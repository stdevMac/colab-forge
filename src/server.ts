import { existsSync, realpathSync } from "node:fs";
import http from "node:http";
import type { AddressInfo } from "node:net";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createMcpExpressApp } from "@modelcontextprotocol/express";
import type { McpHttpHandler } from "@modelcontextprotocol/server";
import express, { type Express, type NextFunction, type Request, type Response } from "express";
import pino, { type Logger } from "pino";
import { CostGuard } from "./core/cost-guard.js";
import { Orchestrator } from "./core/orchestrator.js";
import { type RecipeRegistry, createDefaultRecipeRegistry } from "./core/recipes/registry.js";
import { StateStore } from "./core/state-store.js";
import { DEFAULT_DAEMON_HOST, DEFAULT_DAEMON_PORT } from "./core/types.js";
import { createApiRouter } from "./http/api.js";
import { mountMcp } from "./http/mcp.js";
import { createOpenAiProxyRouter } from "./http/openai-proxy.js";
import type { ComputeProvider } from "./providers/base.js";
import { ColabCliProvider } from "./providers/colab-cli.js";

const LOOPBACK_HOSTS = new Set(["127.0.0.1", "localhost", "::1"]);

export interface CreateServerOptions {
  orchestrator?: Orchestrator;
  provider?: ComputeProvider;
  registry?: RecipeRegistry;
  host?: string;
  port?: number;
  webDistDir?: string;
  runsDir?: string;
  outputsDir?: string;
  stateDir?: string;
  defaultServiceIdleSec?: number;
  watchdogIntervalMs?: number;
  version?: string;
  logger?: Logger;
}

export interface CreatedApp {
  app: Express;
  orchestrator: Orchestrator;
  mcpHandler: McpHttpHandler;
  host: string;
  port: number;
  version: string;
}

export interface StartedServer {
  app: Express;
  server: http.Server;
  host: string;
  port: number;
  url: string;
  orchestrator: Orchestrator;
  close(): Promise<void>;
}

export function isLoopbackHost(host: string): boolean {
  return LOOPBACK_HOSTS.has(host.trim().toLowerCase());
}

export function assertLoopbackHost(host: string): void {
  if (!isLoopbackHost(host)) {
    throw new Error(
      `Refusing to bind colab-forge to non-loopback host "${host}". Only loopback hosts (127.0.0.1, localhost, ::1) are allowed.`,
    );
  }
}

function resolveRepoRoot(): string {
  const currentDir = path.dirname(fileURLToPath(import.meta.url));
  const parent = path.resolve(currentDir, "..");
  // When running compiled JS from dist/src/server.js, parent is dist/.
  if (path.basename(parent) === "dist") {
    return path.resolve(parent, "..");
  }
  return parent;
}

export async function createApp(opts: CreateServerOptions = {}): Promise<CreatedApp> {
  const host = opts.host ?? DEFAULT_DAEMON_HOST;
  assertLoopbackHost(host);

  const port = opts.port ?? DEFAULT_DAEMON_PORT;
  const version = opts.version ?? "0.1.0";
  const logger = opts.logger ?? pino({ enabled: false });

  let orchestrator = opts.orchestrator;
  if (!orchestrator) {
    const provider = opts.provider ?? new ColabCliProvider();
    const registry = opts.registry ?? (await createDefaultRecipeRegistry());
    const stateStore = new StateStore({ stateDir: opts.stateDir });
    await stateStore.init();
    const policy = {
      ...stateStore.getPolicy(),
      ...(opts.defaultServiceIdleSec !== undefined
        ? { defaultServiceIdleSec: opts.defaultServiceIdleSec }
        : {}),
    };
    const costGuard = new CostGuard(provider, policy);
    orchestrator = new Orchestrator({
      provider,
      registry,
      costGuard,
      stateStore,
      runsDir: opts.runsDir,
      outputsDir: opts.outputsDir,
      watchdogIntervalMs: opts.watchdogIntervalMs,
      logger,
    });
  }

  const app = createMcpExpressApp({
    host,
    jsonLimit: "10mb",
  });

  // Mount Streamable HTTP MCP (/mcp)
  const mcpHandler = mountMcp(app, orchestrator, { version, port, logger });

  // Mount management & SSE API (/api/*)
  app.use("/api", createApiRouter(orchestrator, { version, port }));

  // Mount OpenAI-compatible gateway (/v1/*)
  app.use("/v1", createOpenAiProxyRouter(orchestrator));

  // Serve locally archived GenAI outputs at /outputs
  app.use("/outputs", express.static(orchestrator.getOutputsDir()));

  // Serve compiled React Web Studio SPA
  const webDistDir = opts.webDistDir ?? path.join(resolveRepoRoot(), "web", "dist");
  const indexHtmlPath = path.join(webDistDir, "index.html");
  if (existsSync(webDistDir)) {
    app.use(express.static(webDistDir));
  }

  // SPA fallback for non-API / non-MCP / non-v1 / non-outputs GET requests
  app.use((req: Request, res: Response, next: NextFunction) => {
    if (req.method !== "GET") {
      next();
      return;
    }
    if (
      req.path === "/mcp" ||
      req.path.startsWith("/api/") ||
      req.path === "/api" ||
      req.path.startsWith("/v1/") ||
      req.path === "/v1" ||
      req.path.startsWith("/outputs/")
    ) {
      next();
      return;
    }
    if (existsSync(indexHtmlPath)) {
      res.sendFile(indexHtmlPath);
      return;
    }
    res.status(404).json({
      error: "Web Studio build not found. Run `pnpm build:web` to build the UI.",
    });
  });

  return {
    app,
    orchestrator,
    mcpHandler,
    host,
    port,
    version,
  };
}

export async function startServer(opts: CreateServerOptions = {}): Promise<StartedServer> {
  const created = await createApp(opts);
  const { app, orchestrator, mcpHandler, host } = created;
  const server = http.createServer(app);
  // Allow long-running cold-start GPU service boots and model downloads over HTTP.
  server.requestTimeout = 0;

  await new Promise<void>((resolve, reject) => {
    const onError = (err: Error) => {
      reject(err);
    };
    server.once("error", onError);
    server.listen(created.port, host, () => {
      server.off("error", onError);
      resolve();
    });
  });

  const address = server.address() as AddressInfo | null;
  const boundPort = address?.port ?? created.port;
  const urlHost = host.includes(":") ? `[${host}]` : host;
  const url = `http://${urlHost}:${boundPort}`;

  orchestrator.startWatchdog();

  let closing: Promise<void> | null = null;
  const close = (): Promise<void> => {
    closing ??= (async () => {
      await new Promise<void>((resolve) => {
        server.close(() => resolve());
        server.closeIdleConnections?.();
        server.closeAllConnections?.();
      });
      await mcpHandler.close().catch(() => undefined);
      await orchestrator.shutdown();
    })();
    return closing;
  };

  return {
    app,
    server,
    host,
    port: boundPort,
    url,
    orchestrator,
    close,
  };
}

function isEntryPoint(): boolean {
  const arg = process.argv[1];
  if (!arg) return false;
  try {
    return realpathSync(arg) === realpathSync(fileURLToPath(import.meta.url));
  } catch {
    return false;
  }
}

if (isEntryPoint()) {
  const host = process.env.COLAB_FORGE_HOST ?? DEFAULT_DAEMON_HOST;
  const rawPort = process.env.COLAB_FORGE_PORT ?? process.env.PORT;
  const port = rawPort ? Number.parseInt(rawPort, 10) : DEFAULT_DAEMON_PORT;
  const logger = pino({
    level: process.env.LOG_LEVEL ?? "info",
    transport: process.stdout.isTTY ? { target: "pino-pretty" } : undefined,
  });

  startServer({ host, port, logger })
    .then((started) => {
      logger.info({ url: started.url, mcp: `${started.url}/mcp` }, "colab-forge daemon listening");

      const onSignal = () => {
        logger.info("shutting down colab-forge daemon");
        const forceExit = setTimeout(() => process.exit(1), 15_000);
        forceExit.unref();
        void started.close().then(() => process.exit(0));
      };

      process.on("SIGINT", onSignal);
      process.on("SIGTERM", onSignal);
    })
    .catch((err) => {
      console.error(err instanceof Error ? `${err.name}: ${err.message}` : String(err));
      process.exit(1);
    });
}
