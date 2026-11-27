import { existsSync, realpathSync } from "node:fs";
import http from "node:http";
import type { AddressInfo } from "node:net";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { localhostHostValidation, localhostOriginValidation } from "@modelcontextprotocol/express";
import type { McpHttpHandler } from "@modelcontextprotocol/server";
import express, { type Express, type NextFunction, type Request, type Response } from "express";
import pino, { type Logger } from "pino";
import { CostGuard } from "./core/cost-guard.js";
import { Orchestrator } from "./core/orchestrator.js";
import { isSafeOutputExtension } from "./core/path-safety.js";
import { type RecipeRegistry, createDefaultRecipeRegistry } from "./core/recipes/registry.js";
import { StateStore } from "./core/state-store.js";
import { DEFAULT_DAEMON_HOST, DEFAULT_DAEMON_PORT } from "./core/types.js";
import { createApiRouter } from "./http/api.js";
import { mountMcp } from "./http/mcp.js";
import { createOpenAiProxyRouter } from "./http/openai-proxy.js";
import type { ComputeProvider } from "./providers/base.js";
import { ColabCliProvider } from "./providers/colab-cli.js";

const LOOPBACK_HOSTS = new Set(["127.0.0.1", "localhost", "::1"]);
const MUTATING_METHODS = new Set(["POST", "PUT", "PATCH", "DELETE"]);
const LOOPBACK_HOST_HEADER_RE = /^(127\.0\.0\.1|localhost|\[::1\])(?::(\d+))?$/i;
const SPA_CONTENT_SECURITY_POLICY = [
  "default-src 'self'",
  "script-src 'self'",
  "style-src 'self' 'unsafe-inline'",
  "img-src 'self' data: blob:",
  "media-src 'self' data: blob:",
  "font-src 'self' data:",
  "connect-src 'self'",
  "object-src 'none'",
  "base-uri 'self'",
  "frame-ancestors 'none'",
  "form-action 'self'",
].join("; ");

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
  const host = (opts.host ?? DEFAULT_DAEMON_HOST).trim().toLowerCase();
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

  const app = express();
  app.disable("x-powered-by");

  // Global security headers
  app.use((_req: Request, res: Response, next: NextFunction) => {
    res.setHeader("X-Content-Type-Options", "nosniff");
    res.setHeader("X-Frame-Options", "DENY");
    res.setHeader("Referrer-Policy", "no-referrer");
    next();
  });

  // DNS rebinding protection on all routes (loopback host & origin allowlist)
  app.use(localhostHostValidation());
  app.use(localhostOriginValidation());

  // Exact-port loopback Host + Origin + Sec-Fetch-Site + Content-Type CSRF guard on mutating routes
  app.use((req: Request, res: Response, next: NextFunction) => {
    const method = req.method.toUpperCase();
    if (!MUTATING_METHODS.has(method)) {
      next();
      return;
    }

    const secFetchSite = req.headers["sec-fetch-site"];
    if (typeof secFetchSite === "string" && secFetchSite.trim().toLowerCase() === "cross-site") {
      res.status(403).json({ error: "Cross-site requests are forbidden." });
      return;
    }

    const rawHost = typeof req.headers.host === "string" ? req.headers.host.trim() : "";
    const hostMatch = LOOPBACK_HOST_HEADER_RE.exec(rawHost);
    if (!hostMatch) {
      res.status(403).json({ error: "Forbidden Host header." });
      return;
    }
    const rawHostName = hostMatch[1]!.toLowerCase();
    const normalizedHostName =
      rawHostName.startsWith("[") && rawHostName.endsWith("]")
        ? rawHostName.slice(1, -1)
        : rawHostName;
    const hostPort = hostMatch[2] ? Number.parseInt(hostMatch[2], 10) : 80;
    const listeningPort =
      req.socket?.localPort && req.socket.localPort > 0
        ? req.socket.localPort
        : port > 0
          ? port
          : undefined;
    if (listeningPort !== undefined && hostPort !== listeningPort) {
      res.status(403).json({ error: "Host port mismatch." });
      return;
    }

    const rawOrigin = typeof req.headers.origin === "string" ? req.headers.origin.trim() : "";
    if (rawOrigin) {
      let originUrl: URL;
      try {
        originUrl = new URL(rawOrigin);
      } catch {
        res.status(403).json({ error: "Invalid Origin header." });
        return;
      }
      if (originUrl.protocol !== "http:" && originUrl.protocol !== "https:") {
        res.status(403).json({ error: "Forbidden Origin protocol." });
        return;
      }
      const originHostname = originUrl.hostname.toLowerCase();
      const normalizedOriginHost =
        originHostname.startsWith("[") && originHostname.endsWith("]")
          ? originHostname.slice(1, -1)
          : originHostname;
      if (!LOOPBACK_HOSTS.has(normalizedOriginHost)) {
        res.status(403).json({ error: "Forbidden cross-origin request." });
        return;
      }
      if (normalizedOriginHost !== normalizedHostName) {
        res.status(403).json({ error: "Forbidden cross-host Origin header." });
        return;
      }
      const originPort = originUrl.port
        ? Number.parseInt(originUrl.port, 10)
        : originUrl.protocol === "https:"
          ? 443
          : 80;
      if (originPort !== hostPort) {
        res.status(403).json({ error: "Forbidden cross-port Origin header." });
        return;
      }

      // Block simple-request CSRF on mutating JSON routes when a browser Origin is present
      const lowerPath = req.path.toLowerCase();
      const isMultipartRoute = lowerPath === "/v1/audio/transcriptions";
      const isJsonRoute = lowerPath === "/api" || lowerPath.startsWith("/api/");
      const rawContentType =
        typeof req.headers["content-type"] === "string"
          ? req.headers["content-type"].trim().toLowerCase()
          : "";
      if (isJsonRoute && !isMultipartRoute) {
        const isEmptyDelete =
          method === "DELETE" &&
          rawContentType.length === 0 &&
          (!req.headers["content-length"] || req.headers["content-length"] === "0") &&
          !req.headers["transfer-encoding"];
        if (!isEmptyDelete && !rawContentType.startsWith("application/json")) {
          res.status(415).json({
            error: "Unsupported Media Type: expected Content-Type: application/json.",
          });
          return;
        }
      }
    }

    next();
  });

  // Mount Streamable HTTP MCP (/mcp) with its own 4 MiB JSON body parser BEFORE global 10 MiB parser
  const mcpHandler = mountMcp(app, orchestrator, { version, port, logger });

  // Global 10 MiB JSON body parser for /api/* and /v1/* routes
  app.use(express.json({ limit: "10mb" }));

  // Mount management & SSE API (/api/*)
  app.use("/api", createApiRouter(orchestrator, { version, port }));

  // Mount OpenAI-compatible gateway (/v1/*)
  app.use("/v1", createOpenAiProxyRouter(orchestrator));

  // Harden & serve locally archived GenAI outputs at /outputs
  app.use(
    "/outputs",
    (req: Request, res: Response, next: NextFunction) => {
      let decodedPath: string;
      try {
        decodedPath = decodeURIComponent(req.path);
      } catch {
        res.status(404).json({ error: "Not found" });
        return;
      }
      if (!isSafeOutputExtension(decodedPath)) {
        res.status(404).json({ error: "Not found" });
        return;
      }
      res.setHeader("Content-Security-Policy", "default-src 'none'; sandbox");
      res.setHeader("X-Content-Type-Options", "nosniff");
      next();
    },
    express.static(orchestrator.getOutputsDir(), {
      dotfiles: "deny",
      index: false,
    }),
  );

  // Serve compiled React Web Studio SPA
  const webDistDir = opts.webDistDir ?? path.join(resolveRepoRoot(), "web", "dist");
  const indexHtmlPath = path.join(webDistDir, "index.html");
  if (existsSync(webDistDir)) {
    app.use(
      express.static(webDistDir, {
        setHeaders: (res, filePath) => {
          if (filePath.toLowerCase().endsWith(".html")) {
            res.setHeader("Content-Security-Policy", SPA_CONTENT_SECURITY_POLICY);
          }
        },
      }),
    );
  }

  // SPA fallback for non-API / non-MCP / non-v1 / non-outputs GET requests
  app.use((req: Request, res: Response, next: NextFunction) => {
    if (req.method !== "GET") {
      next();
      return;
    }
    const lowerPath = req.path.toLowerCase();
    if (
      lowerPath === "/mcp" ||
      lowerPath.startsWith("/api/") ||
      lowerPath === "/api" ||
      lowerPath.startsWith("/v1/") ||
      lowerPath === "/v1" ||
      lowerPath.startsWith("/outputs/")
    ) {
      next();
      return;
    }
    if (existsSync(indexHtmlPath)) {
      res.setHeader("Content-Security-Policy", SPA_CONTENT_SECURITY_POLICY);
      res.sendFile(indexHtmlPath);
      return;
    }
    res.status(404).json({
      error: "Web Studio build not found. Run `pnpm build:web` to build the UI.",
    });
  });

  // Clean JSON error handling for body-parser 4xx errors (e.g. 413 Payload Too Large, 400 malformed JSON)
  app.use((err: unknown, _req: Request, res: Response, next: NextFunction) => {
    if (res.headersSent) {
      next(err);
      return;
    }
    const status =
      err &&
      typeof err === "object" &&
      "status" in err &&
      typeof (err as { status?: unknown }).status === "number"
        ? (err as { status: number }).status
        : 500;
    if (status >= 400 && status < 500) {
      const message = err instanceof Error ? err.message : "Bad request";
      res.status(status).json({ error: message });
      return;
    }
    next(err);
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
  // Allow long-running cold-start GPU service boots and model downloads over HTTP,
  // while keeping header & keep-alive timeouts cleanly bounded.
  server.requestTimeout = 0;
  server.keepAliveTimeout = 60_000;
  server.headersTimeout = 65_000;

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
