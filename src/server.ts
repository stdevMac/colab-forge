import { createHash, createHmac, randomBytes, timingSafeEqual } from "node:crypto";
import { accessSync, existsSync, constants as fsConstants, realpathSync } from "node:fs";
import { lstat, realpath } from "node:fs/promises";
import http from "node:http";
import type { AddressInfo } from "node:net";
import os from "node:os";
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
import { getAppVersion } from "./http/version.js";
import type { ComputeProvider } from "./providers/base.js";
import { ColabCliProvider } from "./providers/colab-cli.js";
import { MockComputeProvider } from "./providers/mock.js";

const LOOPBACK_HOSTS = new Set(["127.0.0.1", "localhost", "::1"]);
const TAURI_WEBVIEW_ORIGINS = new Set([
  "tauri://localhost",
  "http://tauri.localhost",
  "https://tauri.localhost",
]);
const MUTATING_METHODS = new Set(["POST", "PUT", "PATCH", "DELETE"]);
const LOOPBACK_HOST_HEADER_RE = /^(127\.0\.0\.1|localhost|\[::1\])(?::(\d+))?$/i;
const DEFAULT_REQUEST_TIMEOUT_MS = 5 * 60 * 1000;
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

const initializedOrchestrators = new WeakSet<Orchestrator>();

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
  authToken?: string;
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

export function resolveAppDataDir(
  opts: { home?: string; platform?: NodeJS.Platform; env?: NodeJS.ProcessEnv } = {},
): string {
  const home = opts.home ?? os.homedir();
  const platform = opts.platform ?? process.platform;
  const env = opts.env ?? process.env;
  if (platform === "darwin") {
    return path.join(home, "Library", "Application Support", "colab-forge");
  }
  if (platform === "win32") {
    return path.join(env.LOCALAPPDATA ?? path.join(home, "AppData", "Local"), "colab-forge");
  }
  return path.join(env.XDG_DATA_HOME ?? path.join(home, ".local", "share"), "colab-forge");
}

function isWritableWorkingDir(dir: string): boolean {
  if (!dir || dir === "/" || dir === path.parse(dir).root) {
    return false;
  }
  try {
    accessSync(dir, fsConstants.W_OK);
    return true;
  } catch {
    return false;
  }
}

function resolveDefaultDataDir(envValue: string | undefined, subdir: "runs" | "outputs"): string {
  const trimmed = envValue?.trim();
  if (trimmed) {
    return path.resolve(trimmed);
  }
  const cwd = process.cwd();
  if (!isWritableWorkingDir(cwd)) {
    return path.join(resolveAppDataDir(), subdir);
  }
  return path.resolve(cwd, subdir);
}

const SESSION_COOKIE_NAME = "cf_session";

function constantTimeTokenMatch(provided: string, expected: string): boolean {
  const providedDigest = createHash("sha256").update(provided, "utf8").digest();
  const expectedDigest = createHash("sha256").update(expected, "utf8").digest();
  return timingSafeEqual(providedDigest, expectedDigest);
}

function verifyBearerToken(headerValue: string | undefined, expectedToken: string): boolean {
  if (!headerValue) return false;
  const match = /^Bearer\s+(\S+)$/i.exec(headerValue.trim());
  if (!match?.[1]) return false;
  return constantTimeTokenMatch(match[1], expectedToken);
}

function parseCookieValue(cookieHeader: string | undefined, name: string): string | undefined {
  if (!cookieHeader) return undefined;
  const parts = cookieHeader.split(";");
  for (const part of parts) {
    const trimmed = part.trim();
    const eqIdx = trimmed.indexOf("=");
    if (eqIdx <= 0) continue;
    const key = trimmed.slice(0, eqIdx).trim();
    if (key === name) {
      return trimmed.slice(eqIdx + 1).trim();
    }
  }
  return undefined;
}

function verifySessionCookie(cookieHeader: string | undefined, expectedCookie: string): boolean {
  if (!expectedCookie) return false;
  const raw = parseCookieValue(cookieHeader, SESSION_COOKIE_NAME);
  if (!raw) return false;
  return constantTimeTokenMatch(raw, expectedCookie);
}

function isTauriHealthOriginRequest(req: Request): string | null {
  if (req.method.toUpperCase() !== "GET" || req.path.toLowerCase() !== "/api/health") {
    return null;
  }
  const rawOrigin =
    typeof req.headers.origin === "string" ? req.headers.origin.trim().toLowerCase() : "";
  return TAURI_WEBVIEW_ORIGINS.has(rawOrigin) ? rawOrigin : null;
}

function isLongRunningRoute(method: string, lowerPath: string): boolean {
  if (method === "GET") {
    if (lowerPath === "/api/events") return true;
    if (/^\/api\/jobs\/[^/]+\/(?:events|logs)$/.test(lowerPath)) return true;
    return false;
  }
  if (method === "POST") {
    if (lowerPath.startsWith("/v1/")) return true;
    if (lowerPath.startsWith("/api/generate/")) return true;
    if (/^\/api\/sessions\/[^/]+\/start$/.test(lowerPath)) return true;
    if (lowerPath === "/mcp" || lowerPath.startsWith("/mcp/")) return true;
  }
  return false;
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
  const version = opts.version ?? getAppVersion();
  const logger = opts.logger ?? pino({ enabled: false });
  const authToken = (opts.authToken ?? process.env.COLAB_FORGE_AUTH_TOKEN ?? "").trim();
  const sessionCookieSalt = randomBytes(32);
  const expectedSessionCookie =
    authToken.length > 0
      ? createHmac("sha256", sessionCookieSalt).update(authToken, "utf8").digest("hex")
      : "";
  const isRequestAuthenticated = (req: Request): boolean => {
    if (authToken.length === 0) return true;
    const authHeader =
      typeof req.headers.authorization === "string" ? req.headers.authorization : undefined;
    const cookieHeader = typeof req.headers.cookie === "string" ? req.headers.cookie : undefined;
    return (
      verifyBearerToken(authHeader, authToken) ||
      verifySessionCookie(cookieHeader, expectedSessionCookie)
    );
  };

  let orchestrator = opts.orchestrator;
  if (!orchestrator) {
    const useMockProvider = process.env.COLAB_FORGE_PROVIDER?.trim().toLowerCase() === "mock";
    const provider =
      opts.provider ?? (useMockProvider ? new MockComputeProvider() : new ColabCliProvider());
    const registry = opts.registry ?? (await createDefaultRecipeRegistry());
    const stateDir = opts.stateDir ?? (process.env.COLAB_FORGE_STATE_DIR?.trim() || undefined);
    const runsDir = opts.runsDir ?? resolveDefaultDataDir(process.env.COLAB_FORGE_RUNS_DIR, "runs");
    const outputsDir =
      opts.outputsDir ?? resolveDefaultDataDir(process.env.COLAB_FORGE_OUTPUTS_DIR, "outputs");
    const stateStore = new StateStore({ stateDir });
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
      runsDir,
      outputsDir,
      watchdogIntervalMs: opts.watchdogIntervalMs,
      logger,
    });
  }

  if (!initializedOrchestrators.has(orchestrator)) {
    await orchestrator.init();
    initializedOrchestrators.add(orchestrator);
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
  // Allow read-only GET /api/health from Tauri webview origins for splash screen readiness probes.
  app.use(localhostHostValidation());
  const originValidator = localhostOriginValidation();
  app.use((req: Request, res: Response, next: NextFunction) => {
    const tauriHealthOrigin = isTauriHealthOriginRequest(req);
    if (tauriHealthOrigin) {
      res.setHeader("Access-Control-Allow-Origin", tauriHealthOrigin);
      res.setHeader("Vary", "Origin");
      next();
      return;
    }
    originValidator(req, res, next);
  });

  // Exact-port loopback Host + Origin + Sec-Fetch-Site + Content-Type CSRF guard on ALL routes
  app.use((req: Request, res: Response, next: NextFunction) => {
    const method = req.method.toUpperCase();
    const tauriHealthOrigin = isTauriHealthOriginRequest(req);

    const secFetchSite = req.headers["sec-fetch-site"];
    if (
      !tauriHealthOrigin &&
      typeof secFetchSite === "string" &&
      secFetchSite.trim().toLowerCase() === "cross-site"
    ) {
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
    if (rawOrigin && !tauriHealthOrigin) {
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
      if (MUTATING_METHODS.has(method)) {
        const lowerPath = req.path.toLowerCase();
        const isMultipartRoute =
          lowerPath === "/v1/audio/transcriptions" || lowerPath === "/api/generate/vision";
        const isJsonRoute =
          lowerPath === "/api" ||
          lowerPath.startsWith("/api/") ||
          lowerPath === "/v1" ||
          lowerPath.startsWith("/v1/") ||
          lowerPath === "/mcp" ||
          lowerPath.startsWith("/mcp/");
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
    }

    next();
  });

  // Optional Bearer token / HttpOnly session cookie authentication
  if (authToken.length > 0) {
    app.use((req: Request, res: Response, next: NextFunction) => {
      const method = req.method.toUpperCase();
      const lowerPath = req.path.toLowerCase();
      const isHealth = (method === "GET" || method === "HEAD") && lowerPath === "/api/health";
      const isAuthStatus =
        (method === "GET" || method === "HEAD") && lowerPath === "/api/auth/status";
      const isAuthLogin = method === "POST" && lowerPath === "/api/auth/session";
      const isAuthLogout = method === "POST" && lowerPath === "/api/auth/logout";
      const isApi = lowerPath === "/api" || lowerPath.startsWith("/api/");
      const isV1 = lowerPath === "/v1" || lowerPath.startsWith("/v1/");
      const isMcp = lowerPath === "/mcp" || lowerPath.startsWith("/mcp/");
      const isOutputs = lowerPath === "/outputs" || lowerPath.startsWith("/outputs/");

      if (
        isHealth ||
        isAuthStatus ||
        isAuthLogin ||
        isAuthLogout ||
        (!isApi && !isV1 && !isMcp && !isOutputs)
      ) {
        next();
        return;
      }

      if (!isRequestAuthenticated(req)) {
        res.setHeader("WWW-Authenticate", 'Bearer realm="colab-forge"');
        if (isV1) {
          res.status(401).json({
            error: {
              message: "Unauthorized: valid Bearer token required.",
              type: "authentication_error",
              code: "UNAUTHORIZED",
            },
          });
          return;
        }
        res.status(401).json({ error: "Unauthorized: valid Bearer token required." });
        return;
      }

      next();
    });
  }

  // Bypass per-request inactivity timeouts only for SSE and long-running GPU cold-start routes
  app.use((req: Request, res: Response, next: NextFunction) => {
    if (isLongRunningRoute(req.method.toUpperCase(), req.path.toLowerCase())) {
      req.setTimeout(0);
      res.setTimeout(0);
    }
    next();
  });

  // Mount Streamable HTTP MCP (/mcp) with its own 4 MiB JSON body parser BEFORE global 10 MiB parser
  const mcpHandler = mountMcp(app, orchestrator, { version, port, logger });

  // Global 10 MiB JSON body parser for /api/* and /v1/* routes
  app.use(express.json({ limit: "10mb" }));

  // Mount management & SSE API (/api/*)
  app.use(
    "/api",
    createApiRouter(orchestrator, {
      version,
      port,
      auth: {
        authRequired: authToken.length > 0,
        cookieName: SESSION_COOKIE_NAME,
        sessionCookieValue: expectedSessionCookie,
        verifyToken: (candidate: string) =>
          authToken.length === 0 || constantTimeTokenMatch(candidate, authToken),
        isAuthenticated: isRequestAuthenticated,
      },
    }),
  );

  // Mount OpenAI-compatible gateway (/v1/*)
  app.use("/v1", createOpenAiProxyRouter(orchestrator));

  // Harden & serve locally archived GenAI outputs at /outputs (symlink-safe & realpath-contained)
  app.use(
    "/outputs",
    async (req: Request, res: Response, next: NextFunction) => {
      if (req.method !== "GET" && req.method !== "HEAD") {
        res.status(405).json({ error: "Method not allowed" });
        return;
      }

      let decodedPath: string;
      try {
        decodedPath = decodeURIComponent(req.path);
      } catch {
        res.status(404).json({ error: "Not found" });
        return;
      }
      if (decodedPath.includes("\0") || !isSafeOutputExtension(decodedPath)) {
        res.status(404).json({ error: "Not found" });
        return;
      }

      const segments = decodedPath.replace(/^\/+/, "").split("/").filter(Boolean);
      if (
        segments.length === 0 ||
        segments.some(
          (seg) => seg === "." || seg === ".." || seg.startsWith(".") || seg.includes("\\"),
        )
      ) {
        res.status(404).json({ error: "Not found" });
        return;
      }

      let outputsRoot: string;
      try {
        outputsRoot = await realpath(orchestrator.getOutputsDir());
      } catch {
        res.status(404).json({ error: "Not found" });
        return;
      }

      let current = outputsRoot;
      for (let i = 0; i < segments.length; i++) {
        current = path.join(current, segments[i]!);
        try {
          const st = await lstat(current);
          if (st.isSymbolicLink()) {
            res.status(404).json({ error: "Not found" });
            return;
          }
          if (i === segments.length - 1 ? !st.isFile() : !st.isDirectory()) {
            res.status(404).json({ error: "Not found" });
            return;
          }
        } catch {
          res.status(404).json({ error: "Not found" });
          return;
        }
      }

      try {
        const realTarget = await realpath(current);
        const rootPrefix = outputsRoot.endsWith(path.sep)
          ? outputsRoot
          : `${outputsRoot}${path.sep}`;
        if (!realTarget.startsWith(rootPrefix)) {
          res.status(404).json({ error: "Not found" });
          return;
        }
      } catch {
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

  // Serve compiled React Web Studio SPA (with startup-cached existence checks & immutable /assets/*)
  const webDistDir = opts.webDistDir ?? path.join(resolveRepoRoot(), "web", "dist");
  const webAssetsDir = path.join(webDistDir, "assets");
  const indexHtmlPath = path.join(webDistDir, "index.html");
  const hasWebDist = existsSync(webDistDir);
  const hasWebAssets = hasWebDist && existsSync(webAssetsDir);
  const hasIndexHtml = hasWebDist && existsSync(indexHtmlPath);

  if (hasWebAssets) {
    app.use(
      "/assets",
      express.static(webAssetsDir, {
        maxAge: "1y",
        immutable: true,
        index: false,
      }),
    );
  }

  if (hasWebDist) {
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
    if (hasIndexHtml) {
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
  const created = await createApp({
    ...opts,
    runsDir: opts.runsDir ?? (process.env.COLAB_FORGE_RUNS_DIR?.trim() || undefined),
    outputsDir: opts.outputsDir ?? (process.env.COLAB_FORGE_OUTPUTS_DIR?.trim() || undefined),
    stateDir: opts.stateDir ?? (process.env.COLAB_FORGE_STATE_DIR?.trim() || undefined),
    authToken: opts.authToken ?? (process.env.COLAB_FORGE_AUTH_TOKEN?.trim() || undefined),
  });
  const { app, orchestrator, mcpHandler, host } = created;
  const server = http.createServer(app);
  // Keep a finite server-wide requestTimeout (5m) to guard against stalled requests,
  // while SSE & long-boot routes opt out per-request in middleware above.
  server.requestTimeout = DEFAULT_REQUEST_TIMEOUT_MS;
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

  startServer({
    host,
    port,
    logger,
    runsDir: process.env.COLAB_FORGE_RUNS_DIR?.trim() || undefined,
    outputsDir: process.env.COLAB_FORGE_OUTPUTS_DIR?.trim() || undefined,
    stateDir: process.env.COLAB_FORGE_STATE_DIR?.trim() || undefined,
    authToken: process.env.COLAB_FORGE_AUTH_TOKEN?.trim() || undefined,
  })
    .then((started) => {
      logger.info(
        {
          url: started.url,
          mcp: `${started.url}/mcp`,
          provider:
            process.env.COLAB_FORGE_PROVIDER?.trim().toLowerCase() === "mock" ? "mock" : "colab",
          authEnabled: Boolean(process.env.COLAB_FORGE_AUTH_TOKEN?.trim()),
        },
        "colab-forge daemon listening",
      );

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
