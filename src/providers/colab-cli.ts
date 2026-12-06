import { type ChildProcess, spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync } from "node:fs";
import {
  access,
  chmod,
  copyFile,
  lstat,
  mkdir,
  mkdtemp,
  readFile,
  readdir,
  realpath,
  rename,
  rm,
  stat,
  unlink,
  writeFile,
} from "node:fs/promises";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import { Transform } from "node:stream";
import { fileURLToPath } from "node:url";
import { stripVTControlCharacters } from "node:util";
import { createGunzip } from "node:zlib";
import { execa } from "execa";
import type { Logger } from "pino";
import { assertSafeLocalPath } from "../core/path-safety.js";
import {
  type AccountUsage,
  type AuthStatus,
  GPU_SPECS,
  GPU_TIERS,
  type GpuTier,
  HIGH_MEM_UNSUPPORTED_GPUS,
} from "../core/types.js";
import {
  type ComputeProvider,
  ProviderError,
  type ProviderErrorCode,
  type ProviderSessionInfo,
  type ProvisionOptions,
  type ProvisionResult,
  type RunScriptOptions,
  type RunScriptResult,
  type TransferOptions,
  type TunnelHandle,
  type TunnelOptions,
} from "./base.js";

// ---------------------------------------------------------------------------
// Types & Configuration
// ---------------------------------------------------------------------------

export type ProviderLogger = Pick<Logger, "debug" | "info" | "warn" | "error">;

export interface ExecResult {
  exitCode: number;
  stdout: string;
  stderr: string;
}

export interface ExecCallOptions {
  env?: Record<string, string | undefined>;
  input?: string;
  timeoutMs?: number;
  signal?: AbortSignal;
  onStdoutLine?: (line: string) => void;
  onStderrLine?: (line: string) => void;
}

export type ExecFn = (
  command: string,
  args: string[],
  options?: ExecCallOptions,
) => Promise<ExecResult>;

export interface ColabCliProviderOptions {
  configDir?: string;
  colabBin?: string;
  sshBin?: string;
  /** Override SSH ControlMaster socket directory (primarily for tests). */
  controlDir?: string;
  /** Override SSH tunnel readiness timeout in ms (primarily for tests). */
  tunnelReadyTimeoutMs?: number;
  defaultHighMem?: boolean;
  enableCaffeinate?: boolean;
  logger?: ProviderLogger;
  execFn?: ExecFn;
  /** Override backoff delays (ms) for `waitOnBusy` retries (primarily for tests). */
  retryDelaysMs?: number[];
  /** Override SSH ProxyCommand transport ("native" omits Origin header; "colab" delegates to `colab ssh --proxy-mode`). */
  sshProxyMode?: "native" | "colab";
  /** Override backoff delays (ms) for transient SSH transport/transfer retries (primarily for tests). */
  sshRetryDelaysMs?: number[];
}

export interface ClassifiedColabError {
  code: ProviderErrorCode;
  httpStatus?: number;
  retryable: boolean;
  message: string;
}

// ---------------------------------------------------------------------------
// Pure Helpers
// ---------------------------------------------------------------------------

const REMOTE_PATH_PREAMBLE =
  'export PATH="/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin:$PATH"\n';

const DEFAULT_WAIT_DELAYS_MS = [5_000, 10_000, 15_000, 25_000, 40_000, 60_000];
const DEFAULT_SSH_RETRY_DELAYS_MS = [1_500, 3_000, 5_000, 8_000];

const VALID_ENV_KEY_RE = /^[A-Za-z_][A-Za-z0-9_]*$/;
const SESSION_NAME_RE = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$/;
const ORPHAN_ID_RE = /^[a-zA-Z0-9._:-]+$/;

const COLAB_QUICK_TIMEOUT_MS = 45_000;
const COLAB_PROVISION_TIMEOUT_MS = 120_000;
const MAX_RECONNECT_ATTEMPTS = 3;
const MAX_STREAM_LINE_CHARS = 64 * 1024;
const MAX_STREAM_TAIL_CHARS = 64 * 1024;
const MAX_PIPE_STDERR_CHARS = 64 * 1024;
const DEFAULT_TRANSFER_TIMEOUT_MS = 30 * 60 * 1000;
const DEFAULT_MAX_DOWNLOAD_BYTES = 10 * 1024 * 1024 * 1024;
const MAX_EXTRACTED_FILES = 50_000;

export const DEFAULT_SSH_CONTROL_DIR =
  process.platform === "win32"
    ? path.join(os.tmpdir(), "cf-ssh")
    : `/tmp/cf-ssh-${typeof process.getuid === "function" ? process.getuid() : process.pid}`;

/**
 * Builds a short, deterministic OpenSSH ControlPath socket path (< 80 chars for
 * macOS's 104-byte Unix `sun_path` limit) under `/tmp/cf-ssh/`.
 */
export function buildControlSocketPath(
  sessionName: string,
  configDir: string,
  controlDir = DEFAULT_SSH_CONTROL_DIR,
): string {
  const hash = createHash("sha256")
    .update(`${configDir}:${sessionName}`)
    .digest("hex")
    .slice(0, 12);
  return path.join(controlDir, `cf-ssh-${hash}.sock`);
}

function assertNoControlNewlines(value: string, label: string): void {
  if (/[\r\n\0]/.test(value)) {
    throw new ProviderError(`${label} contains invalid newline or NUL characters.`, {
      code: "BAD_REQUEST",
      retryable: false,
    });
  }
}

export function assertValidSessionName(sessionName: string): void {
  if (!SESSION_NAME_RE.test(sessionName)) {
    throw new ProviderError(
      `Invalid session name "${sessionName}". Must match ${SESSION_NAME_RE.source}.`,
      { code: "BAD_REQUEST", retryable: false },
    );
  }
}

function assertValidOrphanId(endpointOrName: string): void {
  if (!ORPHAN_ID_RE.test(endpointOrName) || endpointOrName.startsWith("-")) {
    throw new ProviderError(
      `Invalid orphan session identifier "${endpointOrName}". Must match ${ORPHAN_ID_RE.source} and not start with '-'.`,
      { code: "BAD_REQUEST", retryable: false },
    );
  }
}

function escapeSshPercent(value: string): string {
  return value.replaceAll("%", "%%");
}

function shellQuote(value: string): string {
  if (/^[A-Za-z0-9_./:@=-]+$/.test(value)) {
    return value;
  }
  return `'${value.replaceAll("'", "'\\''")}'`;
}

function expandHome(filePath: string): string {
  if (filePath === "~") return os.homedir();
  if (filePath.startsWith("~/")) {
    return path.join(os.homedir(), filePath.slice(2));
  }
  return filePath;
}

function normalizeGpuTier(raw: string): GpuTier | undefined {
  const upper = raw.trim().toUpperCase();
  if (upper === "NONE" || upper === "CPU") return "CPU";
  for (const tier of GPU_TIERS) {
    if (tier === upper) return tier;
  }
  return undefined;
}

/**
 * Strips ANSI escapes, Rich traceback box borders, and Python traceback code
 * frames (including 80-col wrapped paths/expressions inside a Rich Traceback box)
 * so error classification only inspects the real diagnostic message rather than
 * source lines in a frame.
 */
export function stripRichBoxBorders(text: string): string {
  const noAnsi = stripVTControlCharacters(text);
  const keptLines: string[] = [];
  let inTracebackBox = false;

  for (const rawLine of noAnsi.split(/\r?\n/)) {
    const trimmed = rawLine.trim();
    if (!trimmed) continue;

    // Detect opening of a Rich Traceback panel (`╭─── Traceback (most recent call last) ───╮`)
    if (/^[╭┌][─━═]/.test(trimmed) && /\bTraceback\b/i.test(trimmed)) {
      inTracebackBox = true;
      continue;
    }

    // Closing border of any Rich box (`╰───...───╯`)
    if (/^[╰└][─━═]{2,}/.test(trimmed)) {
      inTracebackBox = false;
      continue;
    }

    // While inside a Rich Traceback box, drop all framed stack/code/locals lines
    if (inTracebackBox) {
      if (/^[│┃├┤─━═]/.test(trimmed)) {
        continue;
      }
      // If a non-box line appears, we have exited the traceback box.
      inTracebackBox = false;
    }

    // Drop pure horizontal borders & box headers/footers: ╭───...───╮, ├───...───┤
    if (/^[╭╰├┤┌┐└┘┬┴┼─━═]+/.test(trimmed) && /[─━═]{2,}/.test(trimmed)) {
      continue;
    }

    // Inside a non-traceback Rich panel (`│ ... │` or `┃ ... ┃`)
    if (/^[│┃]/.test(trimmed)) {
      const inner = trimmed.replace(/^[│┃]\s?/, "").replace(/\s?[│┃]$/, "");
      // Drop Rich traceback code-frame lines: `170 │ except ...`, `❱ 170 │ ...`, `│ ...`
      if (/^(?:❱\s*)?\d*\s*[│┃]/.test(inner.trim())) {
        continue;
      }
      // Drop Rich traceback file/function header lines: `/path/to/file.py:170 in func`
      if (/^\S+\.py:\d+\s+in\s+/.test(inner.trim())) {
        continue;
      }
      // Drop Rich locals/traceback decorative markers
      if (/^(?:locals|Traceback\b)/i.test(inner.trim())) {
        continue;
      }
      const cleanedInner = inner.trim();
      if (cleanedInner) {
        keptLines.push(cleanedInner);
      }
      continue;
    }

    keptLines.push(trimmed);
  }

  return keptLines.join("\n").trim();
}

function extractHttpStatus(text: string): number | undefined {
  const explicit =
    text.match(/\bHTTP(?:\/\d(?:\.\d)?)?\s*(?:status(?:\s+code)?[:\s]*)?(\d{3})\b/i) ??
    text.match(/\bstatus(?:\s+code)?[:\s=]+(\d{3})\b/i) ??
    text.match(
      /\b(400|401|403|404|412|429|500|502|503|504)\s+(?:Client|Server|Error|Bad|Unauthorized|Forbidden|Not Found|Precondition|Too Many|Service|Gateway)/i,
    ) ??
    text.match(/\b(400|401|403|412|429|502|503|504)\b/);

  if (!explicit?.[1]) return undefined;
  const parsed = Number.parseInt(explicit[1], 10);
  return Number.isNaN(parsed) ? undefined : parsed;
}

/**
 * Returns true when stderr/stdout indicates a network or sandbox HTTP proxy is blocking
 * WebSocket upgrades (HTTP 403) rather than a Colab runtime-proxy or OAuth error.
 */
export function isProxyBlockedSshError(stderr: string, stdout = ""): boolean {
  const combined = `${stdout}\n${stderr}`;
  if (/websocket\s+upgrades?\s+(?:are\s+)?not\s+allowed/i.test(combined)) {
    return true;
  }
  if (/\[colab-proxy\]\s+HTTP\s+proxy\s+rejected\b/i.test(combined)) {
    return true;
  }
  if (/tunnel\s+connection\s+failed:\s*403/i.test(combined)) {
    return true;
  }
  // Never misclassify Colab's own "runtime-proxy token may lack permission" HTTP 403 message
  // as a local sandbox/network HTTP proxy rejection.
  const withoutRuntimeProxy = combined.replace(/\bruntime-proxy\b/gi, "");
  return (
    /(?:\b403\b|\bforbidden\b)/i.test(withoutRuntimeProxy) &&
    /(?:sandbox\s+proxy|http(?:s)?\s+proxy|proxy\s+(?:rejected|blocked|denied|forbidden|error)|blocked\s+by\s+(?:a\s+|the\s+)?proxy)/i.test(
      withoutRuntimeProxy,
    )
  );
}

export function formatProxyBlockedMessage(detail?: string): string {
  const trimmed = detail ? stripRichBoxBorders(detail).replace(/\s+/g, " ").trim() : "";
  const suffix = trimmed ? ` (${trimmed.slice(0, 240)})` : "";
  return `WebSocket upgrade blocked by proxy (HTTP 403). Run colab-forge outside the sandboxed proxy (e.g. directly in macOS Terminal or the local desktop daemon).${suffix}`;
}

/**
 * Returns true when an SSH subprocess or transfer pipeline failed due to a transient
 * transport/proxy hiccup (fresh VM sshd startup race, WebSocket close -> `Connection
 * closed by UNKNOWN port 65535`, stale ControlMaster socket, HTTP 429 single-slot
 * race, HTTP 502/503/504, or network timeout) rather than a remote command exit code
 * or permanent auth/proxy rejection.
 */
export function isTransientSshTransportError(
  exitCode: number | null,
  stderr: string,
  stdout = "",
): boolean {
  const combined = `${stdout}\n${stderr}`;
  if (isProxyBlockedSshError(stderr, stdout)) {
    return false;
  }

  // Permanent SSH / Colab session failures — never retry blindly.
  if (
    /\b(permission denied|publickey|unsupported key type|missing pubkey|HTTP 401|HTTP 403|HTTP 404|does not expose the \/colab\/ssh endpoint|session ['"][^'"]+['"] not found|no such file or directory)\b/i.test(
      combined,
    )
  ) {
    return false;
  }

  // Explicit transient SSH / Colab WebSocket proxy error signatures
  if (
    /connection closed by unknown port 65535|connection closed by remote host|kex_exchange_identification|banner exchange|connection reset by peer|broken pipe|mux_client_request_session|controlsocket .* already exists|control socket connect|client_loop: send disconnect|\b429\b|already-active[- ]?ssh|already-active-session|ssh session limit|\b502\b|bad gateway|local sshd is unreachable|\b503\b|service unavailable|\b504\b|gateway timeout|websocket connection failed|websockettimeoutexception|websocket.*closed|timed out/i.test(
      combined,
    )
  ) {
    return true;
  }

  // OpenSSH uses exit code 255 exclusively for SSH transport/connection errors
  // (remote commands propagate their own exit codes 0..254).
  if (exitCode === 255) {
    return true;
  }

  return false;
}

/**
 * Classifies Colab CLI error output into structured `ProviderErrorCode` values.
 *
 * Hard-stop (`retryable: false`): HTTP 400, 401, 403, 412, 429, auth, quota, bad request,
 * or proxy-blocked WebSocket upgrades.
 * Retryable (`retryable: true`, `GPU_UNAVAILABLE`): HTTP 502, 503, 504, Service Unavailable,
 * transient capacity / network / timeout errors.
 */
export function classifyColabError(output: string): ClassifiedColabError {
  const stripped = stripRichBoxBorders(output);
  const flat = stripped.replace(/\s+/g, " ").trim();
  const message = flat || "Unknown Colab CLI error";
  const httpStatus = extractHttpStatus(flat);

  // 0. Proxy blocking WebSocket upgrades (403) — NOT an OAuth login failure!
  if (isProxyBlockedSshError(flat)) {
    return {
      code: "SSH_FAILED",
      httpStatus: 403,
      retryable: false,
      message: formatProxyBlockedMessage(flat),
    };
  }

  // 0b. Colab runtime /colab/ssh HTTP 403 — NOT an OAuth login failure!
  if (
    httpStatus === 403 &&
    (/runtime-proxy token may lack permission/i.test(flat) ||
      /refused the \/colab\/ssh upgrade/i.test(flat))
  ) {
    return {
      code: "SSH_FAILED",
      httpStatus: 403,
      retryable: false,
      message: `Colab runtime rejected SSH WebSocket upgrade (HTTP 403): ${flat}`,
    };
  }

  // 1. Auth failures (401 / 403 / OAuth token errors / interactive OAuth EOF) — hard stop
  if (
    httpStatus === 401 ||
    httpStatus === 403 ||
    /\b(unauthorized|forbidden|invalid_grant|not authenticated|login required|re-authenticate|credentials?.*(?:invalid|expired|missing)|token.*expired|EOFError)\b/i.test(
      flat,
    ) ||
    /To authorize colab-cli|Enter the authorization code|visit this URL/i.test(flat)
  ) {
    return {
      code: "NOT_AUTHENTICATED",
      httpStatus: httpStatus ?? (/\bforbidden\b/i.test(flat) ? 403 : 401),
      retryable: false,
      message,
    };
  }

  // 2. Rate limiting / SSH session cap (429) — hard stop
  if (
    httpStatus === 429 ||
    /\b(too many requests|rate[- ]?limit|already-active-session|ssh session limit)\b/i.test(flat)
  ) {
    return {
      code: "RATE_LIMITED",
      httpStatus: 429,
      retryable: false,
      message,
    };
  }

  // 3. Quota / precondition / too many assignments (412) — hard stop
  if (
    httpStatus === 412 ||
    /\b(TooManyAssignmentsError|allocation refused|precondition failed|no quota|insufficient|quota exceeded|not entitled|too many active sessions)\b/i.test(
      flat,
    )
  ) {
    return {
      code: "QUOTA_EXCEEDED",
      httpStatus:
        httpStatus ?? (/\bprecondition|TooManyAssignmentsError\b/i.test(flat) ? 412 : undefined),
      retryable: false,
      message,
    };
  }

  // 4. Bad request / unsupported tier or machine shape (400) — tier-rejectable / non-retryable
  if (
    httpStatus === 400 ||
    /\b(backend rejected|bad request|unsupported value|invalid tier|shape=hm)\b/i.test(flat)
  ) {
    return {
      code: "BAD_REQUEST",
      httpStatus: 400,
      retryable: false,
      message,
    };
  }

  // 5. Transient capacity / gateway / service unavailable / network hiccup (502 / 503 / 504) — retryable
  if (
    httpStatus === 502 ||
    httpStatus === 503 ||
    httpStatus === 504 ||
    /\b(service\s+unavailable|bad\s+gateway|gateway\s+timeout|capacity|unavailable|resource\s+exhausted|ReadTimeout|ConnectTimeout|ConnectionError|RemoteDisconnected|ChunkedEncodingError|ECONNRESET|ETIMEDOUT|timed\s+out|temporary|no backends? available)\b/i.test(
      flat,
    )
  ) {
    const inferredStatus =
      httpStatus ??
      (/\bservice\s+unavailable\b/i.test(flat)
        ? 503
        : /\bbad\s+gateway\b/i.test(flat)
          ? 502
          : /\bgateway\s+timeout\b/i.test(flat)
            ? 504
            : undefined);
    return {
      code: "GPU_UNAVAILABLE",
      httpStatus: inferredStatus,
      retryable: true,
      message,
    };
  }

  // 6. Session not found — non-retryable
  if (/\b(not found|does not exist|no active sessions?)\b/i.test(flat)) {
    return {
      code: "SESSION_NOT_FOUND",
      httpStatus,
      retryable: false,
      message,
    };
  }

  return {
    code: "UNKNOWN",
    httpStatus,
    retryable: false,
    message,
  };
}

/**
 * Parses `colab usage` output into structured `AccountUsage`.
 *
 * Supports real `google-colab-cli` v0.8.0 output:
 *   Current balance: 999.84 compute units
 *   Usage rate: 0.00/hr
 *   Active assignments: 0
 * as well as variants like `Balance: 999.84 Compute Units`, `Usage rate: 1.24 CU/hr`.
 */
export function parseColabUsageOutput(output: string): AccountUsage {
  const clean = stripRichBoxBorders(output);

  const balanceMatch = clean.match(
    /(?:current\s+)?balance\s*[:=]\s*([\d,]+(?:\.\d+)?)\s*(?:compute\s+units?|cu\b)?/i,
  );
  if (!balanceMatch?.[1]) {
    throw new ProviderError(
      `Failed to parse compute-unit balance from colab usage output: ${clean}`,
      {
        code: "UNKNOWN",
        retryable: false,
      },
    );
  }

  const rateMatch = clean.match(
    /(?:usage|burn|consumption)\s*rate\s*[:=]\s*([\d,]+(?:\.\d+)?)\s*(?:cu\s*)?(?:\/\s*hr|per\s*hour)?/i,
  );
  const assignmentsMatch = clean.match(/active\s+assignments?\s*[:=]\s*(\d+)/i);

  const balanceCu = Number.parseFloat(balanceMatch[1].replaceAll(",", ""));
  const burnRateCuHr = rateMatch?.[1] ? Number.parseFloat(rateMatch[1].replaceAll(",", "")) : 0;
  const activeAssignments = assignmentsMatch?.[1] ? Number.parseInt(assignmentsMatch[1], 10) : 0;

  return {
    balanceCu,
    burnRateCuHr,
    activeAssignments,
    checkedAt: new Date().toISOString(),
  };
}

/**
 * Parses `colab status` or `colab sessions` output into `ProviderSessionInfo[]`.
 *
 * Real `google-colab-cli` format:
 *   [my-sess] m-s-abc123 | Hardware: L4 | Shape: Standard | Variant: GPU | Status: IDLE
 */
export function parseColabStatusOutput(output: string): ProviderSessionInfo[] {
  const clean = stripVTControlCharacters(output);
  if (!clean.trim() || /no active sessions/i.test(clean)) {
    return [];
  }

  const sessions: ProviderSessionInfo[] = [];

  for (const rawLine of clean.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith("[colab]") || line.startsWith("Last Execution:")) {
      continue;
    }

    // Standard `colab status` / `colab sessions` format:
    //   `[name] endpoint | Hardware: ...`
    //   `[?] endpoint | Hardware: ...` (server-side orphaned assignment)
    const bracketMatch = line.match(/^\[([^\]]+)\]\s+(\S+)(?:\s*\|\s*(.*))?$/);
    if (bracketMatch) {
      const bracketName = bracketMatch[1]!.trim();
      const endpoint = bracketMatch[2]!.trim();
      const rest = bracketMatch[3] ?? "";

      const hwMatch = rest.match(/(?:Hardware|GPU|Accelerator):\s*([^|]+)/i);
      const statusMatch = rest.match(/Status:\s*([^|]+)/i);
      const startedMatch = rest.match(/Started:\s*([^|]+)/i);

      const gpu = hwMatch?.[1] ? normalizeGpuTier(hwMatch[1]) : undefined;
      const status = statusMatch?.[1]?.trim() || "ACTIVE";
      const startedAt = startedMatch?.[1]?.trim();

      const isOrphan =
        bracketName === "?" ||
        bracketName.toLowerCase() === "orphan" ||
        bracketName.toLowerCase() === "untracked" ||
        /\borphan(?:ed)?\b/i.test(rest);

      const info: ProviderSessionInfo = {
        name: bracketName === "?" ? endpoint : bracketName,
        gpu,
        status,
        endpoint,
        startedAt,
      };
      if (isOrphan) {
        info.orphaned = true;
      }

      sessions.push(info);
    }
  }

  return sessions;
}

/**
 * Builds the exact CLI argument list for `colab new`, enforcing:
 * - `--config <configPath>` precedes the `new` subcommand
 * - `--gpu <tier>` is omitted for `CPU`
 * - `--high-mem` is NEVER passed for `HIGH_MEM_UNSUPPORTED_GPUS` (`G4`, `L4`)
 */
export function buildProvisionArgs(
  sessionName: string,
  gpu: GpuTier,
  opts: { configPath: string; highMem?: boolean },
): string[] {
  assertValidSessionName(sessionName);
  if (!(GPU_TIERS as readonly string[]).includes(gpu)) {
    throw new ProviderError(
      `Invalid GPU tier "${String(gpu)}". Expected one of: ${GPU_TIERS.join(", ")}.`,
      { code: "BAD_REQUEST", retryable: false },
    );
  }
  const args = ["--config", opts.configPath, "new", "-s", sessionName];
  if (gpu !== "CPU") {
    args.push("--gpu", gpu);
  }
  if (opts.highMem && !HIGH_MEM_UNSUPPORTED_GPUS.includes(gpu)) {
    args.push("--high-mem");
  }
  return args;
}

/**
 * Ensures a dedicated Ed25519 SSH keypair exists at `keyPath` with `0600` permissions.
 * Idempotent: if the key already exists, enforces `0600` and returns `created: false`.
 */
export async function ensureEd25519Key(
  keyPath: string,
): Promise<{ privateKeyPath: string; publicKeyPath: string; created: boolean }> {
  const privateKeyPath = path.resolve(expandHome(keyPath));
  const publicKeyPath = `${privateKeyPath}.pub`;

  let exists = false;
  try {
    await access(privateKeyPath);
    exists = true;
  } catch {
    exists = false;
  }

  if (exists) {
    await chmod(privateKeyPath, 0o600);
    let pubExists = false;
    try {
      await access(publicKeyPath);
      pubExists = true;
    } catch {
      pubExists = false;
    }
    if (!pubExists) {
      const derived = await execa("ssh-keygen", ["-y", "-f", privateKeyPath], {
        reject: false,
      });
      if (derived.exitCode === 0 && derived.stdout.trim()) {
        await writeFile(publicKeyPath, `${derived.stdout.trim()}\n`, { mode: 0o644 });
      }
    }
    return { privateKeyPath, publicKeyPath, created: false };
  }

  await mkdir(path.dirname(privateKeyPath), { recursive: true, mode: 0o700 });

  const result = await execa(
    "ssh-keygen",
    ["-t", "ed25519", "-N", "", "-f", privateKeyPath, "-C", "colab-forge"],
    { reject: false },
  );

  if (result.exitCode !== 0) {
    throw new ProviderError(
      `Failed to generate Ed25519 SSH key at ${privateKeyPath}: ${result.stderr || result.stdout}`,
      { code: "SSH_FAILED", retryable: false },
    );
  }

  await chmod(privateKeyPath, 0o600);
  return { privateKeyPath, publicKeyPath, created: true };
}

// ---------------------------------------------------------------------------
// Internal Subprocess & Network Helpers
// ---------------------------------------------------------------------------

function buildColabEnv(
  extra?: Record<string, string | undefined>,
): Record<string, string | undefined> {
  const localBin = path.join(os.homedir(), ".local", "bin");
  const currentPath = extra?.PATH ?? process.env.PATH ?? "";
  const pathParts = currentPath.split(path.delimiter).filter(Boolean);
  if (!pathParts.includes(localBin)) {
    pathParts.push(localBin);
  }

  return {
    ...process.env,
    ...extra,
    PATH: pathParts.join(path.delimiter),
    COLAB_CLI_ASSIGN_RETRIES: "0",
    NO_COLOR: "1",
  };
}

function resolveNativeSshProxyScript(): string | null {
  try {
    const dir = path.dirname(fileURLToPath(import.meta.url));
    const candidates = [
      path.join(dir, "colab-ssh-proxy.js"),
      path.resolve(dir, "../../dist/src/providers/colab-ssh-proxy.js"),
    ];
    for (const candidate of candidates) {
      if (existsSync(candidate)) {
        return candidate;
      }
    }
  } catch {
    // Fallback to `colab ssh --proxy-mode`.
  }
  return null;
}

function buildSshEnv(
  extra?: Record<string, string | undefined>,
): Record<string, string | undefined> {
  return {
    ...buildColabEnv(extra),
    SHELL: "/bin/sh",
  };
}

function appendTail(current: string, chunk: string, maxChars: number): string {
  const combined = current + chunk;
  return combined.length > maxChars ? combined.slice(-maxChars) : combined;
}

export function attachLineReader(
  stream: NodeJS.ReadableStream | null,
  onLine: (line: string) => void,
  maxLineChars = MAX_STREAM_LINE_CHARS,
): void {
  if (!stream) return;
  let buffer = "";
  let droppingUntilBreak = false;

  stream.on("data", (chunk: Buffer | string) => {
    const text = typeof chunk === "string" ? chunk : chunk.toString("utf8");
    let start = 0;

    for (let i = 0; i < text.length; i += 1) {
      const code = text.charCodeAt(i);
      if (code === 10 || code === 13) {
        if (droppingUntilBreak) {
          droppingUntilBreak = false;
          buffer = "";
        } else {
          const piece = text.slice(start, i);
          const full = buffer.length > 0 ? buffer + piece : piece;
          buffer = "";
          if (full.length > 0 || code === 10) {
            onLine(full.length > maxLineChars ? full.slice(0, maxLineChars) : full);
          }
        }
        // Treat CRLF as a single line break.
        if (code === 13 && i + 1 < text.length && text.charCodeAt(i + 1) === 10) {
          i += 1;
        }
        start = i + 1;
      }
    }

    if (start < text.length && !droppingUntilBreak) {
      const rem = text.slice(start);
      if (buffer.length + rem.length >= maxLineChars) {
        const capped = (buffer + rem).slice(0, maxLineChars);
        buffer = "";
        droppingUntilBreak = true;
        onLine(capped);
      } else {
        buffer += rem;
      }
    }
  });

  stream.on("end", () => {
    if (!droppingUntilBreak && buffer.length > 0) {
      onLine(buffer);
    }
    buffer = "";
    droppingUntilBreak = false;
  });
}

async function defaultExecFn(
  command: string,
  args: string[],
  options: ExecCallOptions = {},
): Promise<ExecResult> {
  const hasStreamCallbacks = Boolean(options.onStdoutLine || options.onStderrLine);
  const subprocess = execa(command, args, {
    env: options.env,
    ...(options.input !== undefined
      ? { input: options.input, stdio: ["pipe", "pipe", "pipe"] as const }
      : { stdio: ["ignore", "pipe", "pipe"] as const }),
    ...(hasStreamCallbacks ? { buffer: false } : {}),
    timeout: options.timeoutMs,
    cancelSignal: options.signal,
    reject: false,
  });

  let stdoutTail = "";
  let stderrTail = "";

  if (hasStreamCallbacks) {
    subprocess.stdout?.on("data", (chunk: Buffer | string) => {
      stdoutTail = appendTail(
        stdoutTail,
        typeof chunk === "string" ? chunk : chunk.toString("utf8"),
        MAX_STREAM_TAIL_CHARS,
      );
    });
    subprocess.stderr?.on("data", (chunk: Buffer | string) => {
      stderrTail = appendTail(
        stderrTail,
        typeof chunk === "string" ? chunk : chunk.toString("utf8"),
        MAX_STREAM_TAIL_CHARS,
      );
    });
  }

  if (options.onStdoutLine) {
    attachLineReader(subprocess.stdout, options.onStdoutLine);
  }
  if (options.onStderrLine) {
    attachLineReader(subprocess.stderr, options.onStderrLine);
  }

  try {
    const res = await subprocess;
    if (res.isCanceled) {
      throw new ProviderError(`Command cancelled: ${command}`, {
        code: "CANCELLED",
        retryable: false,
      });
    }
    if (res.timedOut) {
      throw new ProviderError(`Command timed out after ${options.timeoutMs}ms: ${command}`, {
        code: "TIMEOUT",
        retryable: true,
      });
    }
    return {
      exitCode: res.exitCode ?? 1,
      stdout: hasStreamCallbacks ? stdoutTail : typeof res.stdout === "string" ? res.stdout : "",
      stderr: hasStreamCallbacks ? stderrTail : typeof res.stderr === "string" ? res.stderr : "",
    };
  } catch (err) {
    if (err instanceof ProviderError) throw err;
    const nodeErr = err as NodeJS.ErrnoException & { isCanceled?: boolean; timedOut?: boolean };
    if (nodeErr.isCanceled || options.signal?.aborted) {
      throw new ProviderError(`Command cancelled: ${command}`, {
        code: "CANCELLED",
        retryable: false,
        cause: err,
      });
    }
    if (nodeErr.timedOut) {
      throw new ProviderError(`Command timed out: ${command}`, {
        code: "TIMEOUT",
        retryable: true,
        cause: err,
      });
    }
    if (nodeErr.code === "ENOENT") {
      throw new ProviderError(`Executable not found: ${command}`, {
        code: "CLI_NOT_INSTALLED",
        retryable: false,
        cause: err,
      });
    }
    throw new ProviderError(`Failed to run ${command}: ${String(err)}`, {
      code: "UNKNOWN",
      retryable: false,
      cause: err,
    });
  }
}

async function allocateEphemeralPort(): Promise<number> {
  return new Promise<number>((resolve, reject) => {
    const server = net.createServer();
    server.unref();
    server.on("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      if (!addr || typeof addr === "string") {
        server.close(() => reject(new Error("Failed to resolve ephemeral port")));
        return;
      }
      const { port } = addr;
      server.close((err) => {
        if (err) reject(err);
        else resolve(port);
      });
    });
  });
}

async function probeTcpPort(host: string, port: number, timeoutMs = 500): Promise<boolean> {
  return new Promise<boolean>((resolve) => {
    const socket = net.createConnection({ host, port });
    const done = (ok: boolean) => {
      socket.removeAllListeners();
      socket.destroy();
      resolve(ok);
    };
    socket.setTimeout(timeoutMs);
    socket.once("connect", () => done(true));
    socket.once("timeout", () => done(false));
    socket.once("error", () => done(false));
  });
}

async function sleepWithSignal(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) {
    throw new ProviderError("Operation cancelled", { code: "CANCELLED", retryable: false });
  }
  await new Promise<void>((resolve, reject) => {
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(new ProviderError("Operation cancelled", { code: "CANCELLED", retryable: false }));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

export interface PipedProcessOptions {
  signal?: AbortSignal;
  timeoutMs?: number;
  maxBytes?: number;
  /** When true, gunzips `src.stdout` in-process and enforces `maxBytes` on the decompressed byte count. */
  gunzip?: boolean;
}

export async function runPipedProcesses(
  src: { command: string; args: string[]; env?: Record<string, string | undefined> },
  dst: { command: string; args: string[]; env?: Record<string, string | undefined> },
  opts: PipedProcessOptions = {},
): Promise<void> {
  if (opts.signal?.aborted) {
    throw new ProviderError("Transfer cancelled", { code: "CANCELLED", retryable: false });
  }

  return new Promise<void>((resolve, reject) => {
    const srcProc = spawn(src.command, src.args, {
      env: src.env as NodeJS.ProcessEnv,
      stdio: ["ignore", "pipe", "pipe"],
    });
    const dstProc = spawn(dst.command, dst.args, {
      env: dst.env as NodeJS.ProcessEnv,
      stdio: ["pipe", "ignore", "pipe"],
    });

    let srcStderr = "";
    let dstStderr = "";
    let settled = false;
    let totalBytes = 0;
    let timeoutHandle: NodeJS.Timeout | null = null;

    const killChild = (proc: ChildProcess) => {
      if (proc.exitCode !== null || proc.killed) return;
      try {
        proc.kill("SIGTERM");
      } catch {
        // Ignore.
      }
      const forceTimer = setTimeout(() => {
        if (proc.exitCode === null) {
          try {
            proc.kill("SIGKILL");
          } catch {
            // Ignore.
          }
        }
      }, 1_000);
      forceTimer.unref();
    };

    const cleanup = () => {
      if (timeoutHandle !== null) {
        clearTimeout(timeoutHandle);
        timeoutHandle = null;
      }
      if (opts.signal) {
        opts.signal.removeEventListener("abort", onAbort);
      }
    };

    const fail = (err: unknown) => {
      if (settled) return;
      settled = true;
      cleanup();
      killChild(srcProc);
      killChild(dstProc);
      reject(err);
    };

    const onAbort = () => {
      fail(new ProviderError("Transfer cancelled", { code: "CANCELLED", retryable: false }));
    };

    if (opts.signal) {
      opts.signal.addEventListener("abort", onAbort, { once: true });
    }

    if (opts.timeoutMs !== undefined && opts.timeoutMs > 0) {
      timeoutHandle = setTimeout(() => {
        fail(
          new ProviderError(`Transfer timed out after ${opts.timeoutMs}ms`, {
            code: "TIMEOUT",
            retryable: true,
          }),
        );
      }, opts.timeoutMs);
      timeoutHandle.unref();
    }

    srcProc.stderr.on("data", (chunk: Buffer) => {
      srcStderr = appendTail(srcStderr, chunk.toString("utf8"), MAX_PIPE_STDERR_CHARS);
    });
    dstProc.stderr.on("data", (chunk: Buffer) => {
      dstStderr = appendTail(dstStderr, chunk.toString("utf8"), MAX_PIPE_STDERR_CHARS);
    });

    const gunzipStream = opts.gunzip ? createGunzip() : null;
    let gunzipErr: Error | null = null;
    if (gunzipStream) {
      gunzipStream.on("error", (err) => {
        gunzipErr = err;
        // Close downstream stdin so `tar` exits cleanly; `maybeFinish()` will then
        // prefer the upstream SSH exit code/stderr (e.g. exit 255 / Connection closed)
        // over a secondary Z_BUF_ERROR unexpected-EOF from gunzip.
        try {
          dstProc.stdin.end();
        } catch {
          // Ignore if already closed.
        }
      });
    }

    const upstream: NodeJS.ReadableStream = gunzipStream
      ? srcProc.stdout.pipe(gunzipStream)
      : srcProc.stdout;

    if (opts.maxBytes !== undefined && opts.maxBytes > 0) {
      const limitBytes = opts.maxBytes;
      const byteKind = opts.gunzip ? "decompressed " : "";
      const limiter = new Transform({
        transform(chunk: Buffer, _encoding, callback) {
          totalBytes += chunk.length;
          if (totalBytes > limitBytes) {
            const err = new ProviderError(
              `Transfer exceeded maximum allowed ${byteKind}size (${limitBytes} bytes).`,
              { code: "TRANSFER_FAILED", retryable: false },
            );
            gunzipStream?.destroy();
            fail(err);
            callback(err);
            return;
          }
          callback(null, chunk);
        },
      });
      limiter.on("error", () => {
        // Error already forwarded via fail().
      });
      upstream.pipe(limiter).pipe(dstProc.stdin);
    } else {
      upstream.pipe(dstProc.stdin);
    }

    dstProc.stdin.on("error", () => {
      // Ignore EPIPE if destination closes early; exit code check reports the real error.
    });

    let srcCode: number | null = null;
    let dstCode: number | null = null;

    const maybeFinish = () => {
      if (settled || srcCode === null || dstCode === null) return;
      settled = true;
      cleanup();
      if (srcCode === 0 && dstCode === 0 && !gunzipErr) {
        resolve();
      } else if (srcCode === 0 && gunzipErr) {
        reject(
          new ProviderError(`Decompression failed during transfer: ${gunzipErr.message}`, {
            code: "TRANSFER_FAILED",
            retryable: false,
            cause: gunzipErr,
          }),
        );
      } else {
        const detail = [srcStderr.trim(), dstStderr.trim()].filter(Boolean).join(" | ");
        if (isProxyBlockedSshError(detail)) {
          reject(
            new ProviderError(formatProxyBlockedMessage(detail), {
              code: "SSH_FAILED",
              httpStatus: 403,
              retryable: false,
            }),
          );
          return;
        }
        const sshExitCode =
          srcCode === 255 || dstCode === 255 ? 255 : srcCode !== 0 ? srcCode : dstCode;
        const transientSsh = isTransientSshTransportError(sshExitCode, detail);
        reject(
          new ProviderError(
            `Transfer pipeline failed (${src.command} exit ${srcCode}, ${dst.command} exit ${dstCode})${detail ? `: ${detail}` : ""}`,
            {
              code: transientSsh ? "SSH_FAILED" : "TRANSFER_FAILED",
              retryable: transientSsh,
            },
          ),
        );
      }
    };

    srcProc.on("error", (err) =>
      fail(
        new ProviderError(`Failed to spawn ${src.command}: ${err.message}`, {
          code: "TRANSFER_FAILED",
          cause: err,
        }),
      ),
    );
    dstProc.on("error", (err) =>
      fail(
        new ProviderError(`Failed to spawn ${dst.command}: ${err.message}`, {
          code: "TRANSFER_FAILED",
          cause: err,
        }),
      ),
    );

    srcProc.on("close", (code) => {
      srcCode = code ?? 1;
      maybeFinish();
    });
    dstProc.on("close", (code) => {
      dstCode = code ?? 1;
      maybeFinish();
    });
  });
}

export async function sanitizeExtractedTree(
  rootDir: string,
  opts?: { maxFiles?: number },
): Promise<void> {
  const realRoot = await realpath(rootDir);
  const rootPrefix = realRoot.endsWith(path.sep) ? realRoot : `${realRoot}${path.sep}`;
  const maxFiles = opts?.maxFiles ?? MAX_EXTRACTED_FILES;
  const violations: string[] = [];
  let fileCount = 0;

  async function walk(currentDir: string): Promise<void> {
    const names = await readdir(currentDir);
    for (const name of names) {
      const fullPath = path.join(currentDir, name);
      let st: Awaited<ReturnType<typeof lstat>>;
      try {
        st = await lstat(fullPath);
      } catch {
        continue;
      }

      if (
        st.isSymbolicLink() ||
        st.isFIFO() ||
        st.isSocket() ||
        st.isCharacterDevice() ||
        st.isBlockDevice()
      ) {
        await rm(fullPath, { recursive: true, force: true }).catch(() => undefined);
        violations.push(`unsafe entry (symlink or special file): ${fullPath}`);
        continue;
      }

      const resolvedReal = await realpath(fullPath);
      if (resolvedReal !== realRoot && !resolvedReal.startsWith(rootPrefix)) {
        await rm(fullPath, { recursive: true, force: true }).catch(() => undefined);
        violations.push(`path escape outside extraction root: ${fullPath}`);
        continue;
      }

      if (st.isDirectory()) {
        await walk(fullPath);
      } else if (st.isFile()) {
        if (st.nlink > 1) {
          await rm(fullPath, { force: true }).catch(() => undefined);
          violations.push(`hardlink entry not allowed (nlink=${st.nlink}): ${fullPath}`);
          continue;
        }
        fileCount += 1;
        if (fileCount > maxFiles) {
          violations.push(`archive exceeded maximum file count (${maxFiles})`);
          return;
        }
      } else {
        await rm(fullPath, { recursive: true, force: true }).catch(() => undefined);
        violations.push(`unsupported entry type: ${fullPath}`);
      }
    }
  }

  await walk(realRoot);

  if (violations.length > 0) {
    throw new ProviderError(
      `Refused ${violations.length} unsafe archive ${violations.length === 1 ? "entry" : "entries"} in download: ${violations.join("; ")}`,
      { code: "TRANSFER_FAILED", retryable: false },
    );
  }
}

export async function copyVerifiedTree(srcRoot: string, dstRoot: string): Promise<void> {
  const realSrcRoot = await realpath(srcRoot);
  const realDstRoot = await realpath(dstRoot);
  const dstPrefix = realDstRoot.endsWith(path.sep) ? realDstRoot : `${realDstRoot}${path.sep}`;

  async function assertDstNotSymlink(dstPath: string): Promise<void> {
    try {
      const dstStat = await lstat(dstPath);
      if (dstStat.isSymbolicLink()) {
        throw new ProviderError(`Refused to write through existing symlink target: ${dstPath}`, {
          code: "TRANSFER_FAILED",
          retryable: false,
        });
      }
    } catch (err) {
      if (err instanceof ProviderError) throw err;
      if ((err as NodeJS.ErrnoException)?.code !== "ENOENT") {
        throw err;
      }
    }
  }

  async function walk(currentSrc: string, currentDst: string): Promise<void> {
    const names = await readdir(currentSrc);
    for (const name of names) {
      const srcPath = path.join(currentSrc, name);
      const dstPath = path.resolve(currentDst, name);
      if (dstPath !== realDstRoot && !dstPath.startsWith(dstPrefix)) {
        throw new ProviderError(`Refused destination path outside target directory: ${dstPath}`, {
          code: "TRANSFER_FAILED",
          retryable: false,
        });
      }
      await assertDstNotSymlink(dstPath);
      const st = await lstat(srcPath);
      if (st.isDirectory()) {
        await mkdir(dstPath, { recursive: true });
        await walk(srcPath, dstPath);
      } else if (st.isFile()) {
        try {
          await rename(srcPath, dstPath);
        } catch (err) {
          const code = (err as NodeJS.ErrnoException)?.code;
          if (code === "EXDEV" || code === "EPERM" || code === "EACCES") {
            await copyFile(srcPath, dstPath);
          } else {
            throw err;
          }
        }
      }
    }
  }

  await walk(realSrcRoot, realDstRoot);
}

// ---------------------------------------------------------------------------
// ColabCliProvider
// ---------------------------------------------------------------------------

export class ColabCliProvider implements ComputeProvider {
  readonly name = "colab-cli";
  readonly configDir: string;
  readonly sessionsJsonPath: string;
  readonly sshKeyPath: string;

  private readonly colabBin: string;
  private readonly sshBin: string;
  private readonly defaultHighMem: boolean;
  private readonly enableCaffeinate: boolean;
  private readonly logger?: ProviderLogger;
  private readonly execFn: ExecFn;
  private readonly retryDelaysMs: number[];
  private readonly sshRetryDelaysMs: number[];
  private readonly tunnelReadyTimeoutMs: number;
  private readonly sshProxyMode: "native" | "colab";

  private readonly activeSessions = new Map<string, GpuTier>();
  private readonly activeTunnels = new Map<string, Set<TunnelHandle>>();
  private controlDir = DEFAULT_SSH_CONTROL_DIR;
  private caffeinateProc: ChildProcess | null = null;

  constructor(options: ColabCliProviderOptions = {}) {
    const rawConfigDir = options.configDir ?? path.join(os.homedir(), ".config", "colab-forge");
    const rawColabBin = options.colabBin ?? process.env.COLAB_BIN ?? "colab";
    const rawSshBin = options.sshBin ?? process.env.SSH_BIN ?? "ssh";
    assertNoControlNewlines(rawConfigDir, "configDir");
    assertNoControlNewlines(rawColabBin, "colabBin");
    assertNoControlNewlines(rawSshBin, "sshBin");
    if (options.controlDir !== undefined) {
      assertNoControlNewlines(options.controlDir, "controlDir");
      this.controlDir = path.resolve(expandHome(options.controlDir));
    }

    this.configDir = path.resolve(expandHome(rawConfigDir));
    this.sessionsJsonPath = path.join(this.configDir, "sessions.json");
    this.sshKeyPath = path.join(this.configDir, "id_ed25519");
    this.colabBin = rawColabBin;
    this.sshBin = rawSshBin;
    this.defaultHighMem = options.defaultHighMem ?? false;
    this.enableCaffeinate = options.enableCaffeinate ?? true;
    this.logger = options.logger;
    this.execFn = options.execFn ?? defaultExecFn;
    this.retryDelaysMs = options.retryDelaysMs ?? DEFAULT_WAIT_DELAYS_MS;
    this.sshRetryDelaysMs = options.sshRetryDelaysMs ?? DEFAULT_SSH_RETRY_DELAYS_MS;
    this.tunnelReadyTimeoutMs = options.tunnelReadyTimeoutMs ?? 30_000;
    this.sshProxyMode =
      options.sshProxyMode ?? (process.env.COLAB_FORGE_SSH_PROXY === "colab" ? "colab" : "native");
  }

  private async runColab(args: string[], options: ExecCallOptions = {}): Promise<ExecResult> {
    return this.execFn(this.colabBin, args, {
      ...options,
      timeoutMs: options.timeoutMs ?? COLAB_QUICK_TIMEOUT_MS,
      env: buildColabEnv(options.env),
    });
  }

  private async enforceConfigPermissions(): Promise<void> {
    await mkdir(this.configDir, { recursive: true, mode: 0o700 });
    await chmod(this.configDir, 0o700).catch(() => undefined);
    await chmod(this.sessionsJsonPath, 0o600).catch(() => undefined);
  }

  private async isSessionPresentInConfig(sessionName: string): Promise<boolean> {
    for (let attempt = 0; attempt < 2; attempt++) {
      try {
        const raw = await readFile(this.sessionsJsonPath, "utf8");
        const parsed: unknown = JSON.parse(raw);
        if (!parsed || typeof parsed !== "object") {
          if (attempt === 0) {
            await sleepWithSignal(100);
            continue;
          }
          return false;
        }
        if (Array.isArray(parsed)) {
          return parsed.some(
            (item) =>
              item &&
              typeof item === "object" &&
              ((item as Record<string, unknown>).name === sessionName ||
                (item as Record<string, unknown>).session === sessionName),
          );
        }
        const obj = parsed as Record<string, unknown>;
        if (obj.sessions && typeof obj.sessions === "object") {
          if (Array.isArray(obj.sessions)) {
            return obj.sessions.some(
              (item) =>
                item &&
                typeof item === "object" &&
                ((item as Record<string, unknown>).name === sessionName ||
                  (item as Record<string, unknown>).session === sessionName),
            );
          }
          return Object.prototype.hasOwnProperty.call(obj.sessions, sessionName);
        }
        return Object.prototype.hasOwnProperty.call(obj, sessionName);
      } catch (err) {
        const code = (err as NodeJS.ErrnoException | undefined)?.code;
        if (code === "ENOENT") {
          return false;
        }
        // Tolerate a transient partial-write parse error once, then treat as absent.
        if (attempt === 0) {
          await sleepWithSignal(100);
          continue;
        }
        return false;
      }
    }
    return false;
  }

  getControlSocketPath(sessionName: string): string {
    assertValidSessionName(sessionName);
    return buildControlSocketPath(sessionName, this.configDir, this.controlDir);
  }

  adoptSession(sessionName: string, gpu: GpuTier): void {
    assertValidSessionName(sessionName);
    this.activeSessions.set(sessionName, gpu);
    this.syncCaffeinate();
  }

  private async ensureControlDir(): Promise<void> {
    const uid = typeof process.getuid === "function" ? process.getuid() : undefined;
    const targetDir = this.controlDir;

    try {
      await mkdir(targetDir, { recursive: false, mode: 0o700 });
    } catch (err) {
      if ((err as NodeJS.ErrnoException)?.code !== "EEXIST") {
        throw new ProviderError(
          `Failed to create secure SSH control directory "${targetDir}": ${err instanceof Error ? err.message : String(err)}`,
          { code: "SSH_FAILED", retryable: false, cause: err },
        );
      }
    }

    let st: Awaited<ReturnType<typeof lstat>>;
    try {
      st = await lstat(targetDir);
    } catch (err) {
      throw new ProviderError(
        `Failed to inspect SSH control directory "${targetDir}": ${err instanceof Error ? err.message : String(err)}`,
        { code: "SSH_FAILED", retryable: false, cause: err },
      );
    }

    if (st.isSymbolicLink() || !st.isDirectory()) {
      throw new ProviderError(
        `Refusing unsafe SSH control directory "${targetDir}": path is a symlink or not a directory.`,
        { code: "SSH_FAILED", retryable: false },
      );
    }

    if (uid !== undefined && st.uid !== uid) {
      throw new ProviderError(
        `Refusing unsafe SSH control directory "${targetDir}": owned by UID ${st.uid} instead of ${uid}.`,
        { code: "SSH_FAILED", retryable: false },
      );
    }

    if (process.platform !== "win32") {
      await chmod(targetDir, 0o700);
      const stAfter = await lstat(targetDir);
      if (stAfter.isSymbolicLink() || !stAfter.isDirectory() || (stAfter.mode & 0o077) !== 0) {
        throw new ProviderError(
          `Refusing unsafe SSH control directory "${targetDir}": permissions could not be locked to 0700.`,
          { code: "SSH_FAILED", retryable: false },
        );
      }
    }
  }

  private async cancelTunnelForward(sessionName: string, forwardSpec: string): Promise<void> {
    const controlPath = this.getControlSocketPath(sessionName);
    try {
      await this.execFn(
        this.sshBin,
        ["-O", "cancel", "-L", forwardSpec, "-S", escapeSshPercent(controlPath), "root@colab"],
        {
          env: buildSshEnv(),
          timeoutMs: 5_000,
        },
      );
    } catch {
      // Best-effort cleanup if master is already gone or forward was not active.
    }
  }

  private async isControlMasterAlive(sessionName: string): Promise<boolean> {
    const controlPath = this.getControlSocketPath(sessionName);
    try {
      const res = await this.execFn(
        this.sshBin,
        ["-O", "check", "-S", escapeSshPercent(controlPath), "root@colab"],
        {
          env: buildSshEnv(),
          timeoutMs: 5_000,
        },
      );
      return res.exitCode === 0;
    } catch {
      return false;
    }
  }

  private async closeControlMaster(sessionName: string): Promise<void> {
    const controlPath = this.getControlSocketPath(sessionName);
    try {
      await this.execFn(
        this.sshBin,
        ["-O", "exit", "-o", `ControlPath=${escapeSshPercent(controlPath)}`, "root@colab"],
        {
          env: buildSshEnv(),
          timeoutMs: 5_000,
        },
      );
    } catch {
      // Best-effort cleanup if master is not running.
    }
    await unlink(controlPath).catch(() => undefined);
  }

  private buildSshArgs(
    sessionName: string,
    extraArgs: string[] = [],
    controlMaster = true,
  ): string[] {
    assertValidSessionName(sessionName);
    const controlPath = this.getControlSocketPath(sessionName);
    const nullConfig = process.platform === "win32" ? "NUL" : "/dev/null";
    const nativeProxyScript = this.sshProxyMode === "native" ? resolveNativeSshProxyScript() : null;
    const proxyCommand = nativeProxyScript
      ? [
          shellQuote(process.execPath),
          shellQuote(nativeProxyScript),
          "--config",
          shellQuote(this.sessionsJsonPath),
          "--proxy-mode",
          "-s",
          shellQuote(sessionName),
          "-i",
          shellQuote(this.sshKeyPath),
          "--colab-bin",
          shellQuote(this.colabBin),
        ].join(" ")
      : [
          shellQuote(this.colabBin),
          "--config",
          shellQuote(this.sessionsJsonPath),
          "ssh",
          "--proxy-mode",
          "-s",
          shellQuote(sessionName),
          "-i",
          shellQuote(this.sshKeyPath),
        ].join(" ");

    const muxArgs = controlMaster
      ? [
          "-o",
          "ControlMaster=auto",
          "-o",
          "ControlPersist=120s",
          "-o",
          `ControlPath=${escapeSshPercent(controlPath)}`,
        ]
      : ["-o", "ControlMaster=no", "-o", "ControlPath=none"];

    return [
      "-F",
      nullConfig,
      "-i",
      this.sshKeyPath,
      "-o",
      "IdentitiesOnly=yes",
      "-o",
      "PreferredAuthentications=publickey",
      "-o",
      "PasswordAuthentication=no",
      "-o",
      "NumberOfPasswordPrompts=0",
      "-o",
      "StrictHostKeyChecking=no",
      "-o",
      `UserKnownHostsFile=${nullConfig}`,
      "-o",
      "BatchMode=yes",
      "-o",
      "ServerAliveInterval=20",
      "-o",
      "ServerAliveCountMax=3",
      "-o",
      "ConnectTimeout=30",
      ...muxArgs,
      "-o",
      `ProxyCommand=${escapeSshPercent(proxyCommand)}`,
      ...extraArgs,
      "root@colab",
    ];
  }

  private syncCaffeinate(): void {
    if (process.platform !== "darwin" || !this.enableCaffeinate) {
      return;
    }

    let billableGpuCount = 0;
    for (const tier of this.activeSessions.values()) {
      if (tier !== "CPU") {
        billableGpuCount += 1;
      }
    }

    if (billableGpuCount > 0) {
      if (!this.caffeinateProc) {
        try {
          const proc = spawn("caffeinate", ["-i", "-w", String(process.pid)], {
            stdio: "ignore",
          });
          proc.unref();
          proc.once("exit", () => {
            if (this.caffeinateProc === proc) {
              this.caffeinateProc = null;
            }
          });
          proc.once("error", () => {
            if (this.caffeinateProc === proc) {
              this.caffeinateProc = null;
            }
          });
          this.caffeinateProc = proc;
          this.logger?.debug({ pid: proc.pid }, "Started macOS caffeinate guard");
        } catch (err) {
          this.logger?.warn({ err }, "Failed to start macOS caffeinate guard");
        }
      }
    } else if (this.caffeinateProc) {
      try {
        this.caffeinateProc.kill("SIGTERM");
      } catch {
        // Already exited.
      }
      this.caffeinateProc = null;
      this.logger?.debug("Stopped macOS caffeinate guard");
    }
  }

  async checkAuth(): Promise<AuthStatus> {
    const issues: string[] = [];
    let sshKeyReady = false;

    try {
      await this.enforceConfigPermissions();
      await ensureEd25519Key(this.sshKeyPath);
      sshKeyReady = true;
    } catch (err) {
      issues.push(
        `SSH key setup failed (${this.sshKeyPath}): ${err instanceof Error ? err.message : String(err)}`,
      );
    }

    let colabInstalled = false;
    let colabVersion: string | null = null;
    try {
      const versionRes = await this.runColab(["version"], { timeoutMs: COLAB_QUICK_TIMEOUT_MS });
      if (versionRes.exitCode === 0) {
        colabInstalled = true;
        const m = versionRes.stdout.match(/Version:\s*([0-9][^\s]*)/i);
        colabVersion = m?.[1] ?? (versionRes.stdout.trim() || null);
      } else {
        issues.push(
          `colab CLI returned exit code ${versionRes.exitCode}: ${stripRichBoxBorders(versionRes.stderr || versionRes.stdout)}`,
        );
      }
    } catch (err) {
      if (err instanceof ProviderError && err.code === "CLI_NOT_INSTALLED") {
        issues.push("google-colab-cli is not installed. Run: uv tool install google-colab-cli");
      } else {
        issues.push(
          `Failed to invoke colab CLI: ${err instanceof Error ? err.message : String(err)}`,
        );
      }
      return {
        colabInstalled: false,
        colabVersion: null,
        authenticated: false,
        email: null,
        sshKeyReady,
        sshKeyPath: this.sshKeyPath,
        issues,
      };
    }

    let authenticated = false;
    let email: string | null = null;
    try {
      const usageRes = await this.runColab(["--config", this.sessionsJsonPath, "usage"], {
        timeoutMs: COLAB_QUICK_TIMEOUT_MS,
      });
      if (usageRes.exitCode === 0) {
        parseColabUsageOutput(usageRes.stdout);
        authenticated = true;
        const emailMatch = `${usageRes.stdout}\n${usageRes.stderr}`.match(
          /([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})/,
        );
        email = emailMatch?.[1] ?? null;
      } else {
        const classified = classifyColabError(`${usageRes.stdout}\n${usageRes.stderr}`);
        issues.push(`Colab authentication check failed: ${classified.message}`);
      }
    } catch (err) {
      issues.push(`Colab usage check failed: ${err instanceof Error ? err.message : String(err)}`);
    }

    return {
      colabInstalled,
      colabVersion,
      authenticated,
      email,
      sshKeyReady,
      sshKeyPath: this.sshKeyPath,
      issues,
    };
  }

  async getUsage(): Promise<AccountUsage> {
    const res = await this.runColab(["--config", this.sessionsJsonPath, "usage"], {
      timeoutMs: COLAB_QUICK_TIMEOUT_MS,
    });
    if (res.exitCode !== 0) {
      const classified = classifyColabError(`${res.stdout}\n${res.stderr}`);
      throw new ProviderError(classified.message, {
        code: classified.code,
        httpStatus: classified.httpStatus,
        retryable: classified.retryable,
      });
    }
    return parseColabUsageOutput(res.stdout);
  }

  async listSessions(): Promise<ProviderSessionInfo[]> {
    let res = await this.runColab(["--config", this.sessionsJsonPath, "sessions"], {
      timeoutMs: COLAB_QUICK_TIMEOUT_MS,
    });
    let combined = `${res.stdout}\n${res.stderr}`;

    // Fall back to `status` only if the installed CLI does not recognize `sessions`.
    if (
      res.exitCode !== 0 &&
      /no such command|unrecognized|unknown command|invalid choice|usage:/i.test(combined)
    ) {
      res = await this.runColab(["--config", this.sessionsJsonPath, "status"], {
        timeoutMs: COLAB_QUICK_TIMEOUT_MS,
      });
      combined = `${res.stdout}\n${res.stderr}`;
    }

    if (res.exitCode !== 0 && !/no active sessions/i.test(combined)) {
      const classified = classifyColabError(combined);
      throw new ProviderError(classified.message, {
        code: classified.code,
        httpStatus: classified.httpStatus,
        retryable: classified.retryable,
      });
    }
    return parseColabStatusOutput(res.stdout);
  }

  async stopOrphan(endpointOrName: string): Promise<void> {
    assertValidOrphanId(endpointOrName);

    const isMissingMsg = (text: string): boolean =>
      /not found|no active sessions|does not exist/i.test(text);

    // 1. Try stopping via colab-forge's isolated sessions.json.
    const first = await this.runColab(
      ["--config", this.sessionsJsonPath, "stop", "-s", endpointOrName],
      {
        timeoutMs: COLAB_QUICK_TIMEOUT_MS,
      },
    );
    const firstCombined = `${first.stdout}\n${first.stderr}`;
    if (first.exitCode === 0 && !isMissingMsg(firstCombined)) {
      await this.enforceConfigPermissions().catch(() => undefined);
      return;
    }

    // 2. Try stopping via google-colab-cli's default sessions.json.
    const second = await this.runColab(["stop", "-s", endpointOrName], {
      timeoutMs: COLAB_QUICK_TIMEOUT_MS,
    });
    const secondCombined = `${second.stdout}\n${second.stderr}`;
    if (second.exitCode === 0 && !isMissingMsg(secondCombined)) {
      return;
    }

    const initialClassified = classifyColabError(secondCombined || firstCombined);
    if (initialClassified.code === "NOT_AUTHENTICATED") {
      throw new ProviderError(initialClassified.message, {
        code: initialClassified.code,
        httpStatus: initialClassified.httpStatus,
        retryable: false,
      });
    }

    // 3. `colab stop -s` returns exit 0 with "Session '...' not found" for untracked `[?]`
    // server-side assignments without calling `unassign(endpoint)`. Check live server sessions.
    const activeBefore = await this.listSessions();
    const matched = activeBefore.find(
      (s) => s.endpoint === endpointOrName || s.name === endpointOrName,
    );
    if (!matched) {
      return;
    }

    // 4. Unassign the untracked server-side endpoint via a temporary owner-only sessions.json
    // so google-colab-cli refreshes the live assignment token and invokes `client.unassign(endpoint)`.
    const targetEndpoint = matched.endpoint ?? endpointOrName;
    const orphanAlias =
      matched.name &&
      matched.name !== "?" &&
      !matched.name.startsWith("orphan-") &&
      SESSION_NAME_RE.test(matched.name)
        ? matched.name
        : `cf-orphan-${createHash("sha256").update(targetEndpoint).digest("hex").slice(0, 8)}`;

    const tmpDir = await mkdtemp(path.join(os.tmpdir(), "cf-orphan-stop-"));
    try {
      await chmod(tmpDir, 0o700).catch(() => undefined);
      const tmpSessionsPath = path.join(tmpDir, "sessions.json");
      const syntheticState = {
        [orphanAlias]: {
          name: orphanAlias,
          token: "",
          url: "",
          endpoint: targetEndpoint,
        },
      };
      await writeFile(tmpSessionsPath, JSON.stringify(syntheticState), {
        encoding: "utf8",
        mode: 0o600,
      });

      const unassignRes = await this.runColab(
        ["--config", tmpSessionsPath, "stop", "-s", orphanAlias],
        { timeoutMs: COLAB_QUICK_TIMEOUT_MS },
      );
      const unassignCombined = `${unassignRes.stdout}\n${unassignRes.stderr}`;
      if (unassignRes.exitCode !== 0) {
        const classified = classifyColabError(unassignCombined);
        if (classified.code === "NOT_AUTHENTICATED") {
          throw new ProviderError(classified.message, {
            code: classified.code,
            httpStatus: classified.httpStatus,
            retryable: false,
          });
        }
      }
    } finally {
      await rm(tmpDir, { recursive: true, force: true }).catch(() => undefined);
    }

    // 5. Verify via `listSessions()` that the untracked assignment was actually terminated.
    const activeAfter = await this.listSessions();
    const stillActive = activeAfter.some(
      (s) =>
        s.endpoint === targetEndpoint || s.endpoint === endpointOrName || s.name === endpointOrName,
    );
    if (stillActive) {
      throw new ProviderError(
        `Failed to terminate untracked Colab assignment "${endpointOrName}" (endpoint: ${targetEndpoint}); it still appears active in "colab sessions".`,
        {
          code: "UNKNOWN",
          retryable: true,
        },
      );
    }
  }

  async getSessionUrl(sessionName: string): Promise<string | null> {
    assertValidSessionName(sessionName);
    const res = await this.runColab(["--config", this.sessionsJsonPath, "url", "-s", sessionName], {
      timeoutMs: COLAB_QUICK_TIMEOUT_MS,
    });
    if (res.exitCode !== 0) {
      return null;
    }
    const urlMatch = res.stdout.match(/https?:\/\/\S+/);
    return urlMatch ? urlMatch[0] : null;
  }

  async provision(
    sessionName: string,
    gpuPreferences: GpuTier[],
    opts: ProvisionOptions = {},
  ): Promise<ProvisionResult> {
    assertValidSessionName(sessionName);
    await this.enforceConfigPermissions();
    await ensureEd25519Key(this.sshKeyPath);

    const preferences: GpuTier[] = gpuPreferences.length > 0 ? [...gpuPreferences] : ["T4"];
    const highMem = opts.highMem ?? this.defaultHighMem;
    const waitOnBusy = opts.waitOnBusy ?? false;
    const maxWaitMs = opts.maxWaitMs ?? 5 * 60 * 1000;
    const maxRounds = opts.maxRounds ?? Number.POSITIVE_INFINITY;
    const deadline = Date.now() + maxWaitMs;

    const rejectedGpus = new Set<GpuTier>();
    const tierSummary = new Map<
      GpuTier,
      { code: ProviderErrorCode; httpStatus?: number; message: string }
    >();

    const formatTierFailure = (
      code: ProviderErrorCode,
      httpStatus: number | undefined,
      message: string,
    ): string => {
      if (httpStatus === 503) return "HTTP 503 Service Unavailable";
      if (httpStatus === 502) return "HTTP 502 Bad Gateway";
      if (httpStatus === 504) return "HTTP 504 Gateway Timeout";
      if (httpStatus === 400) return `HTTP 400 Rejected (${message.slice(0, 120)})`;
      if (code === "TIMEOUT") return "Provision request timed out";
      return httpStatus ? `HTTP ${httpStatus} (${message.slice(0, 120)})` : message.slice(0, 140);
    };

    const finalizeProvisioned = async (
      gpu: GpuTier,
      usedHighMem: boolean,
    ): Promise<ProvisionResult> => {
      await this.enforceConfigPermissions().catch(() => undefined);
      const spec = GPU_SPECS[gpu];
      const vramGb = usedHighMem && gpu === "A100" ? 80 : spec.vramGb;
      const ramGb =
        usedHighMem && gpu === "A100"
          ? 167
          : usedHighMem && (gpu === "T4" || gpu === "CPU")
            ? 51
            : spec.ramGb;
      this.activeSessions.set(sessionName, gpu);
      this.syncCaffeinate();
      return {
        sessionName,
        gpu,
        vramGb,
        ramGb,
        estCuPerHr: spec.estCuPerHr,
        provisionedAt: new Date().toISOString(),
      };
    };

    let round = 0;
    let lastError: ProviderError | null = null;

    while (true) {
      round += 1;
      const activePreferences = preferences.filter((g) => !rejectedGpus.has(g));
      if (activePreferences.length === 0) {
        break;
      }

      for (const gpu of activePreferences) {
        if (opts.signal?.aborted) {
          throw new ProviderError("Provisioning cancelled", {
            code: "CANCELLED",
            retryable: false,
          });
        }

        opts.onAttempt?.({
          gpu,
          attempt: round,
          reason: lastError?.message,
        });
        opts.onProgress?.({
          type: "attempting",
          gpu,
          round,
          ...(Number.isFinite(maxRounds) ? { maxRounds } : {}),
          reason: lastError?.message,
        });

        const tryProvisionOnce = async (
          useHighMem: boolean,
        ): Promise<{ ok: true } | { ok: false; classified: ClassifiedColabError }> => {
          const args = buildProvisionArgs(sessionName, gpu, {
            configPath: this.sessionsJsonPath,
            highMem: useHighMem,
          });
          this.logger?.info(
            { sessionName, gpu, round, highMem: useHighMem },
            "Provisioning Colab runtime",
          );
          try {
            const res = await this.runColab(args, {
              signal: opts.signal,
              timeoutMs: COLAB_PROVISION_TIMEOUT_MS,
            });
            const combined = `${res.stdout}\n${res.stderr}`;
            const looksFailed =
              res.exitCode !== 0 ||
              /\b(?:Error:|Traceback|Service Unavailable|Allocation refused|Backend rejected)\b/i.test(
                stripRichBoxBorders(combined),
              );
            if (!looksFailed) {
              return { ok: true };
            }
            return { ok: false, classified: classifyColabError(combined) };
          } catch (err) {
            if (err instanceof ProviderError && err.code === "TIMEOUT") {
              // Reconcile uncertain timeout: Colab may have finished assigning right before timeout.
              const present = await this.isSessionPresentInConfig(sessionName).catch(() => false);
              if (present) {
                this.logger?.warn(
                  { sessionName, gpu, round },
                  "Colab provision timed out locally, but session appeared in config; adopting",
                );
                return { ok: true };
              }
              return {
                ok: false,
                classified: {
                  code: "TIMEOUT",
                  retryable: true,
                  message: err.message,
                },
              };
            }
            throw err;
          }
        };

        const willPassHighMem = highMem && !HIGH_MEM_UNSUPPORTED_GPUS.includes(gpu);
        let usedHighMem = willPassHighMem;
        let outcome = await tryProvisionOnce(willPassHighMem);

        // If `--high-mem` caused an HTTP 400 (e.g. Google changed shape support for this tier),
        // automatically retry the same tier once with standard shape before rejecting it.
        if (!outcome.ok && willPassHighMem && outcome.classified.code === "BAD_REQUEST") {
          this.logger?.warn(
            { sessionName, gpu, round },
            "Colab rejected --high-mem for tier; retrying once with standard memory shape",
          );
          usedHighMem = false;
          outcome = await tryProvisionOnce(false);
        }

        if (outcome.ok) {
          return finalizeProvisioned(gpu, usedHighMem);
        }

        const { classified } = outcome;
        const providerErr = new ProviderError(classified.message, {
          code: classified.code,
          httpStatus: classified.httpStatus,
          retryable: classified.retryable,
        });

        tierSummary.set(gpu, {
          code: classified.code,
          httpStatus: classified.httpStatus,
          message: classified.message,
        });

        // Per-accelerator HTTP 400 rejection (e.g. entitlement/headless rejection for G4/H100):
        // mark this tier rejected for remaining rounds and fall back to the next tier in preferences.
        if (classified.code === "BAD_REQUEST") {
          rejectedGpus.add(gpu);
          opts.onProgress?.({
            type: "rejected",
            gpu,
            round,
            httpStatus: classified.httpStatus ?? 400,
            reason: classified.message,
          });
          this.logger?.warn(
            { sessionName, gpu, code: classified.code, httpStatus: classified.httpStatus },
            "Colab rejected GPU tier (HTTP 400); skipping tier and trying next fallback",
          );
          lastError = providerErr;
          continue;
        }

        if (!classified.retryable) {
          this.logger?.warn(
            { sessionName, gpu, code: classified.code, httpStatus: classified.httpStatus },
            "Colab provision hit non-retryable hard stop",
          );
          throw providerErr;
        }

        opts.onProgress?.({
          type: "busy",
          gpu,
          round,
          httpStatus: classified.httpStatus,
          reason: formatTierFailure(classified.code, classified.httpStatus, classified.message),
        });
        this.logger?.warn(
          { sessionName, gpu, code: classified.code, httpStatus: classified.httpStatus, round },
          "Colab GPU tier busy; trying next fallback",
        );
        lastError = providerErr;
      }

      const remainingCandidates = preferences.filter((g) => !rejectedGpus.has(g));
      if (remainingCandidates.length === 0) {
        break;
      }

      if (!waitOnBusy || round >= maxRounds) {
        break;
      }

      const remainingMs = deadline - Date.now();
      if (remainingMs <= 0) {
        break;
      }

      const idx = Math.min(round - 1, this.retryDelaysMs.length - 1);
      const baseDelay = this.retryDelaysMs[idx] ?? 30_000;
      const jitter = baseDelay >= 5_000 ? Math.floor((Math.random() - 0.5) * 2_500) : 0;
      const delayMs = Math.max(10, Math.min(remainingMs, baseDelay + jitter));
      opts.onProgress?.({
        type: "waiting",
        gpu: remainingCandidates[0]!,
        round: round + 1,
        delayMs,
        ...(Number.isFinite(maxRounds) ? { maxRounds } : {}),
        reason: `Waiting ${Math.round(delayMs / 1000)}s before retry round ${round + 1}`,
      });
      await sleepWithSignal(delayMs, opts.signal);
    }

    const allRejected = preferences.every((g) => rejectedGpus.has(g));
    if (tierSummary.size > 0) {
      const parts = preferences
        .filter((g) => tierSummary.has(g))
        .map((g) => {
          const entry = tierSummary.get(g)!;
          return `${g}: ${formatTierFailure(entry.code, entry.httpStatus, entry.message)}`;
        });
      const summary = parts.join("; ");
      if (allRejected) {
        throw new ProviderError(
          `Colab rejected all requested GPU tiers (${summary}). Try another tier (e.g. L4 or T4) or check account entitlement.`,
          {
            code: "BAD_REQUEST",
            httpStatus: 400,
            retryable: false,
            cause: lastError ?? undefined,
          },
        );
      }
      const primaryHttpStatus =
        lastError?.httpStatus ??
        [...tierSummary.values()].find((e) => e.httpStatus === 503)?.httpStatus ??
        [...tierSummary.values()].find((e) => e.httpStatus !== undefined)?.httpStatus;
      throw new ProviderError(
        `No Colab GPU available after ${round} round${round === 1 ? "" : "s"} (${summary}).`,
        {
          code: "GPU_UNAVAILABLE",
          httpStatus: primaryHttpStatus,
          retryable: true,
          cause: lastError ?? undefined,
        },
      );
    }

    throw (
      lastError ??
      new ProviderError(`Failed to provision session '${sessionName}'`, {
        code: "GPU_UNAVAILABLE",
        retryable: true,
      })
    );
  }

  async stop(sessionName: string): Promise<void> {
    assertValidSessionName(sessionName);

    // Remove from activeSessions first so no tunnel attempts to reconnect while stopping.
    this.activeSessions.delete(sessionName);

    const tunnels = this.activeTunnels.get(sessionName);
    if (tunnels) {
      const toClose = [...tunnels];
      this.activeTunnels.delete(sessionName);
      await Promise.allSettled(toClose.map((t) => t.close()));
    }

    await this.closeControlMaster(sessionName).catch(() => undefined);

    try {
      const res = await this.runColab(
        ["--config", this.sessionsJsonPath, "stop", "-s", sessionName],
        { timeoutMs: COLAB_QUICK_TIMEOUT_MS },
      );
      const combined = `${res.stdout}\n${res.stderr}`;
      if (res.exitCode !== 0 && !/not found|no active sessions|does not exist/i.test(combined)) {
        const classified = classifyColabError(combined);
        throw new ProviderError(classified.message, {
          code: classified.code,
          httpStatus: classified.httpStatus,
          retryable: classified.retryable,
        });
      }
      await this.enforceConfigPermissions().catch(() => undefined);
    } finally {
      this.activeSessions.delete(sessionName);
      this.syncCaffeinate();
    }
  }

  async runRemoteScript(
    sessionName: string,
    script: string,
    opts: RunScriptOptions = {},
  ): Promise<RunScriptResult> {
    assertValidSessionName(sessionName);
    await ensureEd25519Key(this.sshKeyPath);
    await this.ensureControlDir();

    const headerParts: string[] = [REMOTE_PATH_PREAMBLE];
    if (opts.env) {
      for (const [key, value] of Object.entries(opts.env)) {
        if (VALID_ENV_KEY_RE.test(key)) {
          headerParts.push(`export ${key}=${shellQuote(value)}\n`);
        }
      }
    }
    if (opts.cwd) {
      headerParts.push(`cd ${shellQuote(opts.cwd)}\n`);
    }
    const fullScript = `${headerParts.join("")}${script}`;

    const maxRetries = this.sshRetryDelaysMs.length;
    const startMs = Date.now();
    let lastRes: RunScriptResult | null = null;

    for (let attempt = 0; attempt <= maxRetries; attempt += 1) {
      if (opts.signal?.aborted) {
        throw new ProviderError("Remote script cancelled", {
          code: "CANCELLED",
          retryable: false,
        });
      }

      const useControlMaster = attempt < 2;
      const sshArgs = [...this.buildSshArgs(sessionName, ["-T"], useControlMaster), "bash -s"];
      let sawStdoutLine = false;
      const onStdoutWrapped = opts.onStdout
        ? (line: string) => {
            sawStdoutLine = true;
            opts.onStdout?.(line);
          }
        : undefined;

      const res = await this.execFn(this.sshBin, sshArgs, {
        env: buildSshEnv(),
        input: fullScript,
        timeoutMs: opts.timeoutMs,
        signal: opts.signal,
        onStdoutLine: onStdoutWrapped,
        onStderrLine: opts.onStderr,
      });

      lastRes = {
        exitCode: res.exitCode,
        stdout: res.stdout,
        stderr: res.stderr,
        durationMs: Date.now() - startMs,
      };

      if (res.exitCode === 0) {
        return lastRes;
      }

      if (isProxyBlockedSshError(res.stderr, res.stdout)) {
        throw new ProviderError(formatProxyBlockedMessage(res.stderr || res.stdout), {
          code: "SSH_FAILED",
          httpStatus: 403,
          retryable: false,
        });
      }

      // Only retry if the SSH transport failed BEFORE the remote script produced any stdout
      // (so we never duplicate side-effects of a script that already started executing).
      const canRetryTransport =
        !sawStdoutLine &&
        res.stdout.trim().length === 0 &&
        !opts.signal?.aborted &&
        attempt < maxRetries &&
        isTransientSshTransportError(res.exitCode, res.stderr, res.stdout);

      if (!canRetryTransport) {
        return lastRes;
      }

      const delayMs = this.sshRetryDelaysMs[attempt] ?? 3_000;
      this.logger?.warn(
        {
          sessionName,
          attempt: attempt + 1,
          maxRetries,
          useControlMaster,
          nextUseControlMaster: attempt + 1 < 2,
          delayMs,
          stderr: res.stderr.trim().slice(0, 240),
        },
        "Transient SSH transport failure in runRemoteScript; resetting ControlMaster and retrying",
      );
      await this.closeControlMaster(sessionName).catch(() => undefined);
      if (delayMs > 0) {
        await sleepWithSignal(delayMs, opts.signal);
      }
    }

    return lastRes!;
  }

  async uploadPath(
    sessionName: string,
    localPath: string,
    remotePath: string,
    opts?: TransferOptions,
  ): Promise<void> {
    assertValidSessionName(sessionName);
    await ensureEd25519Key(this.sshKeyPath);
    await this.ensureControlDir();

    // Re-validate immediately before archiving to eliminate preflight-to-upload TOCTOU.
    const safe = await assertSafeLocalPath(expandHome(localPath), {
      kind: "any",
      label: "Upload path",
    });
    const resolvedLocal = safe.realPath;
    const stats = await stat(resolvedLocal);
    const tarEnv = buildColabEnv();
    const sshEnv = buildSshEnv();

    let tarArgs: string[];
    let remoteCmd: string;

    if (stats.isDirectory()) {
      tarArgs = [
        "--exclude=.git",
        "--exclude=node_modules",
        "--exclude=.venv",
        "--exclude=__pycache__",
        "--exclude=.DS_Store",
        "--exclude=.env",
        "--exclude=.env.*",
        "--exclude=.ssh",
        "--exclude=secrets.json",
        "--exclude=id_*",
        "--exclude=*.pem",
        "--exclude=*.key",
        "--exclude=.npmrc",
        "--exclude=.netrc",
        "--exclude=.pypirc",
        "--exclude=.git-credentials",
        "-czf",
        "-",
        "-C",
        resolvedLocal,
        ".",
      ];
      remoteCmd = `mkdir -p ${shellQuote(remotePath)} && tar -xzf - -C ${shellQuote(remotePath)}`;
    } else {
      const localDir = path.dirname(resolvedLocal);
      const localFile = path.basename(resolvedLocal);
      tarArgs = ["-czf", "-", "-C", localDir, "--", localFile];

      if (remotePath.endsWith("/")) {
        const targetDir = remotePath.replace(/\/+$/, "") || "/";
        remoteCmd = `mkdir -p ${shellQuote(targetDir)} && tar -xzf - -C ${shellQuote(targetDir)}`;
      } else {
        const remoteDir = path.posix.dirname(remotePath);
        const remoteFile = path.posix.basename(remotePath);
        const renameStep =
          remoteFile !== localFile
            ? ` && mv -f ${shellQuote(path.posix.join(remoteDir, localFile))} ${shellQuote(remotePath)}`
            : "";
        remoteCmd = `mkdir -p ${shellQuote(remoteDir)} && tar -xzf - -C ${shellQuote(remoteDir)}${renameStep}`;
      }
    }

    const maxRetries = this.sshRetryDelaysMs.length;
    const timeoutMs = opts?.timeoutMs ?? DEFAULT_TRANSFER_TIMEOUT_MS;

    for (let attempt = 0; attempt <= maxRetries; attempt += 1) {
      if (opts?.signal?.aborted) {
        throw new ProviderError("Transfer cancelled", { code: "CANCELLED", retryable: false });
      }

      // After 2 ControlMaster attempts, fall back to direct non-multiplexed SSH (`ControlMaster=no`)
      // to bypass any stuck ControlPersist socket or mux handshake race.
      const useControlMaster = attempt < 2;
      const sshArgs = [...this.buildSshArgs(sessionName, ["-T"], useControlMaster), remoteCmd];

      try {
        await runPipedProcesses(
          { command: "tar", args: tarArgs, env: tarEnv },
          { command: this.sshBin, args: sshArgs, env: sshEnv },
          { timeoutMs, signal: opts?.signal },
        );
        return;
      } catch (err) {
        const retryable =
          err instanceof ProviderError &&
          err.retryable &&
          err.code !== "CANCELLED" &&
          !opts?.signal?.aborted &&
          attempt < maxRetries;
        if (!retryable) {
          throw err;
        }
        const delayMs = this.sshRetryDelaysMs[attempt] ?? 3_000;
        this.logger?.warn(
          {
            sessionName,
            localPath: resolvedLocal,
            remotePath,
            attempt: attempt + 1,
            maxRetries,
            useControlMaster,
            nextUseControlMaster: attempt + 1 < 2,
            delayMs,
            err: err.message,
          },
          "Transient SSH transfer failure during uploadPath; resetting ControlMaster and retrying",
        );
        await this.closeControlMaster(sessionName).catch(() => undefined);
        if (delayMs > 0) {
          await sleepWithSignal(delayMs, opts?.signal);
        }
      }
    }
  }

  async downloadPath(
    sessionName: string,
    remotePath: string,
    localPath: string,
    opts?: TransferOptions,
  ): Promise<void> {
    assertValidSessionName(sessionName);
    await ensureEd25519Key(this.sshKeyPath);
    await this.ensureControlDir();

    const resolvedLocal = path.resolve(expandHome(localPath));
    await mkdir(resolvedLocal, { recursive: true });
    const tarEnv = buildColabEnv();
    const sshEnv = buildSshEnv();

    const remoteCmd = `tar -czf - -C ${shellQuote(remotePath)} .`;

    const envMaxBytes = Number.parseInt(process.env.COLAB_FORGE_MAX_DOWNLOAD_BYTES ?? "", 10);
    const maxDownloadBytes =
      Number.isFinite(envMaxBytes) && envMaxBytes > 0 ? envMaxBytes : DEFAULT_MAX_DOWNLOAD_BYTES;
    const timeoutMs = opts?.timeoutMs ?? DEFAULT_TRANSFER_TIMEOUT_MS;
    const maxRetries = this.sshRetryDelaysMs.length;

    const createStagingDir = async (): Promise<string> => {
      let dir: string;
      try {
        dir = await mkdtemp(path.join(path.dirname(resolvedLocal), ".colab-forge-dl-"));
      } catch {
        dir = await mkdtemp(path.join(os.tmpdir(), "colab-forge-dl-"));
      }
      await chmod(dir, 0o700);
      return dir;
    };

    for (let attempt = 0; attempt <= maxRetries; attempt += 1) {
      if (opts?.signal?.aborted) {
        throw new ProviderError("Transfer cancelled", { code: "CANCELLED", retryable: false });
      }

      const useControlMaster = attempt < 2;
      const sshArgs = [...this.buildSshArgs(sessionName, ["-T"], useControlMaster), remoteCmd];
      const stagingDir = await createStagingDir();

      try {
        await runPipedProcesses(
          { command: this.sshBin, args: sshArgs, env: sshEnv },
          {
            command: "tar",
            args: ["-xf", "-", "--no-same-owner", "--no-same-permissions", "-C", stagingDir],
            env: tarEnv,
          },
          {
            timeoutMs,
            maxBytes: maxDownloadBytes,
            gunzip: true,
            signal: opts?.signal,
          },
        );
        await sanitizeExtractedTree(stagingDir);
        await copyVerifiedTree(stagingDir, resolvedLocal);
        return;
      } catch (err) {
        const retryable =
          err instanceof ProviderError &&
          err.retryable &&
          err.code !== "CANCELLED" &&
          !opts?.signal?.aborted &&
          attempt < maxRetries;
        if (!retryable) {
          throw err;
        }
        const delayMs = this.sshRetryDelaysMs[attempt] ?? 3_000;
        this.logger?.warn(
          {
            sessionName,
            remotePath,
            localPath: resolvedLocal,
            attempt: attempt + 1,
            maxRetries,
            useControlMaster,
            nextUseControlMaster: attempt + 1 < 2,
            delayMs,
            err: err.message,
          },
          "Transient SSH transfer failure during downloadPath; resetting ControlMaster and retrying",
        );
        await this.closeControlMaster(sessionName).catch(() => undefined);
        if (delayMs > 0) {
          await sleepWithSignal(delayMs, opts?.signal);
        }
      } finally {
        await rm(stagingDir, { recursive: true, force: true }).catch(() => {});
      }
    }
  }

  async openTunnel(
    sessionName: string,
    remotePort: number,
    localPort?: number,
    opts?: TunnelOptions,
  ): Promise<TunnelHandle> {
    assertValidSessionName(sessionName);
    if (!this.activeSessions.has(sessionName)) {
      throw new ProviderError(`Cannot open tunnel: session "${sessionName}" is not active.`, {
        code: "SESSION_NOT_FOUND",
        retryable: false,
      });
    }
    await ensureEd25519Key(this.sshKeyPath);
    await this.ensureControlDir();
    if (!this.activeSessions.has(sessionName)) {
      throw new ProviderError(`Cannot open tunnel: session "${sessionName}" is no longer active.`, {
        code: "SESSION_NOT_FOUND",
        retryable: false,
      });
    }

    const resolvedLocalPort =
      localPort && localPort > 0 ? localPort : await allocateEphemeralPort();
    if (!this.activeSessions.has(sessionName)) {
      throw new ProviderError(`Cannot open tunnel: session "${sessionName}" is no longer active.`, {
        code: "SESSION_NOT_FOUND",
        retryable: false,
      });
    }

    const localHost = "127.0.0.1";
    const forwardSpec = `${localHost}:${resolvedLocalPort}:127.0.0.1:${remotePort}`;
    // Do NOT pass `-N`: when attaching `-L` to an already-running ControlMaster, OpenSSH
    // forwards MUX_C_OPEN_FWD and immediately exits 0 on `-N`, which looks like a tunnel drop
    // and also lets ControlPersist=120s expire when idle. Keeping a lightweight remote keepalive
    // command open with `-T` holds the mux client & master alive for the lifetime of the tunnel.
    const keepaliveCmd = `sh -c 'trap "exit 0" TERM INT; while sleep 3600; do :; done'`;
    const sshArgs = [
      "-T",
      "-o",
      "ExitOnForwardFailure=yes",
      "-L",
      forwardSpec,
      ...this.buildSshArgs(sessionName),
      keepaliveCmd,
    ];

    const tunnelState: {
      open: boolean;
      deadNotified: boolean;
      currentProc: ChildProcess | null;
      reconnectTimer: NodeJS.Timeout | null;
      stabilityTimer: NodeJS.Timeout | null;
      initialExitError: string | null;
      lastStderr: string;
      initialConnected: boolean;
      reconnectAttempt: number;
    } = {
      open: true,
      deadNotified: false,
      currentProc: null,
      reconnectTimer: null,
      stabilityTimer: null,
      initialExitError: null,
      lastStderr: "",
      initialConnected: false,
      reconnectAttempt: 0,
    };

    const unregisterHandle = (h: TunnelHandle) => {
      const set = this.activeTunnels.get(sessionName);
      set?.delete(h);
      if (set?.size === 0) {
        this.activeTunnels.delete(sessionName);
      }
    };

    const handle: TunnelHandle = {
      sessionName,
      localHost,
      localPort: resolvedLocalPort,
      remotePort,
      url: `http://${localHost}:${resolvedLocalPort}`,
      isOpen: () => tunnelState.open,
      close: async () => {
        unregisterHandle(handle);
        if (!tunnelState.open && !tunnelState.currentProc) return;
        tunnelState.open = false;
        if (tunnelState.reconnectTimer) {
          clearTimeout(tunnelState.reconnectTimer);
          tunnelState.reconnectTimer = null;
        }
        if (tunnelState.stabilityTimer) {
          clearTimeout(tunnelState.stabilityTimer);
          tunnelState.stabilityTimer = null;
        }
        const proc = tunnelState.currentProc;
        tunnelState.currentProc = null;
        if (proc && proc.exitCode === null && !proc.killed) {
          await new Promise<void>((resolve) => {
            const forceKill = setTimeout(() => {
              try {
                proc.kill("SIGKILL");
              } catch {
                // Ignore.
              }
              resolve();
            }, 2000);
            forceKill.unref();
            proc.once("close", () => {
              clearTimeout(forceKill);
              resolve();
            });
            try {
              proc.kill("SIGTERM");
            } catch {
              clearTimeout(forceKill);
              resolve();
            }
          });
        }
        // Release the local port on the ControlMaster immediately even if the master persists.
        await this.cancelTunnelForward(sessionName, forwardSpec);
        if (!this.activeTunnels.has(sessionName)) {
          await this.closeControlMaster(sessionName).catch(() => undefined);
        }
      },
    };

    const markDead = (reason: string) => {
      tunnelState.open = false;
      if (tunnelState.reconnectTimer) {
        clearTimeout(tunnelState.reconnectTimer);
        tunnelState.reconnectTimer = null;
      }
      if (tunnelState.stabilityTimer) {
        clearTimeout(tunnelState.stabilityTimer);
        tunnelState.stabilityTimer = null;
      }
      unregisterHandle(handle);
      if (!tunnelState.deadNotified) {
        tunnelState.deadNotified = true;
        this.logger?.warn({ sessionName, reason }, "SSH tunnel marked dead; stopping reconnects");
        opts?.onDead?.(reason);
      }
    };

    const spawnTunnelProc = () => {
      if (!tunnelState.open) return;
      const proc = spawn(this.sshBin, sshArgs, {
        env: buildSshEnv() as NodeJS.ProcessEnv,
        stdio: ["ignore", "ignore", "pipe"],
      });
      tunnelState.currentProc = proc;

      if (tunnelState.initialConnected) {
        tunnelState.stabilityTimer = setTimeout(() => {
          tunnelState.stabilityTimer = null;
          if (tunnelState.open && tunnelState.currentProc === proc) {
            tunnelState.reconnectAttempt = 0;
          }
        }, 10_000);
        tunnelState.stabilityTimer.unref();
      }

      let stderrBuf = "";
      proc.stderr.on("data", (chunk: Buffer) => {
        stderrBuf += chunk.toString("utf8");
        if (stderrBuf.length > 4096) {
          stderrBuf = stderrBuf.slice(-4096);
        }
        tunnelState.lastStderr = stderrBuf;
      });

      proc.on("error", (err) => {
        if (!tunnelState.initialConnected) {
          tunnelState.initialExitError = `SSH tunnel spawn error: ${err.message}`;
        }
        this.logger?.warn({ sessionName, err }, "SSH tunnel process error");
      });

      proc.on("exit", (code, signal) => {
        if (tunnelState.stabilityTimer) {
          clearTimeout(tunnelState.stabilityTimer);
          tunnelState.stabilityTimer = null;
        }
        if (tunnelState.currentProc === proc) {
          tunnelState.currentProc = null;
        }
        if (!tunnelState.open) return;

        if (!tunnelState.initialConnected) {
          tunnelState.initialExitError = `SSH tunnel exited before ready (code=${code ?? "null"}, signal=${signal ?? "null"})${stderrBuf.trim() ? `: ${stderrBuf.trim()}` : ""}`;
          return;
        }

        if (!this.activeSessions.has(sessionName)) {
          markDead("session_gone");
          return;
        }

        if (tunnelState.reconnectAttempt >= MAX_RECONNECT_ATTEMPTS) {
          markDead("reconnect_exhausted");
          return;
        }

        tunnelState.reconnectAttempt += 1;
        const backoffMs = Math.min(10_000, 1500 * tunnelState.reconnectAttempt);
        this.logger?.warn(
          {
            sessionName,
            localPort: resolvedLocalPort,
            remotePort,
            code,
            attempt: tunnelState.reconnectAttempt,
            maxAttempts: MAX_RECONNECT_ATTEMPTS,
            backoffMs,
          },
          "SSH tunnel dropped; scheduling reconnect",
        );
        tunnelState.reconnectTimer = setTimeout(() => {
          tunnelState.reconnectTimer = null;
          void (async () => {
            if (!tunnelState.open) return;
            if (!this.activeSessions.has(sessionName)) {
              markDead("session_gone");
              return;
            }
            const stillInConfig = await this.isSessionPresentInConfig(sessionName);
            if (!tunnelState.open) return;
            if (!stillInConfig) {
              markDead("session_gone");
              return;
            }
            // Release any lingering forward or dead master socket before re-establishing the tunnel.
            await this.cancelTunnelForward(sessionName, forwardSpec);
            const masterAlive = await this.isControlMasterAlive(sessionName);
            if (!masterAlive) {
              await this.closeControlMaster(sessionName).catch(() => undefined);
            }
            if (!tunnelState.open) return;
            spawnTunnelProc();
          })();
        }, backoffMs);
        tunnelState.reconnectTimer.unref();
      });
    };

    // Register handle before spawning ssh so provider.stop(sessionName) kills it during startup.
    let set = this.activeTunnels.get(sessionName);
    if (!set) {
      set = new Set();
      this.activeTunnels.set(sessionName, set);
    }
    set.add(handle);

    spawnTunnelProc();

    // Wait until the local TCP forwarder accepts connections (or initial ssh fails / session stops)
    const readyDeadline = Date.now() + this.tunnelReadyTimeoutMs;
    while (Date.now() < readyDeadline) {
      if (!tunnelState.open || !this.activeSessions.has(sessionName)) {
        await handle.close();
        throw new ProviderError(
          `SSH tunnel startup cancelled: session "${sessionName}" was stopped.`,
          { code: "SESSION_NOT_FOUND", retryable: false },
        );
      }
      if (tunnelState.initialExitError) {
        const msg = tunnelState.initialExitError;
        await handle.close();
        if (isProxyBlockedSshError(msg)) {
          throw new ProviderError(formatProxyBlockedMessage(msg), {
            code: "SSH_FAILED",
            httpStatus: 403,
            retryable: false,
          });
        }
        throw new ProviderError(msg, {
          code: "TUNNEL_FAILED",
          retryable: true,
        });
      }
      const reachable = await probeTcpPort(localHost, resolvedLocalPort, 300);
      if (reachable) {
        if (!tunnelState.open || !this.activeSessions.has(sessionName)) {
          await handle.close();
          throw new ProviderError(
            `SSH tunnel startup cancelled: session "${sessionName}" was stopped.`,
            { code: "SESSION_NOT_FOUND", retryable: false },
          );
        }
        tunnelState.initialConnected = true;
        tunnelState.reconnectAttempt = 0;
        break;
      }
      await sleepWithSignal(200);
    }

    if (!tunnelState.initialConnected) {
      await handle.close();
      const stderrTail = tunnelState.lastStderr.trim().slice(-1024);
      throw new ProviderError(
        `Timed out waiting for SSH tunnel on ${localHost}:${resolvedLocalPort} -> :${remotePort}${stderrTail ? ` (ssh stderr: ${stderrTail})` : ""}`,
        { code: "TUNNEL_FAILED", retryable: true },
      );
    }

    return handle;
  }

  async dispose(): Promise<void> {
    const allTunnels: TunnelHandle[] = [];
    for (const set of this.activeTunnels.values()) {
      for (const handle of set) {
        allTunnels.push(handle);
      }
    }
    this.activeTunnels.clear();
    await Promise.allSettled(allTunnels.map((t) => t.close()));

    const sessionNames = [...this.activeSessions.keys()];
    await Promise.allSettled(sessionNames.map((name) => this.closeControlMaster(name)));

    if (this.caffeinateProc) {
      try {
        this.caffeinateProc.kill("SIGTERM");
      } catch {
        // Already exited.
      }
      this.caffeinateProc = null;
    }
  }
}
