// recipes/shared/remote-watchdog.ts
//
// Shared remote runtime helpers & fail-safe idle watchdog injected into
// ephemeral Colab worker scripts.

import { RESERVED_COLAB_PORT } from "../../src/core/recipe-api.js";

export const REMOTE_LAST_HIT_FILE = "/tmp/colab_forge_last_hit";
export const REMOTE_WORKER_LOG_FILE = "/tmp/colab_forge_worker.log";
export const DEFAULT_WATCHDOG_GRACE_SEC = 180;

export const REMOTE_PATH_EXPORT =
  'export PATH="/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin:$PATH"';
export const REMOTE_HF_TRANSFER_EXPORT = "export HF_HUB_ENABLE_HF_TRANSFER=1";

/**
 * Safely single-quotes a string for POSIX bash shells.
 */
export function shellQuote(value: string): string {
  return `'${value.replace(/'/g, "'\\''")}'`;
}

/**
 * Guards against binding a remote Colab worker to reserved port 8080.
 */
export function assertSafeRemotePort(port: number): number {
  if (!Number.isInteger(port) || port <= 0 || port > 65535) {
    throw new Error(`Invalid remote port: ${port}`);
  }
  if (port === RESERVED_COLAB_PORT) {
    throw new Error(
      `Remote port ${RESERVED_COLAB_PORT} is reserved by Google Colab; use 8090+ instead.`,
    );
  }
  return port;
}

const VALID_ENV_KEY_RE = /^[A-Za-z_][A-Za-z0-9_]*$/;

/**
 * Builds the standard non-interactive Colab SSH preamble.
 */
export function buildColabPreamble(env?: Record<string, string>): string {
  const lines = ["set -euo pipefail", REMOTE_PATH_EXPORT, REMOTE_HF_TRANSFER_EXPORT];

  if (env) {
    for (const [key, value] of Object.entries(env)) {
      if (!VALID_ENV_KEY_RE.test(key)) {
        throw new Error(`Invalid environment variable name: "${key}"`);
      }
      lines.push(`export ${key}=${shellQuote(value)}`);
    }
  }

  return lines.join("\n");
}

export interface PackageRequirement {
  /** Package specifier passed to `uv pip install --system` (e.g. "kokoro>=0.9.2"). */
  spec: string;
  /** Python module name checked via `importlib.util.find_spec`. */
  importName: string;
}

/**
 * Emits a bash snippet that checks which Python packages are missing in the
 * pre-loaded Colab environment and installs ONLY the missing ones with `uv`.
 */
export function buildUvInstallMissingSnippet(requirements: readonly PackageRequirement[]): string {
  if (requirements.length === 0) {
    return "";
  }

  const checks = requirements.map((req) => {
    const check = `python3 -c ${shellQuote(`import importlib.util, sys; sys.exit(0 if importlib.util.find_spec(${JSON.stringify(req.importName)}) else 1)`)} 2>/dev/null`;
    return `if ! ${check}; then MISSING_PKGS+=(${shellQuote(req.spec)}); fi`;
  });

  return [
    "MISSING_PKGS=()",
    ...checks,
    'if [ "${#MISSING_PKGS[@]}" -gt 0 ]; then',
    '  uv pip install --system --quiet "${MISSING_PKGS[@]}"',
    "fi",
  ].join("\n");
}

/**
 * Returns clean, self-contained Python code defining `touch_activity()` and
 * `start_watchdog_thread()`. The daemon thread monitors `/tmp/colab_forge_last_hit`
 * and exits cleanly via `os._exit(0)` if the worker has been idle for more than
 * `idleTimeoutSec + graceSec` seconds.
 */
export function buildRemoteWatchdogPython(
  idleTimeoutSec: number,
  graceSec: number = DEFAULT_WATCHDOG_GRACE_SEC,
): string {
  const safeIdleSec = Math.max(0, Math.floor(idleTimeoutSec));
  const safeGraceSec = Math.max(0, Math.floor(graceSec));
  const maxIdleSec = safeIdleSec + safeGraceSec;
  const pollIntervalSec = Math.max(1, Math.min(15, Math.floor(maxIdleSec / 4) || 1));

  return [
    "import os as _wd_os",
    "import threading as _wd_threading",
    "import time as _wd_time",
    "",
    `WATCHDOG_LAST_HIT_FILE = ${JSON.stringify(REMOTE_LAST_HIT_FILE)}`,
    `WATCHDOG_IDLE_TIMEOUT_SEC = ${safeIdleSec}`,
    `WATCHDOG_GRACE_SEC = ${safeGraceSec}`,
    `WATCHDOG_MAX_IDLE_SEC = ${maxIdleSec}`,
    `WATCHDOG_POLL_INTERVAL_SEC = ${pollIntervalSec}`,
    "",
    "def touch_activity() -> None:",
    '    """Record request activity to reset the remote fail-safe idle watchdog."""',
    "    now = _wd_time.time()",
    "    try:",
    '        with open(WATCHDOG_LAST_HIT_FILE, "w", encoding="utf-8") as fh:',
    '            fh.write(f"{now:.3f}\\n")',
    "    except OSError:",
    "        pass",
    "",
    "def _read_last_hit(fallback: float) -> float:",
    "    try:",
    "        stat_mtime = _wd_os.path.getmtime(WATCHDOG_LAST_HIT_FILE)",
    "        return max(stat_mtime, 0.0)",
    "    except OSError:",
    "        return fallback",
    "",
    "def start_watchdog_thread(on_timeout=None, extra_activity_files=None):",
    '    """Start a daemon thread that exits cleanly after idle_timeout + grace seconds."""',
    "    started_at = _wd_time.time()",
    "    touch_activity()",
    "    extra_files = list(extra_activity_files or [])",
    "",
    "    def _loop() -> None:",
    "        if WATCHDOG_MAX_IDLE_SEC <= 0:",
    "            return",
    "        while True:",
    "            _wd_time.sleep(WATCHDOG_POLL_INTERVAL_SEC)",
    "            last_hit = _read_last_hit(started_at)",
    "            for path in extra_files:",
    "                try:",
    "                    last_hit = max(last_hit, _wd_os.path.getmtime(path))",
    "                except OSError:",
    "                    pass",
    "            elapsed = _wd_time.time() - last_hit",
    "            if elapsed > WATCHDOG_MAX_IDLE_SEC:",
    "                try:",
    "                    if on_timeout is not None:",
    "                        on_timeout()",
    "                finally:",
    "                    _wd_os._exit(0)",
    "",
    '    thread = _wd_threading.Thread(target=_loop, name="colab-forge-watchdog", daemon=True)',
    "    thread.start()",
    "    return thread",
  ].join("\n");
}
