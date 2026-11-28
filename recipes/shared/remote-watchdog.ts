// recipes/shared/remote-watchdog.ts
//
// Shared remote runtime helpers & fail-safe idle watchdog injected into
// ephemeral Colab worker scripts.

import { RESERVED_COLAB_PORT } from "../../src/core/recipe-api.js";

export const REMOTE_LAST_HIT_FILE = "/tmp/colab_forge_last_hit";
export const REMOTE_LAST_ACTIVITY_FILE = "/tmp/colab_forge_last_activity";
export const REMOTE_WATCHDOG_DEADLINE_FILE = "/tmp/colab_forge_watchdog_deadline";
export const REMOTE_WORKER_PID_FILE = "/tmp/colab_forge_worker.pid";
export const REMOTE_WORKER_LOG_FILE = "/tmp/colab_forge_worker.log";
export const DEFAULT_WATCHDOG_GRACE_SEC = 180;
export const DEFAULT_WATCHDOG_IDLE_TIMEOUT_SEC = 600;

export const REMOTE_PATH_EXPORT =
  'export PATH="/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin:$PATH"';
export const REMOTE_HF_XET_EXPORT = "export HF_XET_HIGH_PERFORMANCE=1";
export const REMOTE_HF_TRANSFER_EXPORT = "export HF_HUB_ENABLE_HF_TRANSFER=1";
export const REMOTE_HF_TRANSFER_CONDITIONAL = `if python3 -c "import hf_transfer" >/dev/null 2>&1; then ${REMOTE_HF_TRANSFER_EXPORT}; else unset HF_HUB_ENABLE_HF_TRANSFER; fi`;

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
  const lines = [
    "set -euo pipefail",
    REMOTE_PATH_EXPORT,
    REMOTE_HF_XET_EXPORT,
    REMOTE_HF_TRANSFER_CONDITIONAL,
  ];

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
 * Resolves the effective remote watchdog idle timeout and grace period.
 * - `idleTimeoutSec === 0` explicitly DISABLES the watchdog (`0` idle, `0` grace, `0` max).
 * - `undefined`, non-finite (`NaN`/`Infinity`), or negative values fall back to
 *   `DEFAULT_WATCHDOG_IDLE_TIMEOUT_SEC` (600s).
 */
export function resolveWatchdogTimeouts(
  idleTimeoutSec?: number,
  graceSec: number = DEFAULT_WATCHDOG_GRACE_SEC,
): { safeIdleSec: number; safeGraceSec: number; maxIdleSec: number } {
  if (idleTimeoutSec === 0) {
    return { safeIdleSec: 0, safeGraceSec: 0, maxIdleSec: 0 };
  }

  const normalizedIdle =
    typeof idleTimeoutSec === "number" && Number.isFinite(idleTimeoutSec) && idleTimeoutSec > 0
      ? Math.max(1, Math.floor(idleTimeoutSec))
      : DEFAULT_WATCHDOG_IDLE_TIMEOUT_SEC;

  const safeGraceSec =
    typeof graceSec === "number" && Number.isFinite(graceSec) && graceSec >= 0
      ? Math.floor(graceSec)
      : DEFAULT_WATCHDOG_GRACE_SEC;

  return {
    safeIdleSec: normalizedIdle,
    safeGraceSec,
    maxIdleSec: normalizedIdle + safeGraceSec,
  };
}

/**
 * Returns clean, self-contained Python code defining `touch_activity()`,
 * `touch_heartbeat()`, `busy_heartbeat()`, `_terminate_target()`,
 * `register_watchdog_routes()`, and `start_watchdog_thread()`. The daemon
 * thread monitors `/tmp/colab_forge_last_hit` and `/tmp/colab_forge_last_activity`
 * and exits cleanly via `os._exit(0)` if the worker has been idle for more than
 * `idleTimeoutSec + graceSec` seconds.
 * When `idleTimeoutSec === 0`, the remote watchdog is disabled (`WATCHDOG_MAX_IDLE_SEC = 0`).
 */
export function buildRemoteWatchdogPython(
  idleTimeoutSec?: number,
  graceSec: number = DEFAULT_WATCHDOG_GRACE_SEC,
): string {
  const { safeIdleSec, safeGraceSec, maxIdleSec } = resolveWatchdogTimeouts(
    idleTimeoutSec,
    graceSec,
  );
  const pollIntervalSec =
    maxIdleSec > 0 ? Math.max(1, Math.min(15, Math.floor(maxIdleSec / 4) || 1)) : 15;

  return [
    "import contextlib as _wd_contextlib",
    "import os as _wd_os",
    "import signal as _wd_signal",
    "import threading as _wd_threading",
    "import time as _wd_time",
    "",
    `WATCHDOG_LAST_HIT_FILE = ${JSON.stringify(REMOTE_LAST_HIT_FILE)}`,
    `WATCHDOG_LAST_ACTIVITY_FILE = ${JSON.stringify(REMOTE_LAST_ACTIVITY_FILE)}`,
    `WATCHDOG_DEADLINE_FILE = ${JSON.stringify(REMOTE_WATCHDOG_DEADLINE_FILE)}`,
    `WATCHDOG_IDLE_TIMEOUT_SEC = ${safeIdleSec}`,
    `WATCHDOG_GRACE_SEC = ${safeGraceSec}`,
    `WATCHDOG_MAX_IDLE_SEC = ${maxIdleSec}`,
    `WATCHDOG_POLL_INTERVAL_SEC = ${pollIntervalSec}`,
    "",
    "def touch_activity() -> None:",
    '    """Record request activity to reset the remote fail-safe idle watchdog."""',
    "    now = _wd_time.time()",
    "    for _path in (WATCHDOG_LAST_HIT_FILE, WATCHDOG_LAST_ACTIVITY_FILE):",
    "        try:",
    '            with open(_path, "w", encoding="utf-8") as fh:',
    '                fh.write(f"{now:.3f}\\n")',
    "        except OSError:",
    "            pass",
    "",
    "def touch_heartbeat() -> None:",
    '    """Touch remote watchdog heartbeat files (post-load and /_watchdog/touch)."""',
    "    touch_activity()",
    "",
    "def _read_watchdog_deadline() -> float:",
    "    try:",
    '        with open(WATCHDOG_DEADLINE_FILE, "r", encoding="utf-8") as fh:',
    "            val = float(fh.read().strip())",
    "            return val if val > 0 else 0.0",
    "    except (OSError, ValueError):",
    "        return 0.0",
    "",
    "def extend_watchdog(extra_seconds: float = 0.0, extend_until_epoch_sec: float = 0.0) -> float:",
    '    """Extend remote idle deadline via /tmp/colab_forge_watchdog_deadline."""',
    "    now = _wd_time.time()",
    "    existing = _read_watchdog_deadline()",
    "    base = max(now, existing)",
    "    target = base",
    "    if extra_seconds > 0:",
    "        clamped_extra = min(float(extra_seconds), 3600.0)",
    "        target = max(target, base + clamped_extra)",
    "    if extend_until_epoch_sec > 0:",
    "        clamped_until = min(float(extend_until_epoch_sec), now + 86400.0)",
    "        target = max(target, clamped_until)",
    "    if target > now:",
    "        try:",
    '            with open(WATCHDOG_DEADLINE_FILE, "w", encoding="utf-8") as fh:',
    '                fh.write(f"{target:.3f}\\n")',
    "        except OSError:",
    "            pass",
    "    touch_heartbeat()",
    "    return target",
    "",
    "@_wd_contextlib.contextmanager",
    "def busy_heartbeat(interval_sec: float = 30.0):",
    '    """Periodically touch activity while a long model load or render is in flight."""',
    "    stop_event = _wd_threading.Event()",
    "    touch_activity()",
    "",
    "    def _beat() -> None:",
    "        step = max(1.0, float(interval_sec))",
    "        while not stop_event.wait(step):",
    "            touch_activity()",
    "",
    '    beat_thread = _wd_threading.Thread(target=_beat, name="colab-forge-busy-heartbeat", daemon=True)',
    "    beat_thread.start()",
    "    try:",
    "        yield",
    "    finally:",
    "        stop_event.set()",
    "        beat_thread.join(timeout=1.0)",
    "        touch_activity()",
    "",
    "def _read_last_hit(fallback: float) -> float:",
    "    latest = 0.0",
    "    found = False",
    "    for _path in (WATCHDOG_LAST_HIT_FILE, WATCHDOG_LAST_ACTIVITY_FILE):",
    "        try:",
    "            stat_mtime = _wd_os.path.getmtime(_path)",
    "            if stat_mtime > latest:",
    "                latest = stat_mtime",
    "            found = True",
    "        except OSError:",
    "            pass",
    "    return latest if found else fallback",
    "",
    "def _terminate_target(pid: int) -> None:",
    '    """Terminate target process and its entire process group cleanly."""',
    "    pgid = None",
    "    try:",
    "        pgid = _wd_os.getpgid(pid)",
    "    except ProcessLookupError:",
    "        return",
    "    except OSError:",
    "        pgid = None",
    "",
    "    use_pg = pgid is not None and pgid != _wd_os.getpgrp()",
    "    try:",
    "        if use_pg:",
    "            _wd_os.killpg(pgid, _wd_signal.SIGTERM)",
    "        else:",
    "            _wd_os.kill(pid, _wd_signal.SIGTERM)",
    "    except ProcessLookupError:",
    "        return",
    "    except OSError:",
    "        return",
    "    _wd_time.sleep(2)",
    "    try:",
    "        if use_pg:",
    "            _wd_os.killpg(pgid, _wd_signal.SIGKILL)",
    "        else:",
    "            _wd_os.kill(pid, _wd_signal.SIGKILL)",
    "    except ProcessLookupError:",
    "        pass",
    "    except OSError:",
    "        pass",
    "",
    "def register_watchdog_routes(fastapi_app) -> None:",
    '    """Attach POST /_watchdog/touch route so Orchestrator.extendSession() can reset/extend watchdog."""',
    "    import json as _wd_json",
    "    from fastapi import Request as _wd_Request",
    "",
    '    @fastapi_app.post("/_watchdog/touch")',
    '    @fastapi_app.post("/_colab_forge/watchdog/extend")',
    "    async def _watchdog_touch(request: _wd_Request):",
    "        extra_sec = 0.0",
    "        extend_until = 0.0",
    "        try:",
    "            raw = await request.body()",
    "            if raw:",
    "                payload = _wd_json.loads(raw)",
    "                if isinstance(payload, dict):",
    '                    if isinstance(payload.get("extraSeconds"), (int, float)):',
    '                        extra_sec = float(payload["extraSeconds"])',
    '                    if isinstance(payload.get("extendUntilEpochSec"), (int, float)):',
    '                        extend_until = float(payload["extendUntilEpochSec"])',
    "        except Exception:",
    "            pass",
    "        if extra_sec > 0 or extend_until > 0:",
    "            deadline = extend_watchdog(extra_seconds=extra_sec, extend_until_epoch_sec=extend_until)",
    '            return {"ok": True, "deadlineEpochSec": deadline}',
    "        touch_heartbeat()",
    '        return {"ok": True}',
    "",
    "def start_watchdog_thread(on_timeout=None, extra_activity_files=None):",
    '    """Start a daemon thread that exits cleanly after idle_timeout + grace seconds."""',
    "    started_at = _wd_time.time()",
    "    touch_heartbeat()",
    "    if WATCHDOG_MAX_IDLE_SEC <= 0:",
    "        return None",
    "    extra_files = list(extra_activity_files or [])",
    "",
    "    def _loop() -> None:",
    "        if WATCHDOG_MAX_IDLE_SEC <= 0:",
    "            return",
    "        while True:",
    "            _wd_time.sleep(WATCHDOG_POLL_INTERVAL_SEC)",
    "            now = _wd_time.time()",
    "            deadline = _read_watchdog_deadline()",
    "            if deadline > now:",
    "                continue",
    "            last_hit = _read_last_hit(started_at)",
    "            for path in extra_files:",
    "                try:",
    "                    last_hit = max(last_hit, _wd_os.path.getmtime(path))",
    "                except OSError:",
    "                    pass",
    "            elapsed = now - last_hit",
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
