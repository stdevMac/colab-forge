// Payload entry point used by the Colab Forge desktop tray app (copied to app/launcher.mjs).
//
// Orphan guard: the tray app spawns node with a stdin pipe it never writes to
// and never closes while alive. If the tray app exits or crashes for any reason,
// stdin hits EOF (and ppid changes), triggering SIGTERM so the daemon shuts down
// cleanly and stops active Colab GPUs & SSH tunnels.

import os from "node:os";
import path from "node:path";
import { parseArgs } from "node:util";
import pino from "pino";
import { DEFAULT_DAEMON_HOST, DEFAULT_DAEMON_PORT } from "../dist/src/core/types.js";
import { startServer } from "../dist/src/server.js";

function defaultDataDir() {
  if (process.platform === "darwin") {
    return path.join(os.homedir(), "Library", "Application Support", "colab-forge");
  }
  const xdg = process.env.XDG_DATA_HOME;
  return xdg
    ? path.join(xdg, "colab-forge")
    : path.join(os.homedir(), ".local", "share", "colab-forge");
}

const { values } = parseArgs({
  args: process.argv.slice(2),
  options: {
    port: { type: "string" },
    host: { type: "string" },
  },
  strict: false,
  allowPositionals: true,
});

const parentPid = process.ppid;
let stopping = false;

function requestStop(why) {
  if (stopping) return;
  stopping = true;
  console.error(`[launcher] ${why}; sending SIGTERM`);
  try {
    process.kill(process.pid, "SIGTERM");
  } catch {
    process.exit(0);
  }
  setTimeout(() => process.exit(1), 15_000).unref();
}

if (process.env.COLAB_FORGE_PARENT_WATCH === "1") {
  process.stdin.on("end", () => requestStop("parent pipe closed"));
  process.stdin.on("error", () => requestStop("parent pipe error"));
  process.stdin.resume();
  setInterval(() => {
    if (process.ppid !== parentPid) {
      requestStop(`parent ${parentPid} gone`);
    }
  }, 2000).unref();
}

const host =
  (typeof values.host === "string" && values.host) ||
  process.env.COLAB_FORGE_HOST ||
  DEFAULT_DAEMON_HOST;
const rawPort =
  (typeof values.port === "string" && values.port) ||
  process.env.COLAB_FORGE_PORT ||
  process.env.PORT;
const port = rawPort ? Number.parseInt(rawPort, 10) : DEFAULT_DAEMON_PORT;

if (!Number.isInteger(port) || port < 1 || port > 65535) {
  console.error(`[launcher] invalid port: ${String(rawPort)}`);
  process.exit(2);
}

const logger = pino({
  level: process.env.LOG_LEVEL ?? "info",
});

const dataDir = defaultDataDir();
const outputsDir = process.env.COLAB_FORGE_OUTPUTS_DIR || path.join(dataDir, "outputs");
const runsDir = process.env.COLAB_FORGE_RUNS_DIR || path.join(dataDir, "runs");

try {
  const started = await startServer({ host, port, outputsDir, runsDir, logger });
  logger.info(
    { url: started.url, mcp: `${started.url}/mcp` },
    "colab-forge desktop daemon listening",
  );

  let closing = false;
  const onSignal = (signal) => {
    if (closing) return;
    closing = true;
    logger.info({ signal }, "shutting down colab-forge daemon");
    const forceExit = setTimeout(() => process.exit(1), 15_000);
    forceExit.unref();
    void started
      .close()
      .then(() => process.exit(0))
      .catch((err) => {
        console.error(err instanceof Error ? `${err.name}: ${err.message}` : String(err));
        process.exit(1);
      });
  };

  process.on("SIGINT", () => onSignal("SIGINT"));
  process.on("SIGTERM", () => onSignal("SIGTERM"));
} catch (err) {
  console.error(err instanceof Error ? `${err.name}: ${err.message}` : String(err));
  process.exit(1);
}
