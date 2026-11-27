import { spawn } from "node:child_process";
import { parseArgs } from "node:util";
import { DEFAULT_DAEMON_HOST, DEFAULT_DAEMON_PORT } from "../core/types.js";
import { startServer } from "../server.js";

const START_HELP = `Usage: colab-forge start [options]

Starts the local loopback-only colab-forge daemon (Web Studio, MCP server, OpenAI gateway).

Options:
  --port <port>           Loopback port to listen on (default: ${DEFAULT_DAEMON_PORT})
  --idle <sec>            Override default service idle auto-stop timeout in seconds
  --idle-timeout <sec>    Alias for --idle
  --open                  Open the Web Studio in your default browser
  -h, --help              Show this help
`;

function parsePortFlag(raw: string | undefined): { port?: number; error?: string } {
  if (raw === undefined) {
    return { port: DEFAULT_DAEMON_PORT };
  }
  const trimmed = raw.trim();
  if (!/^\d+$/.test(trimmed)) {
    return { error: `Invalid --port value: "${raw}" (expected integer 1..65535)` };
  }
  const port = Number.parseInt(trimmed, 10);
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    return { error: `Invalid --port value: "${raw}" (expected integer 1..65535)` };
  }
  return { port };
}

function parseNonNegativeIntFlag(
  name: string,
  raw: string | undefined,
): { value?: number; error?: string } {
  if (raw === undefined) {
    return {};
  }
  const trimmed = raw.trim();
  if (!/^\d+$/.test(trimmed)) {
    return { error: `Invalid ${name} value: "${raw}" (expected non-negative integer seconds)` };
  }
  const parsed = Number.parseInt(trimmed, 10);
  if (!Number.isSafeInteger(parsed) || parsed < 0) {
    return { error: `Invalid ${name} value: "${raw}" (expected non-negative integer seconds)` };
  }
  return { value: parsed };
}

function openBrowser(url: string): void {
  const cmd =
    process.platform === "darwin" ? "open" : process.platform === "win32" ? "cmd" : "xdg-open";
  const args = process.platform === "win32" ? ["/c", "start", "", url] : [url];
  try {
    const child = spawn(cmd, args, { detached: true, stdio: "ignore" });
    child.unref();
  } catch {
    // Best-effort browser open; ignore if unavailable in headless shells.
  }
}

export async function runStartCommand(argv: string[]): Promise<number> {
  const { values } = parseArgs({
    args: argv,
    options: {
      port: { type: "string" },
      idle: { type: "string" },
      "idle-timeout": { type: "string" },
      open: { type: "boolean", default: false },
      help: { type: "boolean", short: "h", default: false },
    },
    strict: true,
    allowPositionals: false,
  });

  if (values.help) {
    console.log(START_HELP);
    return 0;
  }

  const parsedPort = parsePortFlag(values.port);
  if (parsedPort.error || parsedPort.port === undefined) {
    console.error(parsedPort.error);
    return 2;
  }
  const port = parsedPort.port;

  const rawIdle = values.idle ?? values["idle-timeout"];
  const idleFlagName = values.idle !== undefined ? "--idle" : "--idle-timeout";
  const parsedIdle = parseNonNegativeIntFlag(idleFlagName, rawIdle);
  if (parsedIdle.error) {
    console.error(parsedIdle.error);
    return 2;
  }
  const defaultServiceIdleSec = parsedIdle.value;

  const started = await startServer({
    host: DEFAULT_DAEMON_HOST,
    port,
    ...(defaultServiceIdleSec !== undefined ? { defaultServiceIdleSec } : {}),
  });

  console.log("colab-forge daemon running (loopback-only)\n");
  console.log(`  Web Studio:      ${started.url}`);
  console.log(`  MCP Endpoint:    ${started.url}/mcp`);
  console.log(`  OpenAI Base URL: ${started.url}/v1`);
  if (defaultServiceIdleSec !== undefined) {
    console.log(`  Idle Timeout:    ${defaultServiceIdleSec}s`);
  }
  console.log("\nPress Ctrl+C to stop daemon and shut down managed Colab GPUs.");

  if (values.open) {
    openBrowser(started.url);
  }

  return new Promise<number>((resolve) => {
    let closing = false;
    const onSigint = () => {
      void shutdown("SIGINT");
    };
    const onSigterm = () => {
      void shutdown("SIGTERM");
    };
    const cleanupListeners = () => {
      process.off("SIGINT", onSigint);
      process.off("SIGTERM", onSigterm);
    };
    const shutdown = async (signal: string) => {
      if (closing) {
        if (signal === "SIGINT") {
          console.error("\nForce exiting (second SIGINT).");
          process.exit(130);
        }
        return;
      }
      closing = true;
      console.log(`\nReceived ${signal}, shutting down colab-forge cleanly...`);
      const hardTimeout = setTimeout(() => {
        console.error("Graceful shutdown timed out after 15s; forcing exit.");
        process.exit(1);
      }, 15_000);
      hardTimeout.unref();
      try {
        await started.close();
        clearTimeout(hardTimeout);
        cleanupListeners();
        console.log("colab-forge stopped.");
        resolve(0);
      } catch (err: unknown) {
        clearTimeout(hardTimeout);
        cleanupListeners();
        console.error(`Error during shutdown: ${err instanceof Error ? err.message : String(err)}`);
        resolve(1);
      }
    };

    process.on("SIGINT", onSigint);
    process.on("SIGTERM", onSigterm);
  });
}
