import { spawn } from "node:child_process";
import { parseArgs } from "node:util";
import { DEFAULT_DAEMON_HOST, DEFAULT_DAEMON_PORT } from "../core/types.js";
import { startServer } from "../server.js";

const START_HELP = `Usage: colab-forge start [options]

Starts the local loopback-only colab-forge daemon (Web Studio, MCP server, OpenAI gateway).

Options:
  --port <port>           Loopback port to listen on (default: ${DEFAULT_DAEMON_PORT})
  --idle-timeout <sec>    Override default service idle auto-stop timeout in seconds
  --open                  Open the Web Studio in your default browser
  -h, --help              Show this help
`;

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

  const port = values.port ? Number.parseInt(values.port, 10) : DEFAULT_DAEMON_PORT;
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    console.error(`Invalid --port value: "${values.port}"`);
    return 2;
  }

  let defaultServiceIdleSec: number | undefined;
  if (values["idle-timeout"] !== undefined) {
    const parsedIdle = Number.parseInt(values["idle-timeout"], 10);
    if (
      !Number.isInteger(parsedIdle) ||
      parsedIdle < 0 ||
      String(parsedIdle) !== values["idle-timeout"].trim()
    ) {
      console.error(
        `Invalid --idle-timeout value: "${values["idle-timeout"]}" (expected non-negative integer seconds)`,
      );
      return 2;
    }
    defaultServiceIdleSec = parsedIdle;
  }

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
    const shutdown = async (signal: string) => {
      if (closing) return;
      closing = true;
      console.log(`\nReceived ${signal}, shutting down colab-forge cleanly...`);
      try {
        await started.close();
        console.log("colab-forge stopped.");
        resolve(0);
      } catch (err: unknown) {
        console.error(`Error during shutdown: ${err instanceof Error ? err.message : String(err)}`);
        resolve(1);
      }
    };

    process.once("SIGINT", () => {
      void shutdown("SIGINT");
    });
    process.once("SIGTERM", () => {
      void shutdown("SIGTERM");
    });
  });
}
