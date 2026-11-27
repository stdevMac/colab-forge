import { spawn } from "node:child_process";
import { parseArgs } from "node:util";
import { DEFAULT_DAEMON_HOST, DEFAULT_DAEMON_PORT } from "../core/types.js";

const DASHBOARD_HELP = `Usage: colab-forge dashboard [--port ${DEFAULT_DAEMON_PORT}] [--print]

Opens the local colab-forge Web Studio dashboard in your default browser.

Options:
  --port <port>   Loopback daemon port (default: ${DEFAULT_DAEMON_PORT})
  --print         Print the dashboard URL without opening a browser
  -h, --help      Show this help
`;

export interface RunDashboardCommandOptions {
  openUrl?: (url: string) => void;
}

function defaultOpenBrowser(url: string): void {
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

export async function runDashboardCommand(
  argv: string[],
  opts: RunDashboardCommandOptions = {},
): Promise<number> {
  const { values } = parseArgs({
    args: argv,
    options: {
      port: { type: "string" },
      print: { type: "boolean", default: false },
      help: { type: "boolean", short: "h", default: false },
    },
    strict: true,
    allowPositionals: false,
  });

  if (values.help) {
    console.log(DASHBOARD_HELP);
    return 0;
  }

  const port = values.port ? Number.parseInt(values.port, 10) : DEFAULT_DAEMON_PORT;
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    console.error(`Invalid --port value: "${values.port}"`);
    return 2;
  }

  const url = `http://${DEFAULT_DAEMON_HOST}:${port}/`;

  if (!values.print) {
    const opener = opts.openUrl ?? defaultOpenBrowser;
    opener(url);
  }

  console.log(url);
  return 0;
}
