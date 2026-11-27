import { parseArgs } from "node:util";
import { DEFAULT_DAEMON_HOST, DEFAULT_DAEMON_PORT } from "../core/types.js";
import { ColabCliProvider } from "../providers/colab-cli.js";

const STOP_HELP = `Usage:
  colab-forge stop <session-name-or-recipe> [--port ${DEFAULT_DAEMON_PORT}]
  colab-forge stop --all [--port ${DEFAULT_DAEMON_PORT}]

Stops an active GPU session (or all active sessions) through the running daemon,
falling back to stopping directly via \`colab\` CLI if the daemon is not running.
`;

export async function runStopCommand(argv: string[]): Promise<number> {
  const { values, positionals } = parseArgs({
    args: argv,
    options: {
      all: { type: "boolean", default: false },
      port: { type: "string" },
      help: { type: "boolean", short: "h", default: false },
    },
    strict: true,
    allowPositionals: true,
  });

  if (values.help) {
    console.log(STOP_HELP);
    return 0;
  }

  const target = positionals[0];
  if (!values.all && !target) {
    console.error("Specify a session name or pass --all.\n");
    console.error(STOP_HELP);
    return 2;
  }

  let port = DEFAULT_DAEMON_PORT;
  if (values.port !== undefined) {
    const trimmed = values.port.trim();
    const parsed = Number.parseInt(trimmed, 10);
    if (!/^\d+$/.test(trimmed) || !Number.isInteger(parsed) || parsed < 1 || parsed > 65535) {
      console.error(`Invalid --port value: "${values.port}" (expected integer 1..65535)`);
      return 2;
    }
    port = parsed;
  }
  const baseUrl = `http://${DEFAULT_DAEMON_HOST}:${port}`;

  if (values.all) {
    try {
      const res = await fetch(`${baseUrl}/api/sessions/stop-all`, {
        method: "POST",
        signal: AbortSignal.timeout(15_000),
      });
      if (res.ok) {
        const data = (await res.json()) as { stopped: string[] };
        console.log(
          data.stopped.length > 0
            ? `Stopped sessions: ${data.stopped.join(", ")}`
            : "No active sessions to stop.",
        );
        return 0;
      }
    } catch {
      // Fall back to direct provider stop below
    }

    const provider = new ColabCliProvider();
    const sessions = await provider.listSessions();
    if (sessions.length === 0) {
      console.log("No active Colab sessions found.");
      return 0;
    }
    const stopped: string[] = [];
    for (const s of sessions) {
      await provider.stop(s.name);
      stopped.push(s.name);
    }
    console.log(`Stopped sessions directly: ${stopped.join(", ")}`);
    return 0;
  }

  const name = target!;
  try {
    const res = await fetch(`${baseUrl}/api/sessions/${encodeURIComponent(name)}/stop`, {
      method: "POST",
      signal: AbortSignal.timeout(15_000),
    });
    if (res.ok) {
      const data = (await res.json()) as { stopped: boolean; name: string };
      console.log(
        data.stopped ? `Stopped session: ${data.name}` : `Session "${data.name}" was not active.`,
      );
      return 0;
    }
  } catch {
    // Fall back to direct provider stop below
  }

  const provider = new ColabCliProvider();
  await provider.stop(name);
  console.log(`Stopped session directly: ${name}`);
  return 0;
}
