import { parseArgs } from "node:util";
import {
  DEFAULT_DAEMON_HOST,
  DEFAULT_DAEMON_PORT,
  type DaemonStatus,
  type SessionRecord,
} from "../core/types.js";
import { ColabCliProvider } from "../providers/colab-cli.js";

const STATUS_HELP = `Usage: colab-forge status [--port ${DEFAULT_DAEMON_PORT}] [--json]

Queries the running colab-forge daemon for CU balance, active GPUs, and recent jobs.
Falls back to querying \`colab\` directly when the daemon is not running.
`;

function formatCountdown(session: SessionRecord): string {
  if (session.idleTimeoutSec <= 0) return "job (auto-stop on exit)";
  const lastMs = Date.parse(session.lastActivityAt);
  if (Number.isNaN(lastMs)) return `${session.idleTimeoutSec}s`;
  const remainingSec = Math.max(
    0,
    Math.round((lastMs + session.idleTimeoutSec * 1000 - Date.now()) / 1000),
  );
  const mins = Math.floor(remainingSec / 60);
  const secs = remainingSec % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

async function fetchDaemonStatus(port: number): Promise<DaemonStatus | null> {
  try {
    const res = await fetch(`http://${DEFAULT_DAEMON_HOST}:${port}/api/status`, {
      signal: AbortSignal.timeout(3000),
    });
    if (!res.ok) return null;
    return (await res.json()) as DaemonStatus;
  } catch {
    return null;
  }
}

export async function runStatusCommand(argv: string[]): Promise<number> {
  const { values } = parseArgs({
    args: argv,
    options: {
      port: { type: "string" },
      json: { type: "boolean", default: false },
      help: { type: "boolean", short: "h", default: false },
    },
    strict: true,
    allowPositionals: false,
  });

  if (values.help) {
    console.log(STATUS_HELP);
    return 0;
  }

  const port = values.port ? Number.parseInt(values.port, 10) : DEFAULT_DAEMON_PORT;
  const daemonStatus = await fetchDaemonStatus(port);

  if (daemonStatus) {
    if (values.json) {
      console.log(JSON.stringify({ source: "daemon", ...daemonStatus }, null, 2));
      return 0;
    }

    console.log(
      `colab-forge daemon v${daemonStatus.version} (http://${DEFAULT_DAEMON_HOST}:${daemonStatus.port}, uptime ${Math.round(daemonStatus.uptimeSec)}s)\n`,
    );
    console.log(
      `Compute Units: ${daemonStatus.usage.balanceCu.toFixed(2)} CU remaining | ${daemonStatus.usage.burnRateCuHr.toFixed(2)} CU/hr | ${daemonStatus.usage.activeAssignments} active Colab assignment(s)`,
    );
    console.log(
      `Cost Policy:   floor=${daemonStatus.policy.balanceFloorCu} CU | maxSession=${daemonStatus.policy.maxSessionCu} CU | defaultIdle=${daemonStatus.policy.defaultServiceIdleSec}s\n`,
    );

    if (daemonStatus.sessions.length === 0) {
      console.log("Active Sessions: none");
    } else {
      console.log("Active Sessions:");
      for (const s of daemonStatus.sessions) {
        console.log(
          `  - ${s.name}  recipe=${s.recipeId}  gpu=${s.gpu}  status=${s.status}  idle=${formatCountdown(s)}  est=${s.estimatedCuSpent.toFixed(3)} CU`,
        );
      }
    }

    if (daemonStatus.jobs.length > 0) {
      console.log("\nRecent Jobs:");
      for (const j of daemonStatus.jobs.slice(0, 8)) {
        const lossStr =
          j.latestMetrics?.loss !== undefined ? `  loss=${j.latestMetrics.loss.toFixed(4)}` : "";
        console.log(
          `  - ${j.jobId}  recipe=${j.recipeId}  state=${j.state}${j.gpu ? `  gpu=${j.gpu}` : ""}${lossStr}`,
        );
      }
    }
    return 0;
  }

  // Fallback directly to ColabCliProvider
  const provider = new ColabCliProvider();
  const [usage, sessions] = await Promise.all([
    provider.getUsage().catch(() => null),
    provider.listSessions().catch(() => []),
  ]);

  if (values.json) {
    console.log(
      JSON.stringify({ source: "direct", daemonRunning: false, usage, sessions }, null, 2),
    );
    return 0;
  }

  console.log(`colab-forge daemon: not running on http://${DEFAULT_DAEMON_HOST}:${port}`);
  if (usage) {
    console.log(
      `Compute Units:      ${usage.balanceCu.toFixed(2)} CU remaining | ${usage.burnRateCuHr.toFixed(2)} CU/hr | ${usage.activeAssignments} active assignment(s)`,
    );
  } else {
    console.log("Compute Units:      unavailable (run `colab-forge doctor` to check setup)");
  }

  if (sessions.length === 0) {
    console.log("Colab Sessions:     none");
  } else {
    console.log("\nColab Sessions (direct):");
    for (const s of sessions) {
      console.log(`  - ${s.name}  gpu=${s.gpu ?? "unknown"}  status=${s.status}`);
    }
  }
  return 0;
}
