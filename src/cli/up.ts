import { parseArgs } from "node:util";
import {
  DEFAULT_DAEMON_HOST,
  DEFAULT_DAEMON_PORT,
  GPU_TIERS,
  type GpuTier,
  type SessionRecord,
} from "../core/types.js";

const UP_HELP = `Usage: colab-forge up <recipe> [options]

Starts an on-demand GPU service recipe via the running colab-forge daemon.

Options:
  --gpu <list>     Comma-separated GPU preference chain (e.g. L4,A100,T4)
  --idle <sec>     Idle auto-stop timeout in seconds (default: 600)
  --port <port>    Daemon port (default: ${DEFAULT_DAEMON_PORT})
  -h, --help       Show this help
`;

function parseGpuList(raw: string | undefined): GpuTier[] | undefined {
  if (!raw) return undefined;
  const tiers: GpuTier[] = [];
  for (const token of raw.split(",").map((t) => t.trim().toUpperCase())) {
    if (!token) continue;
    if (!(GPU_TIERS as readonly string[]).includes(token)) {
      throw new Error(`Invalid GPU tier "${token}". Valid tiers: ${GPU_TIERS.join(", ")}`);
    }
    tiers.push(token as GpuTier);
  }
  return tiers.length > 0 ? tiers : undefined;
}

export async function runUpCommand(argv: string[]): Promise<number> {
  const { values, positionals } = parseArgs({
    args: argv,
    options: {
      gpu: { type: "string" },
      idle: { type: "string" },
      port: { type: "string" },
      help: { type: "boolean", short: "h", default: false },
    },
    strict: true,
    allowPositionals: true,
  });

  if (values.help || positionals.length === 0) {
    console.log(UP_HELP);
    return values.help ? 0 : 2;
  }

  const recipeId = positionals[0]!;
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
  const gpuPreferences = parseGpuList(values.gpu);
  let idleTimeoutSec: number | undefined;
  if (values.idle !== undefined) {
    const trimmed = values.idle.trim();
    const parsed = Number.parseInt(trimmed, 10);
    if (!/^\d+$/.test(trimmed) || !Number.isSafeInteger(parsed) || parsed < 0) {
      console.error(`Invalid --idle value: "${values.idle}" (expected non-negative integer)`);
      return 2;
    }
    idleTimeoutSec = parsed;
  }

  const url = `http://${DEFAULT_DAEMON_HOST}:${port}/api/sessions/${encodeURIComponent(recipeId)}/start`;
  console.log(
    `Starting recipe "${recipeId}" via daemon at http://${DEFAULT_DAEMON_HOST}:${port}...`,
  );

  let res: Response;
  try {
    res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ...(gpuPreferences ? { gpuPreferences } : {}),
        ...(idleTimeoutSec !== undefined ? { idleTimeoutSec } : {}),
      }),
    });
  } catch {
    console.error(
      `Could not reach colab-forge daemon at http://${DEFAULT_DAEMON_HOST}:${port}. Start it with: colab-forge start`,
    );
    return 1;
  }

  const body = (await res.json().catch(() => ({}))) as {
    session?: SessionRecord;
    error?: string;
  };

  if (!res.ok || !body.session) {
    console.error(`Failed to start "${recipeId}": ${body.error ?? res.statusText}`);
    return 1;
  }

  const s = body.session;
  console.log(`\nSession ready: ${s.name}`);
  console.log(`  Recipe:       ${s.recipeId}`);
  console.log(`  GPU:          ${s.gpu}`);
  console.log(`  Idle Timeout: ${s.idleTimeoutSec}s`);
  if (s.endpoint) {
    console.log(`  Tunnel:       ${s.endpoint}`);
  }
  for (const [label, targetUrl] of Object.entries(s.urls)) {
    console.log(`  ${label}: ${targetUrl}`);
  }
  return 0;
}
