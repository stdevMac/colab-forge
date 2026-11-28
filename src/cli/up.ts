import { parseArgs } from "node:util";
import {
  DEFAULT_DAEMON_HOST,
  DEFAULT_DAEMON_PORT,
  GPU_TIERS,
  type GpuTier,
  type SessionRecord,
} from "../core/types.js";
import { getDaemonAuthHeaders } from "./auth.js";

const UP_HELP = `Usage: colab-forge up <recipe> [options]

Starts an on-demand GPU service recipe via the running colab-forge daemon.

Options:
  --model <id>        Model ID override passed as recipe param "model"
  --param key=value   Recipe parameter override (repeatable)
  --gpu <list>        Comma-separated GPU preference chain (e.g. L4,A100,T4)
  --idle <sec>        Idle auto-stop timeout in seconds (default: 600)
  --port <port>       Daemon port (default: ${DEFAULT_DAEMON_PORT})
  --json              Output session JSON
  -h, --help          Show this help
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

function coerceParamValue(raw: string): unknown {
  const trimmed = raw.trim();
  if (trimmed === "true") return true;
  if (trimmed === "false") return false;
  if (/^-?\d+(?:\.\d+)?$/.test(trimmed)) {
    const num = Number(trimmed);
    if (Number.isFinite(num)) return num;
  }
  return raw;
}

function parseRecipeParams(
  model: string | undefined,
  rawParams: string[] | undefined,
): { params?: Record<string, unknown>; error?: string } {
  const params: Record<string, unknown> = {};
  if (rawParams) {
    for (const entry of rawParams) {
      const eqIdx = entry.indexOf("=");
      if (eqIdx <= 0) {
        return { error: `Invalid --param value "${entry}" (expected key=value)` };
      }
      const key = entry.slice(0, eqIdx).trim();
      const val = entry.slice(eqIdx + 1);
      if (!key) {
        return { error: `Invalid --param value "${entry}" (key cannot be empty)` };
      }
      params[key] = key === "model" ? val.trim() : coerceParamValue(val);
    }
  }
  if (model && model.trim().length > 0) {
    params.model = model.trim();
  }
  return Object.keys(params).length > 0 ? { params } : {};
}

export async function runUpCommand(argv: string[]): Promise<number> {
  const { values, positionals } = parseArgs({
    args: argv,
    options: {
      model: { type: "string" },
      param: { type: "string", multiple: true },
      gpu: { type: "string" },
      idle: { type: "string" },
      port: { type: "string" },
      json: { type: "boolean", default: false },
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

  const parsedParams = parseRecipeParams(values.model, values.param);
  if (parsedParams.error) {
    console.error(parsedParams.error);
    return 2;
  }

  const url = `http://${DEFAULT_DAEMON_HOST}:${port}/api/sessions/${encodeURIComponent(recipeId)}/start`;
  if (!values.json) {
    console.log(
      `Starting recipe "${recipeId}" via daemon at http://${DEFAULT_DAEMON_HOST}:${port}...`,
    );
  }

  let res: Response;
  try {
    res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...getDaemonAuthHeaders() },
      body: JSON.stringify({
        ...(gpuPreferences ? { gpuPreferences } : {}),
        ...(idleTimeoutSec !== undefined ? { idleTimeoutSec } : {}),
        ...(parsedParams.params ? { params: parsedParams.params } : {}),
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

  if (values.json) {
    console.log(JSON.stringify({ session: body.session }, null, 2));
    return 0;
  }

  const s = body.session;
  console.log(`\nSession ready: ${s.name}`);
  console.log(`  Recipe:       ${s.recipeId}`);
  console.log(`  GPU:          ${s.gpu}`);
  if (s.activeModel) {
    console.log(`  Model:        ${s.activeModel}`);
  }
  console.log(`  Idle Timeout: ${s.idleTimeoutSec}s`);
  if (s.endpoint) {
    console.log(`  Tunnel:       ${s.endpoint}`);
  }
  for (const [label, targetUrl] of Object.entries(s.urls)) {
    console.log(`  ${label}: ${targetUrl}`);
  }
  return 0;
}
