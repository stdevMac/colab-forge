import { parseArgs } from "node:util";
import { CostGuard } from "../core/cost-guard.js";
import { type JobEvent, Orchestrator } from "../core/orchestrator.js";
import { createDefaultRecipeRegistry } from "../core/recipes/registry.js";
import { StateStore } from "../core/state-store.js";
import {
  DEFAULT_DAEMON_HOST,
  DEFAULT_DAEMON_PORT,
  GPU_TIERS,
  type GpuTier,
  type JobRecord,
} from "../core/types.js";
import { ColabCliProvider } from "../providers/colab-cli.js";

const TRAIN_HELP = `Usage:
  colab-forge train lora --model <id> --dataset <pathOrId> [options]
  colab-forge train script <entrypoint> [options] [-- ...scriptArgs]

LoRA Options:
  --model <id>         Hugging Face model ID (default: Qwen/Qwen2.5-3B-Instruct)
  --dataset <pathOrId> Local .jsonl/.json/.csv path or Hugging Face dataset ID (required)
  --gpu <list>         Comma-separated GPU fallback chain (e.g. L4,A100)
  --steps <n>          Max training steps (default: 50)
  --lora-r <n>         LoRA rank (default: 16)
  --lr <float>         Learning rate (default: 2e-4)
  --batch-size <n>     Per-device batch size (default: 2)
  --keep-alive         Keep the Colab VM running after download (default: auto-stop)
  --port <port>        Local daemon port to submit to if running (default: ${DEFAULT_DAEMON_PORT})
  --standalone         Bypass running daemon and orchestrate directly

Script Options:
  --project <dir>      Local project directory to upload to /content/work
  --data <dir>         Local dataset directory to upload to /content/data
  --gpu <list>         Comma-separated GPU fallback chain (default: T4,L4,A100)
  --keep-alive         Keep the Colab VM running after download (default: auto-stop)
  --port <port>        Local daemon port to submit to if running (default: ${DEFAULT_DAEMON_PORT})
  --standalone         Bypass running daemon and orchestrate directly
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

function parsePort(raw: string | undefined): { port?: number; error?: string } {
  if (raw === undefined) {
    return { port: DEFAULT_DAEMON_PORT };
  }
  const trimmed = raw.trim();
  const parsed = Number.parseInt(trimmed, 10);
  if (!/^\d+$/.test(trimmed) || !Number.isInteger(parsed) || parsed < 1 || parsed > 65535) {
    return { error: `Invalid --port value: "${raw}" (expected integer 1..65535)` };
  }
  return { port: parsed };
}

function parsePositiveInt(flag: string, raw: string): { value?: number; error?: string } {
  const trimmed = raw.trim();
  const parsed = Number.parseInt(trimmed, 10);
  if (!/^\d+$/.test(trimmed) || !Number.isInteger(parsed) || parsed <= 0) {
    return { error: `Invalid ${flag} value: "${raw}" (expected positive integer)` };
  }
  return { value: parsed };
}

function parsePositiveFloat(flag: string, raw: string): { value?: number; error?: string } {
  const parsed = Number(raw.trim());
  if (!Number.isFinite(parsed) || parsed <= 0) {
    return { error: `Invalid ${flag} value: "${raw}" (expected positive number)` };
  }
  return { value: parsed };
}

function formatEvent(event: JobEvent): void {
  const payload =
    event.data && typeof event.data === "object" ? (event.data as Record<string, unknown>) : null;

  if (event.type === "state") {
    const state = typeof payload?.state === "string" ? payload.state : String(event.data ?? "");
    const gpu = typeof payload?.gpu === "string" ? ` (${payload.gpu})` : "";
    console.log(`[state] ${state}${gpu}`);
    return;
  }

  if (event.type === "log") {
    const stream = typeof payload?.stream === "string" ? payload.stream : "stdout";
    const line = typeof payload?.line === "string" ? payload.line : String(event.data ?? "");
    if (stream === "stderr") {
      console.error(`[stderr] ${line}`);
    } else if (stream === "system") {
      console.log(`[system] ${line}`);
    } else {
      console.log(line);
    }
    return;
  }

  if (event.type === "metric" && payload) {
    const step = payload.step ?? "?";
    const maxSteps = payload.maxSteps ? `/${payload.maxSteps}` : "";
    const loss = typeof payload.loss === "number" ? ` loss=${payload.loss.toFixed(4)}` : "";
    const mem =
      typeof payload.gpuMemGb === "number" ? ` vram=${payload.gpuMemGb.toFixed(1)}GB` : "";
    console.log(`[metric] step ${step}${maxSteps}${loss}${mem}`);
    return;
  }

  if (event.type === "error") {
    const msg =
      typeof payload?.message === "string"
        ? payload.message
        : typeof payload?.error === "string"
          ? payload.error
          : payload !== null
            ? JSON.stringify(payload)
            : String(event.data ?? "error");
    console.error(`[error] ${msg}`);
  }
}

function printFinalJobSummary(finished: JobRecord, keepAlive: boolean): number {
  if (finished.state === "completed") {
    const finalLoss =
      finished.latestMetrics?.loss !== undefined
        ? ` | final loss=${finished.latestMetrics.loss.toFixed(4)}`
        : "";
    console.log(`\nJob ${finished.jobId} completed${finalLoss}`);
    console.log(`Local artifacts: ${finished.artifactsDir}/output/`);
    if (!keepAlive) {
      console.log("Colab VM stopped cleanly.");
    }
    return 0;
  }

  console.error(
    `\nJob ${finished.jobId} ended with state "${finished.state}"${finished.error ? `: ${finished.error}` : ""}`,
  );
  return 1;
}

async function isDaemonReachable(baseUrl: string): Promise<boolean> {
  try {
    const res = await fetch(`${baseUrl}/api/health`, {
      signal: AbortSignal.timeout(1500),
    });
    return res.ok;
  } catch {
    return false;
  }
}

async function runDaemonJob(
  baseUrl: string,
  recipeId: string,
  params: Record<string, unknown>,
  gpuPreferences: GpuTier[] | undefined,
  keepAlive: boolean,
): Promise<number> {
  const submitRes = await fetch(`${baseUrl}/api/jobs`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      recipeId,
      params,
      ...(gpuPreferences ? { gpuPreferences } : {}),
      keepAlive,
    }),
  });

  if (!submitRes.ok) {
    let errMessage = `HTTP ${submitRes.status}`;
    try {
      const parsed = (await submitRes.json()) as { error?: string };
      if (typeof parsed.error === "string") errMessage = parsed.error;
    } catch {
      // ignore non-JSON error body
    }
    console.error(`Failed to submit job to daemon (${baseUrl}): ${errMessage}`);
    return 1;
  }

  const { job } = (await submitRes.json()) as { job: JobRecord };
  console.log(`Launched job ${job.jobId} (${recipeId}) via daemon (${baseUrl})`);
  console.log(`Artifacts directory: ${job.artifactsDir}\n`);

  const streamAbort = new AbortController();
  let cancelling = false;
  let sigintCount = 0;

  const cancelViaDaemon = async (signal: string) => {
    if (cancelling) return;
    cancelling = true;
    console.error(`\nReceived ${signal}, cancelling job ${job.jobId} and stopping Colab VM...`);
    try {
      await fetch(`${baseUrl}/api/jobs/${encodeURIComponent(job.jobId)}/cancel`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: AbortSignal.timeout(15_000),
      });
    } catch {
      // Best-effort cancellation
    }
  };

  const onSigint = () => {
    sigintCount += 1;
    if (sigintCount >= 2) {
      console.error("\nForce exiting (second SIGINT).");
      process.exit(130);
    }
    void cancelViaDaemon("SIGINT");
  };
  const onSigterm = () => {
    void cancelViaDaemon("SIGTERM");
  };

  process.on("SIGINT", onSigint);
  process.on("SIGTERM", onSigterm);

  let finished: JobRecord | null = null;
  try {
    const sseRes = await fetch(`${baseUrl}/api/jobs/${encodeURIComponent(job.jobId)}/logs`, {
      headers: { Accept: "text/event-stream" },
      signal: streamAbort.signal,
    });
    if (!sseRes.ok || !sseRes.body) {
      console.error(`Failed to stream job logs (HTTP ${sseRes.status}).`);
      return 1;
    }

    const reader = sseRes.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        let sepIndex = buffer.indexOf("\n\n");
        while (sepIndex !== -1) {
          const chunk = buffer.slice(0, sepIndex);
          buffer = buffer.slice(sepIndex + 2);
          for (const rawLine of chunk.split(/\r?\n/)) {
            const line = rawLine.trim();
            if (!line.startsWith("data:")) continue;
            const jsonText = line.slice("data:".length).trim();
            if (!jsonText) continue;
            try {
              const event = JSON.parse(jsonText) as JobEvent;
              formatEvent(event);
              if (event.type === "done" || event.type === "error") {
                const payload =
                  event.data && typeof event.data === "object"
                    ? (event.data as Record<string, unknown>)
                    : null;
                if (payload?.job && typeof payload.job === "object") {
                  finished = payload.job as JobRecord;
                }
              }
            } catch {
              // Ignore malformed SSE event chunks
            }
          }
          sepIndex = buffer.indexOf("\n\n");
        }
      }
    } finally {
      reader.releaseLock();
    }

    if (!finished) {
      try {
        const detailRes = await fetch(`${baseUrl}/api/jobs/${encodeURIComponent(job.jobId)}`, {
          signal: AbortSignal.timeout(5000),
        });
        if (detailRes.ok) {
          const detail = (await detailRes.json()) as { job: JobRecord };
          finished = detail.job;
        }
      } catch {
        // Fallback below
      }
    }

    if (finished) {
      return printFinalJobSummary(finished, keepAlive);
    }

    console.error(`\nJob ${job.jobId} stream ended before final status was received.`);
    return 1;
  } finally {
    streamAbort.abort();
    process.off("SIGINT", onSigint);
    process.off("SIGTERM", onSigterm);
  }
}

async function runStandaloneJob(
  recipeId: string,
  params: Record<string, unknown>,
  gpuPreferences: GpuTier[] | undefined,
  keepAlive: boolean,
): Promise<number> {
  const provider = new ColabCliProvider();
  const registry = await createDefaultRecipeRegistry();
  const stateStore = new StateStore();
  await stateStore.init();
  const costGuard = new CostGuard(provider, stateStore.getPolicy());
  const orchestrator = new Orchestrator({
    provider,
    registry,
    costGuard,
    stateStore,
  });

  const job = await orchestrator.submitJob(recipeId, params, {
    gpuPreferences,
    keepAlive,
  });

  console.log(`Launched job ${job.jobId} (${recipeId})`);
  console.log(`Artifacts directory: ${job.artifactsDir}\n`);

  const unsubscribe = orchestrator.subscribeJobEvents(job.jobId, formatEvent);

  let cancelling = false;
  let sigintCount = 0;
  const onSignal = async (signal: string) => {
    if (cancelling) return;
    cancelling = true;
    console.error(`\nReceived ${signal}, cancelling job ${job.jobId} and stopping Colab VM...`);
    try {
      await orchestrator.cancelJob(job.jobId);
    } catch {
      // Best-effort cancellation
    }
  };

  const onSigint = () => {
    sigintCount += 1;
    if (sigintCount >= 2) {
      console.error("\nForce exiting (second SIGINT).");
      process.exit(130);
    }
    void onSignal("SIGINT");
  };
  const onSigterm = () => {
    void onSignal("SIGTERM");
  };

  process.on("SIGINT", onSigint);
  process.on("SIGTERM", onSigterm);

  try {
    const finished = await orchestrator.waitForJob(job.jobId);
    unsubscribe();
    return printFinalJobSummary(finished, keepAlive);
  } finally {
    unsubscribe();
    process.off("SIGINT", onSigint);
    process.off("SIGTERM", onSigterm);
    if (!keepAlive) {
      await orchestrator.shutdown();
    } else {
      orchestrator.stopWatchdog();
    }
  }
}

async function dispatchTrainJob(opts: {
  recipeId: string;
  params: Record<string, unknown>;
  gpuPreferences: GpuTier[] | undefined;
  keepAlive: boolean;
  port: number;
  standalone: boolean;
}): Promise<number> {
  if (!opts.standalone) {
    const baseUrl = `http://${DEFAULT_DAEMON_HOST}:${opts.port}`;
    if (await isDaemonReachable(baseUrl)) {
      return runDaemonJob(baseUrl, opts.recipeId, opts.params, opts.gpuPreferences, opts.keepAlive);
    }
  }
  return runStandaloneJob(opts.recipeId, opts.params, opts.gpuPreferences, opts.keepAlive);
}

export async function runTrainCommand(argv: string[]): Promise<number> {
  const [mode, ...rest] = argv;
  if (!mode || mode === "-h" || mode === "--help") {
    console.log(TRAIN_HELP);
    return 0;
  }

  if (mode === "lora") {
    const { values } = parseArgs({
      args: rest,
      options: {
        model: { type: "string", default: "Qwen/Qwen2.5-3B-Instruct" },
        dataset: { type: "string" },
        gpu: { type: "string" },
        steps: { type: "string", default: "50" },
        "lora-r": { type: "string", default: "16" },
        lr: { type: "string", default: "2e-4" },
        "batch-size": { type: "string", default: "2" },
        "keep-alive": { type: "boolean", default: false },
        port: { type: "string" },
        standalone: { type: "boolean", default: false },
        help: { type: "boolean", short: "h", default: false },
      },
      strict: true,
      allowPositionals: false,
    });

    if (values.help) {
      console.log(TRAIN_HELP);
      return 0;
    }
    if (!values.dataset) {
      console.error("Missing required --dataset <pathOrId>\n");
      console.error(TRAIN_HELP);
      return 2;
    }

    const parsedPort = parsePort(values.port);
    if (parsedPort.error || parsedPort.port === undefined) {
      console.error(parsedPort.error);
      return 2;
    }
    const parsedSteps = parsePositiveInt("--steps", values.steps);
    if (parsedSteps.error) {
      console.error(parsedSteps.error);
      return 2;
    }
    const parsedLoraR = parsePositiveInt("--lora-r", values["lora-r"]);
    if (parsedLoraR.error) {
      console.error(parsedLoraR.error);
      return 2;
    }
    const parsedLr = parsePositiveFloat("--lr", values.lr);
    if (parsedLr.error) {
      console.error(parsedLr.error);
      return 2;
    }
    const parsedBatch = parsePositiveInt("--batch-size", values["batch-size"]);
    if (parsedBatch.error) {
      console.error(parsedBatch.error);
      return 2;
    }

    const gpuPreferences = parseGpuList(values.gpu);
    const params: Record<string, unknown> = {
      model: values.model,
      dataset: values.dataset,
      maxSteps: parsedSteps.value,
      loraR: parsedLoraR.value,
      learningRate: parsedLr.value,
      batchSize: parsedBatch.value,
    };

    return dispatchTrainJob({
      recipeId: "train-sft-lora",
      params,
      gpuPreferences,
      keepAlive: values["keep-alive"],
      port: parsedPort.port,
      standalone: values.standalone,
    });
  }

  if (mode === "script") {
    const dashIndex = rest.indexOf("--");
    const cliArgs = dashIndex >= 0 ? rest.slice(0, dashIndex) : rest;
    const scriptArgs = dashIndex >= 0 ? rest.slice(dashIndex + 1) : [];

    const { values, positionals } = parseArgs({
      args: cliArgs,
      options: {
        project: { type: "string" },
        data: { type: "string" },
        gpu: { type: "string" },
        "keep-alive": { type: "boolean", default: false },
        port: { type: "string" },
        standalone: { type: "boolean", default: false },
        help: { type: "boolean", short: "h", default: false },
      },
      strict: true,
      allowPositionals: true,
    });

    if (values.help) {
      console.log(TRAIN_HELP);
      return 0;
    }

    const entrypoint = positionals[0];
    if (!entrypoint) {
      console.error("Missing required <entrypoint> Python script path\n");
      console.error(TRAIN_HELP);
      return 2;
    }

    const parsedPort = parsePort(values.port);
    if (parsedPort.error || parsedPort.port === undefined) {
      console.error(parsedPort.error);
      return 2;
    }

    const gpuPreferences = parseGpuList(values.gpu);
    const params: Record<string, unknown> = {
      entrypoint,
      args: scriptArgs,
      ...(values.project ? { projectDir: values.project } : {}),
      ...(values.data ? { dataDir: values.data } : {}),
    };

    return dispatchTrainJob({
      recipeId: "train-script",
      params,
      gpuPreferences,
      keepAlive: values["keep-alive"],
      port: parsedPort.port,
      standalone: values.standalone,
    });
  }

  console.error(`Unknown train subcommand: "${mode}" (expected "lora" or "script")\n`);
  console.error(TRAIN_HELP);
  return 2;
}
