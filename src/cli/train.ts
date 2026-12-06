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
import { getDaemonAuthHeaders } from "./auth.js";

const TRAIN_HELP = `Usage:
  colab-forge train lora --model <id> --dataset <pathOrId> [options]
  colab-forge train script <entrypoint> [options] [-- ...scriptArgs]

LoRA Options:
  --model <id>             Hugging Face model ID (default: Qwen/Qwen2.5-3B-Instruct)
  --dataset <pathOrId>     Local .jsonl/.json/.csv path or Hugging Face dataset ID (required)
  --text-field <name>      Custom text column name in dataset
  --gpu <list>             Comma-separated GPU fallback chain (e.g. L4,A100)
  --high-mem               Request High-RAM runtime shape (e.g. A100 80 GB VRAM / 167 GB RAM)
  --steps <n>              Max training steps (default: 50)
  --epochs <float>         Number of training epochs (overrides steps when set)
  --lora-r <n>             LoRA rank (default: 16)
  --lora-alpha <n>         LoRA alpha scaling factor (default: 32)
  --lr <float>             Learning rate (default: 2e-4)
  --batch-size <n>         Per-device batch size (default: 2)
  --grad-accum <n>         Gradient accumulation steps (default: 4)
  --max-seq-len <n>        Maximum sequence length (default: 1024)
  --no-4bit                Disable 4-bit QLoRA quantization
  --push-to-hub <repo|true> Push adapter to Hugging Face Hub repo ID (or "true")
  --hub-model-id <repo>    Target Hugging Face Hub model repo ID
  --resume <path|true>     Resume from checkpoint ("true" or checkpoint path)
  --save-checkpoints       Save intermediate checkpoints during training
  --trust-remote-code      Allow executing remote HF model code (requires daemon opt-in)
  --keep-alive             Keep the Colab VM running after download (default: auto-stop)
  --no-wait                Fail fast on 503 instead of retrying busy GPUs
  --max-wait <sec>         Maximum seconds to retry busy/503 GPUs (default: 300)
  --port <port>            Local daemon port to submit to if running (default: ${DEFAULT_DAEMON_PORT})
  --standalone             Bypass running daemon and orchestrate directly
  --json                   Output final job record as JSON

Script Options:
  --project <dir>          Local project directory to upload to /content/colab-forge/jobs/<jobId>
  --data <dir>             Local dataset file or directory to upload to /content/data
  --requirements <path>    Local requirements.txt file to install via uv
  --packages <pkg>         Extra Python package to install (repeatable or comma-separated)
  --env <KEY=VALUE>        Environment variable to inject into remote script (repeatable)
  --gpu <list>             Comma-separated GPU fallback chain (default: T4,L4,A100)
  --high-mem               Request High-RAM runtime shape (e.g. A100 80 GB VRAM / 167 GB RAM)
  --keep-alive             Keep the Colab VM running after download (default: auto-stop)
  --no-wait                Fail fast on 503 instead of retrying busy GPUs
  --max-wait <sec>         Maximum seconds to retry busy/503 GPUs (default: 300)
  --port <port>            Local daemon port to submit to if running (default: ${DEFAULT_DAEMON_PORT})
  --standalone             Bypass running daemon and orchestrate directly
  --json                   Output final job record as JSON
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

function parseBoolOrString(raw: string): boolean | string {
  const lower = raw.trim().toLowerCase();
  if (lower === "true") return true;
  if (lower === "false") return false;
  return raw.trim();
}

function parseEnvEntries(entries: string[] | undefined): {
  env?: Record<string, string>;
  error?: string;
} {
  if (!entries || entries.length === 0) return {};
  const env: Record<string, string> = {};
  for (const raw of entries) {
    const eqIndex = raw.indexOf("=");
    if (eqIndex <= 0) {
      return { error: `Invalid --env value "${raw}" (expected KEY=VALUE)` };
    }
    const key = raw.slice(0, eqIndex).trim();
    const val = raw.slice(eqIndex + 1);
    if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(key)) {
      return {
        error: `Invalid --env key "${key}" (must match /^[A-Za-z_][A-Za-z0-9_]*$/)`,
      };
    }
    env[key] = val;
  }
  return { env };
}

function parsePackagesList(rawList: string[] | undefined): string[] | undefined {
  if (!rawList || rawList.length === 0) return undefined;
  const pkgs: string[] = [];
  for (const item of rawList) {
    for (const part of item.split(",")) {
      const trimmed = part.trim();
      if (trimmed) pkgs.push(trimmed);
    }
  }
  return pkgs.length > 0 ? pkgs : undefined;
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

function printFinalJobSummary(
  finished: JobRecord,
  keepAlive: boolean,
  jsonOutput: boolean,
): number {
  if (jsonOutput) {
    console.log(JSON.stringify({ job: finished }, null, 2));
    return finished.state === "completed" ? 0 : 1;
  }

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
  jsonOutput: boolean,
  waitOnBusy: boolean,
  maxWaitMs: number | undefined,
  highMem: boolean,
): Promise<number> {
  const authHeaders = getDaemonAuthHeaders();
  const submitRes = await fetch(`${baseUrl}/api/jobs`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders },
    body: JSON.stringify({
      recipeId,
      params,
      ...(gpuPreferences ? { gpuPreferences } : {}),
      ...(highMem ? { highMem: true } : {}),
      keepAlive,
      waitOnBusy,
      ...(maxWaitMs !== undefined ? { maxWaitMs } : {}),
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
  if (!jsonOutput) {
    console.log(`Launched job ${job.jobId} (${recipeId}) via daemon (${baseUrl})`);
    console.log(`Artifacts directory: ${job.artifactsDir}\n`);
  }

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
        headers: { "Content-Type": "application/json", ...authHeaders },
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
      headers: { Accept: "text/event-stream", ...authHeaders },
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
              if (!jsonOutput) {
                formatEvent(event);
              }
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
          headers: authHeaders,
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
      return printFinalJobSummary(finished, keepAlive, jsonOutput);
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
  jsonOutput: boolean,
  waitOnBusy: boolean,
  maxWaitMs: number | undefined,
  highMem: boolean,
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
  await orchestrator.init();

  const job = await orchestrator.submitJob(recipeId, params, {
    gpuPreferences,
    ...(highMem ? { highMem: true } : {}),
    keepAlive,
    waitOnBusy,
    ...(maxWaitMs !== undefined ? { maxWaitMs } : {}),
  });

  if (!jsonOutput) {
    console.log(`Launched job ${job.jobId} (${recipeId})`);
    console.log(`Artifacts directory: ${job.artifactsDir}\n`);
  }

  const unsubscribe = orchestrator.subscribeJobEvents(job.jobId, (ev) => {
    if (!jsonOutput) {
      formatEvent(ev);
    }
  });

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
    return printFinalJobSummary(finished, keepAlive, jsonOutput);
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
  highMem: boolean;
  keepAlive: boolean;
  waitOnBusy: boolean;
  maxWaitMs?: number;
  port: number;
  standalone: boolean;
  json: boolean;
}): Promise<number> {
  if (!opts.standalone) {
    const baseUrl = `http://${DEFAULT_DAEMON_HOST}:${opts.port}`;
    if (await isDaemonReachable(baseUrl)) {
      return runDaemonJob(
        baseUrl,
        opts.recipeId,
        opts.params,
        opts.gpuPreferences,
        opts.keepAlive,
        opts.json,
        opts.waitOnBusy,
        opts.maxWaitMs,
        opts.highMem,
      );
    }
  }
  return runStandaloneJob(
    opts.recipeId,
    opts.params,
    opts.gpuPreferences,
    opts.keepAlive,
    opts.json,
    opts.waitOnBusy,
    opts.maxWaitMs,
    opts.highMem,
  );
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
        "text-field": { type: "string" },
        gpu: { type: "string" },
        steps: { type: "string", default: "50" },
        epochs: { type: "string" },
        "lora-r": { type: "string", default: "16" },
        "lora-alpha": { type: "string" },
        lr: { type: "string", default: "2e-4" },
        "batch-size": { type: "string", default: "2" },
        "grad-accum": { type: "string" },
        "max-seq-len": { type: "string" },
        "no-4bit": { type: "boolean", default: false },
        "push-to-hub": { type: "string" },
        "hub-model-id": { type: "string" },
        resume: { type: "string" },
        "save-checkpoints": { type: "boolean", default: false },
        "trust-remote-code": { type: "boolean", default: false },
        "keep-alive": { type: "boolean", default: false },
        "high-mem": { type: "boolean", default: false },
        "no-wait": { type: "boolean", default: false },
        "max-wait": { type: "string" },
        port: { type: "string" },
        standalone: { type: "boolean", default: false },
        json: { type: "boolean", default: false },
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

    let epochs: number | undefined;
    if (values.epochs !== undefined) {
      const parsed = parsePositiveFloat("--epochs", values.epochs);
      if (parsed.error) {
        console.error(parsed.error);
        return 2;
      }
      epochs = parsed.value;
    }

    let loraAlpha: number | undefined;
    if (values["lora-alpha"] !== undefined) {
      const parsed = parsePositiveInt("--lora-alpha", values["lora-alpha"]);
      if (parsed.error) {
        console.error(parsed.error);
        return 2;
      }
      loraAlpha = parsed.value;
    }

    let gradAccum: number | undefined;
    if (values["grad-accum"] !== undefined) {
      const parsed = parsePositiveInt("--grad-accum", values["grad-accum"]);
      if (parsed.error) {
        console.error(parsed.error);
        return 2;
      }
      gradAccum = parsed.value;
    }

    let maxSeqLen: number | undefined;
    if (values["max-seq-len"] !== undefined) {
      const parsed = parsePositiveInt("--max-seq-len", values["max-seq-len"]);
      if (parsed.error) {
        console.error(parsed.error);
        return 2;
      }
      maxSeqLen = parsed.value;
    }

    const gpuPreferences = parseGpuList(values.gpu);
    const params: Record<string, unknown> = {
      model: values.model,
      dataset: values.dataset,
      maxSteps: parsedSteps.value,
      loraR: parsedLoraR.value,
      learningRate: parsedLr.value,
      batchSize: parsedBatch.value,
      ...(epochs !== undefined ? { epochs } : {}),
      ...(loraAlpha !== undefined ? { loraAlpha } : {}),
      ...(gradAccum !== undefined ? { gradAccum } : {}),
      ...(maxSeqLen !== undefined ? { maxSeqLen } : {}),
      ...(values["no-4bit"] ? { use4bit: false } : {}),
      ...(values["text-field"] ? { textField: values["text-field"] } : {}),
      ...(values["push-to-hub"] ? { pushToHub: parseBoolOrString(values["push-to-hub"]) } : {}),
      ...(values["hub-model-id"] ? { hubModelId: values["hub-model-id"] } : {}),
      ...(values.resume ? { resumeFromCheckpoint: parseBoolOrString(values.resume) } : {}),
      ...(values["save-checkpoints"] ? { saveCheckpoints: true } : {}),
      ...(values["trust-remote-code"] ? { trustRemoteCode: true } : {}),
    };

    let maxWaitMs: number | undefined;
    if (values["max-wait"] !== undefined) {
      const parsed = parsePositiveInt("--max-wait", values["max-wait"]);
      if (parsed.error || parsed.value === undefined) {
        console.error(parsed.error);
        return 2;
      }
      maxWaitMs = parsed.value * 1000;
    }

    return dispatchTrainJob({
      recipeId: "train-sft-lora",
      params,
      gpuPreferences,
      highMem: values["high-mem"],
      keepAlive: values["keep-alive"],
      waitOnBusy: !values["no-wait"],
      ...(maxWaitMs !== undefined ? { maxWaitMs } : {}),
      port: parsedPort.port,
      standalone: values.standalone,
      json: values.json,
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
        requirements: { type: "string" },
        packages: { type: "string", multiple: true },
        env: { type: "string", multiple: true },
        gpu: { type: "string" },
        "keep-alive": { type: "boolean", default: false },
        "high-mem": { type: "boolean", default: false },
        "no-wait": { type: "boolean", default: false },
        "max-wait": { type: "string" },
        port: { type: "string" },
        standalone: { type: "boolean", default: false },
        json: { type: "boolean", default: false },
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

    const parsedEnv = parseEnvEntries(values.env);
    if (parsedEnv.error) {
      console.error(parsedEnv.error);
      return 2;
    }

    const packages = parsePackagesList(values.packages);
    const gpuPreferences = parseGpuList(values.gpu);
    const params: Record<string, unknown> = {
      entrypoint,
      args: scriptArgs,
      ...(values.project ? { projectDir: values.project } : {}),
      ...(values.data ? { dataDir: values.data } : {}),
      ...(values.requirements ? { requirementsFile: values.requirements } : {}),
      ...(packages ? { packages } : {}),
      ...(parsedEnv.env ? { env: parsedEnv.env } : {}),
    };

    let maxWaitMs: number | undefined;
    if (values["max-wait"] !== undefined) {
      const parsed = parsePositiveInt("--max-wait", values["max-wait"]);
      if (parsed.error || parsed.value === undefined) {
        console.error(parsed.error);
        return 2;
      }
      maxWaitMs = parsed.value * 1000;
    }

    return dispatchTrainJob({
      recipeId: "train-script",
      params,
      gpuPreferences,
      highMem: values["high-mem"],
      keepAlive: values["keep-alive"],
      waitOnBusy: !values["no-wait"],
      ...(maxWaitMs !== undefined ? { maxWaitMs } : {}),
      port: parsedPort.port,
      standalone: values.standalone,
      json: values.json,
    });
  }

  console.error(`Unknown train subcommand: "${mode}" (expected "lora" or "script")\n`);
  console.error(TRAIN_HELP);
  return 2;
}
