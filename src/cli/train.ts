import { parseArgs } from "node:util";
import { CostGuard } from "../core/cost-guard.js";
import { type JobEvent, Orchestrator } from "../core/orchestrator.js";
import { createDefaultRecipeRegistry } from "../core/recipes/registry.js";
import { StateStore } from "../core/state-store.js";
import { GPU_TIERS, type GpuTier } from "../core/types.js";
import { ColabCliProvider } from "../providers/colab-cli.js";

const TRAIN_HELP = `Usage:
  colab-forge train lora --model <id> --dataset <pathOrId> [options]
  colab-forge train script <entrypoint> [options] [-- ...scriptArgs]

LoRA Options:
  --model <id>         Hugging Face model ID (default: Qwen/Qwen2.5-3B-Instruct)
  --dataset <pathOrId> Local .jsonl path or Hugging Face dataset ID (required)
  --gpu <list>         Comma-separated GPU fallback chain (e.g. L4,A100)
  --steps <n>          Max training steps (default: 50)
  --lora-r <n>         LoRA rank (default: 16)
  --lr <float>         Learning rate (default: 2e-4)
  --batch-size <n>     Per-device batch size (default: 2)
  --keep-alive         Keep the Colab VM running after download (default: auto-stop)

Script Options:
  --project <dir>      Local project directory to upload to /content/work
  --data <dir>         Local dataset directory to upload to /content/data
  --gpu <list>         Comma-separated GPU fallback chain (default: T4,L4,A100)
  --keep-alive         Keep the Colab VM running after download (default: auto-stop)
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
    const msg = typeof payload?.error === "string" ? payload.error : String(event.data ?? "error");
    console.error(`[error] ${msg}`);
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

  process.once("SIGINT", () => {
    void onSignal("SIGINT");
  });
  process.once("SIGTERM", () => {
    void onSignal("SIGTERM");
  });

  try {
    const finished = await orchestrator.waitForJob(job.jobId);
    unsubscribe();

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
  } finally {
    unsubscribe();
    if (!keepAlive) {
      await orchestrator.shutdown();
    } else {
      orchestrator.stopWatchdog();
    }
  }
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

    const gpuPreferences = parseGpuList(values.gpu);
    const params: Record<string, unknown> = {
      model: values.model,
      dataset: values.dataset,
      maxSteps: Number.parseInt(values.steps, 10),
      loraR: Number.parseInt(values["lora-r"], 10),
      learningRate: Number.parseFloat(values.lr),
      batchSize: Number.parseInt(values["batch-size"], 10),
    };

    return runStandaloneJob("train-sft-lora", params, gpuPreferences, values["keep-alive"]);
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

    const gpuPreferences = parseGpuList(values.gpu);
    const params: Record<string, unknown> = {
      entrypoint,
      args: scriptArgs,
      ...(values.project ? { projectDir: values.project } : {}),
      ...(values.data ? { dataDir: values.data } : {}),
    };

    return runStandaloneJob("train-script", params, gpuPreferences, values["keep-alive"]);
  }

  console.error(`Unknown train subcommand: "${mode}" (expected "lora" or "script")\n`);
  console.error(TRAIN_HELP);
  return 2;
}
