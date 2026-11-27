import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import {
  DEFAULT_FLUX_MODEL,
  DEFAULT_SDXL_TURBO_MODEL,
  ImageFluxParamsSchema,
  imageFluxRecipe,
  resolveImageModel,
} from "../recipes/image-flux.js";
import { LlmServeParamsSchema, llmServeRecipe } from "../recipes/llm-serve.js";
import {
  REMOTE_HF_TRANSFER_EXPORT,
  REMOTE_LAST_HIT_FILE,
  REMOTE_PATH_EXPORT,
  buildRemoteWatchdogPython,
} from "../recipes/shared/remote-watchdog.js";
import { TrainScriptParamsSchema, trainScriptRecipe } from "../recipes/train-script.js";
import { TrainSftLoraParamsSchema, trainSftLoraRecipe } from "../recipes/train-sft-lora.js";
import { VoiceTtsParamsSchema, voiceTtsRecipe } from "../recipes/voice-tts.js";
import type { RecipeBuildContext } from "../src/core/recipe-api.js";
import {
  BUILTIN_RECIPES,
  RecipeRegistry,
  createDefaultRecipeRegistry,
} from "../src/core/recipes/registry.js";

function makeContext(overrides: Partial<RecipeBuildContext> = {}): RecipeBuildContext {
  return {
    sessionName: "cf-test",
    gpu: "L4",
    vramGb: 23,
    remotePort: 8090,
    idleTimeoutSec: 600,
    remoteWorkDir: "/content/work",
    remoteOutputDir: "/content/output",
    ...overrides,
  };
}

const tempDirs: string[] = [];

async function createTempDir(): Promise<string> {
  const dir = await mkdtemp(path.join(os.tmpdir(), "colab-forge-recipes-test-"));
  tempDirs.push(dir);
  return dir;
}

afterEach(async () => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir) {
      await rm(dir, { recursive: true, force: true });
    }
  }
});

describe("remote-watchdog", () => {
  it("generates watchdog python tracking REMOTE_LAST_HIT_FILE with idle + grace timeout", () => {
    const py = buildRemoteWatchdogPython(600);
    expect(REMOTE_LAST_HIT_FILE).toBe("/tmp/colab_forge_last_hit");
    expect(py).toContain("/tmp/colab_forge_last_hit");
    expect(py).toContain("WATCHDOG_IDLE_TIMEOUT_SEC = 600");
    expect(py).toContain("WATCHDOG_GRACE_SEC = 180");
    expect(py).toContain("WATCHDOG_MAX_IDLE_SEC = 780");
    expect(py).toContain("def touch_activity()");
    expect(py).toContain("def start_watchdog_thread(");
    expect(py).toContain("_wd_os._exit(0)");
  });

  it("supports custom grace seconds", () => {
    const py = buildRemoteWatchdogPython(120, 60);
    expect(py).toContain("WATCHDOG_MAX_IDLE_SEC = 180");
  });
});

describe("built-in recipes", () => {
  it("loads all 5 built-in recipes via createDefaultRecipeRegistry", async () => {
    const emptyDir = await createTempDir();
    const registry = await createDefaultRecipeRegistry({ userRecipesDir: emptyDir });

    expect(BUILTIN_RECIPES).toHaveLength(5);
    expect(
      registry
        .list()
        .map((r) => r.spec.id)
        .sort(),
    ).toEqual(["image-flux", "llm-serve", "train-script", "train-sft-lora", "voice-tts"]);

    expect(registry.findByCapability("training").map((r) => r.spec.id)).toEqual([
      "train-sft-lora",
      "train-script",
    ]);
    expect(registry.findByCapability("image").map((r) => r.spec.id)).toEqual(["image-flux"]);
    expect(registry.findByCapability("tts").map((r) => r.spec.id)).toEqual(["voice-tts"]);
    expect(registry.findByCapability("llm").map((r) => r.spec.id)).toEqual(["llm-serve"]);

    const serialized = registry.listSerialized();
    expect(serialized).toHaveLength(5);
    for (const item of serialized) {
      expect(item.remotePort).not.toBe(8080);
      expect(item.paramsJsonSchema).toBeTypeOf("object");
    }

    expect(() => registry.require("does-not-exist")).toThrow(/Unknown recipe/);
  });

  it("validates default params and generates compliant scripts for all 5 recipes", () => {
    const cases = [
      {
        recipe: trainSftLoraRecipe,
        params: TrainSftLoraParamsSchema.parse({ dataset: "trl-lib/Capybara" }),
        ctx: makeContext({ idleTimeoutSec: 0 }),
        isService: false,
      },
      {
        recipe: trainScriptRecipe,
        params: TrainScriptParamsSchema.parse({ entrypoint: "examples/tiny_train.py" }),
        ctx: makeContext({ gpu: "T4", vramGb: 15.4, idleTimeoutSec: 0 }),
        isService: false,
      },
      {
        recipe: imageFluxRecipe,
        params: ImageFluxParamsSchema.parse({}),
        ctx: makeContext({ gpu: "L4", vramGb: 23, remotePort: 8090, idleTimeoutSec: 600 }),
        isService: true,
      },
      {
        recipe: voiceTtsRecipe,
        params: VoiceTtsParamsSchema.parse({}),
        ctx: makeContext({ gpu: "T4", vramGb: 15.4, remotePort: 8090, idleTimeoutSec: 600 }),
        isService: true,
      },
      {
        recipe: llmServeRecipe,
        params: LlmServeParamsSchema.parse({}),
        ctx: makeContext({ gpu: "A100", vramGb: 40.9, remotePort: 8090, idleTimeoutSec: 600 }),
        isService: true,
      },
    ];

    for (const { recipe, params, ctx, isService } of cases) {
      const bootstrap = recipe.buildBootstrapScript(params as never, ctx);
      const run = recipe.buildRunScript(params as never, ctx);

      expect(bootstrap).toContain(REMOTE_PATH_EXPORT);
      expect(bootstrap).toContain(REMOTE_HF_TRANSFER_EXPORT);
      expect(run).toContain(REMOTE_PATH_EXPORT);
      expect(run).toContain(REMOTE_HF_TRANSFER_EXPORT);

      expect(bootstrap).not.toContain(":8080");
      expect(run).not.toContain(":8080");
      expect(run).not.toContain("--port 8080");
      expect(run).not.toContain("port=8080");

      if (isService) {
        expect(recipe.spec.remotePort).toBe(8090);
        expect(recipe.spec.healthPath).toBe("/health");
        expect(recipe.spec.defaultIdleTimeoutSec).toBe(600);
        expect(bootstrap).toContain("uv pip install --system");
        expect(run).toContain("127.0.0.1");
        expect(run).toContain("8090");
        expect(run).toContain("nohup ");
        expect(run).toContain("/tmp/colab_forge_worker.log");
        expect(run).toContain(REMOTE_LAST_HIT_FILE);
        expect(run).toContain("start_watchdog_thread");
        expect(run).toContain("WATCHDOG_MAX_IDLE_SEC = 780");
        expect(() => recipe.buildRunScript(params as never, { ...ctx, remotePort: 8080 })).toThrow(
          /8080/,
        );
      } else {
        expect(recipe.spec.defaultIdleTimeoutSec).toBe(0);
      }
    }
  });

  it("image-flux selects FLUX.1-schnell when vramGb >= 20 and sdxl-turbo on 15 GB T4", () => {
    const defaults = ImageFluxParamsSchema.parse({});

    expect(resolveImageModel(defaults, { vramGb: 23 })).toBe(DEFAULT_FLUX_MODEL);
    expect(resolveImageModel(defaults, { vramGb: 20 })).toBe(DEFAULT_FLUX_MODEL);
    expect(resolveImageModel(defaults, { vramGb: 15.4 })).toBe(DEFAULT_SDXL_TURBO_MODEL);
    expect(resolveImageModel(defaults, { vramGb: 15 })).toBe(DEFAULT_SDXL_TURBO_MODEL);

    const l4Script = imageFluxRecipe.buildRunScript(
      defaults,
      makeContext({ gpu: "L4", vramGb: 23 }),
    );
    expect(l4Script).toContain("black-forest-labs/FLUX.1-schnell");
    expect(l4Script).toContain("/v1/images/generations");

    const t4Script = imageFluxRecipe.buildRunScript(
      defaults,
      makeContext({ gpu: "T4", vramGb: 15.4 }),
    );
    expect(t4Script).toContain("stabilityai/sdxl-turbo");

    const custom = ImageFluxParamsSchema.parse({ model: "custom/diffusion-model" });
    expect(resolveImageModel(custom, { vramGb: 15 })).toBe("custom/diffusion-model");
  });

  it("voice-tts installs espeak-ng if missing and serves audio/wav", () => {
    const params = VoiceTtsParamsSchema.parse({});
    const ctx = makeContext({ gpu: "T4", vramGb: 15.4 });
    const bootstrap = voiceTtsRecipe.buildBootstrapScript(params, ctx);
    const run = voiceTtsRecipe.buildRunScript(params, ctx);

    expect(bootstrap).toContain("espeak-ng");
    expect(bootstrap).toContain("kokoro>=0.9.2");
    expect(bootstrap).toContain("soundfile");
    expect(run).toContain("/v1/audio/speech");
    expect(run).toContain("audio/wav");
  });

  it("llm-serve runs detached vllm serve with companion watchdog", () => {
    const params = LlmServeParamsSchema.parse({
      extraArgs: ["--enable-auto-tool-choice", "--tool-call-parser", "hermes"],
    });
    const ctx = makeContext({ gpu: "G4", vramGb: 96 });
    const run = llmServeRecipe.buildRunScript(params, ctx);

    expect(run).toContain("vllm serve 'Qwen/Qwen2.5-7B-Instruct'");
    expect(run).toContain("--host 127.0.0.1 --port 8090");
    expect(run).toContain("--max-model-len 8192");
    expect(run).toContain("--gpu-memory-utilization 0.9");
    expect(run).toContain("'--enable-auto-tool-choice'");
    expect(run).toContain("/tmp/colab_forge_vllm_watchdog.py");
  });

  it("train-sft-lora handles local dataset upload specs vs HF hub IDs", () => {
    const ctx = makeContext({ idleTimeoutSec: 0 });

    const hubParams = TrainSftLoraParamsSchema.parse({ dataset: "yahma/alpaca-cleaned" });
    expect(trainSftLoraRecipe.getUploadSpecs?.(hubParams, ctx)).toEqual([]);

    const localJsonl = TrainSftLoraParamsSchema.parse({ dataset: "./data/train.jsonl" });
    expect(trainSftLoraRecipe.getUploadSpecs?.(localJsonl, ctx)).toEqual([
      { localPath: "./data/train.jsonl", remotePath: "/content/work/dataset.jsonl" },
    ]);

    const absCsv = TrainSftLoraParamsSchema.parse({ dataset: "/tmp/my_data.csv" });
    expect(trainSftLoraRecipe.getUploadSpecs?.(absCsv, ctx)).toEqual([
      { localPath: "/tmp/my_data.csv", remotePath: "/content/work/dataset.jsonl" },
    ]);

    const bootstrap = trainSftLoraRecipe.buildBootstrapScript(localJsonl, ctx);
    expect(bootstrap).toContain("uv pip install --system");
    expect(bootstrap).toContain("trl");
    expect(bootstrap).toContain("bitsandbytes");
  });

  it("train-script builds upload specs, bootstrap installs, and run command", () => {
    const ctx = makeContext({ idleTimeoutSec: 0 });
    const singleFile = TrainScriptParamsSchema.parse({
      entrypoint: "examples/tiny_train.py",
      dataDir: "./my-data",
      packages: ["wandb", "einops"],
      args: ["--epochs", "3"],
      env: { MY_FLAG: "hello world" },
    });

    expect(trainScriptRecipe.getUploadSpecs?.(singleFile, ctx)).toEqual([
      { localPath: "examples/tiny_train.py", remotePath: "/content/work/tiny_train.py" },
      { localPath: "./my-data", remotePath: "/content/data" },
    ]);

    const bootstrap = trainScriptRecipe.buildBootstrapScript(singleFile, ctx);
    expect(bootstrap).toContain(
      "uv pip install --system --quiet -r '/content/work/requirements.txt'",
    );
    expect(bootstrap).toContain("uv pip install --system --quiet 'wandb' 'einops'");

    const run = trainScriptRecipe.buildRunScript(singleFile, ctx);
    expect(run).toContain("export COLAB_FORGE_OUTPUT_DIR='/content/output'");
    expect(run).toContain("export COLAB_FORGE_DATA_DIR='/content/data'");
    expect(run).toContain("export MY_FLAG='hello world'");
    expect(run).toContain("python3 -u 'tiny_train.py' '--epochs' '3'");

    const projectParams = TrainScriptParamsSchema.parse({
      projectDir: "/work/my-proj",
      entrypoint: "/work/my-proj/scripts/run.py",
    });
    expect(trainScriptRecipe.getUploadSpecs?.(projectParams, ctx)).toEqual([
      { localPath: "/work/my-proj", remotePath: "/content/work" },
    ]);
    expect(trainScriptRecipe.buildRunScript(projectParams, ctx)).toContain(
      "python3 -u 'scripts/run.py'",
    );
  });
});

describe("parseProgressLine", () => {
  it("parses valid structured JSONL lines from train-sft-lora", () => {
    const line =
      '{"event":"step","step":10,"max_steps":50,"loss":1.42,"lr":0.00018,"epoch":0.25,"gpu_mem_gb":11.3}';
    expect(trainSftLoraRecipe.parseProgressLine?.(line)).toEqual({
      step: 10,
      maxSteps: 50,
      loss: 1.42,
      lr: 0.00018,
      epoch: 0.25,
      gpuMemGb: 11.3,
    });
  });

  it("ignores non-JSON noise, partial JSON, and non-step events on train-sft-lora", () => {
    expect(trainSftLoraRecipe.parseProgressLine?.("")).toBeNull();
    expect(trainSftLoraRecipe.parseProgressLine?.("Loading weights: 100%|####|")).toBeNull();
    expect(trainSftLoraRecipe.parseProgressLine?.('{"event":"step","step":10,')).toBeNull();
    expect(trainSftLoraRecipe.parseProgressLine?.('{"event":"init","cuda":true}')).toBeNull();
    expect(trainSftLoraRecipe.parseProgressLine?.("[1, 2, 3]")).toBeNull();
  });

  it("parses JSON lines with step or loss on train-script and rejects noise", () => {
    expect(
      trainScriptRecipe.parseProgressLine?.(
        '{"event":"step","step":3,"max_steps":10,"loss":0.55,"gpu_mem_gb":0.12}',
      ),
    ).toEqual({
      step: 3,
      maxSteps: 10,
      loss: 0.55,
      gpuMemGb: 0.12,
    });

    expect(trainScriptRecipe.parseProgressLine?.('{"loss": 0.42}')).toEqual({ loss: 0.42 });
    expect(trainScriptRecipe.parseProgressLine?.("Epoch 1/10 - loss: 0.42")).toBeNull();
    expect(trainScriptRecipe.parseProgressLine?.('{"step": 1')).toBeNull();
    expect(trainScriptRecipe.parseProgressLine?.('{"status": "ok"}')).toBeNull();
  });
});

describe("custom user YAML recipes", () => {
  it("loads valid *.yaml and *.yml recipes from userRecipesDir", async () => {
    const dir = await createTempDir();

    await writeFile(
      path.join(dir, "whisper-stt.yaml"),
      [
        "id: whisper-stt",
        "name: Whisper STT Service",
        "description: Custom speech-to-text service",
        "kind: service",
        "capability: stt",
        "gpuPreferences:",
        "  - T4",
        "  - L4",
        "minVramGb: 8",
        "packages:",
        "  - faster-whisper",
        "remotePort: 8095",
        "params:",
        "  model:",
        "    type: string",
        "    default: large-v3-turbo",
        "runScript: |",
        "  nohup python3 -m my_whisper --host 127.0.0.1 --port {{remotePort}} --model {{params.model}} > /tmp/colab_forge_worker.log 2>&1 &",
      ].join("\n"),
      "utf8",
    );

    await writeFile(
      path.join(dir, "eval-job.yml"),
      [
        "id: eval-job",
        "name: Benchmark Eval",
        "kind: job",
        "capability: custom",
        "gpuPreferences: [L4]",
        "runScript: python3 eval.py --out {{remoteOutputDir}}",
      ].join("\n"),
      "utf8",
    );

    // Non-YAML files should be ignored
    await writeFile(path.join(dir, "README.txt"), "ignore me", "utf8");

    const registry = await createDefaultRecipeRegistry({ userRecipesDir: dir });
    expect(registry.list().length).toBe(7);

    const whisper = registry.require("whisper-stt");
    expect(whisper.spec.capability).toBe("stt");
    expect(whisper.spec.remotePort).toBe(8095);
    expect(whisper.spec.defaultIdleTimeoutSec).toBe(600);

    const parsedParams = whisper.spec.paramsSchema.parse({}) as Record<string, unknown>;
    expect(parsedParams).toEqual({ model: "large-v3-turbo" });

    const ctx = makeContext({ remotePort: 8095 });
    const bootstrap = whisper.buildBootstrapScript(parsedParams, ctx);
    expect(bootstrap).toContain(REMOTE_PATH_EXPORT);
    expect(bootstrap).toContain("uv pip install --system --quiet 'faster-whisper'");

    const run = whisper.buildRunScript(parsedParams, ctx);
    expect(run).toContain("--port 8095 --model large-v3-turbo");

    const evalJob = registry.require("eval-job");
    expect(evalJob.spec.defaultIdleTimeoutSec).toBe(0);
    expect(evalJob.parseProgressLine?.('{"step": 1, "loss": 0.2}')).toEqual({
      step: 1,
      loss: 0.2,
    });
  });

  it("rejects custom YAML recipes attempting to bind reserved port 8080", async () => {
    const dir = await createTempDir();
    await writeFile(
      path.join(dir, "bad-port.yaml"),
      [
        "id: bad-port",
        "name: Bad Port",
        "kind: service",
        "remotePort: 8080",
        "runScript: echo hi",
      ].join("\n"),
      "utf8",
    );

    const registry = new RecipeRegistry({ userRecipesDir: dir });
    await expect(registry.load()).rejects.toThrow(/8080/);
  });

  it("handles non-existent userRecipesDir gracefully", async () => {
    const registry = await createDefaultRecipeRegistry({
      userRecipesDir: path.join(os.tmpdir(), "colab-forge-nonexistent-dir-999999"),
    });
    expect(registry.list()).toHaveLength(5);
  });
});

describe("examples/tiny_train.py", () => {
  it("exists and emits structured step JSON to COLAB_FORGE_OUTPUT_DIR", async () => {
    const scriptPath = path.resolve(process.cwd(), "examples/tiny_train.py");
    const content = await readFile(scriptPath, "utf8");
    expect(content).toContain("COLAB_FORGE_OUTPUT_DIR");
    expect(content).toContain('"event": "step"');
    expect(content).toContain("model.pt");
    expect(content).toContain("metrics.json");
    expect(content).toContain("flush=True");
  });
});
