import { copyFile, mkdir, mkdtemp, readFile, realpath, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  CURATED_EMBED_MODELS,
  EmbedServeParamsSchema,
  embedServeRecipe,
} from "../recipes/embed-serve.js";
import {
  CURATED_IMAGE_MODELS,
  DEFAULT_FLUX_KLEIN_MODEL,
  DEFAULT_FLUX_MODEL,
  DEFAULT_SANA_SPRINT_MODEL,
  DEFAULT_SDXL_TURBO_MODEL,
  DEFAULT_Z_IMAGE_MODEL,
  ImageFluxParamsSchema,
  imageFluxRecipe,
  resolveImageModel,
} from "../recipes/image-flux.js";
import { CURATED_LLM_MODELS, LlmServeParamsSchema, llmServeRecipe } from "../recipes/llm-serve.js";
import {
  CURATED_MUSIC_MODELS,
  MusicGenParamsSchema,
  musicGenRecipe,
} from "../recipes/music-gen.js";
import {
  REMOTE_HF_TRANSFER_EXPORT,
  REMOTE_LAST_HIT_FILE,
  REMOTE_PATH_EXPORT,
  buildRemoteWatchdogPython,
} from "../recipes/shared/remote-watchdog.js";
import { TrainScriptParamsSchema, trainScriptRecipe } from "../recipes/train-script.js";
import {
  CURATED_SFT_MODELS,
  TrainSftLoraParamsSchema,
  parseSftLoraProgressLine,
  trainSftLoraRecipe,
  validateJsonlDataset,
} from "../recipes/train-sft-lora.js";
import {
  CURATED_VIDEO_MODELS,
  VideoGenParamsSchema,
  videoGenRecipe,
} from "../recipes/video-gen.js";
import {
  CURATED_VISION_MODELS,
  VisionVlmParamsSchema,
  visionVlmRecipe,
} from "../recipes/vision-vlm.js";
import {
  CURATED_KOKORO_VOICES,
  CURATED_TTS_MODELS,
  VoiceTtsParamsSchema,
  voiceTtsRecipe,
} from "../recipes/voice-tts.js";
import {
  CURATED_STT_MODELS,
  WhisperSttParamsSchema,
  whisperSttRecipe,
} from "../recipes/whisper-stt.js";
import { CostGuard } from "../src/core/cost-guard.js";
import { Orchestrator } from "../src/core/orchestrator.js";
import { PreflightValidationError, type RecipeBuildContext } from "../src/core/recipe-api.js";
import {
  BUILTIN_RECIPES,
  RecipeRegistry,
  createDefaultRecipeRegistry,
} from "../src/core/recipes/registry.js";
import { StateStore } from "../src/core/state-store.js";
import { MockComputeProvider } from "../src/providers/mock.js";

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

  it("supports custom grace seconds and deadline extension via /tmp/colab_forge_watchdog_deadline", () => {
    const py = buildRemoteWatchdogPython(120, 60);
    expect(py).toContain("WATCHDOG_MAX_IDLE_SEC = 180");
    expect(py).toContain("/tmp/colab_forge_watchdog_deadline");
    expect(py).toContain("def extend_watchdog(");
    expect(py).toContain("extraSeconds");
    expect(py).toContain("extendUntilEpochSec");
  });
});

describe("built-in recipes", () => {
  it("loads all 10 built-in recipes via createDefaultRecipeRegistry", async () => {
    const emptyDir = await createTempDir();
    const registry = await createDefaultRecipeRegistry({ userRecipesDir: emptyDir });

    expect(BUILTIN_RECIPES).toHaveLength(10);
    expect(
      registry
        .list()
        .map((r) => r.spec.id)
        .sort(),
    ).toEqual([
      "embed-serve",
      "image-flux",
      "llm-serve",
      "music-gen",
      "train-script",
      "train-sft-lora",
      "video-gen",
      "vision-vlm",
      "voice-tts",
      "whisper-stt",
    ]);

    expect(registry.findByCapability("training").map((r) => r.spec.id)).toEqual([
      "train-sft-lora",
      "train-script",
    ]);
    expect(registry.findByCapability("image").map((r) => r.spec.id)).toEqual(["image-flux"]);
    expect(registry.findByCapability("tts").map((r) => r.spec.id)).toEqual(["voice-tts"]);
    expect(registry.findByCapability("stt").map((r) => r.spec.id)).toEqual(["whisper-stt"]);
    expect(registry.findByCapability("llm").map((r) => r.spec.id)).toEqual(["llm-serve"]);
    expect(registry.findByCapability("music").map((r) => r.spec.id)).toEqual(["music-gen"]);
    expect(registry.findByCapability("video").map((r) => r.spec.id)).toEqual(["video-gen"]);
    expect(registry.findByCapability("vision").map((r) => r.spec.id)).toEqual(["vision-vlm"]);
    expect(registry.findByCapability("embeddings").map((r) => r.spec.id)).toEqual(["embed-serve"]);

    const serialized = registry.listSerialized();
    expect(serialized).toHaveLength(10);
    for (const item of serialized) {
      expect(item.remotePort).not.toBe(8080);
      expect(item.paramsJsonSchema).toBeTypeOf("object");
    }

    expect(() => registry.require("does-not-exist")).toThrow(/Unknown recipe/);
  });

  it("validates default params and generates compliant scripts for all 10 recipes", () => {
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
        recipe: musicGenRecipe,
        params: MusicGenParamsSchema.parse({}),
        ctx: makeContext({ gpu: "T4", vramGb: 15.4, remotePort: 8094 }),
        isService: true,
      },
      {
        recipe: videoGenRecipe,
        params: VideoGenParamsSchema.parse({}),
        ctx: makeContext({ gpu: "L4", vramGb: 23, remotePort: 8095 }),
        isService: true,
      },
      {
        recipe: visionVlmRecipe,
        params: VisionVlmParamsSchema.parse({}),
        ctx: makeContext({ gpu: "L4", vramGb: 23, remotePort: 8096 }),
        isService: true,
      },
      {
        recipe: embedServeRecipe,
        params: EmbedServeParamsSchema.parse({}),
        ctx: makeContext({ gpu: "T4", vramGb: 15.4, remotePort: 8097 }),
        isService: true,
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
        recipe: whisperSttRecipe,
        params: WhisperSttParamsSchema.parse({}),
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
        expect(recipe.spec.remotePort).toBeGreaterThanOrEqual(8090);
        expect(recipe.spec.remotePort).not.toBe(8080);
        expect(recipe.spec.healthPath).toBe("/health");
        expect(recipe.spec.defaultIdleTimeoutSec).toBe(600);
        if (recipe.spec.packages.length > 0) {
          expect(bootstrap).toContain("uv pip install --system");
        }
        expect(run).toContain("127.0.0.1");
        expect(run).toContain(String(ctx.remotePort));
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

  it("whisper-stt installs deps gracefully and supports faster-whisper + transformers ASR fallback", () => {
    expect(whisperSttRecipe.spec.id).toBe("whisper-stt");
    expect(whisperSttRecipe.spec.kind).toBe("service");
    expect(whisperSttRecipe.spec.capability).toBe("stt");
    expect(whisperSttRecipe.spec.gpuPreferences).toEqual(["T4", "L4"]);
    expect(whisperSttRecipe.spec.minVramGb).toBe(4);
    expect(whisperSttRecipe.spec.remotePort).toBe(8090);
    expect(whisperSttRecipe.spec.healthPath).toBe("/health");
    expect(whisperSttRecipe.spec.defaultIdleTimeoutSec).toBe(600);

    const params = WhisperSttParamsSchema.parse({ model: "small", computeType: "float16" });
    const ctx = makeContext({ gpu: "T4", vramGb: 15.4 });
    const bootstrap = whisperSttRecipe.buildBootstrapScript(params, ctx);
    const run = whisperSttRecipe.buildRunScript(params, ctx);

    expect(bootstrap).toContain("ffmpeg");
    expect(bootstrap).toContain("python-multipart");
    expect(bootstrap).toContain("hf_transfer");
    expect(bootstrap).toContain("faster-whisper");
    expect(bootstrap).toContain("|| echo");

    expect(run).toContain("from faster_whisper import WhisperModel");
    expect(run).toContain("automatic-speech-recognition");
    expect(run).toContain("openai/whisper-small");
    expect(run).toContain('"/health"');
    expect(run).toContain('"/v1/audio/transcriptions"');
    expect(run).toContain("audio_base64");
    expect(run).toContain("await request.form()");
    expect(run).toContain('response_format == "text"');
    expect(run).toContain("touch_activity()");
    expect(run).toContain('host="127.0.0.1"');
  });

  it("image-flux selects ungated Z-Image-Turbo on >=20GB and SDXL-Turbo on T4, and uses float32 for Sana Sprint on non-bf16 GPUs", () => {
    const defaults = ImageFluxParamsSchema.parse({});

    expect(resolveImageModel(defaults, { vramGb: 23 })).toBe(DEFAULT_Z_IMAGE_MODEL);
    expect(resolveImageModel(defaults, { vramGb: 20 })).toBe(DEFAULT_Z_IMAGE_MODEL);
    expect(resolveImageModel(defaults, { vramGb: 15.4 })).toBe(DEFAULT_SDXL_TURBO_MODEL);
    expect(resolveImageModel(defaults, { vramGb: 15 })).toBe(DEFAULT_SDXL_TURBO_MODEL);

    const l4Script = imageFluxRecipe.buildRunScript(
      defaults,
      makeContext({ gpu: "L4", vramGb: 23 }),
    );
    expect(l4Script).toContain("Tongyi-MAI/Z-Image-Turbo");
    expect(l4Script).toContain("Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers");
    expect(l4Script).toContain("stabilityai/sdxl-turbo");
    expect(l4Script).toContain("torch.cuda.get_device_properties(0)");
    expect(l4Script).toContain("total_memory");
    expect(l4Script).toContain("HF_TOKEN");
    expect(l4Script).toContain("AutoPipelineForText2Image");
    expect(l4Script).toContain("num_inference_steps");
    expect(l4Script).toContain("guidance_scale");
    expect(l4Script).toContain("b64_json");
    expect(l4Script).toContain("/v1/images/generations");

    const t4Script = imageFluxRecipe.buildRunScript(
      defaults,
      makeContext({ gpu: "T4", vramGb: 15.4 }),
    );
    expect(t4Script).toContain("stabilityai/sdxl-turbo");
    expect(t4Script).toContain("vae.to(dtype=torch.float32)");
    expect(t4Script).toContain("_detect_system_ram_gb");
    expect(t4Script).toContain("requires >=20 GB RAM");

    const custom = ImageFluxParamsSchema.parse({ model: "custom/diffusion-model" });
    expect(resolveImageModel(custom, { vramGb: 15 })).toBe("custom/diffusion-model");
  });

  it("voice-tts installs espeak-ng if missing and keeps Kokoro primary with fallback handling", () => {
    const params = VoiceTtsParamsSchema.parse({});
    const ctx = makeContext({ gpu: "T4", vramGb: 15.4 });
    const bootstrap = voiceTtsRecipe.buildBootstrapScript(params, ctx);
    const run = voiceTtsRecipe.buildRunScript(params, ctx);

    expect(bootstrap).toContain("apt-get update -qq && apt-get install -y -qq espeak-ng");
    expect(bootstrap).toContain("kokoro>=0.9.2");
    expect(bootstrap).toContain("soundfile");
    expect(run).toContain("from kokoro import KPipeline");
    expect(run).toContain("espeak-ng");
    expect(run).toContain("/v1/audio/speech");
    expect(run).toContain("audio/wav");
  });

  it("llm-serve runs vLLM OpenAI API server with automatic FastAPI + transformers streaming fallback", () => {
    const params = LlmServeParamsSchema.parse({
      extraArgs: ["--enable-auto-tool-choice", "--tool-call-parser", "hermes"],
    });
    const ctx = makeContext({ gpu: "G4", vramGb: 96 });
    const bootstrap = llmServeRecipe.buildBootstrapScript(params, ctx);
    const run = llmServeRecipe.buildRunScript(params, ctx);

    expect(bootstrap).toContain("uv pip install --system --quiet 'vllm' || echo");
    expect(run).toContain('if python3 -c "import vllm"');
    expect(run).toContain("vllm.entrypoints.openai.api_server");
    expect(run).toContain("--model 'Qwen/Qwen2.5-7B-Instruct'");
    expect(run).toContain("--host 127.0.0.1 --port 8090");
    expect(run).toContain("--max-model-len 8192");
    expect(run).toContain("--gpu-memory-utilization 0.9");
    expect(run).toContain("'--enable-auto-tool-choice'");
    expect(run).toContain("/tmp/colab_forge_vllm_watchdog.py");
    expect(run).toContain("/tmp/colab_forge_llm_fallback.py");
    expect(run).toContain("TextIteratorStreamer");
    expect(run).toContain("text/event-stream");
    expect(run).toContain("data: [DONE]");
    expect(run).toContain("/v1/chat/completions");
    expect(run).toContain("/v1/models");
  });

  it("train-sft-lora handles local dataset upload specs, resumeFromCheckpoint, pushToHub, and Py3.13/CUDA13 resilience", () => {
    const ctx = makeContext({ idleTimeoutSec: 0 });

    const hubParams = TrainSftLoraParamsSchema.parse({ dataset: "yahma/alpaca-cleaned" });
    expect(trainSftLoraRecipe.getUploadSpecs?.(hubParams, ctx)).toEqual([]);

    const localJsonl = TrainSftLoraParamsSchema.parse({ dataset: "./data/train.jsonl" });
    expect(trainSftLoraRecipe.getUploadSpecs?.(localJsonl, ctx)).toEqual([
      { localPath: "./data/train.jsonl", remotePath: "/content/work/dataset.jsonl" },
    ]);

    const absCsv = TrainSftLoraParamsSchema.parse({ dataset: "/tmp/my_data.csv" });
    expect(trainSftLoraRecipe.getUploadSpecs?.(absCsv, ctx)).toEqual([
      { localPath: "/tmp/my_data.csv", remotePath: "/content/work/dataset.csv" },
    ]);
    const csvRun = trainSftLoraRecipe.buildRunScript(absCsv, ctx);
    expect(csvRun).toContain("/content/work/dataset.csv");

    const bootstrap = trainSftLoraRecipe.buildBootstrapScript(localJsonl, ctx);
    expect(bootstrap).toContain("uv pip install --system");
    expect(bootstrap).toContain("trl");
    expect(bootstrap).toContain("bitsandbytes");
    expect(bootstrap).toContain("|| echo");

    const advancedParams = TrainSftLoraParamsSchema.parse({
      dataset: "yahma/alpaca-cleaned",
      resumeFromCheckpoint: "/content/work/checkpoints/checkpoint-20",
      pushToHub: true,
      hubModelId: "demo-user/my-lora-adapter",
      hfToken: "hf_test_token",
    });
    const run = trainSftLoraRecipe.buildRunScript(advancedParams, ctx);
    expect(run).toContain("inspect.signature");
    expect(run).toContain("BitsAndBytesConfig");
    expect(run).toContain("falling back to");
    expect(run).toContain("processing_class");
    expect(run).toContain("max_seq_length");
    expect(run).toContain("eval_strategy");
    expect(run).toContain("evaluation_strategy");
    expect(run).toContain("formatting_func");
    expect(run).toContain('os.path.join(CFG["output_dir"], "adapter")');
    expect(run).toContain("metrics.json");
    expect(run).toContain("/content/work/checkpoints/checkpoint-20");
    expect(run).toContain("demo-user/my-lora-adapter");
    expect(run).toContain("resume_from_checkpoint=");
    expect(run).toContain("push_to_hub");

    const boolResume = TrainSftLoraParamsSchema.parse({
      dataset: "yahma/alpaca-cleaned",
      resumeFromCheckpoint: true,
      pushToHub: "legacy-user/legacy-repo",
    });
    const boolRun = trainSftLoraRecipe.buildRunScript(boolResume, ctx);
    const cfgMatch = boolRun.match(/CFG = json\.loads\(("(?:\\.|[^"\\])*")\)/);
    expect(cfgMatch).toBeTruthy();
    const parsedCfg = JSON.parse(JSON.parse(cfgMatch![1]!)) as Record<string, unknown>;
    expect(parsedCfg.resume_from_checkpoint).toBe(true);
    expect(parsedCfg.push_to_hub).toBe(true);
    expect(parsedCfg.hub_model_id).toBe("legacy-user/legacy-repo");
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

describe("pre-flight JSONL dataset validation", () => {
  it("accepts valid text, messages, and instruction/output JSONL files", async () => {
    const dir = await createTempDir();

    const textFile = path.join(dir, "text.jsonl");
    await writeFile(
      textFile,
      `${JSON.stringify({ text: "Hello world" })}\n\n${JSON.stringify({ text: "Second sample" })}\n`,
      "utf8",
    );
    expect(await validateJsonlDataset(textFile)).toEqual({ lineCount: 2, format: "text" });

    const messagesFile = path.join(dir, "messages.jsonl");
    await writeFile(
      messagesFile,
      `${JSON.stringify({
        messages: [
          { role: "user", content: "Hi" },
          { role: "assistant", content: "Hello!" },
        ],
      })}\n`,
      "utf8",
    );
    expect(await validateJsonlDataset(messagesFile)).toEqual({ lineCount: 1, format: "messages" });

    const instrFile = path.join(dir, "instruction.jsonl");
    await writeFile(
      instrFile,
      `${JSON.stringify({ instruction: "Translate hi", input: "", output: "Hola" })}\n`,
      "utf8",
    );
    expect(await validateJsonlDataset(instrFile)).toEqual({
      lineCount: 1,
      format: "instruction",
    });
  });

  it("validates examples/sample_sft.jsonl with 20 valid examples", async () => {
    const samplePath = path.resolve(process.cwd(), "examples/sample_sft.jsonl");
    const result = await validateJsonlDataset(samplePath);
    expect(result.lineCount).toBe(20);
    expect(result.format).toBe("messages");
  });

  it("rejects missing, empty, invalid JSON, and bad-field JSONL files with PreflightValidationError", async () => {
    const dir = await createTempDir();

    // Missing file
    const missingErr = await validateJsonlDataset(path.join(dir, "nope.jsonl")).catch((e) => e);
    expect(missingErr).toBeInstanceOf(PreflightValidationError);
    expect(missingErr.statusCode).toBe(400);
    expect(missingErr.code).toBe("PREFLIGHT_FAILED");
    expect(missingErr.message).toMatch(/not found/i);

    // Empty / blank-only file
    const emptyFile = path.join(dir, "empty.jsonl");
    await writeFile(emptyFile, "   \n\n  \n", "utf8");
    const emptyErr = await validateJsonlDataset(emptyFile).catch((e) => e);
    expect(emptyErr).toBeInstanceOf(PreflightValidationError);
    expect(emptyErr.message).toMatch(/empty/i);

    // Invalid JSON on line 2
    const badJsonFile = path.join(dir, "bad-json.jsonl");
    await writeFile(badJsonFile, '{"text":"ok"}\n{"text": broken}\n', "utf8");
    const badJsonErr = await validateJsonlDataset(badJsonFile).catch((e) => e);
    expect(badJsonErr).toBeInstanceOf(PreflightValidationError);
    expect(badJsonErr.message).toMatch(/line 2/i);

    // Non-object JSON line
    const arrayLineFile = path.join(dir, "array.jsonl");
    await writeFile(arrayLineFile, "[1, 2, 3]\n", "utf8");
    const arrayErr = await validateJsonlDataset(arrayLineFile).catch((e) => e);
    expect(arrayErr).toBeInstanceOf(PreflightValidationError);
    expect(arrayErr.message).toMatch(/line 1/i);

    // Bad fields (empty text / missing output / malformed messages)
    const badFieldsFile = path.join(dir, "bad-fields.jsonl");
    await writeFile(badFieldsFile, '{"text":"ok"}\n{"foo":"bar"}\n', "utf8");
    const badFieldsErr = await validateJsonlDataset(badFieldsFile).catch((e) => e);
    expect(badFieldsErr).toBeInstanceOf(PreflightValidationError);
    expect(badFieldsErr.message).toMatch(/line 2/i);

    const badMessagesFile = path.join(dir, "bad-messages.jsonl");
    await writeFile(badMessagesFile, '{"messages":[{"role":"user"}]}\n', "utf8");
    const badMessagesErr = await validateJsonlDataset(badMessagesFile).catch((e) => e);
    expect(badMessagesErr).toBeInstanceOf(PreflightValidationError);
    expect(badMessagesErr.message).toMatch(/line 1/i);
  });

  it("allows Hugging Face hub dataset IDs through preflight without touching disk", async () => {
    const params = TrainSftLoraParamsSchema.parse({ dataset: "trl-lib/Capybara" });
    await expect(trainSftLoraRecipe.preflight?.(params)).resolves.toBeUndefined();
  });

  it("Orchestrator.submitJob fails fast before CostGuard and burns 0 GPU provisions on invalid local dataset", async () => {
    const dir = await createTempDir();
    const badFile = path.join(dir, "malformed.jsonl");
    await writeFile(badFile, '{"text": "valid"}\nnot-json-at-all\n', "utf8");

    const provider = new MockComputeProvider({ initialBalanceCu: 500 });
    const registry = await createDefaultRecipeRegistry({
      userRecipesDir: path.join(dir, "no-user-recipes"),
    });
    const stateStore = new StateStore({ stateDir: path.join(dir, "state") });
    await stateStore.init();
    const costGuard = new CostGuard(provider, { balanceFloorCu: 5, maxSessionCu: 25 });
    const assertCanProvisionSpy = vi.spyOn(costGuard, "assertCanProvision");

    const orchestrator = new Orchestrator({
      provider,
      registry,
      costGuard,
      stateStore,
      runsDir: path.join(dir, "runs"),
      outputsDir: path.join(dir, "outputs"),
    });

    try {
      const err = await orchestrator
        .submitJob("train-sft-lora", { dataset: badFile, maxSteps: 5 })
        .catch((e) => e);

      expect(err).toBeInstanceOf(PreflightValidationError);
      expect(err.statusCode).toBe(400);
      expect(err.code).toBe("PREFLIGHT_FAILED");
      expect(err.message).toMatch(/line 2/i);

      // Must fail BEFORE CostGuard and BEFORE provisioning any GPU (0 CUs burned)
      expect(assertCanProvisionSpy).not.toHaveBeenCalled();
      expect(provider.provisionCalls).toHaveLength(0);
      expect(orchestrator.listJobs()).toHaveLength(0);
    } finally {
      await orchestrator.shutdown();
    }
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
      path.join(dir, "custom-asr.yaml"),
      [
        "id: custom-asr",
        "name: Custom ASR Service",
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
    expect(registry.list().length).toBe(12);

    const customAsr = registry.require("custom-asr");
    expect(customAsr.spec.capability).toBe("stt");
    expect(customAsr.spec.remotePort).toBe(8095);
    expect(customAsr.spec.defaultIdleTimeoutSec).toBe(600);

    const parsedParams = customAsr.spec.paramsSchema.parse({}) as Record<string, unknown>;
    expect(parsedParams).toEqual({ model: "large-v3-turbo" });

    const ctx = makeContext({ remotePort: 8095 });
    const bootstrap = customAsr.buildBootstrapScript(parsedParams, ctx);
    expect(bootstrap).toContain(REMOTE_PATH_EXPORT);
    expect(bootstrap).toContain("uv pip install --system --quiet 'faster-whisper'");

    const run = customAsr.buildRunScript(parsedParams, ctx);
    expect(run).toContain("--port 8095 --model 'large-v3-turbo'");

    const evalJob = registry.require("eval-job");
    expect(evalJob.spec.defaultIdleTimeoutSec).toBe(0);
    expect(evalJob.parseProgressLine?.('{"step": 1, "loss": 0.2}')).toEqual({
      step: 1,
      loss: 0.2,
    });
  });

  it("loads examples/custom-recipe.yaml cleanly through RecipeRegistry", async () => {
    const dir = await createTempDir();
    const exampleYaml = path.resolve(process.cwd(), "examples/custom-recipe.yaml");
    await copyFile(exampleYaml, path.join(dir, "custom-recipe.yaml"));

    const registry = await createDefaultRecipeRegistry({ userRecipesDir: dir });
    expect(registry.list()).toHaveLength(11);

    const custom = registry.require("custom-embeddings");
    expect(custom.spec.kind).toBe("service");
    expect(custom.spec.remotePort).toBe(8095);
    expect(custom.spec.healthPath).toBe("/health");

    const parsedParams = custom.spec.paramsSchema.parse({}) as Record<string, unknown>;
    expect(parsedParams).toEqual({ model: "BAAI/bge-small-en-v1.5", normalize: true });

    const ctx = makeContext({ remotePort: 8095 });
    const bootstrap = custom.buildBootstrapScript(parsedParams, ctx);
    const run = custom.buildRunScript(parsedParams, ctx);

    expect(bootstrap).toContain("sentence-transformers");
    expect(bootstrap).toContain("BAAI/bge-small-en-v1.5");
    expect(run).toContain('host="127.0.0.1", port=8095');
    expect(run).toContain("/v1/embeddings");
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
    await registry.load();
    expect(registry.get("bad-port")).toBeUndefined();
    expect(registry.getLoadWarnings().some((w) => /8080/.test(w))).toBe(true);
  });

  it("handles non-existent userRecipesDir gracefully", async () => {
    const registry = await createDefaultRecipeRegistry({
      userRecipesDir: path.join(os.tmpdir(), "colab-forge-nonexistent-dir-999999"),
    });
    expect(registry.list()).toHaveLength(10);
  });
});

describe("2026 curated model catalogs and multi-architecture loaders", () => {
  it("exposes live-Colab-verified curated models across all 9 modalities while preserving multi-architecture loaders", () => {
    expect(CURATED_LLM_MODELS.map((m) => m.id)).toEqual([
      "Qwen/Qwen2.5-7B-Instruct",
      "Qwen/Qwen3-4B",
      "Qwen/Qwen3-8B",
    ]);
    expect(CURATED_IMAGE_MODELS.map((m) => m.id)).toEqual([
      DEFAULT_Z_IMAGE_MODEL,
      DEFAULT_SANA_SPRINT_MODEL,
      DEFAULT_SDXL_TURBO_MODEL,
    ]);
    expect(CURATED_VIDEO_MODELS.map((m) => m.id)).toEqual([
      "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
      "Lightricks/LTX-Video-0.9.5",
    ]);
    expect(CURATED_VISION_MODELS.map((m) => m.id)).toEqual([
      "Qwen/Qwen2.5-VL-3B-Instruct",
      "Qwen/Qwen3-VL-4B-Instruct",
    ]);
    expect(CURATED_MUSIC_MODELS.map((m) => m.id)).toEqual([
      "facebook/musicgen-stereo-small",
      "facebook/musicgen-small",
      "cvssp/audioldm2-music",
    ]);
    expect(CURATED_EMBED_MODELS.map((m) => m.id)).toEqual([
      "BAAI/bge-small-en-v1.5",
      "Qwen/Qwen3-Embedding-0.6B",
      "Snowflake/snowflake-arctic-embed-l-v2.0",
    ]);

    const ctx = makeContext({ gpu: "L4", vramGb: 23 });
    const llmRun = llmServeRecipe.buildRunScript(
      LlmServeParamsSchema.parse({ model: "thinkingmachines/Inkling-2-Mini" }),
      ctx,
    );
    expect(llmRun).toContain("quantization_config");
    expect(llmRun).toContain("AutoModelForImageTextToText");

    const imgRun = imageFluxRecipe.buildRunScript(
      ImageFluxParamsSchema.parse({ model: DEFAULT_Z_IMAGE_MODEL }),
      ctx,
    );
    expect(imgRun).toContain("ZImagePipeline");
    expect(imgRun).toContain("Tongyi-MAI/Z-Image-Turbo");

    const wanRun = videoGenRecipe.buildRunScript(
      VideoGenParamsSchema.parse({ model: "Wan-AI/Wan2.1-T2V-1.3B-Diffusers" }),
      { ...ctx, remotePort: 8095 },
    );
    const wanBoot = videoGenRecipe.buildBootstrapScript(
      VideoGenParamsSchema.parse({ model: "Wan-AI/Wan2.1-T2V-1.3B-Diffusers" }),
      { ...ctx, remotePort: 8095 },
    );
    expect(wanBoot).toContain("ftfy");
    expect(wanRun).toContain("WanPipeline");

    const embedRun = embedServeRecipe.buildRunScript(
      EmbedServeParamsSchema.parse({ model: "Qwen/Qwen3-Embedding-0.6B" }),
      { ...ctx, remotePort: 8097 },
    );
    expect(embedRun).toContain("_last_token_pool");

    // Metadata consistency checks (#7 P2-28)
    expect(videoGenRecipe.spec.description).not.toContain("T4");
    expect(videoGenRecipe.spec.endpoints).toEqual(["/api/generate/video"]);
    expect(musicGenRecipe.spec.endpoints).toEqual(["/api/generate/music"]);
    expect(visionVlmRecipe.spec.endpoints).toEqual(["/api/generate/vision"]);
  });

  it("streams CSV preflight validation and checks textField header cleanly", async () => {
    const dir = await createTempDir();
    const csvPath = path.join(dir, "train.csv");
    await writeFile(csvPath, "prompt,body\nhello,world\n", "utf8");

    const okParams = TrainSftLoraParamsSchema.parse({ dataset: csvPath, textField: "body" });
    await expect(trainSftLoraRecipe.preflight?.(okParams)).resolves.toBeUndefined();

    const badFieldParams = TrainSftLoraParamsSchema.parse({
      dataset: csvPath,
      textField: "missing_col",
    });
    await expect(trainSftLoraRecipe.preflight?.(badFieldParams)).rejects.toThrow(/missing_col/);
  });

  it("validates llm-serve LoRA adapters, propagates realPath, emits vLLM/PEFT args, and honors companion watchdog deadline", async () => {
    const dir = await createTempDir();

    // Missing adapter_config.json fails preflight
    const emptyDir = path.join(dir, "empty-lora");
    await mkdir(emptyDir, { recursive: true });
    await expect(
      llmServeRecipe.preflight?.(LlmServeParamsSchema.parse({ loraPath: emptyDir })),
    ).rejects.toThrow(/adapter_config\.json/i);

    // Invalid loraName rejected by schema (traversal, .., leading dash flag injection)
    expect(LlmServeParamsSchema.safeParse({ loraName: "../evil" }).success).toBe(false);
    expect(LlmServeParamsSchema.safeParse({ loraName: "-flag-inject" }).success).toBe(false);
    expect(LlmServeParamsSchema.safeParse({ loraName: "--enable-lora" }).success).toBe(false);
    expect(LlmServeParamsSchema.safeParse({ loraName: "foo..bar" }).success).toBe(false);
    expect(LlmServeParamsSchema.safeParse({ loraName: "lora-v1.0_test" }).success).toBe(true);

    // Supports both direct adapter dir and job artifactsDir/output/adapter layout
    const artifactsDir = path.join(dir, "job-run");
    const adapterDir = path.join(artifactsDir, "output", "adapter");
    await mkdir(adapterDir, { recursive: true });
    await writeFile(path.join(adapterDir, "adapter_config.json"), '{"peft_type":"LORA"}\n', "utf8");

    const params = LlmServeParamsSchema.parse({
      loraPath: artifactsDir,
      loraName: "my-lora-v1",
    });
    await llmServeRecipe.preflight?.(params);

    const ctx = makeContext({ gpu: "L4", vramGb: 23 });
    const uploads = llmServeRecipe.getUploadSpecs?.(params, ctx);
    expect(uploads).toEqual([
      {
        localPath: await realpath(adapterDir),
        remotePath: "/content/colab-forge/lora/my-lora-v1",
      },
    ]);

    const run = llmServeRecipe.buildRunScript(params, ctx);
    expect(run).toContain("--enable-lora");
    expect(run).toContain("--lora-modules 'my-lora-v1=/content/colab-forge/lora/my-lora-v1'");
    expect(run).toContain("PeftModel.from_pretrained");
    expect(run).toContain("/tmp/colab_forge_watchdog_deadline");
  });

  it("train-sft-lora guards against trailing summary metrics without loss and disables noisy tqdm bars", () => {
    expect(
      parseSftLoraProgressLine(
        JSON.stringify({ event: "step", step: 5, max_steps: 5, epoch: 1.0, gpu_mem_gb: 2.6 }),
      ),
    ).toBeNull();
    expect(
      parseSftLoraProgressLine(
        JSON.stringify({
          event: "step",
          step: 5,
          max_steps: 5,
          loss: 1.844,
          lr: 0.0001,
          gpu_mem_gb: 2.6,
        }),
      ),
    ).toEqual({ step: 5, maxSteps: 5, loss: 1.844, lr: 0.0001, gpuMemGb: 2.6 });

    const run = trainSftLoraRecipe.buildRunScript(
      TrainSftLoraParamsSchema.parse({ dataset: "yahma/alpaca-cleaned" }),
      makeContext({ idleTimeoutSec: 0 }),
    );
    expect(run).toContain('if not logs or "loss" not in logs:');
    expect(run).toContain('"disable_tqdm"');
  });

  it("Wave 3 SOTA catalogs & MiaAI-Lab serving formulas across all 9 recipes", () => {
    const ctxL4 = makeContext({ gpu: "L4", vramGb: 23 });
    const ctxG4 = makeContext({ gpu: "G4", vramGb: 96 });
    const ctxT4 = makeContext({ gpu: "T4", vramGb: 15.4 });

    // 1. llm-serve: live-verified catalog, backend enum, TensorFold fast path, NF4, reasoning_effort, repetition watchdog, VRAM telemetry
    const llmIds = CURATED_LLM_MODELS.map((m) => m.id);
    expect(llmIds).toEqual(["Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B"]);
    expect(CURATED_LLM_MODELS.every((m) => m.gated === false)).toBe(true);
    const llmInkling = llmServeRecipe.buildRunScript(
      LlmServeParamsSchema.parse({ model: "thinkingmachines/Inkling-2-Mini", backend: "auto" }),
      ctxG4,
    );
    expect(llmInkling).toContain("tensorfold-native");
    expect(llmInkling).toContain("--kv-cache fp8");
    expect(llmInkling).toContain("BitsAndBytesConfig");
    expect(llmInkling).toContain('attn_implementation"] = "sdpa"');
    expect(llmInkling).toContain("reasoning_effort");
    expect(llmInkling).toContain("_detect_repetition_loop");
    expect(llmInkling).toContain('"vram_used_gb"');
    expect(llmInkling).toContain('"vram_total_gb"');

    const llmTransformersOnly = llmServeRecipe.buildRunScript(
      LlmServeParamsSchema.parse({ model: "Qwen/Qwen3-8B", backend: "transformers" }),
      ctxL4,
    );
    expect(llmTransformersOnly).not.toContain(
      "nohup python3 -m vllm.entrypoints.openai.api_server",
    );

    // 2. image-flux: live-verified catalog + _is_gated_model bug fix + FP8 casting + SOTA DiT pipelines for custom HF models
    expect(CURATED_IMAGE_MODELS.map((m) => m.id)).toEqual([
      "Tongyi-MAI/Z-Image-Turbo",
      "Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers",
      "stabilityai/sdxl-turbo",
    ]);
    const sanaMeta = CURATED_IMAGE_MODELS.find((m) => m.id === DEFAULT_SANA_SPRINT_MODEL);
    expect(sanaMeta?.recommendedGpu).toBe("L4");
    expect(sanaMeta?.minVramGb).toBe(16);
    const imgRun = imageFluxRecipe.buildRunScript(
      ImageFluxParamsSchema.parse({ model: DEFAULT_FLUX_KLEIN_MODEL }),
      ctxL4,
    );
    const gatedBlockMatch = imgRun.match(/_GATED_IMAGE_MODELS = frozenset\(\{([\s\S]*?)\}\)/);
    expect(gatedBlockMatch).toBeTruthy();
    expect(gatedBlockMatch![1]).toContain('"black-forest-labs/flux.1-schnell"');
    expect(gatedBlockMatch![1]).toContain('"black-forest-labs/flux.2-dev"');
    expect(gatedBlockMatch![1]).not.toContain("flux.2-klein");
    expect(imgRun).not.toContain('"black-forest-labs/" in lower');
    expect(imgRun).toContain("Flux2KleinPipeline");
    expect(imgRun).toContain("SanaSprintPipeline");
    expect(imgRun).toContain("QwenImage21Pipeline");
    expect(imgRun).toContain("HiDreamImagePipeline");
    expect(imgRun).toContain("enable_layerwise_casting");
    expect(imgRun).toContain("vae.enable_tiling()");

    // 3. video-gen: live-verified catalog + expanded pipelines & FP8 layerwise casting for custom HF models
    expect(CURATED_VIDEO_MODELS.map((m) => m.id)).toEqual([
      "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
      "Lightricks/LTX-Video-0.9.5",
    ]);
    const cogRun = videoGenRecipe.buildRunScript(
      VideoGenParamsSchema.parse({ model: "THUDM/CogVideoX-2b" }),
      { ...ctxL4, remotePort: 8095 },
    );
    expect(cogRun).toContain("CogVideoXPipeline");
    expect(cogRun).toContain("LTX2Pipeline");
    expect(cogRun).toContain("HunyuanVideoPipeline");
    expect(cogRun).toContain("enable_layerwise_casting");

    // 4. music-gen: live-verified catalog + true stereo MusicGen + AudioLDM2 + Stable Audio Open
    expect(CURATED_MUSIC_MODELS.map((m) => m.id)).toEqual([
      "facebook/musicgen-stereo-small",
      "facebook/musicgen-small",
      "cvssp/audioldm2-music",
    ]);
    const stableAudioParams = MusicGenParamsSchema.parse({
      model: "stabilityai/stable-audio-open-1.0",
    });
    const musicBoot = musicGenRecipe.buildBootstrapScript(stableAudioParams, {
      ...ctxL4,
      remotePort: 8094,
    });
    const musicRun = musicGenRecipe.buildRunScript(stableAudioParams, {
      ...ctxL4,
      remotePort: 8094,
    });
    expect(musicBoot).toContain("torchsde");
    expect(musicRun).toContain("AudioLDM2Pipeline");
    expect(musicRun).toContain("StableAudioPipeline");
    expect(musicRun).toContain("_normalize_audio_layout");
    expect(musicRun).toContain('"X-Channels"');

    // 5. vision-vlm: live-verified catalog + auto 4-bit NF4 bitsandbytes fallback
    expect(CURATED_VISION_MODELS.map((m) => m.id)).toEqual([
      "Qwen/Qwen2.5-VL-3B-Instruct",
      "Qwen/Qwen3-VL-4B-Instruct",
    ]);
    const visionRun = visionVlmRecipe.buildRunScript(
      VisionVlmParamsSchema.parse({ model: "Qwen/Qwen3-VL-8B-Instruct" }),
      { ...ctxT4, remotePort: 8096 },
    );
    expect(visionRun).toContain("BitsAndBytesConfig");
    expect(visionRun).toContain("nf4-4bit");

    // 6. voice-tts: live-verified Kokoro (4 verified langs / 11 voices) + Bark + custom Dia-1.6B support
    expect(CURATED_TTS_MODELS.map((m) => m.id)).toEqual(["hexgrad/Kokoro-82M", "suno/bark-small"]);
    expect(CURATED_KOKORO_VOICES).toHaveLength(11);
    expect(new Set(CURATED_KOKORO_VOICES.map((v) => v.langCode))).toEqual(
      new Set(["a", "b", "e", "j", "z"]),
    );
    const ttsRun = voiceTtsRecipe.buildRunScript(VoiceTtsParamsSchema.parse({}), ctxT4);
    expect(ttsRun).toContain("_resolve_kokoro_lang_code");
    expect(ttsRun).toContain("_kokoro_pipelines");
    expect(ttsRun).toContain("DiaForConditionalGeneration");
    expect(ttsRun).toContain("BarkModel");

    // 7. whisper-stt: live-verified catalog + custom Distil-v3.5/Parakeet-TDT/Qwen3-ASR support
    expect(WhisperSttParamsSchema.parse({}).model).toBe("large-v3-turbo");
    expect(CURATED_STT_MODELS.map((m) => m.id)).toEqual([
      "large-v3-turbo",
      "nvidia/parakeet-tdt-0.6b-v3",
      "small",
    ]);
    const sttRun = whisperSttRecipe.buildRunScript(
      WhisperSttParamsSchema.parse({ model: "nvidia/parakeet-tdt-0.6b-v3" }),
      ctxT4,
    );
    expect(sttRun).toContain("distil-whisper/distil-large-v3.5");
    expect(sttRun).toContain("_is_non_whisper_asr");

    // 8. embed-serve: live-verified catalog + CLS/last-token pooling + MRL dimensions + 32K maxLength
    expect(CURATED_EMBED_MODELS.map((m) => m.id)).toEqual([
      "BAAI/bge-small-en-v1.5",
      "Qwen/Qwen3-Embedding-0.6B",
      "Snowflake/snowflake-arctic-embed-l-v2.0",
    ]);
    const embedParams = EmbedServeParamsSchema.parse({
      model: "Snowflake/snowflake-arctic-embed-l-v2.0",
      maxLength: 32768,
      dimensions: 512,
    });
    const embedRun = embedServeRecipe.buildRunScript(embedParams, { ...ctxT4, remotePort: 8097 });
    expect(embedRun).toContain("_cls_pool");
    expect(embedRun).toContain("snowflake-arctic-embed");
    expect(embedRun).toContain("DEFAULT_DIMENSIONS = 512");
    expect(embedRun).toContain("pooled[:, : int(target_dims)]");

    // 9. train-sft-lora: live-verified CURATED_SFT_MODELS + rsLoRA + NEFTune
    expect(CURATED_SFT_MODELS.map((m) => m.id)).toEqual([
      "Qwen/Qwen2.5-3B-Instruct",
      "Qwen/Qwen3-1.7B",
      "Qwen/Qwen2.5-0.5B-Instruct",
    ]);
    expect(CURATED_SFT_MODELS.every((m) => m.gated === false)).toBe(true);
    const sftParams = TrainSftLoraParamsSchema.parse({
      dataset: "yahma/alpaca-cleaned",
      useRslora: true,
      neftuneNoiseAlpha: 5,
    });
    const sftRun = trainSftLoraRecipe.buildRunScript(sftParams, makeContext({ idleTimeoutSec: 0 }));
    expect(sftRun).toContain("use_rslora");
    expect(sftRun).toContain("neftune_noise_alpha");
    const sftCfgMatch = sftRun.match(/CFG = json\.loads\(("(?:\\.|[^"\\])*")\)/);
    expect(sftCfgMatch).toBeTruthy();
    const sftCfg = JSON.parse(JSON.parse(sftCfgMatch![1]!)) as Record<string, unknown>;
    expect(sftCfg.use_rslora).toBe(true);
    expect(sftCfg.neftune_noise_alpha).toBe(5);

    // 10. Regression checks for live Colab GPU fixes (#128 / #129):
    // - AudioLDM2 explicitly loads GPT2LMHeadModel
    expect(musicRun).toContain("GPT2LMHeadModel");
    expect(musicRun).toContain('"language_model": language_model');
    // - Kokoro lazily installs misaki[ja] + unidic-lite (uninstalling empty unidic) and misaki[zh] on demand
    expect(ttsRun).toContain("_ensure_kokoro_lang_deps");
    expect(ttsRun).toContain('"misaki[ja]"');
    expect(ttsRun).toContain('"uninstall", "--system", "unidic"');
    expect(ttsRun).toContain('"unidic-lite"');
    expect(ttsRun).toContain('"misaki[zh]"');
    // - llm-serve emits Python None (never bare JS null) when loraPath is absent
    expect(llmInkling).toContain("LORA_ADAPTER_PATH = None");
    expect(llmInkling).toContain("LORA_ADAPTER_NAME = None");
    expect(llmInkling).not.toContain("LORA_ADAPTER_PATH = null");
    expect(llmInkling).not.toContain("LORA_ADAPTER_NAME = null");
  });

  it("emits valid Python free of bare JS null/true/false literals across all built-in recipes (default & optional params)", () => {
    const ctxSvc = makeContext({ gpu: "L4", vramGb: 23, remotePort: 8090, idleTimeoutSec: 600 });
    const ctxJob = makeContext({ gpu: "T4", vramGb: 15.4, idleTimeoutSec: 0 });

    const scripts: Array<{ name: string; script: string }> = [
      {
        name: "llm-serve (default)",
        script: llmServeRecipe.buildRunScript(LlmServeParamsSchema.parse({}), ctxSvc),
      },
      {
        name: "llm-serve (lora)",
        script: llmServeRecipe.buildRunScript(
          LlmServeParamsSchema.parse({ loraPath: "/tmp/adapter", loraName: "demo-lora" }),
          ctxSvc,
        ),
      },
      {
        name: "image-flux (default)",
        script: imageFluxRecipe.buildRunScript(ImageFluxParamsSchema.parse({}), ctxSvc),
      },
      {
        name: "image-flux (sana)",
        script: imageFluxRecipe.buildRunScript(
          ImageFluxParamsSchema.parse({ model: DEFAULT_SANA_SPRINT_MODEL }),
          ctxSvc,
        ),
      },
      {
        name: "video-gen (default)",
        script: videoGenRecipe.buildRunScript(VideoGenParamsSchema.parse({}), {
          ...ctxSvc,
          remotePort: 8095,
        }),
      },
      {
        name: "music-gen (default)",
        script: musicGenRecipe.buildRunScript(MusicGenParamsSchema.parse({}), {
          ...ctxSvc,
          remotePort: 8094,
        }),
      },
      {
        name: "music-gen (audioldm2)",
        script: musicGenRecipe.buildRunScript(
          MusicGenParamsSchema.parse({ model: "cvssp/audioldm2-music" }),
          { ...ctxSvc, remotePort: 8094 },
        ),
      },
      {
        name: "vision-vlm (default)",
        script: visionVlmRecipe.buildRunScript(VisionVlmParamsSchema.parse({}), {
          ...ctxSvc,
          remotePort: 8096,
        }),
      },
      {
        name: "voice-tts (default)",
        script: voiceTtsRecipe.buildRunScript(VoiceTtsParamsSchema.parse({}), ctxSvc),
      },
      {
        name: "voice-tts (bark)",
        script: voiceTtsRecipe.buildRunScript(
          VoiceTtsParamsSchema.parse({ model: "suno/bark-small" }),
          ctxSvc,
        ),
      },
      {
        name: "whisper-stt (default)",
        script: whisperSttRecipe.buildRunScript(WhisperSttParamsSchema.parse({}), ctxSvc),
      },
      {
        name: "embed-serve (default)",
        script: embedServeRecipe.buildRunScript(EmbedServeParamsSchema.parse({}), {
          ...ctxSvc,
          remotePort: 8097,
        }),
      },
      {
        name: "embed-serve (dims)",
        script: embedServeRecipe.buildRunScript(EmbedServeParamsSchema.parse({ dimensions: 256 }), {
          ...ctxSvc,
          remotePort: 8097,
        }),
      },
      {
        name: "train-sft-lora (default)",
        script: trainSftLoraRecipe.buildRunScript(
          TrainSftLoraParamsSchema.parse({ dataset: "yahma/alpaca-cleaned" }),
          ctxJob,
        ),
      },
    ];

    const heredocRe = /cat <<'(__COLAB_FORGE_[A-Z0-9_]+__)' > \/tmp\/[^\n]+\n([\s\S]*?)\n\1/g;
    let totalPyFiles = 0;
    for (const { name, script } of scripts) {
      let match: RegExpExecArray | null;
      while ((match = heredocRe.exec(script)) !== null) {
        totalPyFiles += 1;
        const pyCode = match[2] ?? "";
        // Strip single/double quoted string literals before checking for bare JS literals `= null/true/false`
        const stripped = pyCode.replace(/"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'/g, '""');
        expect(stripped, `${name} emitted bare JS null`).not.toMatch(/=\s*null\b/);
        expect(stripped, `${name} emitted bare JS true`).not.toMatch(/=\s*true\b/);
        expect(stripped, `${name} emitted bare JS false`).not.toMatch(/=\s*false\b/);
      }
    }
    expect(totalPyFiles).toBeGreaterThanOrEqual(14);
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
