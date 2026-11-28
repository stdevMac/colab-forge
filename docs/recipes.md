# Built-in & Custom Recipes

[Home](../README.md) · [Getting Started](getting-started.md) · **Recipes** · [MCP & AI Agents](mcp-and-agents.md) · [Architecture](architecture.md) · [Desktop App](../app/README.md)

A **recipe** tells `colab-forge` which GPU tiers to try in order, which Python packages to install on the ephemeral Colab VM, how to launch the worker on loopback (`127.0.0.1:8090+`), and what endpoints or artifacts it produces.

Run `colab-forge recipes` (or `colab-forge recipes --json`) at any time to list all 10 built-in recipes plus any custom YAML recipes discovered in `~/.config/colab-forge/recipes/`.

---

## Training Job Recipes (`kind: job`)

Training jobs provision a GPU, upload local code/data over streaming SSH `tar`, emit live metrics over SSE, pull `/content/output` back into `./runs/<job_id>/output/`, and **terminate the Colab VM automatically** whether the job succeeds, fails, or is cancelled.

### `train-sft-lora`

4-bit QLoRA and full-precision LoRA supervised fine-tuning built on `transformers`, `peft`, `trl`, and `bitsandbytes`.

- **Default GPU Chain:** `L4 → A100 → G4 → T4` (Min VRAM: `15 GB`)
- **Output:** `./runs/<job_id>/output/` containing `adapter_model.safetensors`, `adapter_config.json`, tokenizer files, and `metrics.json`
- **Zero-CU Pre-Flight Validation:** Before allocating a VM, local `.jsonl`, `.json`, and `.csv` datasets are chunk-streamed and checked for valid `messages` (`{role, content}`), `text`, `instruction`/`output`, `prompt`/`completion`, or custom `--text-field` records. Bad data fails locally with HTTP `400` (`PREFLIGHT_FAILED`).
- **CUDA 13.0 / T4 Hardening:** Guards `bf16` behind SM >= 8 (Ampere+) so Tesla T4 (SM 7.5) never hits `GradScaler` or dtype crashes, and keeps compatibility with `transformers` 5.x + TRL `SFTTrainer`.

```bash
colab-forge train lora \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --dataset examples/sample_sft.jsonl \
  --gpu T4 \
  --steps 20 \
  --lora-alpha 32 \
  --max-seq-len 1024
```

Key flags: `--epochs`, `--steps`, `--grad-accum`, `--lora-alpha`, `--max-seq-len`, `--no-4bit`, `--text-field`, `--resume <path>`, `--save-checkpoints`, `--push-to-hub <repo>` (requires `HF_TOKEN` in Secrets Vault).

### `train-script`

Upload and run any local Python or PyTorch training script or project folder on a Colab GPU.

- **Default GPU Chain:** `T4 → L4 → A100 → G4` (Min VRAM: `12 GB`)
- **Remote Layout:** Uploads your script/project to `/content/colab-forge/jobs/<jobId>`, optional `--data` to `/content/data`, installs `--requirements` or `--packages` via `uv`, and syncs `/content/output` back to `./runs/<job_id>/output/`.
- **Live Metric Parsing:** Print single-line JSON objects containing `step` and `loss` (plus optional `maxSteps`, `epoch`, `lr`, `gpuMemGb`) to stdout, and `colab-forge` streams them into Web Studio's live loss chart and `get_job_status`.

```bash
colab-forge train script train.py \
  --project ./my-experiment \
  --data ./dataset \
  --requirements ./my-experiment/requirements.txt \
  --env SEED=42 \
  --gpu L4,T4
```

---

## GenAI Service Recipes (`kind: service`)

Service recipes lazy-boot on the first request (or manually via `colab-forge up <recipe>`), bind strictly to `127.0.0.1:8090+` on the Colab VM, tunnel to your local daemon, and shut down after `defaultServiceIdleSec` (`600s` default) of inactivity.

### `image-flux`

- **GPU Chain:** `L4 → A100 → G4 → T4` (Min VRAM: `15 GB`)
- **Endpoint:** `POST /v1/images/generations` (archives PNGs to `./outputs/images/`)
- **Behavior:** Runs `black-forest-labs/FLUX.1-schnell` when `>= 20 GB` VRAM and `HF_TOKEN` are available; automatically falls back to ungated `stabilityai/sdxl-turbo` (`variant="fp16"`) on T4 or when no `HF_TOKEN` is configured.

```bash
colab-forge generate image "Isometric cutaway of a retro synthesizer, warm studio lighting" --steps 4 --out synth.png
```

### `voice-tts`

- **GPU Chain:** `T4 → L4` (Min VRAM: `8 GB`)
- **Endpoint:** `POST /v1/audio/speech` (archives 24 kHz WAV to `./outputs/audio/`, returns `X-Colab-Forge-Local-Path` header)
- **Behavior:** Runs Kokoro-82M with auto-installed `espeak-ng` phonemizer and graceful fallback.

```bash
colab-forge generate speech "All GPUs stopped. Burn rate is zero." --voice af_heart --speed 1.0 --out status.wav
```

### `whisper-stt`

- **GPU Chain:** `T4 → L4` (Min VRAM: `4 GB`)
- **Endpoints:** `POST /v1/audio/transcriptions` (multipart up to 50 MB, JSON `audio_base64`, or `filePath`), `GET /v1/models`
- **Behavior:** Archives transcript JSON to `./outputs/transcripts/`. Decodes and resamples input audio to 16 kHz mono float32 numpy, checks for `libcublas.so.12` at startup, and automatically falls back to GPU `transformers` Whisper ASR on Colab's CUDA 13.0+ runtimes.

```bash
colab-forge generate transcribe recording.wav --language en
```

### `llm-serve`

- **GPU Chain:** `G4 → A100 → L4 → T4` (Min VRAM: `12 GB`)
- **Endpoints:** `POST /v1/chat/completions` (JSON and backpressure-aware SSE streaming), `GET /v1/models`
- **Behavior:** Launches vLLM's OpenAI server when compatible, and supports optional `loraPath` / `loraName` adapter mounting so you can test a freshly trained LoRA directly in Web Studio Chat. On Python 3.13+ runtimes, it skips `vllm` installation to preserve PyTorch 2.14 / CUDA 13.0 and starts a built-in FastAPI + `transformers` OpenAI server (with auto 4-bit NF4 quantization on T4).

#### Curated Models for `llm-serve`

`recipes/llm-serve.ts` (`CURATED_LLM_MODELS`) ships 3 live-verified, ungated Apache-2.0 models out of the box:

| Model ID | Tier | Min VRAM | Recommended GPU | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `Qwen/Qwen2.5-7B-Instruct` | Balanced (default) | 16 GB | `L4` | Live-verified balanced 7B instruction model (L4+ default, Apache-2.0) |
| `Qwen/Qwen3-4B` | Fast | 10 GB | `T4` | Live-verified T4/L4 all-rounder with native `reasoning_effort` and thinking mode (Apache-2.0) |
| `Qwen/Qwen3-8B` | Balanced | 10 GB | `T4` | Live-verified 8B dense reasoning model (auto 4-bit NF4 on T4 / `bf16` on L4, Apache-2.0) |

You can also pass any custom Hugging Face causal LM repo ID (standard or abliterated) via `--model` or the OpenAI `model` field to hot-switch the `llm-serve` worker.

### `music-gen`

- **GPU Chain:** `T4 → L4` (Min VRAM: `10 GB`)
- **Endpoint:** `POST /api/generate/music` (archives WAV to `./outputs/music/`)
- **Behavior:** Meta MusicGen (`facebook/musicgen-small`, `medium`, or `large`) text-to-music synthesis for 2–30 second clips with SM >= 8 `bf16` guard.

```bash
colab-forge generate music "Lo-fi Rhodes chords over vinyl crackle and brushed drums" --duration 10 --out lofi.wav
```

### `video-gen`

- **GPU Chain:** `L4 → A100 → G4` (Min VRAM: `16 GB`)
- **Endpoint:** `POST /api/generate/video` (archives MP4 to `./outputs/videos/`)
- **Behavior:** Diffusers text-to-video MP4 synthesis (Wan2.1 / CogVideoX / LTX-Video) with CPU offload and VRAM optimization.

```bash
colab-forge generate video "Drone shot gliding over misty basalt sea stacks at dawn" --frames 25 --steps 20 --out coast.mp4
```

### `vision-vlm`

- **GPU Chain:** `L4 → T4 → A100 → G4` (Min VRAM: `12 GB`)
- **Endpoint:** `POST /api/generate/vision` (accepts `multipart/form-data` `file` up to 25 MiB, JSON `imagePath`, or `imageBase64`)
- **Behavior:** Qwen2.5-VL (`Qwen/Qwen2.5-VL-3B-Instruct` default) multimodal image analysis with SM >= 8 `bf16` guard.

```bash
colab-forge generate vision ./screenshot.png --prompt "List every error message visible in this UI"
```

### `embed-serve`

- **GPU Chain:** `T4 → L4` (Min VRAM: `4 GB`)
- **Endpoints:** `POST /v1/embeddings`, `GET /v1/models`
- **Behavior:** OpenAI-compatible dense vector embeddings (`BAAI/bge-small-en-v1.5` default) with L2 normalization and optional Matryoshka (`dimensions`) truncation.

```bash
colab-forge generate embed "Local-first GPU orchestration on Google Colab"
```

---

## Authoring Custom YAML Recipes (No TypeScript Needed)

Drop any `.yaml` or `.yml` file into `~/.config/colab-forge/recipes/` to register a new service or batch job. Start from [`examples/custom-recipe.yaml`](../examples/custom-recipe.yaml):

```bash
mkdir -p ~/.config/colab-forge/recipes
cp examples/custom-recipe.yaml ~/.config/colab-forge/recipes/my-worker.yaml
colab-forge recipes
```

### YAML Recipe Rules & Template Variables

- **`remotePort` must be `8090` or higher.** Google Colab reserves port `8080` for its internal proxy; `colab-forge` rejects `8080`.
- **`packages`** are installed automatically with `uv pip install --system --quiet` before `bootstrapScript` runs.
- **Injection-safe parameters:** Validated parameters are exported as base64-encoded JSON in `COLAB_FORGE_PARAMS_JSON`. Decode that env var inside Python instead of interpolating untrusted strings into Python source.
- **Shell template variables** available in `bootstrapScript` and `runScript`:
  - `{{sessionName}}`, `{{jobId}}`, `{{gpu}}`, `{{vramGb}}`
  - `{{remotePort}}`, `{{idleTimeoutSec}}`
  - `{{remoteWorkDir}}`, `{{remoteOutputDir}}`
  - `{{params.<name>}}` (POSIX single-quoted automatically for safe bash argument passing)

Once registered, start your custom service with `colab-forge up my-worker --param key=value` or inspect its schema in Web Studio.

---

## Programmatic TypeScript Recipes (`colab-forge/recipe`)

When you need custom Zod validation, local file uploads (`getUploadSpecs`), zero-CU pre-flight checks (`preflight`), or custom stdout metric parsers (`parseProgressLine`), import from the zero-side-effect `colab-forge/recipe` export:

```ts
import {
  DEFAULT_REMOTE_PORT,
  PreflightValidationError,
  defineRecipe,
  z,
} from "colab-forge/recipe";

const ParamsSchema = z.object({
  model: z.string().default("BAAI/bge-small-en-v1.5"),
});

export const myCustomRecipe = defineRecipe({
  spec: {
    id: "my-custom-worker",
    name: "My Custom Worker",
    description: "Custom FastAPI worker on loopback port 8096",
    kind: "service",
    capability: "custom",
    gpuPreferences: ["T4", "L4"],
    minVramGb: 4,
    packages: ["fastapi", "uvicorn"],
    remotePort: DEFAULT_REMOTE_PORT + 6,
    healthPath: "/health",
    defaultIdleTimeoutSec: 600,
    paramsSchema: ParamsSchema,
  },
  preflight(params) {
    if (!params.model.includes("/")) {
      throw new PreflightValidationError("Expected a Hugging Face org/model ID.");
    }
  },
  buildBootstrapScript(_params, ctx) {
    return `echo "Preparing worker on ${ctx.gpu} (${ctx.vramGb} GB VRAM)"`;
  },
  buildRunScript(_params, ctx) {
    return `echo "Launch worker bound to 127.0.0.1:${ctx.remotePort}"`;
  },
});
```

`defineRecipe` checks static port invariants at definition time without loading daemon state or performing any I/O. See [`src/core/recipe-api.ts`](../src/core/recipe-api.ts) for the complete interface definitions.
