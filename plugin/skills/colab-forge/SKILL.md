---
name: colab-forge
description: Cost-aware orchestration of on-demand Google Colab GPUs via the local colab-forge MCP daemon (LoRA fine-tuning, custom PyTorch training scripts, FLUX image generation, Kokoro TTS, Whisper STT transcription, vLLM/abliterated LLM serving, MusicGen audio, video diffusion, Qwen-VL image analysis, and dense text embeddings). Use whenever a task needs a GPU for model training or GenAI inference, or to check and stop running Colab sessions.
---

# Using colab-forge (Cost-Aware GPU Orchestration)

`colab-forge` exposes a local loopback-only MCP server at `http://127.0.0.1:7860/mcp`, an OpenAI-compatible HTTP gateway at `http://127.0.0.1:7860/v1`, GenAI REST routes under `http://127.0.0.1:7860/api/generate/*`, live status SSE at `http://127.0.0.1:7860/api/events`, and a React Web Studio at `http://127.0.0.1:7860/`. It boots ephemeral Google Colab GPUs on demand over SSH and shuts them down automatically when idle or when training finishes.

> If the daemon is configured with `COLAB_FORGE_AUTH_TOKEN`, pass `Authorization: Bearer <token>` on `/api/*` (except `GET /api/health`), `/v1/*`, and `/mcp` requests.

## 1. Always Check `colab_status` First

Before launching any GPU workload, call `colab_status` to inspect:
- Remaining Compute Units (`balanceCu`) and current live burn rate (`burnRateCuHr`)
- Any already-warm GPU sessions you can reuse without paying another cold start
- Any currently running training jobs or orphan Colab assignments

If the MCP server does not answer, tell the user to start the local daemon:
```bash
colab-forge start
```

## 2. All 10 Built-In Recipes & GPU Right-Sizing (Cost Discipline)

Pick the smallest GPU tier that satisfies VRAM needs:

| Recipe ID | Kind | Capability | Default GPU Chain | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `train-sft-lora` | `job` | `training` | `L4 → A100 → G4 → T4` | QLoRA / LoRA SFT fine-tuning with streaming dataset pre-flight validation |
| `train-script` | `job` | `training` | `T4 → L4 → A100 → G4` | Upload and run any local Python/PyTorch script or project |
| `image-flux` | `service` | `image` | `L4 → A100 → G4 → T4` | FLUX.1-schnell / SDXL-Turbo image generation (`/v1/images/generations`) |
| `voice-tts` | `service` | `tts` | `T4 → L4` | Kokoro-82M voice synthesis (`/v1/audio/speech`) |
| `whisper-stt` | `service` | `stt` | `T4 → L4` | Faster-Whisper / Whisper audio transcription (`/v1/audio/transcriptions`) |
| `llm-serve` | `service` | `llm` | `G4 → A100 → L4` | OpenAI-compatible vLLM / Transformers chat serving (`/v1/chat/completions`) |
| `music-gen` | `service` | `music` | `T4 → L4 → A100` | MusicGen text-to-music WAV synthesis (`/api/generate/music`, archived in `outputs/music/`) |
| `video-gen` | `service` | `video` | `L4 → A100 → G4` | Text-to-video MP4 diffusion (`/api/generate/video`, archived in `outputs/videos/`) |
| `vision-vlm` | `service` | `vision` | `T4 → L4 → A100` | Qwen2.5-VL multimodal image analysis (`/api/generate/vision`) |
| `embed-serve` | `service` | `embeddings` | `T4 → L4` | OpenAI-compatible dense text embeddings (`/v1/embeddings`) |

| GPU Tier | VRAM | Approx Burn Rate | Best Used For |
| :--- | :---: | :---: | :--- |
| **T4** | 15.4 GB | `1.24 CU/hr` | `voice-tts` (Kokoro), `whisper-stt`, `embed-serve`, `music-gen` (small), `vision-vlm` (3B), compact 0.5B–4B LLMs, smoke tests |
| **L4** | 23.0 GB | `2.33 CU/hr` | `image-flux` (FLUX.1-schnell), `video-gen`, 7B–8B LLMs (including abliterated Qwen3-8B), 3B–7B QLoRA (`train-sft-lora`) |
| **A100** | 40.9 GB | `8.16 CU/hr` | Larger LoRA/full fine-tunes, fast video diffusion, 14B–32B models |
| **G4** | 96 GB | `~10.05 CU/hr` | Large `llm-serve` (vLLM) coding/reasoning models (e.g. LFM2.5-24B), heavy VRAM workloads |
| **H100** | 80 GB | `~18.05 CU/hr` | Only when explicitly requested for maximum throughput |

Use `list_recipes` to inspect each recipe's live GPU fallback chain, estimated CU/hr range, and parameter schema.

## 3. Curated Standard & Abliterated LLM Models (`llm-serve`)

Pass any valid Hugging Face causal LM repo ID via the `model` parameter of `chat_completion` (or `/v1/chat/completions`) to hot-switch the `llm-serve` worker. Built-in curated models include:

| Model ID | Category | Min VRAM | Recommended GPU | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `LiquidAI/LFM2.5-1.2B-Instruct` | Standard | 4 GB | `T4` | Ultra-fast Liquid AI hybrid conv+attention 1.2B instruct model (ungated) |
| `LiquidAI/LFM2.5-2.6B` | Standard | 6 GB | `T4` | Liquid AI LFM2.5 2.6B hybrid architecture model for T4/L4 GPUs (ungated) |
| `Qwen/Qwen3-4B` | Standard | 10 GB | `T4` | Strong compact Qwen3 4B model with thinking/non-thinking modes (ungated) |
| `Qwen/Qwen2.5-7B-Instruct` | Standard | 16 GB | `L4` | Balanced general-purpose 7B instruction model (default, ungated) |
| `Qwen/Qwen3-8B` | Standard | 18 GB | `L4` | High-capability Qwen3 8B model with native reasoning support (ungated) |
| `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | Standard | 16 GB | `L4` | Chain-of-thought reasoning 7B distilled from DeepSeek-R1 (ungated) |
| `thinkingmachines/Inkling-2-Mini` | Standard | 32 GB | `A100` | Thinking Machines 26.4B (3.4B active) multimodal looped MoE (ungated) |
| `LiquidAI/LFM2.5-24B-A2B` | Standard | 48 GB | `G4` | Liquid AI 24B MoE (2B active params; 48 GB bf16 / 24 GB quantized, ungated) |
| `huihui-ai/Huihui-Qwen3-8B-abliterated-v2` | Abliterated | 18 GB | `L4` | Verified ungated uncensored Qwen3 8B v2 model with native thinking support |
| `huihui-ai/Huihui-Qwen3.5-4B-abliterated` | Abliterated | 10 GB | `T4` | Verified ungated uncensored Qwen3.5 4B model for T4/L4 GPUs |
| `PhillyLabs/LFM2.5-2.6B-UNCENSORED-ABLITERATED-PHILADELPHIA-CLASS` | Abliterated | 6 GB | `T4` | Verified ungated abliterated Liquid AI LFM2.5 2.6B model for T4/L4 |
| `mlabonne/gemma-3-4b-it-abliterated` | Abliterated | 10 GB | `T4` | Verified ungated abliterated Gemma 3 4B instruct model for T4/L4 |
| `OehmJoa/Llama-3.2-3B-Instruct-abliterated` | Abliterated | 8 GB | `T4` | Verified ungated uncensored Llama 3.2 3B instruct model for T4/L4 |
| `huihui-ai/Qwen2.5-0.5B-Instruct-abliterated-v3` | Abliterated | 2 GB | `T4` | Ultra-fast ungated 0.5B abliterated edge/test model for CPU/T4 |

## 4. All 17 MCP Tools

| Tool | Category | Purpose |
| :--- | :--- | :--- |
| `colab_status` | Monitoring | Live CU balance, burn rate, active GPU sessions, orphans, cost policy, recent jobs |
| `list_recipes` | Discovery | List all 10 built-in + custom YAML recipes (optional `capability` filter) |
| `start_training_lora` | Training | Async QLoRA/LoRA fine-tuning (`train-sft-lora`) with streaming dataset pre-flight checks |
| `start_training_script` | Training | Upload & run any local Python/PyTorch script or project (`train-script`) |
| `get_job_status` | Training | Inspect job state, live loss/step metrics, artifact directory, recent logs |
| `cancel_job` | Training | Cancel a queued/running training job and immediately stop its GPU VM |
| `generate_image` | GenAI | Generate PNG images via `image-flux`; archives under `outputs/images/` |
| `generate_speech` | GenAI | Synthesize WAV/audio speech via `voice-tts`; archives under `outputs/audio/` |
| `transcribe_audio` | GenAI | Transcribe local or base64 audio via `whisper-stt`; archives under `outputs/transcripts/` |
| `chat_completion` | GenAI | Run chat completions via `llm-serve` (supports standard & abliterated models) |
| `generate_music` | GenAI | Generate text-to-music WAV clips (2–30s) via `music-gen`; archives under `outputs/music/` |
| `generate_video` | GenAI | Generate text-to-video MP4 clips via `video-gen`; archives under `outputs/videos/` |
| `analyze_image` | GenAI | Analyze a local (`imagePath`) or base64 image with a VLM via `vision-vlm` |
| `create_embeddings` | GenAI | Create OpenAI-compatible dense vector embeddings via `embed-serve` |
| `extend_session` | Lifecycle | Extend idle auto-stop timeout on an active warm GPU service session (up to 3600s) |
| `stop_session` | Lifecycle | Stop a specific active GPU session and close its SSH tunnel immediately |
| `stop_all_sessions` | Lifecycle | Emergency kill switch: stop all active GPU sessions and cancel active jobs |

## 5. Local Secrets Vault (`HF_TOKEN` & `WANDB_API_KEY`)

Gated Hugging Face models (such as FLUX, Llama, or private repos) and Hub uploads require an `HF_TOKEN`. `colab-forge` includes a file-secured local Secrets Vault at `~/.config/colab-forge/secrets.json` (`0700` directory / `0600` file permissions):
- Manage secrets in the Web Studio Settings view or via local HTTP API (`GET /api/secrets`, `PUT /api/secrets/HF_TOKEN`, `DELETE /api/secrets/HF_TOKEN`).
- Stored secrets (`HF_TOKEN`, `WANDB_API_KEY`) are injected automatically into remote Colab workers and training jobs when needed—never paste raw tokens into chat prompts or job logs.
- Secret values are masked in metadata responses (`GET /api/secrets`) and redacted automatically from job records, SSE logs, HTTP/OpenAI errors, and MCP responses.

## 6. Training Jobs & Pre-Flight Dataset Validation

- Launch QLoRA/LoRA fine-tuning with `start_training_lora` (pass `model`, `dataset`, `textField`, `maxSteps`, `epochs`, `loraR`, `loraAlpha`, `learningRate`, `gradAccum`, `maxSeqLen`, `use4bit`, `pushToHub`, `hubModelId`, `resumeFromCheckpoint`, `saveCheckpoints`, and optional `gpuPreferences`). Note: `trustRemoteCode: true` is disabled unless the daemon is started with `COLAB_FORGE_ALLOW_TRUST_REMOTE_CODE=1`.
- **Pre-flight dataset validation (zero CU spent on bad data):** Before provisioning a GPU, `train-sft-lora` and `POST /api/preflight/dataset` stream-validate local `.jsonl`/`.json`/`.csv` datasets to verify the file exists, is readable and non-empty, and every record contains either:
  - a non-empty custom `textField` string (if specified),
  - a non-empty `text` string,
  - a non-empty `messages` array of `{role, content}` objects,
  - `instruction` and `output` strings, or
  - `prompt` and `completion` strings (`prompt_completion` format).
  Malformed local datasets fail immediately with HTTP 400 (`PREFLIGHT_FAILED`) before any GPU is requested.
- Launch any local Python training script or project folder with `start_training_script` (pass `entrypoint`, optional `projectDir`, `dataDir`, `requirementsFile`, `packages`, `env`, `args`, `gpuPreferences`).
- Training jobs run asynchronously and return a `jobId`. Monitor progress with `get_job_status` (inspect `state`, `latestMetrics.loss`, `progress`, and `artifactsDir`).
- Checkpoints and `metrics.json` are downloaded automatically to `./runs/<jobId>/output/` and the **Colab VM is stopped immediately on completion or failure** (never leave `keepAlive: true` unless the user explicitly asks to inspect the VM).
- Use `cancel_job` if the user wants to abort a run early; this cancels the script and stops the GPU.

## 7. Batch Warm GenAI Inference

- Service recipes (`image-flux`, `voice-tts`, `whisper-stt`, `llm-serve`, `music-gen`, `video-gen`, `vision-vlm`, `embed-serve`) lazy-boot on the first call (~20–60s cold start) and stay warm for 10 minutes (`600s`) before auto-stopping.
- For audio transcription (`transcribe_audio`) or image analysis (`analyze_image`), pass a local file path (`audioPath` / `imagePath`) or base64 payload (`audioBase64` / `imageBase64`). Local paths are verified with `assertSafeLocalPath` before reading.
- Media outputs are archived automatically under `outputs/` (`images/`, `audio/`, `music/`, `videos/`, `transcripts/`). Return the saved `localPath` / `url` to the user instead of pasting large base64 blobs.
- When generating multiple assets (images, speech, music, videos, embeddings, or vision analyses), batch them back-to-back in the same warm window so you pay the cold start only once.
- If a long interactive workflow needs more warm time, call `extend_session` (up to 3600s per extension).

## 8. CLI Subcommands

Users can also drive `colab-forge` directly from the terminal:
```bash
colab-forge doctor [--json]                                  # Verify colab CLI, OAuth, CU balance, SSH key
colab-forge start [--port 7860] [--idle <sec>] [--open]      # Start local daemon (Web Studio, MCP, /v1)
colab-forge dashboard [--port 7860] [--print]                # Open (or print) the Web Studio URL
colab-forge status [--port 7860] [--json]                    # Check CU balance, active GPUs, orphans, recent jobs
colab-forge recipes [--json]                                 # List all 10 built-in and user YAML recipes
colab-forge up <recipe> [--model <id>] [--param k=v] [--gpu <list>] [--json]
colab-forge generate image "<prompt>" [--model ...] [--steps N] [--seed N] [--gpu TIER] [--out out.png]
colab-forge generate speech "<text>" [--voice af_heart] [--speed 1.0] [--model ...] [--gpu TIER] [--out out.wav]
colab-forge generate transcribe <audio-file> [--language en] [--response-format json|text] [--gpu TIER]
colab-forge generate chat "<prompt>" [--system "..."] [--model ...] [--temperature 0.7] [--max-tokens 512] [--stream] [--gpu TIER]
colab-forge generate music "<prompt>" [--duration 8] [--model facebook/musicgen-small] [--gpu TIER] [--out out.wav]
colab-forge generate video "<prompt>" [--frames 25] [--steps 20] [--fps 16] [--width 512] [--height 320] [--gpu TIER] [--out out.mp4]
colab-forge generate vision <imagePath> [--prompt "Describe this image"] [--model Qwen/Qwen2.5-VL-3B-Instruct] [--gpu TIER]
colab-forge generate embed "<text>" [--model BAAI/bge-small-en-v1.5] [--gpu TIER]
colab-forge train lora --dataset <pathOrId> [--model ...] [--epochs N] [--steps N] [--json]
colab-forge train script <entrypoint> [--project <dir>] [--requirements <file>] [--packages <pkg>] [--env K=V] [--json]
colab-forge jobs list [--json]                               # List jobs (works offline via StateStore fallback)
colab-forge jobs status <jobId> [--json]                     # Inspect job state & metrics
colab-forge jobs logs <jobId>                                # Print job logs
colab-forge jobs cancel <jobId>                              # Cancel running job & stop its VM
colab-forge stop [name | --all]                              # Stop a session or all active GPU VMs
```

## 9. Stop VMs Cleanly When Finished

When the user finishes a burst of interactive inference or asks to stop spending Compute Units:
- Call `stop_session` for a specific session, or `stop_all_sessions` to immediately tear down every active Colab GPU and return burn rate to `0.00 CU/hr`.
- Confirm with `colab_status` when appropriate so the user has peace of mind that no GPU is left running.
