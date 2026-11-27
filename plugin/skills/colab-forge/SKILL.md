---
name: colab-forge
description: Cost-aware orchestration of on-demand Google Colab GPUs via the local colab-forge MCP daemon (LoRA fine-tuning, custom PyTorch training scripts, FLUX image generation, Kokoro TTS, Whisper STT transcription, and vLLM serving). Use whenever a task needs a GPU for model training or GenAI inference, or to check and stop running Colab sessions.
---

# Using colab-forge (Cost-Aware GPU Orchestration)

`colab-forge` exposes a local loopback-only MCP server at `http://127.0.0.1:7860/mcp`, an OpenAI-compatible HTTP gateway at `http://127.0.0.1:7860/v1`, and a React Web Studio at `http://127.0.0.1:7860/`. It boots ephemeral Google Colab GPUs on demand over SSH and shuts them down automatically when idle or when training finishes.

## 1. Always Check `colab_status` First

Before launching any GPU workload, call `colab_status` to inspect:
- Remaining Compute Units (`balanceCu`) and current live burn rate (`burnRateCuHr`)
- Any already-warm GPU sessions you can reuse without paying another cold start
- Any currently running training jobs

If the MCP server does not answer, tell the user to start the local daemon:
```bash
colab-forge start
```

## 2. Built-In Recipes & GPU Right-Sizing (Cost Discipline)

Pick the smallest GPU tier that satisfies VRAM needs:

| Recipe ID | Kind | Capability | Default GPU Chain | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `train-sft-lora` | `job` | `training` | `L4 → A100 → G4 → T4` | QLoRA / LoRA SFT fine-tuning with JSONL pre-flight validation |
| `train-script` | `job` | `training` | `T4 → L4 → A100 → G4` | Upload and run any local Python/PyTorch script or project |
| `image-flux` | `service` | `image` | `L4 → A100 → G4` | FLUX.1-schnell image generation (`/v1/images/generations`) |
| `voice-tts` | `service` | `tts` | `T4 → L4` | Kokoro-82M voice synthesis (`/v1/audio/speech`) |
| `whisper-stt` | `service` | `stt` | `T4 → L4` | Faster-Whisper / Whisper audio transcription (`/v1/audio/transcriptions`) |
| `llm-serve` | `service` | `llm` | `L4 → A100 → G4` | OpenAI-compatible vLLM chat serving (`/v1/chat/completions`) |

| GPU Tier | VRAM | Approx Burn Rate | Best Used For |
| :--- | :---: | :---: | :--- |
| **T4** | 15.4 GB | `1.24 CU/hr` | `voice-tts` (Kokoro), `whisper-stt` (Whisper), smoke tests (`examples/tiny_train.py`), small PyTorch jobs |
| **L4** | 23.0 GB | `2.33 CU/hr` | `image-flux` (FLUX.1-schnell), 3B–7B QLoRA (`train-sft-lora`), 7B inference |
| **A100** | 40.9 GB | `8.16 CU/hr` | Larger LoRA/full fine-tunes, fast batch training, 14B–32B models |
| **G4** | 96 GB | `~10.05 CU/hr` | Large `llm-serve` (vLLM) coding models, heavy VRAM workloads |
| **H100** | 80 GB | `~18.05 CU/hr` | Only when explicitly requested for maximum throughput |

Use `list_recipes` to inspect each recipe's live GPU fallback chain, estimated CU/hr range, and parameter schema.

## 3. All 13 MCP Tools

- **Monitoring & Discovery:** `colab_status`, `list_recipes`
- **Training Jobs:** `start_training_lora`, `start_training_script`, `get_job_status`, `cancel_job`
- **GenAI Inference Services:** `generate_image`, `generate_speech`, `transcribe_audio`, `chat_completion`
- **Session Lifecycle & Safety:** `extend_session`, `stop_session`, `stop_all_sessions`

## 4. Training Jobs & Pre-Flight JSONL Validation

- Launch QLoRA/LoRA fine-tuning with `start_training_lora` (pass `model`, `dataset`, `maxSteps`, `loraR`, `learningRate`, and optional `gpuPreferences`).
- **Pre-flight JSONL validation (zero CU spent on bad data):** Before provisioning a GPU, `train-sft-lora` validates local `.jsonl`/`.json` datasets to verify the file exists, is readable and non-empty, and every non-blank line is a valid JSON object containing either:
  - a non-empty `text` string,
  - a non-empty `messages` array of `{role, content}` objects, or
  - `instruction` and `output` strings.
  Malformed local datasets fail immediately with HTTP 400 (`PREFLIGHT_FAILED`) before any GPU is requested. You can also check datasets ahead of time via `POST /api/preflight/dataset`.
- Launch any local Python training script or project folder with `start_training_script` (pass `entrypoint`, optional `projectDir`, `dataDir`, `args`, `gpuPreferences`).
- Training jobs run asynchronously and return a `jobId`. Monitor progress with `get_job_status` (inspect `state`, `latestMetrics.loss`, `progress`, and `artifactsDir`).
- Checkpoints and `metrics.json` are downloaded automatically to `./runs/<jobId>/output/` and the **Colab VM is stopped immediately on completion or failure** (never leave `keepAlive: true` unless the user explicitly asks to inspect the VM).
- Use `cancel_job` if the user wants to abort a run early; this cancels the script and stops the GPU.

## 5. Batch Warm GenAI Inference (`generate_image`, `generate_speech`, `transcribe_audio`, `chat_completion`)

- Service recipes (`image-flux`, `voice-tts`, `whisper-stt`, `llm-serve`) lazy-boot on the first call (~20–45s cold start) and stay warm for 10 minutes (`600s`) before auto-stopping.
- For audio transcription, call `transcribe_audio` with either `audioPath` (local `.wav`, `.mp3`, `.m4a`, `.ogg`, `.flac`) or `audioBase64` plus optional `language` and `prompt`. Transcripts are automatically archived under `outputs/transcripts/` and returned with `text`, `localPath`, and `url`.
- When generating multiple images, speech clips, or transcripts, batch them back-to-back in the same warm window so you pay the cold start only once.
- Return the saved local artifact path (`localPath` / `url`) to the user instead of pasting large base64 blobs.
- If a long interactive workflow needs more warm time, call `extend_session`.

## 6. CLI Subcommands

Users can also drive `colab-forge` directly from the terminal:
```bash
colab-forge doctor                                      # Verify colab CLI, OAuth, CU balance, SSH key
colab-forge start [--port 7860] [--open]                # Start local daemon (Web Studio, MCP, /v1)
colab-forge dashboard [--port 7860] [--print]           # Open (or print) the Web Studio URL
colab-forge status [--port 7860] [--json]               # Check CU balance, active GPUs, recent jobs
colab-forge recipes [--json]                            # List built-in and user YAML recipes
colab-forge generate image "<prompt>" [--size 1024x1024] [--out out.png]
colab-forge generate speech "<text>" [--voice af_heart] [--speed 1.0] [--out out.wav]
colab-forge generate transcribe <audio-file> [--language en] [--prompt "..."]
colab-forge generate chat "<prompt>" [--system "..."] [--model ...]
colab-forge jobs list [--json]                          # List jobs (works offline via StateStore fallback)
colab-forge jobs status <jobId> [--json]                # Inspect job state & metrics
colab-forge jobs logs <jobId>                           # Print job logs
colab-forge jobs cancel <jobId>                         # Cancel running job & stop its VM
colab-forge stop [name | --all]                         # Stop a session or all active GPU VMs
```

## 7. Stop VMs Cleanly When Finished

When the user finishes a burst of interactive inference or asks to stop spending Compute Units:
- Call `stop_session` for a specific session, or `stop_all_sessions` to immediately tear down every active Colab GPU and return burn rate to `0.00 CU/hr`.
- Confirm with `colab_status` when appropriate so the user has peace of mind that no GPU is left running.
