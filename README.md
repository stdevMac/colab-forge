# colab-forge

Local-first, on-demand GPU orchestration daemon, CLI, **Streamable HTTP MCP server (13 tools)**, **OpenAI-compatible API gateway**, **React 19 Web Studio**, and **native Tauri v2 desktop tray app** built on top of Google Colab CLI (`google-colab-cli`).

- **Zero local CUDA setup:** Local control plane runs in Node.js 22 / TypeScript; remote GPU workers stream over OpenSSH (`colab ssh --proxy-mode`) to Colab's pre-loaded Python 3.13 + PyTorch 2.14 + CUDA 13.0 runtimes.
- **First-class Model Training:** Built-in `train-sft-lora` (QLoRA/LoRA fine-tuning with zero-CU pre-flight JSONL validation) and `train-script` (any local Python training script/project + dataset) with live SSE loss streaming, automatic local checkpoint retrieval (`./runs/<job_id>/output/`), and **guaranteed VM teardown** the instant training completes or fails.
- **Everyday GenAI Gateway:** Lazy-booting `image-flux` (`/v1/images/generations`), `voice-tts` (`/v1/audio/speech`), `whisper-stt` (`/v1/audio/transcriptions`), and `llm-serve` (`/v1/chat/completions`) tunneled privately to `127.0.0.1`, with real-time Compute Unit (CU) cost guards and automatic idle shutdown.
- **Native Desktop Tray App & Agent MCP:** Native macOS & Linux Tauri v2 menu-bar tray app (`app/`), Streamable HTTP MCP endpoint (`/mcp`), one-command client setup (`colab-forge connect`), and a cost-aware Agent Skill (`plugin/skills/colab-forge/SKILL.md`).

---

## Quickstart

### 1. Prerequisites
- **Node.js >= 22** & **pnpm**
- **`google-colab-cli`** installed and authenticated:
  ```bash
  uv tool install google-colab-cli
  colab login
  ```

### 2. Install & Check Environment
```bash
pnpm install
pnpm build
node dist/src/cli.js doctor
```

### 3. Start the Local Daemon & Web Studio
```bash
node dist/src/cli.js start --open
```
This binds strictly to loopback (`127.0.0.1:7860`):
- **Web Studio:** `http://127.0.0.1:7860`
- **MCP Endpoint:** `http://127.0.0.1:7860/mcp`
- **OpenAI Base URL:** `http://127.0.0.1:7860/v1`

Pass `--idle-timeout <sec>` (e.g. `colab-forge start --idle-timeout 120`) to override the default 600s idle auto-stop window for service sessions.

### 4. Run Training or GenAI Workloads from the CLI
```bash
# Run the included 10-step PyTorch GPU smoke test on a T4 (auto-stops VM on exit)
colab-forge train script examples/tiny_train.py --gpu T4

# Instant QLoRA smoke test using the bundled 20-line chat JSONL dataset
colab-forge train lora \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --dataset examples/sample_sft.jsonl \
  --gpu T4 \
  --steps 5

# Everyday GenAI inference via the local OpenAI-compatible gateway (lazy-boots GPU)
colab-forge generate image "Minimalist studio photo of a mechanical keyboard" --out keyboard.png
colab-forge generate speech "Hello from Colab Forge." --voice af_heart --out hello.wav
colab-forge generate transcribe hello.wav --language en
colab-forge generate chat "Explain LoRA in two sentences."
```

---

## Built-in Recipes (6)

Run `colab-forge recipes` to inspect all built-in and custom YAML recipes with GPU fallback chains and live CU/hr estimates.

| Recipe ID | Kind | Capability | Default GPU Chain | Min VRAM | Endpoints / Output | Python 3.13 / PyTorch 2.14 / CUDA 13.0 Hardening |
| :--- | :---: | :---: | :--- | :---: | :--- | :--- |
| **`train-sft-lora`** | `job` | `training` | `L4 → A100 → G4 → T4` | 15 GB | `./runs/<job_id>/output/` (PEFT adapter, tokenizer, `metrics.json`) | Zero-CU pre-flight JSONL validation; SM ≥ 8 `bf16` guard (prevents PyTorch 2.14 T4 SM 7.5 BF16 GEMM failure); `compute_dtype` + `prepare_model_for_kbit_training` fp16/fp32 `GradScaler` safety; `transformers` 5.x + TRL SFTTrainer compat |
| **`train-script`** | `job` | `training` | `T4 → L4 → A100 → G4` | 12 GB | `./runs/<job_id>/output/` (synced from `/content/output`) | Streams local script/project (`--project`), data (`--data`), and `requirements.txt` over SSH `tar`; parses JSON stdout progress lines into live SSE metrics |
| **`image-flux`** | `service` | `image` | `L4 → A100 → G4 → T4` | 15 GB | `POST /v1/images/generations` (archives PNG to `./outputs/images/`) | Runs `FLUX.1-schnell` on ≥20 GB VRAM + `HF_TOKEN`; auto-falls back to `stabilityai/sdxl-turbo` (`variant="fp16"`) when ungated/low-VRAM; SM ≥ 8 `bf16` guard + `/tmp/colab_forge_worker.pid` |
| **`voice-tts`** | `service` | `tts` | `T4 → L4` | 8 GB | `POST /v1/audio/speech` (archives WAV to `./outputs/audio/`) | Kokoro-82M (`24 kHz` WAV) with auto-installed `espeak-ng` phonemizer and graceful `espeak-ng` fallback |
| **`whisper-stt`** | `service` | `stt` | `T4 → L4` | 4 GB | `POST /v1/audio/transcriptions`, `GET /v1/models` (archives JSON to `./outputs/transcripts/`) | Decodes & resamples audio to 16 kHz mono float32 numpy (bypasses PyAV `metadata_errors` crash); startup `libcublas.so.12` check with automatic GPU `transformers` Whisper ASR fallback on CUDA 13.0+ |
| **`llm-serve`** | `service` | `llm` | `G4 → A100 → L4` | 20 GB | `POST /v1/chat/completions`, `GET /v1/models` | Uses vLLM OpenAI server when available; skips `vllm` install on Python 3.13+ to preserve Colab's PyTorch 2.14 / CUDA 13.0 and launches the built-in FastAPI + `transformers` OpenAI server (streaming & non-streaming) with SM ≥ 8 `bf16` guard |

---

## Live Verification Results

All 6 built-in recipes, real idle auto-teardown, Web Studio, and the 13-tool MCP surface were verified end-to-end against live Google Colab GPUs (`google-colab-cli v0.8.0`, Python 3.13, PyTorch 2.14, CUDA 13.0):

- **Total Compute Units Consumed:** **`0.16 CU`** (`999.82 CU → 999.66 CU`, well below the `2.0 CU` verification budget)
- **Zero-Leak Cleanup Verified After Every Test:** `Usage rate: 0.00/hr`, `Active assignments: 0`, no lingering Colab sessions

| # | Live Test | Result | Verified Outcome |
| :-: | :--- | :---: | :--- |
| 1 | **LoRA Training (`train-sft-lora`)** | PASS | 4-bit QLoRA (`Qwen/Qwen2.5-0.5B-Instruct`, `examples/sample_sft.jsonl`, 5 steps on T4): live loss `4.7054 → 2.5196` (`vram=0.7GB`), downloaded `adapter_model.safetensors` (35.2 MB) + `adapter_config.json` + tokenizer + `metrics.json`, auto-stopped VM (`0.00/hr`) |
| 2 | **Voice TTS (`voice-tts`) + Real Idle Auto-Teardown** | PASS | Synthesized valid 93,644-byte `RIFF/WAVE` on T4 with `--idle-timeout 25`; after 40s idle, adaptive watchdog auto-terminated the T4 VM (`0` active assignments, `0.00/hr`) |
| 3 | **Audio Transcription (`whisper-stt`)** | PASS | Transcribed Test 2's 1.95s WAV via GPU `transformers` Whisper ASR fallback on CUDA 13.0, archived transcript JSON under `./outputs/transcripts/`, stopped cleanly (`0.00/hr`) |
| 4 | **Image Generation (`image-flux`)** | PASS | Auto-fell back to `stabilityai/sdxl-turbo` (`variant="fp16"`) on T4, generated valid 219,900-byte PNG archived under `./outputs/images/`, stopped cleanly (`0.00/hr`) |
| 5 | **LLM Serving (`llm-serve`)** | PASS | Served `Qwen/Qwen2.5-0.5B-Instruct` on T4 via FastAPI + `transformers` OpenAI server (ready in 43s), returned exact chat completion (`44` tokens), stopped cleanly (`0.00/hr`) |
| 6 | **Daemon + Web Studio + MCP + Tray Smoke Check** | PASS (`0 CU`) | Verified `GET /api/health`, `GET /api/tray-summary`, `GET /api/doctor`, `GET /` (React 19 Web Studio), and `POST /mcp` (`initialize`, `tools/list` returning all 13 tools, `tools/call` `colab_status`) |

---

## Empirical Colab Runtime & Compute Unit Table

Measured live against Google Colab Pro/Pro+ (`google-colab-cli` + OpenSSH proxy):

| Runtime | Boot Time | Live Burn Rate | Verified Hardware | `/content` Disk |
| :--- | :---: | :---: | :--- | :---: |
| **CPU** | ~5s | `0.08 CU/hr` | Standard CPU, 12 GiB RAM | — |
| **T4** | ~10s | `1.24 CU/hr` | Tesla T4 (15.4 GiB VRAM), 12 GiB RAM | 235.6 GB free |
| **L4** | ~11s | `2.33 CU/hr` | NVIDIA L4 (23.0 GiB VRAM), 52 GiB RAM | 235.6 GB free |
| **A100** | ~4s | `8.16 CU/hr` | A100-SXM4 (40.9 GiB VRAM), 83 GiB RAM | 236 GB free |
| **G4** | *(capacity-dependent)* | `~10.05 CU/hr` | RTX PRO 6000 Blackwell (96 GiB VRAM), 176 GiB RAM | 236 GB |
| **H100** | *(capacity-dependent)* | `~18.05 CU/hr` | NVIDIA H100 (80 GiB VRAM), 176 GiB RAM | 236 GB |

---

## Desktop Tray App (macOS & Linux, Tauri v2)

`app/` packages the `colab-forge` daemon, compiled React 19 Web Studio (`web/dist/`), and a SHA-256-verified Node.js 22 LTS sidecar into a native **Tauri v2** menu-bar / system-tray application:

- **Live 5s CU Status Badge:** Polls `GET /api/tray-summary` every 5 seconds (`Idle · 999.7 CU (0.00/hr)` or `Active · 1 GPU · 2.33 CU/hr · 8m left`).
- **Native Web Studio Window:** Opens or focuses a `1280×820` window (min `900×600`, remembers window bounds). Closing the window keeps the tray app and daemon alive in the background.
- **Instant Stop All GPUs Kill Switch:** Calls `POST /api/sessions/stop-all` directly from the menu bar to terminate active Colab VMs and SSH tunnels immediately.
- **Copy MCP Endpoint:** Copies `http://127.0.0.1:<port>/mcp` to the clipboard in one click.
- **Connect a client ▸ Submenu:** One-click connect/disconnect with checkmarks for Claude Code, Cursor, Codex, and Claude Desktop (backed by `colab-forge connect` with automatic `.bak` backups).
- **Start at login:** Toggles OS autostart via `tauri-plugin-autostart` (macOS LaunchAgent / Linux XDG autostart).
- **Troubleshoot ▸:** **Restart Daemon**, **Run Doctor**, and **Show Logs** (`~/.config/colab-forge/logs/daemon.log`).
- **Graceful `SIGTERM` Shutdown:** Quitting sends `SIGTERM` to the sidecar daemon and waits for active Colab GPUs and SSH tunnels to shut down cleanly before exit.

### Build & Launch
```bash
# Build TS + Web Studio + Tauri v2 bundle (embeds latest dist/ and web/dist/)
pnpm build && pnpm app:build

# Launch on macOS
open "app/src-tauri/target/release/bundle/macos/Colab Forge.app"
```
On Linux, `pnpm app:build` produces `.deb` and `.AppImage` bundles under `app/src-tauri/target/release/bundle/`. See [app/README.md](app/README.md) for full prerequisites, dev mode (`cd app && npm run dev`), and Linux packaging notes.

---

## Connect AI Coding Clients

`colab-forge connect` safely injects the Streamable HTTP MCP server entry (`http://127.0.0.1:7860/mcp`) into your client's config file, preserves existing servers, and creates a `.bak` backup before editing:

```bash
# Preview changes without modifying disk
colab-forge connect claude-code --dry-run

# Configure your client
colab-forge connect claude-code
colab-forge connect cursor
colab-forge connect codex
colab-forge connect claude-desktop

# Remove cleanly later
colab-forge connect cursor --remove
```

### Run at Login (CLI OS Service)
```bash
colab-forge service install    # macOS LaunchAgent or Linux systemd --user unit
colab-forge service status
colab-forge service uninstall
```

---

## Custom Recipe Authoring & Dataset Pre-Flight

### YAML Recipes (No TypeScript Required)
Copy [`examples/custom-recipe.yaml`](examples/custom-recipe.yaml) into `~/.config/colab-forge/recipes/*.yaml` to register a custom GPU service or batch training job. Template variables (`{{sessionName}}`, `{{gpu}}`, `{{vramGb}}`, `{{remotePort}}`, `{{idleTimeoutSec}}`, `{{remoteWorkDir}}`, `{{remoteOutputDir}}`, `{{params.<name>}}`) are interpolated automatically, and `colab-forge recipes` discovers new files alongside the 6 built-ins.

```bash
mkdir -p ~/.config/colab-forge/recipes
cp examples/custom-recipe.yaml ~/.config/colab-forge/recipes/custom-embeddings.yaml
colab-forge recipes
```

### TypeScript Recipe Plugin API (`colab-forge/recipe`)
For programmatic recipes with custom Zod parameter validation, progress parsing, upload specs, or zero-CU pre-flight checks, import from the zero-side-effect `colab-forge/recipe` export (`defineRecipe`, `PreflightValidationError`, `z`, `GPU_TIERS`, `DEFAULT_REMOTE_PORT`).

### Instant LoRA Smoke Tests & Pre-Flight Validation
Use [`examples/sample_sft.jsonl`](examples/sample_sft.jsonl) (20 clean chat-format `messages` records) to verify QLoRA fine-tuning end-to-end in under two minutes. Before provisioning any Colab GPU, `train-sft-lora` and `POST /api/preflight/dataset` validate local JSONL files (`text`, `messages`, or `instruction`/`output` records) and fail fast with HTTP `400` (`PREFLIGHT_FAILED`) on missing files or malformed lines — consuming **0 CUs**.

---

## CLI Reference

| Command | Description |
| :--- | :--- |
| `colab-forge doctor` | Verify Node >=22, `colab` CLI, OAuth, live CU balance, and Ed25519 SSH key |
| `colab-forge start [--port 7860] [--idle-timeout <sec>] [--open]` | Start loopback daemon (Web Studio, MCP server, OpenAI gateway) with optional idle-timeout override |
| `colab-forge status [--port 7860]` | Show live CU balance, burn rate, active GPUs, countdowns, and recent jobs |
| `colab-forge recipes` | List all 6 built-in recipes and custom `~/.config/colab-forge/recipes/*.yaml` recipes with GPU chains & CU/hr |
| `colab-forge train lora --dataset <pathOrId> [--model <id>] [--gpu <list>] [--steps <n>] ...` | Run QLoRA/LoRA fine-tuning with pre-flight validation, live streaming metrics, checkpoint sync, and auto-stop |
| `colab-forge train script <entrypoint> [--project <dir>] [--data <dir>] [--gpu <list>] ...` | Upload and run any local Python training script/project with `/content/output` sync and auto-stop |
| `colab-forge up <recipe> [--gpu <list>] [--idle <sec>] [--port 7860]` | Warm up a service recipe (`image-flux`, `voice-tts`, `whisper-stt`, `llm-serve`, or custom YAML) |
| `colab-forge generate <image\|speech\|transcribe\|chat> ...` | Run GenAI inference via the local `/v1/*` gateway (lazy-booting the GPU service if idle) |
| `colab-forge jobs <list\|status\|logs\|cancel> [jobId]` | Inspect or cancel training jobs (`list`/`status`/`logs` fall back to local StateStore when daemon is offline) |
| `colab-forge dashboard [--port 7860] [--print]` | Open (or print with `--print`) the local Web Studio dashboard URL |
| `colab-forge stop [name \| --all]` | Stop one or all active Colab GPU sessions and close their SSH tunnels |
| `colab-forge connect <claude-code\|cursor\|codex\|claude-desktop> [--dry-run \| --remove]` | Safely inject or remove the `colab-forge` MCP server config with `.bak` backup |
| `colab-forge service <install\|status\|uninstall>` | Manage macOS LaunchAgent / Linux `systemd --user` background service |

---

See [docs/architecture.md](docs/architecture.md) for system internals, MCP tool catalog, and HTTP/SSE API contracts.
