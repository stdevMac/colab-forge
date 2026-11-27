# colab-forge Architecture

`colab-forge` separates a lightweight, loopback-only **TypeScript/Node 22 local control plane** from ephemeral **Python/CUDA GPU workers** running on Google Colab VMs over OpenSSH, wrapped in a native **Tauri v2 desktop tray app** for macOS and Linux.

## System Overview

```mermaid
flowchart TD
    subgraph Desktop["Phase 2 (Shipped): Native Tray App (Tauri v2, app/)"]
        TRAY["Menu Bar / System Tray Shell\n5s /api/tray-summary badge\nStop All GPUs Kill Switch\nConnect Client & Autostart"]
        WIN["Native Web Studio Window\n1280x820 (min 900x600)"]
    end

    subgraph Surfaces["Client Surfaces"]
        CLI["CLI (colab-forge)\ndoctor / start / status / recipes / train\nup / generate / jobs / dashboard / stop / connect / service"]
        WEB["React 19 + Vite Web Studio\nhttp://127.0.0.1:7860"]
        MCP["Streamable HTTP MCP (13 Tools)\nhttp://127.0.0.1:7860/mcp"]
        OAI["OpenAI-Compatible Gateway\n/v1/models, /v1/images/generations\n/v1/audio/speech, /v1/audio/transcriptions\n/v1/chat/completions"]
        PLUGIN["Agent Plugin & Skill\nplugin/skills/colab-forge/SKILL.md"]
    end

    subgraph Daemon["Local Daemon (Node 22 + Express, Loopback-Only)"]
        API["HTTP & SSE Router\n/api/*, /v1/*, /mcp, /outputs/*"]
        PRE["Pre-Flight Validator\nPreflightValidationError & /api/preflight/dataset"]
        REG["RecipeRegistry\n6 Built-in TS + ~/.config/colab-forge/recipes/*.yaml"]
        ORCH["Orchestrator\nSingle-Flight Lazy Boot, GPU Fallback\nJob Runner, 10s PID Fail-Fast Health"]
        GUARD["CostGuard & Adaptive IdleWatchdog\nBalance Floor, Max Session Cap\n2s-15s Adaptive Sweep"]
        STORE["StateStore\nAtomic JSON persistence"]
        TUN["SSHTunnelManager\nSelf-healing ssh -N -L + Ed25519"]
    end

    subgraph Providers["ComputeProvider Interface"]
        COLAB["ColabCliProvider\ncolab new/stop/usage + OpenSSH ProxyCommand"]
        MOCK["MockComputeProvider\nDeterministic Zero-CU Vitest Suite"]
    end

    subgraph Remote["Ephemeral Colab Cloud VM (Python 3.13 + PyTorch 2.14 + CUDA 13.0)"]
        SSHD["Colab sshd (/colab/ssh)"]
        WORKER["Remote Worker (127.0.0.1:8090+)\nFastAPI / vLLM / Whisper / Kokoro / Diffusers\nOR Training Script (/tmp/colab_forge_worker.pid)"]
        RWD["In-VM Fail-Safe Watchdog\n/tmp/colab_forge_last_hit"]
    end

    TRAY -->|"Supervises Node 22 sidecar (SIGTERM teardown)"| API
    TRAY --> WIN
    WIN --> WEB
    CLI --> API
    WEB --> API
    MCP --> ORCH
    PLUGIN -.-> MCP
    OAI --> API

    API --> PRE
    API --> ORCH
    ORCH --> PRE
    ORCH --> REG
    ORCH --> GUARD
    ORCH --> STORE
    ORCH --> TUN
    ORCH --> Providers
    COLAB -->|"colab new/stop/usage"| Remote
    TUN <-->|"ssh -N -L 127.0.0.1:P:127.0.0.1:8090"| SSHD
    SSHD <--> WORKER
    RWD -.-> WORKER
```

---

## Built-in Recipes (6) & Extensibility

`RecipeRegistry` registers **6 built-in TypeScript recipes** alongside user-authored YAML recipes from `~/.config/colab-forge/recipes/*.yaml` (and TypeScript plugins importing `colab-forge/recipe`):

| Recipe ID | Kind | Capability | Default GPU Chain | Remote Port / Output | Hardening Highlights |
| :--- | :---: | :---: | :--- | :--- | :--- |
| `train-sft-lora` | `job` | `training` | `L4 → A100 → G4 → T4` | `/content/output` → `./runs/<id>/output/` | Zero-CU pre-flight JSONL check (`PreflightValidationError`), SM ≥ 8 `bf16` guard, `prepare_model_for_kbit_training` fp16/fp32 `GradScaler` safety on T4 (SM 7.5), `transformers` 5.x + TRL compat |
| `train-script` | `job` | `training` | `T4 → L4 → A100 → G4` | `/content/output` → `./runs/<id>/output/` | Uploads local script/project + optional `/content/data` + `requirements.txt`, streams JSON stdout progress metrics |
| `image-flux` | `service` | `image` | `L4 → A100 → G4 → T4` | `127.0.0.1:8090` (`/v1/images/generations`) | FLUX.1-schnell (≥20 GB + `HF_TOKEN`) with auto-fallback to `stabilityai/sdxl-turbo` (`variant="fp16"`), SM ≥ 8 `bf16` guard, writes `/tmp/colab_forge_worker.pid` |
| `voice-tts` | `service` | `tts` | `T4 → L4` | `127.0.0.1:8090` (`/v1/audio/speech`) | Kokoro-82M `24 kHz` WAV synthesis with `espeak-ng` phonemizer and fallback |
| `whisper-stt` | `service` | `stt` | `T4 → L4` | `127.0.0.1:8090` (`/v1/audio/transcriptions`) | Pre-decodes & resamples audio to 16 kHz mono float32 numpy (bypassing PyAV `metadata_errors`), checks `libcublas.so.12` via `ctypes.CDLL`, falls back to GPU `transformers` Whisper ASR on CUDA 13.0+ |
| `llm-serve` | `service` | `llm` | `G4 → A100 → L4` | `127.0.0.1:8090` (`/v1/chat/completions`) | vLLM OpenAI server when available; skips `vllm` install on Python 3.13+ to preserve PyTorch 2.14 / CUDA 13.0 and runs built-in FastAPI + `transformers` OpenAI server (streaming + non-streaming), writes `/tmp/colab_forge_worker.pid` |

---

## SSH-First Rationale & Worker Health Diagnostics

Empirical verification against `google-colab-cli v0.8.0` established several hard constraints that directly shaped `ColabCliProvider` and `Orchestrator`:

1. **No `colab exec` for orchestration:** Back-to-back `colab exec` calls trigger a `RuntimeError: Connection was lost.` hang before `runtime.stop()` returns. Instead, **all remote provisioning, script execution, file sync, and port forwarding run exclusively over OpenSSH** using `ProxyCommand="colab --config <sessions.json> ssh --proxy-mode -s <session> -i <ed25519>"`.
2. **Dedicated Ed25519 identity:** `colab-forge` generates and manages `~/.config/colab-forge/id_ed25519` (`0600`) automatically so users never hit missing-key errors or rejected RSA keys.
3. **Isolated session state:** Every `colab` invocation passes `--config ~/.config/colab-forge/sessions.json` so daemon-managed VMs never collide with a user's manual `colab` sessions.
4. **Streaming `tar` over SSH:** Dataset uploads (`uploadPath`) and checkpoint downloads (`downloadPath`) pipe `tar -czf -` directly over SSH for fast multi-file transfer with zero extra tools.
5. **Loopback-only tunnels (`ssh -N -L`):** Remote workers bind strictly to `127.0.0.1:8090+` (never `:8080`, which Colab reserves) and are forwarded exclusively to `127.0.0.1:<localPort>`. No public URLs, ngrok, or Cloudflare tunnels are ever exposed.
6. **Orchestrator-owned retries (`COLAB_CLI_ASSIGN_RETRIES=0`):** `ColabCliProvider` disables internal CLI retries, strips Rich traceback box characters, and classifies errors cleanly:
   - Hard-stop (`400/401/403/412/429`, auth/quota) → fail immediately.
   - Transient capacity (`502/503/504`, `Service Unavailable`) → advance down the GPU fallback chain (`G4 → A100 → L4 → T4`).
   - Never pass `--high-mem` for `G4` or `L4` (rejected by Colab backend).
7. **Cold-start resilience & PID fail-fast health diagnostics:**
   - The local HTTP server disables Node's default request timeout (`server.requestTimeout = 0`) so lazy-boot cold starts and multi-GB Hugging Face weight downloads never disconnect prematurely.
   - `Orchestrator.waitForHealth()` polls `/health` for up to `300s` (`DEFAULT_HEALTH_TIMEOUT_MS = 300_000`) while checking remote worker PID liveness (`/tmp/colab_forge_worker.pid`) every `10s`. If the worker process exits before becoming healthy, the orchestrator fails fast and surfaces the last 40 lines of `/tmp/colab_forge_worker.log` (and tails 30 lines on timeout) before tearing down the VM.
8. **macOS sleep prevention:** While active billable GPU sessions > 0, `ColabCliProvider` spawns `caffeinate -i -w <pid>` on macOS so a sleeping laptop never strands a running tunnel.

---

## Pre-Flight Validation, CostGuard & Two-Layer Watchdog

Protecting the user's Google AI Compute Unit (CU) balance is enforced at every stage — before provisioning, during execution, and on teardown:

### Zero-CU Pre-Flight Validation
- `RecipePlugin.preflight()` runs **before** any Colab VM is allocated.
- `train-sft-lora` validates local `.jsonl` datasets line-by-line (non-empty file, valid JSON objects, supported `text`, `messages`, or `instruction`/`output` schema) and throws `PreflightValidationError` (`statusCode = 400`, `code = "PREFLIGHT_FAILED"`).
- Web Studio and CLI callers can also invoke `POST /api/preflight/dataset` directly for instant dataset validation without touching Colab.

### Layer 1: Local Daemon Controls (`CostGuard` + `Orchestrator`)
- **Pre-flight Balance Floor (`balanceFloorCu`, default `5 CU`):** Refuses to provision new GPUs if `balanceCu <= balanceFloorCu`. Usage lookups are cached with a 15s TTL to avoid hammering `colab usage`.
- **Single-Flight Lazy Boot:** Concurrent requests to `/v1/images/generations`, `/v1/audio/speech`, `/v1/audio/transcriptions`, or `/v1/chat/completions` coalesce onto a single VM provision/bootstrap promise per recipe.
- **Per-Session Spend Cap (`maxSessionCu`, default `25 CU`):** The watchdog estimates spend from elapsed wall time × verified tier CU/hr and stops any session exceeding the cap.
- **Adaptive Idle Auto-Stop (`defaultServiceIdleSec`, default `600s`, configurable via `--idle-timeout <sec>`):** Every proxied OpenAI request calls `touchSession(name)` to refresh `lastActivityAt`. The watchdog runs every `15s` by default and automatically adapts to `2s–15s` (`Math.min(15_000, Math.max(2_000, policyIdleSec * 200))`) when `defaultServiceIdleSec < 60s` so short timeouts tear down promptly. Once idle for `idleTimeoutSec`, the watchdog closes the SSH tunnel and runs `colab stop`.
- **Unconditional Training Teardown:** Every `job` workload (`train-sft-lora`, `train-script`) wraps execution in `try { ... } finally { await provider.stop(sessionName); }` so the VM stops immediately after checkpoint download — on success, failure, or cancellation — unless `keepAlive: true` is explicitly passed.
- **Graceful Daemon Exit (`stopOnDaemonExit: true`):** `SIGINT`/`SIGTERM` triggers `orchestrator.shutdown()`, tearing down tunnels and managed Colab VMs before process exit.

### Layer 2: In-VM Fail-Safe Watchdog (`recipes/shared/remote-watchdog.ts`)
- Every remote service worker writes request timestamps to `/tmp/colab_forge_last_hit` and runs a daemon watchdog thread.
- If the local laptop loses power, crashes, or disconnects abruptly, the remote worker self-exits cleanly after `idleTimeoutSec + 180s` so the remote process doesn't stay pinned indefinitely.

---

## Streamable HTTP MCP Server (13 Tools)

Mounted at `POST / GET / DELETE /mcp` using the `@modelcontextprotocol/server` v2 stateless handler + `@modelcontextprotocol/node` adapter (4 MiB JSON body limit):

| Tool | Purpose |
| :--- | :--- |
| `colab_status` | Live CU balance, burn rate, active sessions with idle countdowns, cost policy, and recent jobs |
| `list_recipes` | List all built-in and custom YAML recipes (optional `capability` filter) |
| `start_training_lora` | Submit async `train-sft-lora` QLoRA/LoRA job (with pre-flight validation & auto-stop) |
| `start_training_script` | Submit async `train-script` custom Python script/project job |
| `get_job_status` | Inspect job state, live loss/step metrics, artifact path, and recent logs |
| `cancel_job` | Abort a queued/running training job and immediately stop its Colab VM |
| `generate_image` | Lazy-boot `image-flux`, generate image, archive PNG to `./outputs/images/` |
| `generate_speech` | Lazy-boot `voice-tts`, synthesize speech, archive WAV to `./outputs/audio/` |
| `transcribe_audio` | Lazy-boot `whisper-stt` (`audioPath` or `audioBase64`), archive transcript JSON to `./outputs/transcripts/` |
| `chat_completion` | Lazy-boot `llm-serve`, run OpenAI-compatible chat completion |
| `extend_session` | Extend an active service session's idle auto-stop countdown |
| `stop_session` | Stop a specific active GPU session and close its SSH tunnel |
| `stop_all_sessions` | Global kill switch: stop all active GPU sessions and cancel active jobs |

---

## Phase 2 Desktop Tray App (`app/`, Shipped)

The native **Tauri v2** desktop shell (`app/src-tauri/`) wraps the exact same daemon and compiled `web/dist/` bundle with zero core rewrites:

- **Bundled Node 22 LTS Sidecar:** `app/scripts/build-payload.mjs` bundles `dist/`, `web/dist/`, `plugin/`, production `node_modules`, and a SHA-256-verified Node.js 22 LTS binary into the app resources.
- **Supervised Loopback Lifecycle:** Spawns the daemon on `127.0.0.1:<port>`, probes `GET /api/health`, streams rotating logs (`5 MB × 3`) to `~/.config/colab-forge/logs/daemon.log`, and sends graceful `SIGTERM` on quit so active Colab GPUs and SSH tunnels terminate cleanly.
- **Live Tray UX:** Polls `GET /api/tray-summary` every 5 seconds to update the menu-bar CU badge, exposes **Open Web Studio** (`1280×820` native window with persisted bounds), **Stop All GPUs**, **Copy MCP Endpoint**, **Connect a client ▸** (Claude Code, Cursor, Codex, Claude Desktop), **Start at login** (`tauri-plugin-autostart`), and **Troubleshoot ▸** (Restart Daemon, Run Doctor, Show Logs).
- **Bundle Outputs:** macOS ad-hoc signed `.app` (`LSUIElement=true`) at `app/src-tauri/target/release/bundle/macos/Colab Forge.app`, plus Linux `.deb` and `.AppImage` packages.

---

## Daemon HTTP & OpenAI Gateway Contract

The local Express server (`src/server.ts`) enforces strict loopback binding (`127.0.0.1`, `localhost`, or `::1`) and exposes:

| Endpoint | Purpose |
| :--- | :--- |
| `GET /api/health` | Sidecar readiness probe (`{ ok: true, service, version, uptimeSec }`) |
| `GET /api/tray-summary` | Lightweight 5s tray poll (`status`, `balanceCu`, `burnRateCuHr`, `activeSessionsCount`, `activeJobsCount`, `sessions`, `checkedAt`) |
| `GET /api/status` | Full daemon snapshot (`usage`, `sessions`, `jobs`, `policy`, `version`, `port`, `uptimeSec`) |
| `GET /api/doctor` | Environment, `colab` CLI, OAuth, and live CU balance diagnostics |
| `GET /api/recipes` | Serialized built-in (6) + custom YAML recipe specs |
| `POST /api/preflight/dataset` | Zero-CU JSONL / Hugging Face dataset validation (`{ ok, isLocal, lineCount, format, error }`) |
| `GET /api/policy` / `PUT /api/policy` | Read or update runtime `CostPolicy` (`balanceFloorCu`, `maxSessionCu`, `defaultServiceIdleSec`, etc.) |
| `POST /api/sessions/:recipeId/start` | Warm up a service recipe on demand |
| `POST /api/sessions/:name/extend` | Extend idle auto-stop window (`{ extraSeconds }`) |
| `POST /api/sessions/:name/stop` | Stop a single GPU session |
| `POST /api/sessions/stop-all` | Global **Stop All GPUs** kill switch |
| `POST /api/jobs` / `GET /api/jobs` / `GET /api/jobs/:id` | Submit and inspect async training jobs |
| `GET /api/jobs/:id/events` | Server-Sent Events (SSE) stream of state changes, stdout/stderr logs, and live parsed loss metrics |
| `POST /api/jobs/:id/cancel` | Abort running job and tear down its VM |
| `GET /v1/models` | OpenAI-compatible list of available service recipes |
| `POST /v1/images/generations` | OpenAI image proxy (archives PNG to `./outputs/images/`) |
| `POST /v1/audio/speech` | OpenAI TTS proxy (archives WAV to `./outputs/audio/` + `X-Colab-Forge-Local-Path` header) |
| `POST /v1/audio/transcriptions` | OpenAI STT proxy accepting multipart `file` (up to 50 MB), JSON `audio_base64`, or `filePath` (archives JSON to `./outputs/transcripts/` + `X-Colab-Forge-Local-Path` header) |
| `POST /v1/chat/completions` | OpenAI chat proxy (JSON & SSE streaming) |
| `POST / GET / DELETE /mcp` | Streamable HTTP MCP server (13 tools) for AI coding agents |
