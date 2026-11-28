# colab-forge Architecture

[Home](../README.md) · [Getting Started](getting-started.md) · [Recipes](recipes.md) · [MCP & AI Agents](mcp-and-agents.md) · **Architecture** · [Desktop App](../app/README.md)

`colab-forge` separates a lightweight, loopback-only **TypeScript/Node 22 local control plane** from ephemeral **Python/CUDA GPU workers** running on Google Colab VMs over OpenSSH, wrapped in a native **Tauri v2 desktop tray app** for macOS and Linux.

## System Overview

```mermaid
flowchart TD
    subgraph Desktop["Native Tray App (Tauri v2, app/)"]
        TRAY["Menu Bar / System Tray Shell\n5s /api/tray-summary badge\nStop All GPUs Kill Switch\nConnect Client & Autostart"]
        WIN["Native Web Studio Window\n1340x860 (min 960x640)"]
    end

    subgraph Surfaces["Client Surfaces"]
        CLI["CLI (colab-forge)\ndoctor / start / status / recipes / train\nup / generate (8 modalities) / jobs / dashboard / stop / connect / service"]
        WEB["React 19 + Vite Web Studio\nhttp://127.0.0.1:7860"]
        MCP["Streamable HTTP MCP (17 Tools)\nhttp://127.0.0.1:7860/mcp"]
        OAI["OpenAI-Compatible Gateway\n/v1/models, /v1/images/generations\n/v1/audio/speech, /v1/audio/transcriptions\n/v1/chat/completions, /v1/embeddings"]
        PLUGIN["Agent Plugin & Skill\nplugin/skills/colab-forge/SKILL.md"]
    end

    subgraph Daemon["Local Daemon (Node 22 + Express, Loopback-Only)"]
        API["HTTP & SSE Router\n/api/*, /api/events, /v1/*, /mcp, /outputs/*\nOptional Bearer Auth (COLAB_FORGE_AUTH_TOKEN)"]
        PRE["Streaming Pre-Flight Validator\nPreflightValidationError & /api/preflight/dataset"]
        REG["RecipeRegistry\n10 Built-in TS + ~/.config/colab-forge/recipes/*.yaml"]
        ORCH["Orchestrator\nSingle-Flight Lazy Boot, GPU Fallback\nJob Runner, Secrets Vault & Orphan Tracking"]
        GUARD["CostGuard & Adaptive IdleWatchdog\nBalance Floor, Max Session Cap\nBounded Policy & 2s-15s Sweep"]
        STORE["StateStore & SecretsStore\nAtomic 0600 JSON persistence"]
        TUN["SSHTunnelManager\nSelf-healing ssh -N -L + Ed25519"]
    end

    subgraph Providers["ComputeProvider Interface"]
        COLAB["ColabCliProvider\ncolab new/stop/usage + OpenSSH ProxyCommand"]
        MOCK["MockComputeProvider\nZero-CU Vitest & COLAB_FORGE_PROVIDER=mock"]
    end

    subgraph Remote["Ephemeral Colab Cloud VM (Python 3.13 + PyTorch 2.14 + CUDA 13.0)"]
        SSHD["Colab sshd (/colab/ssh)"]
        WORKER["Remote Worker (127.0.0.1:8090+)\nFastAPI / vLLM / Whisper / Kokoro / Diffusers / MusicGen / Video / VLM / Embed\nOR Training Script (/tmp/colab_forge_worker.pid)"]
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

## Built-in Recipes (10) & Extensibility

`RecipeRegistry` registers **10 built-in TypeScript recipes** alongside user-authored YAML recipes from `~/.config/colab-forge/recipes/*.yaml` (and TypeScript plugins importing `colab-forge/recipe`):

| Recipe ID | Kind | Capability | Default GPU Chain | Remote Port / Output | Hardening Highlights |
| :--- | :---: | :---: | :--- | :--- | :--- |
| `train-sft-lora` | `job` | `training` | `L4 → A100 → G4 → T4` | `/content/output` → `./runs/<id>/output/` | Zero-CU streaming pre-flight check (`PreflightValidationError`), SM ≥ 8 `bf16` guard, `prepare_model_for_kbit_training` fp16/fp32 `GradScaler` safety on T4 (SM 7.5), `transformers` 5.x + TRL compat |
| `train-script` | `job` | `training` | `T4 → L4 → A100 → G4` | `/content/output` → `./runs/<id>/output/` | Uploads local script/project to `/content/colab-forge/jobs/<jobId>` + optional `/content/data` + `requirements.txt`, streams JSON stdout progress metrics |
| `image-flux` | `service` | `image` | `L4 → A100 → G4 → T4` | `127.0.0.1:8090` (`/v1/images/generations`) | FLUX.1-schnell (≥20 GB + `HF_TOKEN`) with auto-fallback to `stabilityai/sdxl-turbo` (`variant="fp16"`), SM ≥ 8 `bf16` guard |
| `voice-tts` | `service` | `tts` | `T4 → L4` | `127.0.0.1:8090` (`/v1/audio/speech`) | Kokoro-82M `24 kHz` WAV synthesis with `espeak-ng` phonemizer and fallback |
| `whisper-stt` | `service` | `stt` | `T4 → L4` | `127.0.0.1:8090` (`/v1/audio/transcriptions`) | Pre-decodes & resamples audio to 16 kHz mono float32 numpy, checks `libcublas.so.12` via `ctypes.CDLL`, falls back to GPU `transformers` Whisper ASR on CUDA 13.0+ |
| `llm-serve` | `service` | `llm` | `G4 → A100 → L4 → T4` | `127.0.0.1:8090` (`/v1/chat/completions`) | vLLM OpenAI server when available; skips `vllm` install on Python 3.13+ to preserve PyTorch 2.14 / CUDA 13.0 and runs built-in FastAPI + `transformers` OpenAI server (streaming + non-streaming) |
| `music-gen` | `service` | `music` | `T4 → L4` | `127.0.0.1:8090` (`/api/generate/music`) | Meta MusicGen text-to-music WAV synthesis streamed directly to `./outputs/music/` |
| `video-gen` | `service` | `video` | `L4 → A100 → G4` | `127.0.0.1:8090` (`/api/generate/video`) | Diffusers text-to-video MP4 generation streamed directly to `./outputs/videos/` |
| `vision-vlm` | `service` | `vision` | `L4 → T4 → A100 → G4` | `127.0.0.1:8090` (`/api/generate/vision`) | Qwen2.5-VL multimodal image analysis (`imagePath` or `imageBase64`) |
| `embed-serve` | `service` | `embeddings` | `T4 → L4` | `127.0.0.1:8090` (`/v1/embeddings`) | Sentence-Transformers OpenAI-compatible dense vector embeddings with L2 normalization |

---

## SSH-First Rationale & Worker Health Diagnostics

Empirical verification against `google-colab-cli v0.8.0` established several hard constraints that directly shaped `ColabCliProvider` and `Orchestrator`:

1. **No `colab exec` for orchestration & OpenSSH `ControlMaster` multiplexing:** Back-to-back `colab exec` calls trigger a `RuntimeError: Connection was lost.` hang before `runtime.stop()` returns. Instead, **all remote provisioning, script execution, file sync, live worker log tailing, and port forwarding run exclusively over OpenSSH** using `ProxyCommand="colab --config <sessions.json> ssh --proxy-mode -s <session> -i <ed25519>"` with per-session `ControlMaster=auto` (`ControlPersist=120s`, `0700` socket dir) to reuse one persistent connection without hitting single-slot 429 limits.
2. **Session state persistence & restart re-attachment:** Active `SessionRecord` metadata is persisted atomically to `state/sessions.json` (`0600`, symlink-safe). On daemon startup, `Orchestrator.init()` reconciles persisted sessions against `provider.listSessions()`, re-attaching tunnels for live healthy sessions and surfacing any unreachable VMs cleanly via orphan tracking.
3. **Dedicated Ed25519 identity:** `colab-forge` generates and manages `~/.config/colab-forge/id_ed25519` (`0600`) automatically so users never hit missing-key errors or rejected RSA keys.
4. **Isolated session state:** Every `colab` invocation passes `--config ~/.config/colab-forge/sessions.json` so daemon-managed VMs never collide with a user's manual `colab` sessions.
5. **Streaming `tar` over SSH:** Dataset uploads (`uploadPath`) and checkpoint downloads (`downloadPath`) pipe `tar -czf -` directly over SSH for fast multi-file transfer with zero extra tools.
6. **Loopback-only tunnels (`ssh -N -L`):** Remote workers bind strictly to `127.0.0.1:8090+` (never `:8080`, which Colab reserves) and are forwarded exclusively to `127.0.0.1:<localPort>`. No public URLs, ngrok, or Cloudflare tunnels are ever exposed.
7. **Orchestrator-owned retries (`COLAB_CLI_ASSIGN_RETRIES=0`):** `ColabCliProvider` disables internal CLI retries, strips Rich traceback box characters, and classifies errors cleanly:
   - Hard-stop (`400/401/403/412/429`, auth/quota) → fail immediately.
   - Transient capacity (`502/503/504`, `Service Unavailable`) → advance down the GPU fallback chain (`G4 → A100 → L4 → T4`).
   - Never pass `--high-mem` for `G4` or `L4` (rejected by Colab backend).
8. **Cold-start resilience & bounded request timeouts:**
   - The local HTTP server keeps a finite `server.requestTimeout = 300_000` (5 minutes) for standard endpoints while opting out per-request for SSE (`/api/events`, `/api/jobs/:id/events`, `/api/jobs/:id/logs`) and long-running cold-start GPU routes (`POST /v1/*`, `POST /api/generate/*`, `POST /api/sessions/:id/start`, `POST /mcp`).
   - Every upstream worker `fetch()` carries a bounded `AbortSignal.timeout(...)` (combined with client disconnect via `AbortSignal.any()` on streaming chat) so stalled workers cannot pin `inFlightRequests > 0` indefinitely.
9. **macOS sleep prevention:** While active billable GPU sessions > 0, `ColabCliProvider` spawns `caffeinate -i -w <pid>` on macOS so a sleeping laptop never strands a running tunnel.

---

## Security Controls, CostGuard & Two-Layer Watchdog

Protecting both the user's host credentials and their Google AI Compute Unit (CU) balance is enforced across all layers:

- **Strict Loopback & Exact-Port CSRF/DNS-Rebinding Guard:** `assertLoopbackHost()` rejects non-loopback bind hosts. All routes (including `GET /api/*`, `GET /mcp`, `GET /outputs/*`) enforce exact-port loopback `Host`, `Origin`, and `Sec-Fetch-Site: cross-site` rejection. Mutating browser requests to `/api/*`, `/v1/*` (except multipart `/v1/audio/transcriptions` and `/api/generate/vision`), and `/mcp` require `Content-Type: application/json`.
- **Optional Bearer Token & Browser Cookie Auth (`COLAB_FORGE_AUTH_TOKEN`):** When configured, all `/api/*` (except `GET /api/health` and `/api/auth/*`), `/v1/*`, `/mcp`, and `/outputs/*` routes require either `Authorization: Bearer <token>` or a valid `HttpOnly; SameSite=Strict` HMAC-SHA256 `cf_session` cookie issued by `POST /api/auth/session` (verified via `crypto.timingSafeEqual`).
- **Symlink-Safe `/outputs` Static Serving:** Every path component under `/outputs/*` is checked with `lstat` (rejecting symlinks and dotfiles) and verified via `realpath` containment inside `outputsDir`, served with `Content-Security-Policy: default-src 'none'; sandbox` and extension allowlisting.
- **Secrets Vault & Redaction (`~/.config/colab-forge/secrets.json`):** Stored with `0700`/`0600` atomic writes, loaded at daemon startup (`orchestrator.init()`), and passed into all HTTP/OpenAI/MCP error & log redactors.
- **Bounded CostGuard & Opt-In Safety Gates:** `PUT /api/policy`, `POST /api/sessions/:recipeId/start`, and `POST /api/sessions/:name/extend` enforce safe minimums/maximums (disallowing `idleTimeoutSec: 0` unless `COLAB_FORGE_ALLOW_UNSAFE_POLICY=1` and capping `extraSeconds <= 3600`). `trustRemoteCode: true` requires `COLAB_FORGE_ALLOW_TRUST_REMOTE_CODE=1`.
- **Zero-CU Streaming Pre-Flight Validation:** `POST /api/preflight/dataset` validates `.jsonl` and `.csv` datasets via a fast 64 KiB chunked `\n` stream scanner (yielding periodically with `setImmediate` to avoid event-loop stalls) and supports `.json` arrays/objects and custom `textField`.
- **Two-Layer Idle Watchdog:** Local `Orchestrator` idle checks (`2s–15s` adaptive interval) plus an in-VM fail-safe watchdog (`recipes/shared/remote-watchdog.ts`) guarantee GPUs shut down even if the laptop loses power.

---

## Streamable HTTP MCP Server (17 Tools)

Mounted at `POST / GET / DELETE /mcp` using the `@modelcontextprotocol/server` v2 stateless handler + `@modelcontextprotocol/node` adapter (4 MiB JSON body limit):

| Tool | Purpose |
| :--- | :--- |
| `colab_status` | Live CU balance, burn rate, active sessions with idle countdowns, orphans, cost policy, and recent jobs |
| `list_recipes` | List all 10 built-in and custom YAML recipes (optional `capability` filter) |
| `start_training_lora` | Submit async `train-sft-lora` QLoRA/LoRA job (aligned with `TrainSftLoraParamsSchema`, pre-flight validated, auto-stop) |
| `start_training_script` | Submit async `train-script` custom Python script/project job |
| `get_job_status` | Inspect job state, live loss/step metrics, artifact path, and recent logs |
| `cancel_job` | Abort a queued/running training job and immediately stop its Colab VM |
| `generate_image` | Lazy-boot `image-flux`, generate image, archive PNG to `./outputs/images/` |
| `generate_speech` | Lazy-boot `voice-tts`, synthesize speech, archive WAV to `./outputs/audio/` |
| `transcribe_audio` | Lazy-boot `whisper-stt` (`audioPath` or `audioBase64`), archive transcript JSON to `./outputs/transcripts/` |
| `chat_completion` | Lazy-boot `llm-serve`, run OpenAI-compatible chat completion |
| `generate_music` | Lazy-boot `music-gen`, generate text-to-music WAV clips (2–30s) archived under `./outputs/music/` |
| `generate_video` | Lazy-boot `video-gen`, generate text-to-video MP4 clips archived under `./outputs/videos/` |
| `analyze_image` | Lazy-boot `vision-vlm`, analyze a local (`imagePath`) or base64 image with a VLM |
| `create_embeddings` | Lazy-boot `embed-serve`, generate dense vector embeddings (compact JSON output) |
| `extend_session` | Extend an active service session's idle auto-stop countdown (capped at `<= 3600s`) |
| `stop_session` | Stop a specific active GPU session and close its SSH tunnel |
| `stop_all_sessions` | Global kill switch: stop all active GPU sessions and cancel active jobs |

---

## Desktop Tray App (`app/`, Tauri v2)

The native **Tauri v2** desktop shell (`app/src-tauri/`) wraps the exact same daemon and compiled `web/dist/` bundle with zero core rewrites:

- **Bundled Node 22 LTS Sidecar:** `app/scripts/build-payload.mjs` bundles `dist/`, `web/dist/`, `plugin/`, production `node_modules`, and a SHA-256-verified Node.js 22 LTS binary into the app resources.
- **Supervised Loopback Lifecycle:** Spawns the daemon on `127.0.0.1:<port>`, probes `GET /api/health`, streams rotating logs (`5 MB × 3`) to `~/.config/colab-forge/logs/daemon.log`, and sends graceful `SIGTERM` on quit so active Colab GPUs and SSH tunnels terminate cleanly.
- **Live Tray UX:** Polls `GET /api/tray-summary` every 5 seconds to update the menu-bar CU badge, exposes **Open Web Studio** (`1340×860` native window, min `960×640`, persisted bounds), **Stop All GPUs**, **Copy MCP Endpoint**, **Connect a client ▸** (Claude Code, Cursor, Codex, Claude Desktop), **Start at login** (`tauri-plugin-autostart`), and **Troubleshoot ▸** (Restart Daemon, Run Doctor, Show Logs).
- **Bundle Outputs:** macOS `.app` (`LSUIElement=true`) at `app/src-tauri/target/release/bundle/macos/Colab Forge.app`, plus Linux `.deb` and `.AppImage` packages.

---

## Daemon HTTP & OpenAI Gateway Contract

The local Express server (`src/server.ts`) enforces strict loopback binding (`127.0.0.1`, `localhost`, or `::1`), optional Bearer token auth (`COLAB_FORGE_AUTH_TOKEN`), and exposes:

| Endpoint | Purpose |
| :--- | :--- |
| `GET /api/health` | Sidecar readiness probe (`{ ok: true, service, version, uptimeSec }`, exempt from Bearer auth, allows read-only Tauri webview CORS) |
| `GET /api/auth/status` | Auth gate probe (`{ authRequired, authenticated }`, exempt from auth guard) |
| `POST /api/auth/session` / `POST /api/auth/logout` | Exchange Bearer token for an `HttpOnly; SameSite=Strict` HMAC `cf_session` cookie, or clear cookie on logout |
| `GET /api/tray-summary` | Lightweight 5s tray poll (`status`, `balanceCu`, `burnRateCuHr`, `activeSessionsCount`, `activeJobsCount`, `orphansCount`, `sessions`, `checkedAt`) |
| `GET /api/status` | Full daemon snapshot (`usage`, `sessions`, `orphans`, `jobs`, `policy`, `version`, `port`, `uptimeSec`) |
| `GET /api/events` | Live Server-Sent Events (SSE) stream of orchestrator status events (`connected`, `session_dead`, `session_stopped`, `orphans_updated`) |
| `GET /api/doctor` | Environment, `colab` CLI, OAuth, and cached live CU balance diagnostics |
| `GET /api/recipes` | Serialized built-in (10) + custom YAML recipe specs |
| `POST /api/preflight/dataset` | Zero-CU chunked-stream `.jsonl`/`.json`/`.csv` / Hugging Face dataset validation (`{ ok, isLocal, lineCount, format, error }`) |
| `GET /api/secrets` / `PUT /api/secrets/:name` / `DELETE /api/secrets/:name` | Manage masked local Secrets Vault entries (`HF_TOKEN`, `WANDB_API_KEY`, etc.) |
| `POST /api/orphans/:target/stop` | Terminate an unmanaged orphan Colab GPU runtime |
| `GET /api/policy` / `PUT /api/policy` | Read or update bounded runtime `CostPolicy` (`balanceFloorCu`, `maxSessionCu`, `defaultServiceIdleSec`, `stopOnDaemonExit`) |
| `POST /api/sessions/:recipeId/start` | Warm up a service recipe on demand |
| `GET /api/sessions/:name/logs` | Tail live redacted remote worker logs (`?lines=200`, clamped `1..500`) over multiplexed SSH |
| `POST /api/sessions/:name/extend` | Extend idle auto-stop window (`{ extraSeconds }` capped at `<= 3600`, stacked max 24h) |
| `POST /api/sessions/:name/stop` | Stop a single GPU session |
| `POST /api/sessions/stop-all` | Global **Stop All GPUs** kill switch |
| `POST /api/jobs` / `GET /api/jobs` / `GET /api/jobs/:id` | Submit and inspect async training jobs |
| `GET /api/jobs/:id/artifacts` / `GET /api/jobs/:id/artifacts/*` | List trained job artifacts (`isLoraAdapter`, file metadata) and safely stream artifact downloads (symlink-refused, `realpath`-contained, `Content-Disposition: attachment`) |
| `GET /api/jobs/:id/events` / `GET /api/jobs/:id/logs` | SSE stream of state changes, stdout/stderr logs, and live parsed loss metrics (capped at 20/job, 100 total) |
| `POST /api/jobs/:id/cancel` | Abort running job and tear down its VM |
| `POST /api/generate/music` / `POST /api/generate/video` / `POST /api/generate/vision` | Multimodal GenAI endpoints for MusicGen, Video Diffusion, and Qwen2.5-VL Vision (supports `multipart/form-data` up to 25 MiB or JSON) |
| `GET /api/outputs` / `GET /outputs/*` | List and safely serve archived GenAI artifacts (symlink-safe, sandboxed CSP, protected by Bearer/cookie auth when enabled) |
| `GET /api/clients` / `POST /api/clients/:client/connect` / `POST /api/clients/:client/disconnect` | Async mtime-cached inspection and atomic 1-click MCP client configuration |
| `GET /v1/models` | OpenAI-compatible list of service recipes, active loaded models, and standard aliases (`whisper-1`, `tts-1`, `text-embedding-3-small`) |
| `POST /v1/images/generations` | OpenAI image proxy (archives PNG to `./outputs/images/`) |
| `POST /v1/audio/speech` | OpenAI TTS proxy (archives WAV to `./outputs/audio/` + `X-Colab-Forge-Local-Path` header) |
| `POST /v1/audio/transcriptions` | OpenAI STT proxy accepting multipart `file` (up to 50 MB), JSON `audio_base64`, or `filePath` (archives JSON to `./outputs/transcripts/`) |
| `POST /v1/chat/completions` | OpenAI chat proxy (JSON & backpressure-aware SSE streaming, plus optional `loraPath` / `loraName` adapter mounting) |
| `POST /v1/embeddings` | OpenAI-compatible dense vector embeddings proxy (`embed-serve`) |
| `POST / GET / DELETE /mcp` | Streamable HTTP MCP server (17 tools) for AI coding agents |
