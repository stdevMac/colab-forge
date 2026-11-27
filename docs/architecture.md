# colab-forge Architecture

`colab-forge` separates a lightweight, loopback-only **TypeScript/Node 22 local control plane** from ephemeral **Python/CUDA GPU workers** running on Google Colab VMs over OpenSSH.

## System Overview

```mermaid
flowchart TD
    subgraph Desktop["Phase 2: Native Tray App (Tauri v2)"]
        TRAY["Menu Bar / Tray Shell\nPolls /api/tray-summary\nStop All GPUs Kill Switch"]
    end

    subgraph Surfaces["Phase 1: Client Surfaces"]
        CLI["CLI (colab-forge)\ndoctor / start / train / up / stop / connect / service"]
        WEB["React 19 + Vite Web Studio\nhttp://127.0.0.1:7860"]
        MCP["Streamable HTTP MCP\nhttp://127.0.0.1:7860/mcp"]
        OAI["OpenAI-Compatible Gateway\n/v1/images, /v1/audio, /v1/chat"]
        PLUGIN["Agent Plugin & Skill\nplugin/skills/colab-forge/SKILL.md"]
    end

    subgraph Daemon["Local Daemon (Node 22 + Express, Loopback-Only)"]
        API["HTTP & SSE Router\n/api/*, /v1/*, /mcp"]
        REG["RecipeRegistry\nBuilt-in TS + ~/.config/colab-forge/recipes/*.yaml"]
        ORCH["Orchestrator\nSingle-Flight Lazy Boot, GPU Fallback, Job Runner"]
        GUARD["CostGuard & IdleWatchdog\nBalance Floor, Max Session Cap, 15s Sweep"]
        STORE["StateStore\nAtomic JSON persistence"]
        TUN["SSHTunnelManager\nSelf-healing ssh -N -L + Ed25519"]
    end

    subgraph Providers["ComputeProvider Interface"]
        COLAB["ColabCliProvider\ncolab new/stop/usage + OpenSSH ProxyCommand"]
        MOCK["MockComputeProvider\nDeterministic Zero-CU Vitest Suite"]
    end

    subgraph Remote["Ephemeral Colab Cloud VM (Python 3.13 + CUDA 13.0)"]
        SSHD["Colab sshd (/colab/ssh)"]
        WORKER["Remote Worker (127.0.0.1:8090+)\nFastAPI / vLLM OR Training Script"]
        RWD["In-VM Fail-Safe Watchdog\n/tmp/colab_forge_last_hit"]
    end

    TRAY -.->|"Spawns sidecar + loads web/dist"| API
    CLI --> API
    WEB --> API
    MCP --> ORCH
    PLUGIN -.-> MCP
    OAI --> API

    API --> ORCH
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

## SSH-First Rationale

Empirical Phase 0 testing against `google-colab-cli v0.8.0` established several hard constraints that directly shaped `ColabCliProvider`:

1. **No `colab exec` for orchestration:** Back-to-back `colab exec` calls trigger a `RuntimeError: Connection was lost.` hang before `runtime.stop()` returns. Instead, **all remote provisioning, script execution, file sync, and port forwarding run exclusively over OpenSSH** using `ProxyCommand="colab --config <sessions.json> ssh --proxy-mode -s <session> -i <ed25519>"`.
2. **Dedicated Ed25519 identity:** `colab-forge` generates and manages `~/.config/colab-forge/id_ed25519` (`0600`) automatically so users never hit missing-key errors or rejected RSA keys.
3. **Isolated session state:** Every `colab` invocation passes `--config ~/.config/colab-forge/sessions.json` so daemon-managed VMs never collide with a user's manual `colab` sessions.
4. **Streaming `tar` over SSH:** Dataset uploads (`uploadPath`) and checkpoint downloads (`downloadPath`) pipe `tar -czf -` directly over SSH for fast multi-file transfer with zero extra tools.
5. **Loopback-only tunnels (`ssh -N -L`):** Remote workers bind strictly to `127.0.0.1:8090+` (never `:8080`, which Colab reserves) and are forwarded exclusively to `127.0.0.1:<localPort>`. No public URLs, ngrok, or Cloudflare tunnels are ever exposed.
6. **Orchestrator-owned retries (`COLAB_CLI_ASSIGN_RETRIES=0`):** `ColabCliProvider` disables internal CLI retries, strips Rich traceback box characters, and classifies errors cleanly:
   - Hard-stop (`400/401/403/412/429`, auth/quota) -> fail immediately.
   - Transient capacity (`502/503/504`, `Service Unavailable`) -> advance down the GPU fallback chain (`G4 -> A100 -> L4 -> T4`).
   - Never pass `--high-mem` for `G4` or `L4` (rejected by Colab backend).
7. **macOS sleep prevention:** While active billable GPU sessions > 0, `ColabCliProvider` spawns `caffeinate -i -w <pid>` on macOS so a sleeping laptop never strands a running tunnel.

---

## CostGuard & Two-Layer Watchdog

Protecting the user's Google AI Compute Unit (CU) balance is built into every layer:

### Layer 1: Local Daemon Controls (`CostGuard` + `Orchestrator`)
- **Pre-flight Balance Floor (`balanceFloorCu`, default `5 CU`):** Refuses to provision new GPUs if `balanceCu <= balanceFloorCu`. Usage lookups are cached with a 15s TTL to avoid hammering `colab usage`.
- **Single-Flight Lazy Boot:** Concurrent requests to `/v1/images/generations`, `/v1/audio/speech`, or `/v1/chat/completions` coalesce onto a single VM provision/bootstrap promise per recipe.
- **Per-Session Spend Cap (`maxSessionCu`, default `25 CU`):** The 15-second watchdog estimates spend from elapsed wall time × verified tier CU/hr and stops any session exceeding the cap.
- **Idle Auto-Stop (`defaultServiceIdleSec`, default `600s`):** Every proxied OpenAI request calls `touchSession(name)` to refresh `lastActivityAt`. Once idle for `idleTimeoutSec`, the watchdog closes the SSH tunnel and runs `colab stop`.
- **Unconditional Training Teardown:** Every `job` workload (`train-sft-lora`, `train-script`) wraps execution in `try { ... } finally { await provider.stop(sessionName); }` so the VM stops immediately after checkpoint download — on success, failure, or cancellation — unless `keepAlive: true` is explicitly passed.
- **Graceful Daemon Exit (`stopOnDaemonExit: true`):** `SIGINT`/`SIGTERM` triggers `orchestrator.shutdown()`, tearing down tunnels and managed Colab VMs before process exit.

### Layer 2: In-VM Fail-Safe Watchdog (`recipes/shared/remote-watchdog.ts`)
- Every remote service worker writes request timestamps to `/tmp/colab_forge_last_hit` and runs a daemon watchdog thread.
- If the local laptop loses power, crashes, or disconnects abruptly, the remote worker self-exits cleanly after `idleTimeoutSec + 180s` so the remote process doesn't stay pinned indefinitely.

---

## Phase 2 Tray & Daemon HTTP Contract

The local Express server (`src/server.ts`) enforces strict loopback binding (`127.0.0.1`, `localhost`, or `::1`) and exposes a stable contract ready for a Phase 2 Tauri v2 tray wrapper:

| Endpoint | Purpose |
| :--- | :--- |
| `GET /api/health` | Sidecar readiness probe (`{ ok: true, service, version, uptimeSec }`) |
| `GET /api/tray-summary` | Lightweight 5s tray poll (`status`, `balanceCu`, `burnRateCuHr`, `activeSessionsCount`, `activeJobsCount`, `sessions`, `checkedAt`) |
| `GET /api/status` | Full daemon snapshot (`usage`, `sessions`, `jobs`, `policy`, `version`, `port`, `uptimeSec`) |
| `GET /api/doctor` | Environment & OAuth onboarding diagnostics |
| `GET /api/recipes` | Serialized built-in + custom YAML recipe specs |
| `POST /api/sessions/:recipeId/start` | Warm up a service recipe on demand |
| `POST /api/sessions/:name/extend` | Extend idle auto-stop window (`{ extraSeconds }`) |
| `POST /api/sessions/:name/stop` | Stop a single GPU session |
| `POST /api/sessions/stop-all` | Global **Stop All GPUs** kill switch |
| `POST /api/jobs` / `GET /api/jobs` / `GET /api/jobs/:id` | Submit and inspect async training jobs |
| `GET /api/jobs/:id/events` | Server-Sent Events (SSE) stream of state changes, stdout/stderr logs, and live parsed loss metrics |
| `POST /api/jobs/:id/cancel` | Abort running job and tear down its VM |
| `POST /v1/images/generations` | OpenAI image proxy (archives PNG to `./outputs/images/`) |
| `POST /v1/audio/speech` | OpenAI TTS proxy (archives WAV to `./outputs/audio/` + `X-Colab-Forge-Local-Path` header) |
| `POST /v1/chat/completions` | OpenAI chat proxy (JSON & SSE streaming) |
| `POST / GET / DELETE /mcp` | Streamable HTTP MCP server for AI coding agents |
