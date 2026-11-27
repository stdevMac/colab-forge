# colab-forge

Local-first, on-demand GPU orchestration daemon, CLI, **Streamable HTTP MCP server**, **OpenAI-compatible API gateway**, and **React 19 Web Studio** built on top of Google Colab CLI (`google-colab-cli`).

- **Zero local CUDA setup:** Local control plane runs in Node.js 22 / TypeScript; remote GPU workers stream over OpenSSH (`colab ssh --proxy-mode`) to Colab's pre-loaded Python 3.13 + PyTorch 2.14 + CUDA 13.0 runtimes.
- **First-class Model Training:** Built-in `train-sft-lora` (QLoRA/LoRA fine-tuning) and `train-script` (any local Python training script/project + dataset) with live SSE loss streaming, automatic local checkpoint retrieval (`./runs/<job_id>/output/`), and **guaranteed VM teardown** the instant training completes or fails.
- **Everyday GenAI Gateway:** Lazy-booting `image-flux` (`/v1/images/generations`), `voice-tts` (`/v1/audio/speech`), and `llm-serve` (`/v1/chat/completions`) tunneled privately to `127.0.0.1`, with real-time Compute Unit (CU) cost guards and automatic idle shutdown.
- **Agent-native MCP & Plugin:** Streamable HTTP MCP endpoint (`/mcp`), one-command client setup (`colab-forge connect`), and a cost-aware Agent Skill (`plugin/skills/colab-forge/SKILL.md`).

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

### 4. Run a Training Job from the CLI
```bash
# Run the included 10-step PyTorch GPU smoke test on a T4 (auto-stops VM on exit)
node dist/src/cli.js train script examples/tiny_train.py --gpu T4

# Fine-tune a Hugging Face LLM with QLoRA
node dist/src/cli.js train lora \
  --model Qwen/Qwen2.5-3B-Instruct \
  --dataset ./my_data.jsonl \
  --gpu L4,A100 \
  --steps 50
```

---

## Empirical Colab Runtime & Compute Unit Table (Phase 0 Verified)

Measured live against Google Colab Pro/Pro+ (`google-colab-cli` + SSH proxy):

| Runtime | Boot Time | Live Burn Rate | Verified Hardware | `/content` Disk |
| :--- | :---: | :---: | :--- | :---: |
| **CPU** | ~5s | `0.08 CU/hr` | Standard CPU, 12 GiB RAM | — |
| **T4** | ~10s | `1.24 CU/hr` | Tesla T4 (15.4 GiB VRAM), 12 GiB RAM | 235.6 GB free |
| **L4** | ~11s | `2.33 CU/hr` | NVIDIA L4 (23.0 GiB VRAM), 52 GiB RAM | 235.6 GB free |
| **A100** | ~4s | `8.16 CU/hr` | A100-SXM4 (40.9 GiB VRAM), 83 GiB RAM | 236 GB free |
| **G4** | *(capacity-dependent)* | `~10.05 CU/hr` | RTX PRO 6000 Blackwell (96 GiB VRAM), 176 GiB RAM | 236 GB |
| **H100** | *(capacity-dependent)* | `~18.05 CU/hr` | NVIDIA H100 (80 GiB VRAM), 176 GiB RAM | 236 GB |

---

## Connect AI Coding Clients

`colab-forge connect` safely injects the MCP server entry into your client's config file, preserves existing servers, and creates a `.bak` backup before editing:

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

### Run at Login (OS Service)
```bash
colab-forge service install    # macOS LaunchAgent or Linux systemd --user unit
colab-forge service status
colab-forge service uninstall
```

---

## Custom YAML Recipes

Drop a `.yaml` file into `~/.config/colab-forge/recipes/` to add a custom model server or training pipeline without writing TypeScript:

```yaml
id: my-whisper-stt
name: Whisper Turbo STT
description: FastAPI Whisper transcription worker on T4
kind: service
capability: stt
gpuPreferences: [T4, L4]
minVramGb: 8
packages: [faster-whisper, python-multipart]
remotePort: 8090
healthPath: /health
defaultIdleTimeoutSec: 600
bootstrapScript: |
  echo "Installing extra tools..."
runScript: |
  nohup python3 -m uvicorn app:app --host 127.0.0.1 --port 8090 > /tmp/colab_forge_worker.log 2>&1 &
```

Run `colab-forge recipes` to verify your custom recipe is discovered alongside the 5 built-ins (`train-sft-lora`, `train-script`, `image-flux`, `voice-tts`, `llm-serve`).

For TypeScript recipe authoring, import the zero-side-effect plugin contract from `colab-forge/recipe`.

---

## CLI Reference

| Command | Description |
| :--- | :--- |
| `colab-forge doctor` | Verify Node >=22, `colab` CLI, OAuth, CU balance, Ed25519 SSH key |
| `colab-forge start [--port 7860] [--open]` | Start loopback daemon + Web Studio + MCP + OpenAI gateway |
| `colab-forge status [--port 7860]` | Show live CU balance, active GPUs, countdowns, recent jobs |
| `colab-forge recipes` | List built-in and custom YAML recipes with GPU chains & CU/hr |
| `colab-forge train lora ...` | Run QLoRA/LoRA fine-tuning with live streaming metrics & auto-stop |
| `colab-forge train script <file> ...` | Run any local Python training script/project with artifact sync |
| `colab-forge up <recipe>` | Warm up a service recipe (`image-flux`, `voice-tts`, `llm-serve`) |
| `colab-forge stop [name \| --all]` | Stop one or all active Colab GPU sessions |
| `colab-forge connect <client>` | Configure MCP in Claude Code, Cursor, Codex, or Claude Desktop |
| `colab-forge service <install\|status\|uninstall>` | Manage macOS LaunchAgent / Linux systemd user service |

---

## Roadmap: Phase 2 Native Tauri v2 Tray App (`app/`)

`colab-forge` is architected so Phase 2 wraps the exact same daemon and compiled `web/dist/` bundle into a native **Tauri v2 macOS & Linux menu-bar tray app** with zero core rewrites:
- Menu bar icon with live CU burn-rate badge polling `GET /api/tray-summary` every 5 seconds
- One-click **Stop All GPUs** kill switch directly in the menu bar
- Native dashboard window loading the React 19 Web Studio
- Bundled Node sidecar with graceful `SIGTERM` VM teardown
- Signed `.app` / `.dmg` (macOS) and `.deb` / `.AppImage` (Linux) installers

See [docs/architecture.md](docs/architecture.md) for system internals and API contracts.
