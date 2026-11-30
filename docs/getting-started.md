# Getting Started with colab-forge

[Home](../README.md) · **Getting Started** · [Recipes](recipes.md) · [MCP & AI Agents](mcp-and-agents.md) · [Architecture](architecture.md) · [Desktop App](../app/README.md)

This guide takes you from a fresh checkout to your first LoRA fine-tune and GenAI call on a Google Colab GPU, with CostGuard active so you never leave a VM burning Compute Units.

---

## 1. Prerequisites & Colab Authentication

You need **Node.js 22+**, **pnpm**, and an authenticated **`google-colab-cli`** installation (Colab Pro or Pro+ recommended for reliable GPU access and Compute Unit tracking).

```bash
# Install google-colab-cli with uv
uv tool install google-colab-cli

# Authenticate your Google account (opens OAuth flow)
colab login
```

Verify that `colab` can see your Compute Unit balance:

```bash
colab usage
```

---

## 2. Install, Build & Run `doctor`

Clone the repo, build the TypeScript daemon and React 19 Web Studio, and run the environment check:

```bash
git clone https://github.com/stdevMac/colab-forge.git
cd colab-forge
pnpm install
pnpm build
node dist/src/cli.js doctor
```

If you want `colab-forge` on your `PATH` globally while developing, link it with `pnpm link --global` (or invoke `node dist/src/cli.js` directly).

`colab-forge doctor` checks five things:
1. Node.js version (`>= 22`).
2. `colab` CLI binary availability and version.
3. Active Google OAuth session and account email.
4. Live Compute Unit balance and current burn rate.
5. Managed Ed25519 SSH key at `~/.config/colab-forge/id_ed25519` (`0600`). If the key doesn't exist yet, `colab-forge` generates it automatically on first use.

Pass `--json` (`colab-forge doctor --json`) for machine-readable output.

---

## 3. Start the Daemon (or Launch the Desktop Tray App)

Start the loopback-only daemon and open Web Studio in your browser:

```bash
colab-forge start --open
```

By default, everything binds strictly to `127.0.0.1:7860`:
- **Web Studio:** `http://127.0.0.1:7860`
- **OpenAI-compatible Gateway:** `http://127.0.0.1:7860/v1`
- **Streamable HTTP MCP Server:** `http://127.0.0.1:7860/mcp`

Want a shorter idle shutdown window while testing? Override the default 600s timeout on startup:

```bash
colab-forge start --idle-timeout 180 --open
```

### Prefer a Native Menu-Bar App?

If you'd rather not keep a terminal tab open, build the Tauri v2 desktop tray app (macOS `.app` or Linux `.deb`/`.AppImage`). It supervises a bundled Node.js 22 sidecar, polls live CU burn every 5 seconds, and puts a **Stop All GPUs** kill switch right in your menu bar:

```bash
pnpm build && pnpm app:build
open "app/src-tauri/target/release/bundle/macos/Colab Forge.app"
```

See [app/README.md](../app/README.md) for Rust and Linux GTK prerequisites. For a headless background daemon without the tray UI, run `colab-forge service install` (macOS LaunchAgent or Linux `systemd --user`).

### Test Everything at 0 CU First (Mock Mode)

Before spending any Compute Units, you can run the entire daemon, Web Studio, CLI, and MCP server against the built-in `MockComputeProvider`:

```bash
COLAB_FORGE_PROVIDER=mock colab-forge start --open
```

---

## 4. Run Your First Training Job

### Smoke Test a Custom PyTorch Script

The repository includes [`examples/tiny_train.py`](../examples/tiny_train.py), a 10-step PyTorch GPU smoke test that emits JSON progress lines and saves a checkpoint to `/content/output`:

```bash
colab-forge train script examples/tiny_train.py --gpu T4
```

`colab-forge` provisions a T4 (~10s boot, `1.24 CU/hr`), uploads the script over SSH, streams live loss metrics to your terminal and Web Studio, downloads `/content/output` into `./runs/<job_id>/output/`, and terminates the Colab VM immediately on exit.

### Run a 5-Step QLoRA Fine-Tune

Next, test `train-sft-lora` with the bundled 20-line chat JSONL dataset ([`examples/sample_sft.jsonl`](../examples/sample_sft.jsonl)):

```bash
colab-forge train lora \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --dataset examples/sample_sft.jsonl \
  --gpu T4 \
  --steps 5
```

Before provisioning any GPU, `train-sft-lora` stream-validates the local JSONL file. If a line is malformed or missing expected fields (`messages`, `text`, `instruction`/`output`, `prompt`/`completion`, or a custom `--text-field`), it fails immediately with `PREFLIGHT_FAILED` at **0 CU**.

When the run finishes, your PEFT adapter (`adapter_model.safetensors`, `adapter_config.json`), tokenizer, and `metrics.json` land in `./runs/<job_id>/output/`, and the T4 VM shuts down automatically.

You can inspect past or active runs anytime (even when the daemon is offline, via local StateStore fallback):

```bash
colab-forge jobs list
colab-forge jobs status <job_id>
colab-forge jobs logs <job_id>
```

---

## 5. Run Your First GenAI Inference Call

GenAI services lazy-boot on the first request (~20 to 60 seconds cold start), stay warm for your configured idle timeout (`600s` by default), and then shut down automatically.

```bash
# Generate speech on a T4 (Kokoro-82M, 24 kHz WAV)
colab-forge generate speech "Hello from Colab Forge." --voice af_heart --out hello.wav

# Transcribe that WAV back to text on a T4 (Whisper)
colab-forge generate transcribe hello.wav --language en

# Generate an image (FLUX.1-schnell on L4+ with HF_TOKEN, or SDXL-Turbo fallback on T4)
colab-forge generate image "Studio product shot of an anodized aluminum keycap" --out keycap.png

# Stream a chat completion
colab-forge generate chat "Explain gradient accumulation in two sentences." --stream
```

Every generated file is archived under `./outputs/` (`images/`, `audio/`, `music/`, `videos/`, `transcripts/`) and visible in Web Studio. When you're done with an interactive session and don't want to wait for the idle timer, shut everything down immediately:

```bash
colab-forge stop --all
colab-forge status
```

---

## 6. Configure Secrets (`HF_TOKEN` & `WANDB_API_KEY`)

Gated Hugging Face models (such as `black-forest-labs/FLUX.1-schnell`, Llama repos, or private models) and Hub uploads require an `HF_TOKEN`.

Store tokens in the local file-secured Secrets Vault (`~/.config/colab-forge/secrets.json`, `0700` directory / `0600` file permissions) via Web Studio (**Settings**) or the local HTTP API:

```bash
curl -X PUT http://127.0.0.1:7860/api/secrets/HF_TOKEN \
  -H "Content-Type: application/json" \
  -d '{"value":"hf_your_token_here"}'
```

Stored secrets are injected into remote workers only when a recipe allows them, masked in `GET /api/secrets`, and redacted from logs, job records, HTTP errors, and MCP tool responses.

---

## 7. Cost Safety Defaults & Auth Hardening

`CostGuard` enforces four default policy settings out of the box (configurable in Web Studio or `PUT /api/policy`):

| Setting | Default | What It Protects |
| :--- | :---: | :--- |
| `balanceFloorCu` | `5` CU | Refuses to provision any new GPU if your effective CU balance (minus in-flight reservations) is at or below this floor. |
| `maxSessionCu` | `25` CU | Auto-stops any running session whose estimated CU spend reaches this cap. |
| `defaultServiceIdleSec` | `600` s | Shuts down idle GenAI service VMs after 10 minutes of inactivity (tracked by both the local watchdog and an in-VM fail-safe timer). |
| `stopOnDaemonExit` | `true` | Tears down managed Colab VMs cleanly when the daemon receives `SIGINT` or `SIGTERM`. |

By default, HTTP clients cannot set `idleTimeoutSec: 0` (infinite idle) or enable `trustRemoteCode: true` unless you explicitly start the daemon with `COLAB_FORGE_ALLOW_UNSAFE_POLICY=1` or `COLAB_FORGE_ALLOW_TRUST_REMOTE_CODE=1`.

If you share your machine or want an extra local auth boundary, set `COLAB_FORGE_AUTH_TOKEN` before starting the daemon. All `/api/*` (except `GET /api/health` and `/api/auth/*`), `/v1/*`, `/mcp`, and `/outputs/*` routes will require `Authorization: Bearer <token>` (or the browser HMAC session cookie in Web Studio).

---

## Troubleshooting

- **Daemon isn't reachable:** Run `colab-forge start` or check `colab-forge service status`. Logs for the desktop app live in `~/.config/colab-forge/logs/daemon.log`.
- **Colab auth expired:** Run `colab login` and re-run `colab-forge doctor`.
- **Orphan GPU showing in `colab-forge status`:** If a previous process crashed or a manual `colab` session is still alive, stop it with `colab-forge stop --all` or via `POST /api/orphans/:target/stop` in Web Studio.
- **Need to connect Claude Code, Cursor, Codex, or Claude Desktop?** Head to [docs/mcp-and-agents.md](mcp-and-agents.md).
