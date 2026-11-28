# MCP Server & AI Agent Workflows

[Home](../README.md) · [Getting Started](getting-started.md) · [Recipes](recipes.md) · **MCP & AI Agents** · [Architecture](architecture.md) · [Desktop App](../app/README.md)

`colab-forge` mounts a stateless **Streamable HTTP MCP server** at `http://127.0.0.1:7860/mcp` with **17 tools** covering GPU monitoring, training jobs, all 8 GenAI modalities, and session teardown, plus an **OpenAI-compatible HTTP gateway** at `http://127.0.0.1:7860/v1`.

---

## 1. Connect AI Coding Clients in One Command

`colab-forge connect` edits your client's config file in place, preserves existing MCP servers, and writes an atomic `0600` `.bak` backup before modifying anything:

```bash
# Inspect the exact diff before touching disk
colab-forge connect claude-code --dry-run

# Connect any supported client
colab-forge connect claude-code
colab-forge connect cursor
colab-forge connect codex
colab-forge connect claude-desktop

# Disconnect cleanly later
colab-forge connect cursor --remove
```

### Target Config Files & Transport Details

| Client | Default Config Path | Transport Entry Written |
| :--- | :--- | :--- |
| `claude-code` | `~/.claude.json` (or `$CLAUDE_CONFIG_DIR/.claude.json`) | `{ "type": "http", "url": "http://127.0.0.1:7860/mcp" }` |
| `cursor` | `~/.cursor/mcp.json` | `{ "url": "http://127.0.0.1:7860/mcp" }` |
| `codex` | `~/.codex/config.toml` (or `$CODEX_HOME/config.toml`) | TOML Streamable HTTP MCP server entry |
| `claude-desktop` | macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`<br>Linux: `~/.config/Claude/claude_desktop_config.json`<br>Windows: `%APPDATA%\Claude\claude_desktop_config.json` | Pinned `npx -y mcp-remote@0.1.15 http://127.0.0.1:7860/mcp --transport http-only` bridge |

Useful flags:
- `--url <url>` if you run the daemon on a non-default port (for example, `http://127.0.0.1:7861/mcp`).
- `--config-path <path>` to target a custom config file.

If you use the [Desktop Tray App](../app/README.md), the **Connect a client ▸** submenu runs the exact same config merger with checkmarks showing which clients are already wired up.

---

## 2. All 17 MCP Tools

Every tool returns structured JSON with secrets automatically redacted. Local file paths passed to `transcribe_audio`, `analyze_image`, `start_training_lora`, or `start_training_script` are checked with `assertSafeLocalPath` before reading.

| Tool | Category | Key Parameters | What It Does |
| :--- | :---: | :--- | :--- |
| `colab_status` | Monitoring | *(none)* | Returns live CU balance, burn rate, active GPU sessions with idle countdowns, orphans, CostGuard policy, and recent jobs. |
| `list_recipes` | Discovery | `capability?` | Lists all 10 built-in and custom YAML recipes with GPU chains, CU/hr ranges, and parameter JSON schemas. |
| `start_training_lora` | Training | `model`, `dataset`, `maxSteps?`, `epochs?`, `loraR?`, `loraAlpha?`, `learningRate?`, `use4bit?`, `gpuPreferences?` | Submits an async `train-sft-lora` job with zero-CU dataset pre-flight validation, local artifact download, and automatic VM teardown. |
| `start_training_script` | Training | `entrypoint`, `projectDir?`, `dataDir?`, `requirementsFile?`, `packages?`, `args?`, `env?`, `gpuPreferences?` | Uploads a local Python script or project folder, runs it on a Colab GPU, downloads `/content/output`, and auto-stops the VM. |
| `get_job_status` | Training | `jobId`, `includeLogs?` | Returns job state (`queued` → `completed`), live loss/step metrics, artifact directory, and up to the last 50 log lines. |
| `cancel_job` | Training | `jobId` | Cancels a queued or running training job and immediately stops its Colab GPU VM. |
| `generate_image` | GenAI | `prompt`, `size?`, `steps?`, `seed?`, `model?`, `gpuPreferences?` | Lazy-boots `image-flux`, generates PNG, archives under `./outputs/images/`, returns `localPath` and `url`. |
| `generate_speech` | GenAI | `input`, `voice?`, `speed?`, `response_format?`, `model?`, `gpuPreferences?` | Lazy-boots `voice-tts` (Kokoro-82M), archives WAV under `./outputs/audio/`, returns `localPath` and `bytes`. |
| `transcribe_audio` | GenAI | `audioPath` or `audioBase64`, `language?`, `prompt?`, `model?`, `gpuPreferences?` | Lazy-boots `whisper-stt`, archives transcript JSON under `./outputs/transcripts/`, returns `text`, `language`, and `localPath`. |
| `chat_completion` | GenAI | `messages`, `model?`, `temperature?`, `max_tokens?`, `reasoning_effort?`, `backend?`, `gpuPreferences?` | Lazy-boots `llm-serve`, runs OpenAI-compatible chat completion across standard or abliterated Hugging Face models. |
| `generate_music` | GenAI | `prompt`, `durationSec?` (`2..30`), `guidanceScale?`, `seed?`, `model?`, `gpu?` | Lazy-boots `music-gen` (MusicGen), archives WAV under `./outputs/music/`, returns `localPath`, `durationSec`, `sampleRate`. |
| `generate_video` | GenAI | `prompt`, `negativePrompt?`, `width?`, `height?`, `numFrames?`, `steps?`, `fps?`, `model?`, `gpu?` | Lazy-boots `video-gen`, archives MP4 under `./outputs/videos/`, returns `localPath` and video metadata. |
| `analyze_image` | GenAI | `imagePath` or `imageBase64`, `prompt?`, `maxTokens?`, `temperature?`, `model?`, `gpu?` | Lazy-boots `vision-vlm` (Qwen2.5-VL) and returns text analysis of the image. |
| `create_embeddings` | GenAI | `input` (string or string[]), `model?`, `dimensions?` (`16..8192`), `gpu?` | Lazy-boots `embed-serve` and returns compact JSON dense embeddings with optional Matryoshka dimension truncation. |
| `extend_session` | Lifecycle | `name`, `extraSeconds?` (default `600`, max `3600`) | Extends an active service session's idle auto-stop countdown (stacked max 24 hours). |
| `stop_session` | Lifecycle | `name` | Stops one active GPU session and closes its SSH tunnel immediately. |
| `stop_all_sessions` | Lifecycle | *(none)* | Global kill switch: stops all active GPU sessions and cancels active jobs. |

---

## 3. OpenAI SDK Drop-In Examples

Point any OpenAI client at `http://127.0.0.1:7860/v1`. If `COLAB_FORGE_AUTH_TOKEN` is unset, pass any non-empty placeholder string as `apiKey`; if it is set, pass your Bearer token.

### Python (`openai` SDK)

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:7860/v1",
    api_key=os.environ.get("COLAB_FORGE_AUTH_TOKEN", "local"),
)

# 1. Chat completion (lazy-boots llm-serve)
chat = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[{"role": "user", "content": "Write a haiku about SSH tunnels."}],
)
print(chat.choices[0].message.content)

# 2. Text-to-speech (lazy-boots voice-tts on T4)
speech = client.audio.speech.create(
    model="kokoro",
    voice="af_heart",
    input="Your Colab GPU is ready.",
)
speech.stream_to_file("ready.wav")

# 3. Embeddings (lazy-boots embed-serve on T4)
emb = client.embeddings.create(
    model="BAAI/bge-small-en-v1.5",
    input=["local-first GPU orchestration", "ephemeral Colab workers"],
)
print(len(emb.data[0].embedding))
```

### TypeScript (`openai` SDK)

```ts
import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "http://127.0.0.1:7860/v1",
  apiKey: process.env.COLAB_FORGE_AUTH_TOKEN || "local",
});

const image = await client.images.generate({
  model: "flux-schnell",
  prompt: "Macro photograph of a mechanical watch movement, soft side light",
  size: "1024x1024",
});

console.log(image.data?.[0]);
```

The gateway also serves `GET /v1/models` with standard OpenAI aliases (`whisper-1`, `tts-1`, `text-embedding-3-small`) alongside active recipe models.

---

## 4. Cost-Aware Agent Workflows

This repo ships an Agent Skill at [`plugin/skills/colab-forge/SKILL.md`](../plugin/skills/colab-forge/SKILL.md) built around four habits that keep Compute Unit spend tiny:

1. **Call `colab_status` before starting anything.** Check your remaining CU balance, see if a warm session is already running, and spot any orphan assignments before provisioning a fresh VM.
2. **Pick the smallest GPU that fits VRAM.** `voice-tts`, `whisper-stt`, `embed-serve`, `music-gen` (small), `vision-vlm` (3B), and compact 0.5B–4B LLMs run cleanly on a **T4 (`1.24 CU/hr`)**. Reserve **L4 (`2.33 CU/hr`)** for FLUX.1-schnell, 7B–8B LLMs, and 3B–7B QLoRA, and reach for **A100 (`8.16 CU/hr`)** or **G4 (`~10.05 CU/hr`)** only when VRAM genuinely requires it.
3. **Batch calls inside one warm window.** Generating 10 images or transcribing 5 audio files back-to-back pays the 20–60s cold start once instead of 10 times. Use `extend_session` if a long batch needs more than 10 minutes.
4. **Stop GPUs explicitly when the task wraps up.** Call `stop_session` or `stop_all_sessions` instead of letting an idle GPU sit for 10 minutes after an agent finishes its work, then confirm `burnRateCuHr: 0` with `colab_status`.

---

## 5. Authentication & Security Notes for Agents

- The MCP server binds strictly to loopback (`127.0.0.1`) with exact-port `Host`, `Origin`, and `Sec-Fetch-Site: cross-site` guards so random browser tabs can't drive your GPUs.
- If you start the daemon with `COLAB_FORGE_AUTH_TOKEN=<secret>`, configure your MCP client to send `Authorization: Bearer <secret>` on `/mcp` requests.
- `trustRemoteCode: true` in `start_training_lora` is blocked unless the daemon runs with `COLAB_FORGE_ALLOW_TRUST_REMOTE_CODE=1`.
- Never pass raw `HF_TOKEN` or `WANDB_API_KEY` strings in agent prompts; store them once in the Secrets Vault (`~/.config/colab-forge/secrets.json`) so workers inherit them automatically.
