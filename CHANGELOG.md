# Changelog

All notable changes to `colab-forge` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-11-30

### Added
- **Loopback Control Plane & OpenAI Gateway (`127.0.0.1:7860`):** Private OpenSSH multiplexed tunnels (`colab ssh --proxy-mode`) exposing `/v1/*` and `/api/generate/*` endpoints with zero local CUDA setup.
- **10 Built-in GPU Recipes:** `train-sft-lora`, `train-script`, `image-flux`, `voice-tts`, `whisper-stt`, `llm-serve`, `music-gen`, `video-gen`, `vision-vlm`, and `embed-serve`, plus custom YAML recipes (`~/.config/colab-forge/recipes/*.yaml`) and the `colab-forge/recipe` TypeScript API.
- **17-Tool Streamable HTTP MCP Server (`/mcp`):** One-click client wiring (`colab-forge connect`) for Claude Code, Cursor, Codex, and Claude Desktop with atomic `0600` `.bak` backups and a bundled cost-aware agent skill (`plugin/skills/colab-forge/SKILL.md`).
- **React 19 Web Studio:** Overview dashboard, Training Studio with live SSE loss curves and zero-CU streaming dataset pre-flight validation, GenAI Studio with 2026 model catalog & Same-VM Hot-Swap, Outputs Gallery, Secrets Vault, CostGuard controls, and `⌘K` Command Palette.
- **Native Tauri v2 Desktop Tray App (`app/`):** macOS & Linux menu-bar app with SHA-256-verified Node.js 22 sidecar, live 5s CU status badge, instant Stop All GPUs kill switch, autostart, and graceful `SIGTERM` teardown.
- **Two-Layer Idle Watchdog & CostGuard:** Automatic local + in-VM idle shutdown, macOS `caffeinate` while active, and balance/session spend caps.
- **Security Hardening:** Loopback-only binding, DNS rebinding & CSRF guards, strict CSP, optional `COLAB_FORGE_AUTH_TOKEN` Bearer/HMAC cookie auth, `0600` Secrets Vault with log redaction, and explicit opt-in gating for `trustRemoteCode` and unsafe policies.
- **GitHub Pages Landing Site & Documentation:** Interactive Recipe Workbench, GPU/CU Estimator, Architecture, Recipes, Getting Started, and MCP guides.
