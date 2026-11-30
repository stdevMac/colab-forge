# Contributing to colab-forge

Thanks for your interest in contributing to `colab-forge`!

## Prerequisites

- **Node.js >= 22** and **pnpm** (Corepack or `pnpm` matching `packageManager` in `package.json`)
- **Rust 1.90+** (only required if working on the Tauri desktop tray app under `app/`)
- **`google-colab-cli`** (`uv tool install google-colab-cli && colab login`) for live GPU testing

## Local Setup

```bash
git clone https://github.com/stdevMac/colab-forge.git
cd colab-forge
pnpm install
pnpm build
```

You can explore the daemon, CLI, and Web Studio with **zero Compute Units** using the built-in mock provider:

```bash
COLAB_FORGE_PROVIDER=mock node dist/src/cli.js start --open
```

## Verification Checks

Before opening a pull request, please make sure the relevant checks pass:

```bash
# Typecheck, Biome lint/format check, and core unit/integration tests
pnpm check

# React 19 Web Studio tests
pnpm test:web

# Production build + npm tarball integrity check
pnpm build && pnpm check:pack

# Playwright browser E2E suite (runs against mock provider)
pnpm test:e2e

# Tauri desktop Rust check & unit tests (if modifying app/)
pnpm app:check
```

To auto-format files with Biome:

```bash
pnpm format
```

## Pull Request Guidelines

- Keep PRs focused and well-scoped.
- Add or update regression tests for bug fixes, security hardening, and new features.
- Never commit secrets, `.env` files, SSH keys, or generated `runs/` / `outputs/` artifacts.
- For new recipes or recipe updates, include parameter validation and VRAM/GPU fallback notes.

## License

By contributing, you agree that your contributions will be licensed under the [Apache-2.0 License](LICENSE).
