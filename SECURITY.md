# Security Policy

## Threat Model & Built-in Defenses

`colab-forge` is designed as a **local-first, loopback-only** control plane:

- **Loopback-only binding:** The HTTP daemon refuses to bind to any non-loopback address (`127.0.0.1`, `localhost`, `::1`).
- **DNS rebinding & CSRF protection:** Strict `Host` / `Origin` / `Sec-Fetch-Site` validation and `Content-Type: application/json` enforcement on mutating browser requests.
- **Optional Bearer / session authentication:** Setting `COLAB_FORGE_AUTH_TOKEN` protects `/api/*` (except `GET /api/health` and `/api/auth/*`), `/v1/*`, `/mcp`, and `/outputs/*` using constant-time comparison and an `HttpOnly; SameSite=Strict` HMAC session cookie for Web Studio.
- **Secrets Vault & log redaction:** Secrets (`HF_TOKEN`, `WANDB_API_KEY`, etc.) are stored locally with `0600` permissions, injected only over private SSH channels, and scrubbed from daemon and desktop tray logs.
- **Explicit opt-in for high-risk flags:** `trustRemoteCode` and weakened CostGuard policies require `COLAB_FORGE_ALLOW_TRUST_REMOTE_CODE=1` and `COLAB_FORGE_ALLOW_UNSAFE_POLICY=1` respectively.
- **Minimal Tauri desktop permissions:** The desktop tray app uses a minimal capability scope and pins the Node.js 22 sidecar archive by SHA-256.

## Supported Versions

Security fixes are applied to the latest `0.x` release on `main`.

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues.**

Instead, please report them privately via GitHub Security Advisories:

- https://github.com/stdevMac/colab-forge/security/advisories/new

Include:
- A clear description of the vulnerability and potential impact
- Steps to reproduce or a minimal proof of concept
- Any suggested remediation if known

We aim to acknowledge reports within 72 hours and coordinate a fix before public disclosure.
