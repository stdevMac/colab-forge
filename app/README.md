# Colab Forge Desktop App (macOS & Linux)

A native Tauri v2 menu-bar / system-tray app for **Colab Forge** that bundles
the local `colab-forge` daemon together with a SHA-256-verified Node.js 22 LTS
runtime sidecar, supervises it on loopback (`127.0.0.1`), shows live Compute
Unit (CU) burn & GPU countdowns in the tray, opens the Web Studio in a native
window, and wires up MCP clients in one click.

## Tray Menu

- **Live Status Line** (updated every 5 seconds from `GET /api/tray-summary`):
  - `Starting colab-forge…` while booting
  - `Idle · 999.8 CU (0.00/hr)` when idle
  - `Active · 1 GPU · 2.33 CU/hr · 8m left` while a Colab GPU or job is running
- **Open Web Studio**: opens or focuses a native `1340x860` window (min
  `960x640`, remembers window geometry) pointing at `http://127.0.0.1:<port>/`.
  Closing the window keeps the tray app and daemon running.
- **Stop All GPUs**: instant kill switch calling `POST /api/sessions/stop-all`
  to terminate active Colab GPU sessions and tunnels immediately.
- **Copy MCP Endpoint**: copies `http://127.0.0.1:<port>/mcp` to the clipboard.
- **Connect a client ▸**: Claude Code, Cursor, Codex, and Claude Desktop.
  Checkmarked entries are already configured; clicking connects or removes the
  `colab-forge` MCP entry using the bundled `colab-forge connect` CLI (with
  automatic `.bak` backups).
- **Start at login**: toggles OS autostart via `tauri-plugin-autostart`
  (LaunchAgent on macOS, XDG autostart entry on Linux).
- **Troubleshoot ▸**:
  - **Restart Daemon**: cleanly stops and restarts the local daemon
  - **Run Doctor**: runs `colab-forge doctor` and shows the readiness report
  - **Show Logs**: reveals `~/.config/colab-forge/logs/daemon.log`
  - **Copy Recent Daemon Logs**: copies the last 120 redacted daemon log lines to the clipboard
- **Quit colab-forge**: sends graceful `SIGTERM` to the daemon and waits so
  active Colab GPUs and SSH tunnels shut down cleanly before exit.

## Prerequisites

- **Rust** 1.90+ (`rustc`, `cargo`)
- **Node.js** 22+ and **pnpm** (repo dependencies installed via `pnpm install`)
- **macOS** 12+: Xcode Command Line Tools
- **Linux** (Debian / Ubuntu):
  ```sh
  sudo apt install libwebkit2gtk-4.1-dev libayatana-appindicator3-dev \
    librsvg2-dev build-essential curl file
  ```

## Development & Build

From the repository root:

```sh
# 1. Install Tauri CLI in app/
cd app && npm install

# 2. (Optional) Regenerate app & tray icons into app/src-tauri/icons/
npm run icons

# 3. Run Rust type-check and unit tests
npm run check
# or from repo root:
pnpm app:check

# 4. Build payload only (dist/, web/dist/, plugin/, prod node_modules, Node 22 sidecar)
npm run build:payload
# or from repo root:
pnpm app:payload

# 5. Build native desktop bundle (macOS .app, Linux .deb & .AppImage)
npm run build
# or from repo root:
pnpm app:build
```

### Development Mode

```sh
cd app && npm run dev
```

### Bundle Outputs

Under `app/src-tauri/target/release/bundle/`:

| Platform | Output |
| --- | --- |
| macOS | `macos/Colab Forge.app` (ad-hoc signed, `LSUIElement=true`) |
| Linux | `deb/*.deb` and `appimage/*.AppImage` |

### Running on macOS

```sh
open "app/src-tauri/target/release/bundle/macos/Colab Forge.app"
```

> **Downloading a pre-built macOS archive from GitHub Releases:** Release builds
> are ad-hoc signed (not Apple-notarized). If macOS Gatekeeper blocks the app
> after extracting it to `/Applications`, clear the quarantine attribute once:
>
> ```sh
> xattr -dr com.apple.quarantine "/Applications/Colab Forge.app"
> ```

### Running on Linux

```sh
sudo apt install ./app/src-tauri/target/release/bundle/deb/*.deb
# or run the AppImage directly:
chmod +x ./app/src-tauri/target/release/bundle/appimage/*.AppImage
./app/src-tauri/target/release/bundle/appimage/*.AppImage
```

> On GNOME, install/enable the AppIndicator extension to display tray menus.

## Configuration & Logs

| Purpose | Path |
| --- | --- |
| Desktop config (port, autostart, window bounds) | `~/.config/colab-forge/desktop.json` |
| Rotating daemon & app logs (5 MB x 3) | `~/.config/colab-forge/logs/daemon.log`, `app.log` |
| Daemon state & job history | `~/.config/colab-forge/state/` |

Set `COLAB_FORGE_APP_HOME=/tmp/cf-test` to isolate desktop config, logs, and
client configs during testing without touching your real home directory.
