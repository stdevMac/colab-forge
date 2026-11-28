// Colab Forge native desktop tray app (macOS & Linux).
//
// Supervises the bundled Node 22 sidecar + colab-forge daemon on loopback
// (127.0.0.1), polls `/api/tray-summary` every 5 seconds for live CU & GPU
// status, opens the Web Studio in a native window, provides a one-click
// "Stop All GPUs" kill switch, and configures MCP clients.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod clients;
mod config;
mod logs;
mod supervisor;
mod tray_status;

use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime};

use clients::{find_client, ClientBridge, CLIENTS};
use config::{AppConfig, AppPaths, Geometry};
use logs::RotatingLog;
use serde::Deserialize;
use supervisor::{daemon_path, Snapshot, Status, Supervisor};
use tauri::image::Image;
use tauri::menu::{CheckMenuItem, Menu, MenuEvent, MenuItem, PredefinedMenuItem, Submenu};
use tauri::tray::{TrayIconBuilder, TrayIconEvent};
use tauri::webview::NewWindowResponse;
use tauri::{AppHandle, Manager, RunEvent, Url, WebviewUrl, WebviewWindowBuilder, WindowEvent, Wry};
use tauri_plugin_autostart::{MacosLauncher, ManagerExt as _};
use tauri_plugin_clipboard_manager::ClipboardExt as _;
use tauri_plugin_dialog::{DialogExt, MessageDialogButtons, MessageDialogKind};
use tauri_plugin_notification::NotificationExt as _;
use tauri_plugin_opener::OpenerExt as _;
use tray_status::{
    fetch_tray_summary, format_status_line, format_stop_all_label, format_tooltip, now_unix_secs,
    select_visual, should_enable_stop_all, stop_all_gpus, TraySummary, TrayVisual, POLL_EVERY,
};

const WINDOW: &str = "studio";
const DEFAULT_W: f64 = 1340.0;
const DEFAULT_H: f64 = 860.0;
const MIN_W: f64 = 960.0;
const MIN_H: f64 = 640.0;

// macOS: monochrome template images (black + alpha) tinted by the menu bar.
#[cfg(target_os = "macos")]
mod tray_icons {
    pub const IDLE: &[u8] = include_bytes!("../icons/tray.png");
    pub const ACTIVE: &[u8] = include_bytes!("../icons/tray-active.png");
    pub const STARTING: &[u8] = include_bytes!("../icons/tray-starting.png");
    pub const ATTENTION: &[u8] = include_bytes!("../icons/tray-attention.png");
    pub const TEMPLATE: bool = true;
}

// Linux / Windows: colour tray icons with status dot.
#[cfg(not(target_os = "macos"))]
mod tray_icons {
    pub const IDLE: &[u8] = include_bytes!("../icons/tray-color.png");
    pub const ACTIVE: &[u8] = include_bytes!("../icons/tray-color-active.png");
    pub const STARTING: &[u8] = include_bytes!("../icons/tray-color-starting.png");
    pub const ATTENTION: &[u8] = include_bytes!("../icons/tray-color-attention.png");
    pub const TEMPLATE: bool = false;
}

const MAX_SECRETS_FILE_BYTES: u64 = 256 * 1024;
const MIN_VAULT_SECRET_LEN: usize = 6;
const RECENT_LOGS_COPY_LIMIT: usize = 120;

#[derive(Clone, Debug, PartialEq, Eq)]
struct VaultFileStamp {
    exists: bool,
    mtime: Option<SystemTime>,
    len: u64,
}

fn inspect_vault_stamp(path: &Path) -> Option<VaultFileStamp> {
    if let Some(dir) = path.parent() {
        if std::fs::symlink_metadata(dir)
            .map(|m| m.file_type().is_symlink() || !m.is_dir())
            .unwrap_or(true)
        {
            return None;
        }
    }
    match std::fs::symlink_metadata(path) {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Some(VaultFileStamp {
            exists: false,
            mtime: None,
            len: 0,
        }),
        Err(_) => None,
        Ok(meta) => {
            if meta.file_type().is_symlink()
                || !meta.is_file()
                || meta.len() > MAX_SECRETS_FILE_BYTES
            {
                return None;
            }
            Some(VaultFileStamp {
                exists: true,
                mtime: meta.modified().ok(),
                len: meta.len(),
            })
        }
    }
}

/// Reload vault secrets into `log` only when `secrets.json` is a safe regular file
/// (`<= 256 KiB`, non-symlink) whose `(exists, mtime, len)` changed since `last_stamp`.
fn refresh_vault_secrets_if_changed(
    config_dir: &Path,
    last_stamp: &mut Option<VaultFileStamp>,
    log: &RotatingLog,
) -> bool {
    let path = config_dir.join("secrets.json");
    let Some(stamp) = inspect_vault_stamp(&path) else {
        return false;
    };
    if last_stamp.as_ref() == Some(&stamp) {
        return false;
    }
    let values = if stamp.exists {
        load_startup_secrets(config_dir)
    } else {
        load_env_fallback_secrets()
    };
    log.replace_secrets(values);
    *last_stamp = Some(stamp);
    true
}

fn load_env_fallback_secrets() -> Vec<String> {
    let mut seen = HashSet::new();
    let mut values = Vec::new();
    for key in ["HF_TOKEN", "WANDB_API_KEY"] {
        if let Ok(val) = std::env::var(key) {
            let trimmed = val.trim();
            if trimmed.len() >= MIN_VAULT_SECRET_LEN && seen.insert(trimmed.to_string()) {
                values.push(trimmed.to_string());
            }
        }
    }
    values
}

#[derive(Deserialize)]
struct VaultFile {
    #[serde(default)]
    secrets: HashMap<String, VaultEntry>,
}

#[derive(Deserialize)]
struct VaultEntry {
    value: String,
}

/// Safely load existing vault secret values from `~/.config/colab-forge/secrets.json`
/// (regular file only, refusing symlinks, capped at 256 KiB) for log redaction.
fn load_vault_secrets_from_file(path: &Path) -> Vec<String> {
    if let Some(dir) = path.parent() {
        if std::fs::symlink_metadata(dir)
            .map(|m| m.file_type().is_symlink() || !m.is_dir())
            .unwrap_or(true)
        {
            return Vec::new();
        }
    }
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return Vec::new();
    };
    if meta.file_type().is_symlink() || !meta.is_file() || meta.len() > MAX_SECRETS_FILE_BYTES {
        return Vec::new();
    }
    let mut opts = std::fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW);
    }
    let Ok(file) = opts.open(path) else {
        return Vec::new();
    };
    let Ok(opened_meta) = file.metadata() else {
        return Vec::new();
    };
    if !opened_meta.is_file() || opened_meta.len() > MAX_SECRETS_FILE_BYTES {
        return Vec::new();
    }
    let mut bytes = Vec::with_capacity((opened_meta.len() as usize).min(32 * 1024));
    if file
        .take(MAX_SECRETS_FILE_BYTES + 1)
        .read_to_end(&mut bytes)
        .is_err()
        || bytes.len() as u64 > MAX_SECRETS_FILE_BYTES
    {
        return Vec::new();
    }
    let Ok(parsed) = serde_json::from_slice::<VaultFile>(&bytes) else {
        return Vec::new();
    };
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for entry in parsed.secrets.into_values() {
        let trimmed = entry.value.trim();
        if trimmed.len() >= MIN_VAULT_SECRET_LEN && seen.insert(trimmed.to_string()) {
            out.push(trimmed.to_string());
        }
    }
    out
}

fn load_startup_secrets(config_dir: &Path) -> Vec<String> {
    let mut values = load_vault_secrets_from_file(&config_dir.join("secrets.json"));
    let mut seen: HashSet<String> = values.iter().cloned().collect();
    for key in ["HF_TOKEN", "WANDB_API_KEY"] {
        if let Ok(val) = std::env::var(key) {
            let trimmed = val.trim();
            if trimmed.len() >= MIN_VAULT_SECRET_LEN && seen.insert(trimmed.to_string()) {
                values.push(trimmed.to_string());
            }
        }
    }
    values
}

struct TrayIconCache {
    starting: Image<'static>,
    idle: Image<'static>,
    active: Image<'static>,
    attention: Image<'static>,
}

impl TrayIconCache {
    fn load() -> tauri::Result<Self> {
        Ok(Self {
            starting: Image::from_bytes(tray_icons::STARTING)?.to_owned(),
            idle: Image::from_bytes(tray_icons::IDLE)?.to_owned(),
            active: Image::from_bytes(tray_icons::ACTIVE)?.to_owned(),
            attention: Image::from_bytes(tray_icons::ATTENTION)?.to_owned(),
        })
    }

    fn get(&self, visual: TrayVisual) -> Image<'static> {
        match visual {
            TrayVisual::Starting => self.starting.clone(),
            TrayVisual::Idle => self.idle.clone(),
            TrayVisual::Active => self.active.clone(),
            TrayVisual::Attention => self.attention.clone(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct TrayUiState {
    status_text: String,
    open_studio_enabled: bool,
    stop_all_text: String,
    stop_all_enabled: bool,
    copy_mcp_enabled: bool,
    tooltip: String,
    visual: TrayVisual,
}

struct Items {
    status: MenuItem<Wry>,
    open_studio: MenuItem<Wry>,
    stop_all: MenuItem<Wry>,
    copy_mcp: MenuItem<Wry>,
    clients: Vec<(&'static str, CheckMenuItem<Wry>)>,
    autostart: CheckMenuItem<Wry>,
}

struct Shared {
    paths: AppPaths,
    config: Arc<Mutex<AppConfig>>,
    config_save_tx: SyncSender<()>,
    config_save_lock: Arc<Mutex<()>>,
    sup: Arc<Supervisor>,
    bridge: ClientBridge,
    app_log: Arc<RotatingLog>,
    daemon_log: Arc<RotatingLog>,
    items: Items,
    tray_icons: TrayIconCache,
    origin: Arc<Mutex<Option<Url>>>,
    open_when_ready: Mutex<bool>,
    last_client_refresh: Mutex<Option<Instant>>,
    last_client_ui: Mutex<HashMap<&'static str, (String, bool)>>,
    last_tray_ui: Mutex<Option<TrayUiState>>,
    latest_summary: Mutex<Option<TraySummary>>,
    vault_stamp: Mutex<Option<VaultFileStamp>>,
    shutting_down: Arc<AtomicBool>,
    shutdown_wake: Arc<(Mutex<()>, Condvar)>,
}

impl Shared {
    /// Queue a non-blocking config save on the dedicated background worker thread
    /// so `fsync` never stalls the UI main thread.
    fn save_config_async(&self) {
        let _ = self.config_save_tx.try_send(());
    }

    /// Synchronously persist config (used only on `RunEvent::Exit` before process exit).
    fn save_config_sync(&self) {
        let _save_guard = self.config_save_lock.lock().unwrap();
        let cfg = self.config.lock().unwrap().clone();
        if let Err(err) = cfg.save(&self.paths.config_file()) {
            self.app_log
                .line("app", &format!("could not save desktop.json: {err}"));
        }
    }

    fn log(&self, msg: &str) {
        self.app_log.line("app", msg);
    }
}

fn shared(app: &AppHandle) -> tauri::State<'_, Arc<Shared>> {
    app.state::<Arc<Shared>>()
}

// ---------------------------------------------------------------- helpers

fn dialog(app: &AppHandle, title: &str, text: &str, kind: MessageDialogKind) {
    app.dialog()
        .message(text)
        .title(title)
        .kind(kind)
        .buttons(MessageDialogButtons::Ok)
        .blocking_show();
}

fn confirm(app: &AppHandle, title: &str, text: &str, ok: &str, cancel: &str) -> bool {
    app.dialog()
        .message(text)
        .title(title)
        .kind(MessageDialogKind::Info)
        .buttons(MessageDialogButtons::OkCancelCustom(
            ok.into(),
            cancel.into(),
        ))
        .blocking_show()
}

fn notify(app: &AppHandle, title: &str, body: &str) {
    if let Err(err) = app.notification().builder().title(title).body(body).show() {
        shared(app).log(&format!("notification error: {err}"));
    }
}

fn background(app: &AppHandle, f: impl FnOnce(AppHandle) + Send + 'static) {
    let h = app.clone();
    let _ = std::thread::Builder::new()
        .name("app-worker".into())
        .spawn(move || f(h));
}

fn is_external_link(url: &Url) -> bool {
    matches!(url.scheme(), "http" | "https" | "mailto")
}

fn open_external(app: &AppHandle, url: &Url) {
    if is_external_link(url) {
        if let Err(err) = app.opener().open_url(url.as_str(), None::<&str>) {
            shared(app).log(&format!("could not open external link: {err}"));
        }
    }
}

fn set_dock_visible(app: &AppHandle, visible: bool) {
    #[cfg(target_os = "macos")]
    {
        let policy = if visible {
            tauri::ActivationPolicy::Regular
        } else {
            tauri::ActivationPolicy::Accessory
        };
        let _ = app.set_activation_policy(policy);
    }
    #[cfg(not(target_os = "macos"))]
    let _ = (app, visible);
}

// ---------------------------------------------------------------- Web Studio window

fn studio_url(app: &AppHandle) -> Option<Url> {
    let base = shared(app).sup.base_url()?;
    format!("{base}/").parse().ok()
}

fn is_splash_url(url: &Url) -> bool {
    #[cfg(target_os = "windows")]
    if matches!(url.scheme(), "http" | "https")
        && url.host_str() == Some("tauri.localhost")
        && url.port().is_none()
    {
        return true;
    }
    url.scheme() == "tauri" && url.host_str() == Some("localhost") && url.port().is_none()
}

fn is_allowed_studio_navigation(target: &Url, allowed_origin: Option<&Url>) -> bool {
    if target.as_str() == "about:blank" || is_splash_url(target) {
        return true;
    }
    allowed_origin.is_some_and(|o| o.origin() == target.origin())
}

fn splash_webview_url(port: u16) -> WebviewUrl {
    WebviewUrl::App(PathBuf::from(format!("index.html?port={port}")))
}

fn geometry_visible(app: &AppHandle, g: &Geometry) -> bool {
    let Ok(monitors) = app.available_monitors() else {
        return false;
    };
    monitors.iter().any(|m| {
        let scale = m.scale_factor();
        let p = m.position().to_logical::<f64>(scale);
        let s = m.size().to_logical::<f64>(scale);
        g.x + 80.0 > p.x
            && g.x < p.x + s.width - 80.0
            && g.y >= p.y - 10.0
            && g.y < p.y + s.height - 80.0
    })
}

fn open_studio(app: &AppHandle) {
    let st = shared(app);
    let snap = st.sup.snapshot();
    let effective_port = if snap.port != 0 {
        snap.port
    } else {
        st.config.lock().unwrap().port
    };
    let expected_url: Option<Url> = format!("http://127.0.0.1:{effective_port}/").parse().ok();

    let (webview_url, live_ready) = if snap.status == Status::Running {
        if let Some(url) = studio_url(app) {
            *st.origin.lock().unwrap() = Some(url.clone());
            (WebviewUrl::External(url), true)
        } else {
            *st.origin.lock().unwrap() = expected_url;
            (splash_webview_url(effective_port), false)
        }
    } else {
        *st.origin.lock().unwrap() = expected_url;
        (splash_webview_url(effective_port), false)
    };

    set_dock_visible(app, true);

    if let Some(window) = app.get_webview_window(WINDOW) {
        if live_ready {
            if let (Ok(current), Some(target)) = (window.url(), studio_url(app)) {
                if is_splash_url(&current) {
                    let _ = window.navigate(target);
                }
            }
        }
        let _ = window.show();
        let _ = window.unminimize();
        let _ = window.set_focus();
        return;
    }

    let nav_origin = Arc::clone(&st.origin);
    let nav_app = app.clone();
    let popup_app = app.clone();

    let mut builder = WebviewWindowBuilder::new(app, WINDOW, webview_url)
        .title("Colab Forge")
        .inner_size(DEFAULT_W, DEFAULT_H)
        .min_inner_size(MIN_W, MIN_H)
        .resizable(true)
        .initialization_script(if cfg!(target_os = "macos") {
            "window.__COLAB_FORGE_DESKTOP__ = { platform: 'macos', overlayTitlebar: true };"
        } else {
            "window.__COLAB_FORGE_DESKTOP__ = { platform: 'linux', overlayTitlebar: false };"
        })
        .on_navigation(move |u| {
            let origin_guard = nav_origin.lock().unwrap();
            if is_allowed_studio_navigation(u, origin_guard.as_ref()) {
                return true;
            }
            drop(origin_guard);
            open_external(&nav_app, u);
            false
        })
        .on_new_window(move |u, _features| {
            open_external(&popup_app, &u);
            NewWindowResponse::Deny
        });

    #[cfg(target_os = "macos")]
    {
        builder = builder
            .title_bar_style(tauri::TitleBarStyle::Overlay)
            .hidden_title(true);
    }

    let saved = st.config.lock().unwrap().window;
    match saved {
        Some(g) if g.width >= MIN_W && g.height >= MIN_H && geometry_visible(app, &g) => {
            builder = builder.inner_size(g.width, g.height).position(g.x, g.y);
        }
        Some(g) if g.width >= MIN_W && g.height >= MIN_H => {
            builder = builder.inner_size(g.width, g.height).center();
        }
        _ => builder = builder.center(),
    }

    match builder.build() {
        Ok(window) => {
            let _ = window.set_focus();
            let h = app.clone();
            window.on_window_event(move |event| match event {
                WindowEvent::Moved(_) | WindowEvent::Resized(_) => remember_geometry(&h, false),
                WindowEvent::CloseRequested { .. } => remember_geometry(&h, true),
                WindowEvent::Destroyed => set_dock_visible(&h, false),
                _ => {}
            });
        }
        Err(err) => st.log(&format!("could not open Web Studio window: {err}")),
    }
}

fn remember_geometry(app: &AppHandle, persist: bool) {
    let Some(w) = app.get_webview_window(WINDOW) else {
        return;
    };
    if w.is_minimized().unwrap_or(false) || w.is_fullscreen().unwrap_or(false) {
        return;
    }
    let Ok(scale) = w.scale_factor() else { return };
    let (Ok(pos), Ok(size)) = (w.outer_position(), w.inner_size()) else {
        return;
    };
    let pos = pos.to_logical::<f64>(scale);
    let size = size.to_logical::<f64>(scale);
    let st = shared(app);
    st.config.lock().unwrap().window = Some(Geometry {
        x: pos.x,
        y: pos.y,
        width: size.width,
        height: size.height,
    });
    if persist {
        st.save_config_async();
    }
}

// ---------------------------------------------------------------- status & tray polling

fn apply_tray_state(app: &AppHandle, snap: &Snapshot, summary: Option<&TraySummary>) {
    let st = shared(app);
    let line = format_status_line(&snap.status, summary, now_unix_secs());
    let running = snap.status == Status::Running;
    let next = TrayUiState {
        tooltip: format_tooltip(&line),
        status_text: line,
        open_studio_enabled: snap.status != Status::Stopped,
        stop_all_text: format_stop_all_label(summary),
        stop_all_enabled: should_enable_stop_all(&snap.status, summary),
        copy_mcp_enabled: running,
        visual: select_visual(&snap.status, summary),
    };

    let prev = {
        let mut last = st.last_tray_ui.lock().unwrap();
        if last.as_ref() == Some(&next) {
            return;
        }
        last.replace(next.clone())
    };

    let h = app.clone();
    let _ = app.run_on_main_thread(move || {
        let st = shared(&h);
        if prev
            .as_ref()
            .is_none_or(|p| p.status_text != next.status_text)
        {
            let _ = st.items.status.set_text(&next.status_text);
        }
        if prev
            .as_ref()
            .is_none_or(|p| p.open_studio_enabled != next.open_studio_enabled)
        {
            let _ = st.items.open_studio.set_enabled(next.open_studio_enabled);
        }
        if prev
            .as_ref()
            .is_none_or(|p| p.stop_all_text != next.stop_all_text)
        {
            let _ = st.items.stop_all.set_text(&next.stop_all_text);
        }
        if prev
            .as_ref()
            .is_none_or(|p| p.stop_all_enabled != next.stop_all_enabled)
        {
            let _ = st.items.stop_all.set_enabled(next.stop_all_enabled);
        }
        if prev
            .as_ref()
            .is_none_or(|p| p.copy_mcp_enabled != next.copy_mcp_enabled)
        {
            let _ = st.items.copy_mcp.set_enabled(next.copy_mcp_enabled);
        }

        if let Some(tray) = h.tray_by_id("main") {
            if prev.as_ref().is_none_or(|p| p.tooltip != next.tooltip) {
                let _ = tray.set_tooltip(Some(&next.tooltip));
            }
            if prev.as_ref().is_none_or(|p| p.visual != next.visual) {
                let _ = tray.set_icon(Some(st.tray_icons.get(next.visual)));
                let _ = tray.set_icon_as_template(tray_icons::TEMPLATE);
            }
        }
    });
}

fn on_daemon_status(app: &AppHandle, snap: Snapshot) {
    let st = shared(app);
    let summary = if snap.status == Status::Running {
        let fresh = fetch_tray_summary(snap.port);
        *st.latest_summary.lock().unwrap() = fresh.clone();
        fresh
    } else {
        *st.latest_summary.lock().unwrap() = None;
        None
    };

    st.log(&format!(
        "daemon status: {:?} (port {}{}, pid {}, restarts {})",
        snap.status,
        snap.port,
        if snap.port_fallback { " fallback" } else { "" },
        snap.pid
            .map(|p| p.to_string())
            .unwrap_or_else(|| "-".into()),
        snap.restarts
    ));
    apply_tray_state(app, &snap, summary.as_ref());

    if snap.status != Status::Running {
        return;
    }

    let h = app.clone();
    let _ = app.run_on_main_thread(move || {
        let st = shared(&h);
        if let (Some(w), Some(url)) = (h.get_webview_window(WINDOW), studio_url(&h)) {
            *st.origin.lock().unwrap() = Some(url.clone());
            let _ = w.navigate(url);
        }
        let first_run = !st.config.lock().unwrap().first_run_done;
        let pending = std::mem::take(&mut *st.open_when_ready.lock().unwrap());
        if first_run || pending {
            open_studio(&h);
            if first_run {
                st.config.lock().unwrap().first_run_done = true;
                st.save_config_async();
            }
        }
    });
    refresh_clients(app, true);
}

fn on_port_change(app: &AppHandle, old: u16, new: u16) {
    let st = shared(app);
    st.log(&format!(
        "port {old} unavailable; using session-only fallback port {new} (desktop.json unchanged)"
    ));
    notify(
        app,
        "Colab Forge — Port Fallback",
        &format!(
            "Port {old} is in use. Running this session on 127.0.0.1:{new} (saved port {old} unchanged)."
        ),
    );
}

fn watch_tray_summary(app: &AppHandle) {
    let st = shared(app);
    let shutting_down = Arc::clone(&st.shutting_down);
    let wake = Arc::clone(&st.shutdown_wake);
    let h = app.clone();
    let _ = std::thread::Builder::new()
        .name("tray-summary-poll".into())
        .spawn(move || {
            let (lock, cvar) = &*wake;
            while !shutting_down.load(Ordering::Acquire) {
                let guard = lock.lock().unwrap();
                let _ = cvar.wait_timeout(guard, POLL_EVERY).unwrap();
                if shutting_down.load(Ordering::Acquire) {
                    break;
                }
                refresh_tray_summary_now(&h);
            }
        });
}

fn refresh_tray_summary_now(app: &AppHandle) {
    let st = shared(app);
    {
        let mut stamp = st.vault_stamp.lock().unwrap();
        if refresh_vault_secrets_if_changed(&st.paths.config_dir, &mut stamp, &st.daemon_log) {
            st.log("reloaded updated vault secrets for log redaction");
        }
    }
    let snap = st.sup.snapshot();
    if snap.status != Status::Running {
        apply_tray_state(app, &snap, None);
        return;
    }
    let summary = fetch_tray_summary(snap.port);
    *st.latest_summary.lock().unwrap() = summary.clone();
    apply_tray_state(app, &snap, summary.as_ref());
}

const CLIPBOARD_CMD_TIMEOUT: Duration = Duration::from_secs(5);

fn pipe_to_clipboard_cmd_with_timeout(
    bin: &str,
    args: &[&str],
    text: &str,
    timeout: Duration,
) -> Result<(), String> {
    let mut cmd = Command::new(bin);
    cmd.args(args)
        .env_clear()
        .env("PATH", "/usr/bin:/bin:/usr/local/bin")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    for key in [
        "DISPLAY",
        "WAYLAND_DISPLAY",
        "XDG_RUNTIME_DIR",
        "XAUTHORITY",
        "HOME",
        "USER",
    ] {
        if let Ok(val) = std::env::var(key) {
            cmd.env(key, val);
        }
    }

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }

    let mut child = cmd.spawn().map_err(|e| format!("{bin}: {e}"))?;
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(text.as_bytes());
    }

    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                return if status.success() {
                    Ok(())
                } else {
                    Err(format!("{bin} exited with {status}"))
                };
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    #[cfg(unix)]
                    if let Ok(pid) = i32::try_from(child.id()) {
                        if pid > 0 {
                            unsafe {
                                libc::kill(-pid, libc::SIGKILL);
                            }
                        }
                    }
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!(
                        "{bin} timed out after {}s",
                        timeout.as_secs().max(1)
                    ));
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("{bin} wait: {e}"));
            }
        }
    }
}

fn pipe_to_clipboard_cmd(bin: &str, args: &[&str], text: &str) -> Result<(), String> {
    pipe_to_clipboard_cmd_with_timeout(bin, args, text, CLIPBOARD_CMD_TIMEOUT)
}

fn copy_text_with_fallback(app: &AppHandle, text: &str) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        if pipe_to_clipboard_cmd("/usr/bin/pbcopy", &[], text).is_ok() {
            return Ok(());
        }
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if std::env::var_os("WAYLAND_DISPLAY").is_some() {
            for bin in ["/usr/bin/wl-copy", "/usr/local/bin/wl-copy"] {
                if Path::new(bin).is_file() && pipe_to_clipboard_cmd(bin, &[], text).is_ok() {
                    return Ok(());
                }
            }
        }
        for bin in ["/usr/bin/xclip", "/usr/local/bin/xclip"] {
            if Path::new(bin).is_file()
                && pipe_to_clipboard_cmd(bin, &["-selection", "clipboard"], text).is_ok()
            {
                return Ok(());
            }
        }
        for bin in ["/usr/bin/wl-copy", "/usr/local/bin/wl-copy"] {
            if Path::new(bin).is_file() && pipe_to_clipboard_cmd(bin, &[], text).is_ok() {
                return Ok(());
            }
        }
    }
    app.clipboard()
        .write_text(text)
        .map_err(|e| e.to_string())
}

fn handle_copy_recent_logs(app: &AppHandle) {
    background(app, |app| {
        let st = shared(&app);
        let lines = st.daemon_log.recent_lines(RECENT_LOGS_COPY_LIMIT);
        if lines.is_empty() {
            notify(
                &app,
                "Colab Forge",
                "No recent daemon log lines captured yet.",
            );
            return;
        }
        let count = lines.len();
        let payload = lines.join("\n");
        match copy_text_with_fallback(&app, &payload) {
            Ok(()) => {
                let unit = if count == 1 { "line" } else { "lines" };
                notify(
                    &app,
                    "Colab Forge",
                    &format!("Copied {count} recent redacted daemon log {unit} to clipboard."),
                );
            }
            Err(err) => {
                st.log(&format!("could not copy recent daemon logs: {err}"));
                notify(
                    &app,
                    "Colab Forge",
                    "Could not copy recent daemon logs to clipboard.",
                );
            }
        }
    });
}

// ---------------------------------------------------------------- actions

fn handle_stop_all_gpus(app: &AppHandle) {
    background(app, |app| {
        let st = shared(&app);
        let snap = st.sup.snapshot();
        if snap.status != Status::Running {
            notify(
                &app,
                "Colab Forge",
                "Local daemon is not running; no active GPUs to stop.",
            );
            return;
        }
        st.log("Stop All GPUs triggered from tray menu");
        match stop_all_gpus(snap.port) {
            Ok(res) => {
                let msg = if res.stopped.is_empty() {
                    "No active GPU sessions were running.".to_string()
                } else if res.stopped.len() == 1 {
                    format!("Stopped 1 GPU session ({}).", res.stopped[0])
                } else {
                    format!(
                        "Stopped {} GPU sessions: {}",
                        res.stopped.len(),
                        res.stopped.join(", ")
                    )
                };
                st.log(&msg);
                notify(&app, "Colab Forge — Stop All GPUs", &msg);
                refresh_tray_summary_now(&app);
            }
            Err(err) => {
                st.log(&format!("Stop All GPUs failed: {err}"));
                notify(&app, "Colab Forge — Stop All GPUs Failed", &err);
            }
        }
    });
}

fn handle_run_doctor(app: &AppHandle) {
    background(app, |app| {
        let st = shared(&app);
        let path_env = daemon_path();
        match st.bridge.run_doctor(&path_env) {
            Ok(res) => {
                let output = res.combined_output();
                let body = if output.is_empty() {
                    format!("colab-forge doctor exited with status {}.", res.exit_code)
                } else {
                    output
                };
                let kind = if res.success {
                    MessageDialogKind::Info
                } else {
                    MessageDialogKind::Warning
                };
                dialog(&app, "Colab Forge — Doctor Report", &body, kind);
            }
            Err(err) => {
                dialog(&app, "Colab Forge — Doctor Failed", &err, MessageDialogKind::Error);
            }
        }
    });
}

fn refresh_clients(app: &AppHandle, force: bool) {
    {
        let st = shared(app);
        let mut last = st.last_client_refresh.lock().unwrap();
        if !force
            && last
                .map(|t| t.elapsed() < Duration::from_secs(3))
                .unwrap_or(false)
        {
            return;
        }
        *last = Some(Instant::now());
    }
    background(app, |app| {
        let st = shared(&app);
        let list = st.bridge.list();
        let mut updates: Vec<(&'static str, String, bool)> = Vec::new();
        {
            let mut last = st.last_client_ui.lock().unwrap();
            for info in list {
                let label = if info.error.is_some() {
                    format!("{} (config unreadable)", info.label)
                } else if !info.installed && !info.connected {
                    format!("{} (not installed)", info.label)
                } else {
                    info.label.to_string()
                };
                let next = (label.clone(), info.connected);
                if last.get(info.id) != Some(&next) {
                    last.insert(info.id, next);
                    updates.push((info.id, label, info.connected));
                }
            }
        }
        if updates.is_empty() {
            return;
        }
        let h = app.clone();
        let _ = app.run_on_main_thread(move || {
            let st = shared(&h);
            for (id, label, checked) in updates {
                if let Some((_, item)) = st.items.clients.iter().find(|(cid, _)| *cid == id) {
                    let _ = item.set_text(label);
                    let _ = item.set_checked(checked);
                }
            }
        });
    });
}

fn handle_client_clicked(app: &AppHandle, client_id: &'static str) {
    background(app, move |app| {
        let st = shared(&app);
        let Some(spec) = find_client(client_id) else {
            return;
        };
        let status = st
            .bridge
            .list()
            .into_iter()
            .find(|c| c.id == client_id);
        let Some(status) = status else {
            return;
        };

        if let Some(err) = &status.error {
            dialog(
                &app,
                &format!("{} config unreadable", spec.label),
                &format!(
                    "Could not read {}:\n\n{err}\n\nNo changes were made.",
                    status.config_path.display()
                ),
                MessageDialogKind::Error,
            );
            refresh_clients(&app, true);
            return;
        }

        let port = st.sup.snapshot().port;
        let mcp_url = format!("http://127.0.0.1:{port}/mcp");

        if status.connected {
            let ask = format!(
                "Remove the colab-forge MCP entry from {}?\n\nConfig file: {}",
                spec.label,
                status.config_path.display()
            );
            if confirm(
                &app,
                &format!("Disconnect {}", spec.label),
                &ask,
                "Disconnect",
                "Cancel",
            ) {
                match st.bridge.connect(client_id, &mcp_url, true) {
                    Ok(res) if res.success => {
                        let out = res.combined_output();
                        st.log(&format!("disconnected client {client_id}: {out}"));
                        dialog(
                            &app,
                            &format!("Disconnected {}", spec.label),
                            &format!("{out}\n\n{}", spec.restart_hint),
                            MessageDialogKind::Info,
                        );
                    }
                    Ok(res) => {
                        dialog(
                            &app,
                            &format!("Could not disconnect {}", spec.label),
                            &res.combined_output(),
                            MessageDialogKind::Error,
                        );
                    }
                    Err(err) => {
                        dialog(
                            &app,
                            &format!("Could not disconnect {}", spec.label),
                            &err,
                            MessageDialogKind::Error,
                        );
                    }
                }
            }
            refresh_clients(&app, true);
            return;
        }

        match st.bridge.connect(client_id, &mcp_url, false) {
            Ok(res) if res.success => {
                let out = res.combined_output();
                st.log(&format!("connected client {client_id}: {out}"));
                dialog(
                    &app,
                    &format!("Connected {}", spec.label),
                    &format!("{out}\n\nMCP Endpoint: {mcp_url}\n\n{}", spec.restart_hint),
                    MessageDialogKind::Info,
                );
            }
            Ok(res) => {
                dialog(
                    &app,
                    &format!("Could not connect {}", spec.label),
                    &res.combined_output(),
                    MessageDialogKind::Error,
                );
            }
            Err(err) => {
                dialog(
                    &app,
                    &format!("Could not connect {}", spec.label),
                    &err,
                    MessageDialogKind::Error,
                );
            }
        }
        refresh_clients(&app, true);
    });
}

// ---------------------------------------------------------------- menu handling

fn on_menu(app: &AppHandle, event: MenuEvent) {
    match event.id().as_ref() {
        "open_studio" => open_studio(app),
        "stop_all" => handle_stop_all_gpus(app),
        "copy_mcp" => {
            let st = shared(app);
            let port = st.sup.snapshot().port;
            let url = format!("http://127.0.0.1:{port}/mcp");
            match app.clipboard().write_text(&url) {
                Ok(()) => notify(app, "Colab Forge", &format!("Copied {url}")),
                Err(err) => st.log(&format!("clipboard copy failed: {err}")),
            }
        }
        "autostart" => {
            let st = shared(app);
            let al = app.autolaunch();
            let currently_enabled = al.is_enabled().unwrap_or(false);
            let res = if currently_enabled {
                al.disable()
            } else {
                al.enable()
            };
            if let Err(err) = res {
                st.log(&format!("start at login toggle failed: {err}"));
            }
            let now_enabled = al.is_enabled().unwrap_or(false);
            st.config.lock().unwrap().autostart = now_enabled;
            st.save_config_async();
            let _ = st.items.autostart.set_checked(now_enabled);
        }
        "restart" => {
            shared(app).log("Restart Daemon requested from tray menu");
            shared(app).sup.request_restart();
        }
        "doctor" => handle_run_doctor(app),
        "logs" => {
            let st = shared(app);
            let log_file = st.daemon_log.path().to_path_buf();
            let target = if log_file.exists() {
                log_file
            } else {
                st.paths.log_dir.clone()
            };
            let res = if target.is_file() {
                tauri_plugin_opener::reveal_item_in_dir(&target)
            } else {
                app.opener()
                    .open_path(target.to_string_lossy(), None::<&str>)
            };
            if let Err(err) = res {
                st.log(&format!("could not open logs: {err}"));
            }
        }
        "copy_logs" => handle_copy_recent_logs(app),
        "quit" => app.exit(0),
        other => {
            if let Some(cid) = other.strip_prefix("client:") {
                if let Some(spec) = find_client(cid) {
                    handle_client_clicked(app, spec.id);
                }
            }
        }
    }
}

#[cfg(target_os = "macos")]
fn app_menu(app: &AppHandle) -> tauri::Result<Menu<Wry>> {
    let quit = MenuItem::with_id(app, "quit", "Quit colab-forge", true, Some("CmdOrCtrl+Q"))?;
    let app_sub = Submenu::with_items(
        app,
        "Colab Forge",
        true,
        &[
            &PredefinedMenuItem::hide(app, None)?,
            &PredefinedMenuItem::hide_others(app, None)?,
            &PredefinedMenuItem::separator(app)?,
            &quit,
        ],
    )?;
    let edit = Submenu::with_items(
        app,
        "Edit",
        true,
        &[
            &PredefinedMenuItem::undo(app, None)?,
            &PredefinedMenuItem::redo(app, None)?,
            &PredefinedMenuItem::separator(app)?,
            &PredefinedMenuItem::cut(app, None)?,
            &PredefinedMenuItem::copy(app, None)?,
            &PredefinedMenuItem::paste(app, None)?,
            &PredefinedMenuItem::select_all(app, None)?,
        ],
    )?;
    let window = Submenu::with_items(
        app,
        "Window",
        true,
        &[
            &PredefinedMenuItem::minimize(app, None)?,
            &PredefinedMenuItem::close_window(app, Some("Close Window"))?,
        ],
    )?;
    Menu::with_items(app, &[&app_sub, &edit, &window])
}

// ---------------------------------------------------------------- private dir & single instance

fn private_dir(dir: &std::path::Path) -> std::io::Result<()> {
    if let Ok(meta) = std::fs::symlink_metadata(dir) {
        if meta.file_type().is_symlink() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("refusing symlink directory: {}", dir.display()),
            ));
        }
        if !meta.is_dir() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("expected directory, found non-directory: {}", dir.display()),
            ));
        }
    }
    std::fs::create_dir_all(dir)?;
    let meta = std::fs::symlink_metadata(dir)?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("refusing unsafe directory path: {}", dir.display()),
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

#[cfg(target_os = "macos")]
mod instance {
    use std::fs::File;
    use std::io::Write;
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::Path;
    use std::time::{Duration, Instant};

    pub enum Claim {
        Won(File, std::io::Result<UnixListener>),
        Lost,
        Failed,
    }

    pub fn claim(dir: &Path) -> Claim {
        use std::os::unix::fs::OpenOptionsExt;
        if super::private_dir(dir).is_err() {
            return Claim::Failed;
        }
        let Ok(file) = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(dir.join("app.lock"))
        else {
            return Claim::Failed;
        };
        match file.try_lock() {
            Ok(()) => {
                let sock = dir.join("app.sock");
                let _ = std::fs::remove_file(&sock);
                let listener = UnixListener::bind(&sock);
                if listener.is_ok() {
                    use std::os::unix::fs::PermissionsExt;
                    let _ = std::fs::set_permissions(&sock, std::fs::Permissions::from_mode(0o600));
                }
                Claim::Won(file, listener)
            }
            Err(std::fs::TryLockError::WouldBlock) => Claim::Lost,
            Err(_) => Claim::Failed,
        }
    }

    pub fn notify(dir: &Path) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if let Ok(mut stream) = UnixStream::connect(dir.join("app.sock")) {
                let _ = stream.write_all(b"open\n");
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    pub fn listen(listener: UnixListener, on_open: impl Fn() + Send + 'static) {
        let _ = std::thread::Builder::new()
            .name("single-instance".into())
            .spawn(move || {
                for conn in listener.incoming() {
                    if conn.is_ok() {
                        on_open();
                    }
                }
            });
    }
}

#[cfg(target_os = "macos")]
fn claim_instance() -> Option<(std::fs::File, std::io::Result<std::os::unix::net::UnixListener>)> {
    let paths = AppPaths::resolve();
    match instance::claim(&paths.config_dir) {
        instance::Claim::Won(lock, listener) => Some((lock, listener)),
        instance::Claim::Lost => {
            instance::notify(&paths.config_dir);
            std::process::exit(0);
        }
        instance::Claim::Failed => None,
    }
}

// ---------------------------------------------------------------- main

fn main() {
    #[cfg(target_os = "macos")]
    let (_instance_lock, instance_listener) = match claim_instance() {
        Some((lock, listener)) => (Some(lock), Some(listener)),
        None => (None, None),
    };

    let builder = tauri::Builder::default();
    #[cfg(not(target_os = "macos"))]
    let builder = builder.plugin(tauri_plugin_single_instance::init(|app, _argv, _cwd| {
        open_studio(app);
    }));

    let builder = builder
        .plugin(tauri_plugin_autostart::init(
            MacosLauncher::LaunchAgent,
            None,
        ))
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_clipboard_manager::init())
        .plugin(tauri_plugin_notification::init());

    #[cfg(target_os = "macos")]
    let builder = builder.menu(app_menu);

    let app = builder
        .on_menu_event(on_menu)
        .setup(move |app| {
            set_dock_visible(app.handle(), false);
            let handle = app.handle().clone();

            let paths = AppPaths::resolve();
            private_dir(&paths.config_dir)?;
            private_dir(&paths.log_dir)?;

            let initial_vault_stamp = inspect_vault_stamp(&paths.config_dir.join("secrets.json"));
            let secrets = Arc::new(Mutex::new(load_startup_secrets(&paths.config_dir)));
            let app_log = RotatingLog::new(paths.log_dir.join("app.log"), Arc::clone(&secrets));
            let daemon_log =
                RotatingLog::new(paths.log_dir.join("daemon.log"), Arc::clone(&secrets));
            let cfg = AppConfig::load(&paths.config_file());
            let config_arc = Arc::new(Mutex::new(cfg.clone()));
            let config_save_lock = Arc::new(Mutex::new(()));
            let (config_save_tx, config_save_rx) = mpsc::sync_channel::<()>(1);
            {
                let cfg_ref = Arc::clone(&config_arc);
                let save_lock = Arc::clone(&config_save_lock);
                let cfg_path = paths.config_file();
                let save_log = Arc::clone(&app_log);
                let _ = std::thread::Builder::new()
                    .name("config-saver".into())
                    .spawn(move || {
                        while config_save_rx.recv().is_ok() {
                            let _guard = save_lock.lock().unwrap();
                            let snapshot = cfg_ref.lock().unwrap().clone();
                            if let Err(err) = snapshot.save(&cfg_path) {
                                save_log
                                    .line("app", &format!("could not save desktop.json: {err}"));
                            }
                        }
                    });
            }

            app_log.line(
                "app",
                &format!(
                    "Colab Forge {} starting; config {}; logs {}",
                    app.package_info().version,
                    paths.config_file().display(),
                    paths.log_dir.display()
                ),
            );

            let exe_dir: PathBuf = std::env::current_exe()?
                .parent()
                .map(PathBuf::from)
                .ok_or("no executable directory")?;
            let node = exe_dir.join(if cfg!(windows) { "node.exe" } else { "node" });
            let daemon_dir = app.path().resource_dir()?.join("daemon");

            let h1 = handle.clone();
            let h2 = handle.clone();
            let sup = Supervisor::new(
                supervisor::Config {
                    node: node.clone(),
                    daemon_dir: daemon_dir.clone(),
                    port: cfg.port,
                    extra_env: Vec::new(),
                    daemon_log: Arc::clone(&daemon_log),
                    app_log: Arc::clone(&app_log),
                },
                move |snap| on_daemon_status(&h1, snap),
                move |old, new| on_port_change(&h2, old, new),
            );

            // Build tray menu items
            let status_item = MenuItem::with_id(
                app,
                "status",
                "Starting colab-forge…",
                false,
                None::<&str>,
            )?;
            let open_studio_item = MenuItem::with_id(
                app,
                "open_studio",
                "Open Web Studio",
                true,
                None::<&str>,
            )?;
            let stop_all_item = MenuItem::with_id(
                app,
                "stop_all",
                "Stop All GPUs",
                false,
                None::<&str>,
            )?;
            let copy_mcp_item = MenuItem::with_id(
                app,
                "copy_mcp",
                "Copy MCP Endpoint",
                false,
                None::<&str>,
            )?;

            let mut client_items = Vec::new();
            for spec in CLIENTS {
                client_items.push((
                    spec.id,
                    CheckMenuItem::with_id(
                        app,
                        format!("client:{}", spec.id),
                        spec.label,
                        true,
                        false,
                        None::<&str>,
                    )?,
                ));
            }
            let client_refs: Vec<&dyn tauri::menu::IsMenuItem<Wry>> = client_items
                .iter()
                .map(|(_, item)| item as &dyn tauri::menu::IsMenuItem<Wry>)
                .collect();
            let connect_sub = Submenu::with_items(app, "Connect a client", true, &client_refs)?;

            let autostart_enabled = app.autolaunch().is_enabled().unwrap_or(cfg.autostart);
            let autostart_item = CheckMenuItem::with_id(
                app,
                "autostart",
                "Start at login",
                true,
                autostart_enabled,
                None::<&str>,
            )?;

            let restart_item =
                MenuItem::with_id(app, "restart", "Restart Daemon", true, None::<&str>)?;
            let doctor_item = MenuItem::with_id(app, "doctor", "Run Doctor", true, None::<&str>)?;
            let logs_item = MenuItem::with_id(app, "logs", "Show Logs", true, None::<&str>)?;
            let copy_logs_item = MenuItem::with_id(
                app,
                "copy_logs",
                "Copy Recent Daemon Logs",
                true,
                None::<&str>,
            )?;
            let troubleshoot_sub = Submenu::with_items(
                app,
                "Troubleshoot",
                true,
                &[&restart_item, &doctor_item, &logs_item, &copy_logs_item],
            )?;

            let quit_item =
                MenuItem::with_id(app, "quit", "Quit colab-forge", true, None::<&str>)?;

            let menu = Menu::with_items(
                app,
                &[
                    &status_item,
                    &PredefinedMenuItem::separator(app)?,
                    &open_studio_item,
                    &stop_all_item,
                    &copy_mcp_item,
                    &connect_sub,
                    &PredefinedMenuItem::separator(app)?,
                    &autostart_item,
                    &troubleshoot_sub,
                    &PredefinedMenuItem::separator(app)?,
                    &quit_item,
                ],
            )?;

            let tray_icons = TrayIconCache::load()?;
            let initial_tray_ui = TrayUiState {
                status_text: "Starting colab-forge…".to_string(),
                open_studio_enabled: true,
                stop_all_text: "Stop All GPUs".to_string(),
                stop_all_enabled: false,
                copy_mcp_enabled: false,
                tooltip: "Colab Forge — Starting colab-forge…".to_string(),
                visual: TrayVisual::Starting,
            };

            let st = Arc::new(Shared {
                bridge: ClientBridge {
                    node,
                    daemon_dir,
                    home: paths.clients_home.clone(),
                },
                paths,
                config: config_arc,
                config_save_tx,
                config_save_lock,
                sup: Arc::clone(&sup),
                app_log,
                daemon_log,
                items: Items {
                    status: status_item,
                    open_studio: open_studio_item,
                    stop_all: stop_all_item,
                    copy_mcp: copy_mcp_item,
                    clients: client_items,
                    autostart: autostart_item,
                },
                tray_icons,
                origin: Arc::new(Mutex::new(None)),
                open_when_ready: Mutex::new(false),
                last_client_refresh: Mutex::new(None),
                last_client_ui: Mutex::new(HashMap::new()),
                last_tray_ui: Mutex::new(Some(initial_tray_ui)),
                latest_summary: Mutex::new(None),
                vault_stamp: Mutex::new(initial_vault_stamp),
                shutting_down: Arc::new(AtomicBool::new(false)),
                shutdown_wake: Arc::new((Mutex::new(()), Condvar::new())),
            });
            app.manage(Arc::clone(&st));

            #[cfg(target_os = "macos")]
            match instance_listener {
                Some(Ok(listener)) => {
                    let h = handle.clone();
                    instance::listen(listener, move || {
                        let app = h.clone();
                        let _ = h.run_on_main_thread(move || open_studio(&app));
                    });
                }
                Some(Err(err)) => {
                    st.log(&format!("could not listen for second instance: {err}"))
                }
                None => st.log("could not take single-instance lock"),
            }

            TrayIconBuilder::with_id("main")
                .icon(st.tray_icons.get(TrayVisual::Starting))
                .icon_as_template(tray_icons::TEMPLATE)
                .tooltip("Colab Forge — Starting colab-forge…")
                .menu(&menu)
                .show_menu_on_left_click(true)
                .on_tray_icon_event(|tray, event| {
                    if matches!(
                        event,
                        TrayIconEvent::Enter { .. } | TrayIconEvent::Click { .. }
                    ) {
                        refresh_clients(tray.app_handle(), false);
                    }
                })
                .build(app)?;

            refresh_clients(&handle, true);
            sup.start();
            watch_tray_summary(&handle);
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building Colab Forge desktop app");

    app.run(|app, event| match event {
        // Closing the Web Studio window keeps the tray app & daemon running.
        RunEvent::ExitRequested {
            code: None, api, ..
        } => api.prevent_exit(),
        RunEvent::Exit => {
            if let Some(st) = app.try_state::<Arc<Shared>>() {
                st.shutting_down.store(true, Ordering::Release);
                st.shutdown_wake.1.notify_all();
                remember_geometry(app, false);
                st.save_config_sync();
                st.log("quitting colab-forge desktop app");
                st.sup.shutdown();
                st.app_log.flush();
                st.daemon_log.flush();
            }
        }
        _ => {}
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_safe_web_and_mail_links_open_externally() {
        for ok in [
            "https://colab.research.google.com/",
            "http://example.com",
            "mailto:support@colabforge.dev",
        ] {
            assert!(is_external_link(&Url::parse(ok).unwrap()), "{ok}");
        }
        for bad in [
            "file:///etc/passwd",
            "javascript:alert(1)",
            "smb://host/share",
        ] {
            assert!(!is_external_link(&Url::parse(bad).unwrap()), "{bad}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn private_dir_refuses_symlink() {
        let base = std::env::temp_dir().join(format!("colab-forge-pdir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let real = base.join("real");
        std::fs::create_dir_all(&real).unwrap();
        let link = base.join("link");
        std::os::unix::fs::symlink(&real, &link).unwrap();

        let err = private_dir(&link).expect_err("symlink directory must be refused");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);

        // Regular directory still succeeds with 0o700 permissions
        let ok_dir = base.join("ok");
        private_dir(&ok_dir).expect("regular directory should succeed");
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::symlink_metadata(&ok_dir)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o700);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn load_vault_secrets_reads_valid_entries_and_rejects_unsafe_files() {
        let base = std::env::temp_dir().join(format!("colab-forge-vault-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        let file = base.join("secrets.json");
        std::fs::write(
            &file,
            r#"{
              "version": 1,
              "secrets": {
                "HF_TOKEN": { "value": "hf_supersecret123456", "updatedAt": "2026-01-01T00:00:00Z" },
                "CUSTOM_KEY": { "value": "  mycustomval  ", "updatedAt": "2026-01-01T00:00:00Z" },
                "TOO_SHORT": { "value": "12345", "updatedAt": "2026-01-01T00:00:00Z" }
              }
            }"#,
        )
        .unwrap();
        let mut loaded = load_vault_secrets_from_file(&file);
        loaded.sort();
        assert_eq!(loaded, vec!["hf_supersecret123456", "mycustomval"]);

        // Oversized (> 256 KiB) is refused
        let big = base.join("big.json");
        std::fs::write(&big, vec![b' '; (MAX_SECRETS_FILE_BYTES as usize) + 16]).unwrap();
        assert!(load_vault_secrets_from_file(&big).is_empty());

        // Symlink is refused
        #[cfg(unix)]
        {
            let link = base.join("link.json");
            std::os::unix::fs::symlink(&file, &link).unwrap();
            assert!(load_vault_secrets_from_file(&link).is_empty());
        }

        // Missing file returns empty cleanly
        assert!(load_vault_secrets_from_file(&base.join("missing.json")).is_empty());

        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn instance_claim_sets_app_sock_permissions_0600() {
        let base = std::env::temp_dir().join(format!("cf-sock-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        match instance::claim(&base) {
            instance::Claim::Won(_lock, Ok(_listener)) => {
                use std::os::unix::fs::PermissionsExt;
                let mode = std::fs::symlink_metadata(base.join("app.sock"))
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o777;
                assert_eq!(mode, 0o600);
            }
            other => panic!("expected Won with listener, got {:?}", std::mem::discriminant(&other)),
        }
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn studio_navigation_allows_splash_and_exact_loopback_origin_only() {
        let studio = Url::parse("http://127.0.0.1:7860/").unwrap();

        // Splash origins: tauri://localhost everywhere; http(s)://tauri.localhost on Windows only
        assert!(is_allowed_studio_navigation(
            &Url::parse("tauri://localhost/index.html?port=7860").unwrap(),
            Some(&studio)
        ));
        #[cfg(target_os = "windows")]
        {
            assert!(is_allowed_studio_navigation(
                &Url::parse("http://tauri.localhost/index.html?port=7860").unwrap(),
                Some(&studio)
            ));
            assert!(is_allowed_studio_navigation(
                &Url::parse("https://tauri.localhost/index.html?port=7860").unwrap(),
                Some(&studio)
            ));
        }
        #[cfg(not(target_os = "windows"))]
        {
            assert!(!is_allowed_studio_navigation(
                &Url::parse("http://tauri.localhost/index.html?port=7860").unwrap(),
                Some(&studio)
            ));
            assert!(!is_allowed_studio_navigation(
                &Url::parse("https://tauri.localhost/index.html?port=7860").unwrap(),
                Some(&studio)
            ));
        }
        assert!(is_allowed_studio_navigation(
            &Url::parse("about:blank").unwrap(),
            Some(&studio)
        ));

        // Transition from splash -> exact loopback Web Studio origin
        assert!(is_allowed_studio_navigation(
            &Url::parse("http://127.0.0.1:7860/").unwrap(),
            Some(&studio)
        ));
        assert!(is_allowed_studio_navigation(
            &Url::parse("http://127.0.0.1:7860/outputs/img.png").unwrap(),
            Some(&studio)
        ));

        // Wrong loopback port, external origins, lookalike hosts, and file:// are rejected
        for blocked in [
            "http://127.0.0.1:9999/",
            "http://localhost:7860/",
            "https://example.com/",
            "http://tauri.localhost.evil.com/",
            "tauri://localhost:8080/index.html",
            "file:///etc/passwd",
        ] {
            assert!(
                !is_allowed_studio_navigation(&Url::parse(blocked).unwrap(), Some(&studio)),
                "{blocked} must be blocked"
            );
        }
    }

    #[test]
    fn refresh_vault_secrets_reloads_on_mtime_change_and_redacts_recent_lines() {
        let base = std::env::temp_dir().join(format!("cf-vault-refresh-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        let log = RotatingLog::with_limits(
            base.join("daemon.log"),
            1024 * 1024,
            10,
            Arc::new(Mutex::new(Vec::new())),
        );
        let mut stamp = inspect_vault_stamp(&base.join("secrets.json"));

        // Initially missing: no-op on repeat check
        assert!(!refresh_vault_secrets_if_changed(&base, &mut stamp, &log));

        // Create secrets.json with a custom vault secret -> detected and loaded
        let secrets_path = base.join("secrets.json");
        std::fs::write(
            &secrets_path,
            r#"{"version":1,"secrets":{"MY_VAULT_KEY":{"value":"vaultalpha999","updatedAt":"2026-01-01T00:00:00Z"}}}"#,
        )
        .unwrap();
        assert!(refresh_vault_secrets_if_changed(&base, &mut stamp, &log));
        // Unchanged file skips re-read
        assert!(!refresh_vault_secrets_if_changed(&base, &mut stamp, &log));

        log.line("daemon", "loaded vaultalpha999 from runtime");
        let lines = log.recent_lines(5);
        assert_eq!(lines.len(), 1);
        assert!(
            lines[0].contains("[redacted]") && !lines[0].contains("vaultalpha999"),
            "expected redacted line, got: {}",
            lines[0]
        );

        // Update secrets.json with a new longer secret -> detected via len/mtime change
        std::fs::write(
            &secrets_path,
            r#"{"version":1,"secrets":{"MY_VAULT_KEY":{"value":"vaultalpha999","updatedAt":"2026-01-01T00:00:00Z"},"SECOND_KEY":{"value":"secondsecretvalue777","updatedAt":"2026-01-02T00:00:00Z"}}}"#,
        )
        .unwrap();
        assert!(refresh_vault_secrets_if_changed(&base, &mut stamp, &log));

        log.line("daemon", "secondsecretvalue777 emitted");
        let recent = log.recent_lines(2);
        assert_eq!(recent.len(), 2);
        assert!(
            recent[1].contains("[redacted]") && !recent[1].contains("secondsecretvalue777"),
            "expected newly added secret redacted, got: {}",
            recent[1]
        );

        // Symlinked secrets.json is refused cleanly
        #[cfg(unix)]
        {
            let target = base.join("other.json");
            std::fs::write(
                &target,
                r#"{"version":1,"secrets":{"EVIL":{"value":"shouldnotload123","updatedAt":"2026-01-03T00:00:00Z"}}}"#,
            )
            .unwrap();
            std::fs::remove_file(&secrets_path).unwrap();
            std::os::unix::fs::symlink(&target, &secrets_path).unwrap();
            assert!(!refresh_vault_secrets_if_changed(&base, &mut stamp, &log));
        }

        log.flush();
        drop(log);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[test]
    fn clipboard_command_enforces_bounded_timeout() {
        let started = Instant::now();
        let err = pipe_to_clipboard_cmd_with_timeout(
            "/bin/sleep",
            &["5"],
            "hello",
            Duration::from_millis(200),
        )
        .expect_err("hung clipboard helper must time out");
        assert!(err.contains("timed out"), "unexpected error: {err}");
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "timeout took too long: {:?}",
            started.elapsed()
        );
    }
}
