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

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use clients::{find_client, ClientBridge, CLIENTS};
use config::{AppConfig, AppPaths, Geometry};
use logs::RotatingLog;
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

fn icon_bytes(visual: TrayVisual) -> &'static [u8] {
    match visual {
        TrayVisual::Starting => tray_icons::STARTING,
        TrayVisual::Idle => tray_icons::IDLE,
        TrayVisual::Active => tray_icons::ACTIVE,
        TrayVisual::Attention => tray_icons::ATTENTION,
    }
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
    config: Mutex<AppConfig>,
    sup: Arc<Supervisor>,
    bridge: ClientBridge,
    app_log: Arc<RotatingLog>,
    daemon_log: Arc<RotatingLog>,
    items: Items,
    origin: Arc<Mutex<Option<Url>>>,
    open_when_ready: Mutex<bool>,
    last_client_refresh: Mutex<Option<Instant>>,
    last_visual: Mutex<Option<TrayVisual>>,
    latest_summary: Mutex<Option<TraySummary>>,
}

impl Shared {
    fn save_config(&self) {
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
    let Some(url) = studio_url(app) else {
        *shared(app).open_when_ready.lock().unwrap() = true;
        return;
    };

    let st = shared(app);
    *st.origin.lock().unwrap() = Some(url.clone());
    set_dock_visible(app, true);

    if let Some(window) = app.get_webview_window(WINDOW) {
        let _ = window.show();
        let _ = window.unminimize();
        let _ = window.set_focus();
        return;
    }

    let nav_origin = Arc::clone(&st.origin);
    let nav_app = app.clone();
    let popup_app = app.clone();

    let mut builder = WebviewWindowBuilder::new(app, WINDOW, WebviewUrl::External(url))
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
            let allowed = nav_origin
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|o| o.origin() == u.origin());
            if allowed || u.as_str() == "about:blank" {
                return true;
            }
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
        st.save_config();
    }
}

// ---------------------------------------------------------------- status & tray polling

fn apply_tray_state(app: &AppHandle, snap: &Snapshot, summary: Option<&TraySummary>) {
    let st = shared(app);
    let line = format_status_line(&snap.status, summary, now_unix_secs());
    let running = snap.status == Status::Running;
    let visual = select_visual(&snap.status, summary);

    let _ = st.items.status.set_text(&line);
    let _ = st.items.open_studio.set_enabled(running);
    let _ = st.items.stop_all.set_text(format_stop_all_label(summary));
    let _ = st
        .items
        .stop_all
        .set_enabled(should_enable_stop_all(&snap.status, summary));
    let _ = st.items.copy_mcp.set_enabled(running);

    if let Some(tray) = app.tray_by_id("main") {
        let _ = tray.set_tooltip(Some(format_tooltip(&line)));
        let prev = st.last_visual.lock().unwrap().replace(visual);
        if prev != Some(visual) {
            if let Ok(img) = Image::from_bytes(icon_bytes(visual)) {
                let _ = tray.set_icon(Some(img));
                let _ = tray.set_icon_as_template(tray_icons::TEMPLATE);
            }
        }
    }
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
        "daemon status: {:?} (port {}, pid {}, restarts {})",
        snap.status,
        snap.port,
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
                st.save_config();
            }
        }
    });
    refresh_clients(app, true);
}

fn on_port_change(app: &AppHandle, old: u16, new: u16) {
    let st = shared(app);
    st.config.lock().unwrap().port = new;
    st.save_config();
    st.log(&format!(
        "port {old} unavailable; switched daemon port to {new}"
    ));
}

fn watch_tray_summary(app: &AppHandle) {
    let h = app.clone();
    let _ = std::thread::Builder::new()
        .name("tray-summary-poll".into())
        .spawn(move || loop {
            std::thread::sleep(POLL_EVERY);
            refresh_tray_summary_now(&h);
        });
}

fn refresh_tray_summary_now(app: &AppHandle) {
    let st = shared(app);
    let snap = st.sup.snapshot();
    if snap.status != Status::Running {
        apply_tray_state(app, &snap, None);
        return;
    }
    let summary = fetch_tray_summary(snap.port);
    *st.latest_summary.lock().unwrap() = summary.clone();
    apply_tray_state(app, &snap, summary.as_ref());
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
        for (id, item) in &st.items.clients {
            let Some(info) = list.iter().find(|c| c.id == *id) else {
                continue;
            };
            let label = if info.error.is_some() {
                format!("{} (config unreadable)", info.label)
            } else if !info.installed && !info.connected {
                format!("{} (not installed)", info.label)
            } else {
                info.label.to_string()
            };
            let _ = item.set_text(label);
            let _ = item.set_checked(info.connected);
        }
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
            st.save_config();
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
                Claim::Won(file, UnixListener::bind(&sock))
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

            let secrets = Arc::new(Mutex::new(Vec::new()));
            let app_log = RotatingLog::new(paths.log_dir.join("app.log"), Arc::clone(&secrets));
            let daemon_log =
                RotatingLog::new(paths.log_dir.join("daemon.log"), Arc::clone(&secrets));
            let cfg = AppConfig::load(&paths.config_file());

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
                false,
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
            let troubleshoot_sub = Submenu::with_items(
                app,
                "Troubleshoot",
                true,
                &[&restart_item, &doctor_item, &logs_item],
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

            let st = Arc::new(Shared {
                bridge: ClientBridge {
                    node,
                    daemon_dir,
                    home: paths.clients_home.clone(),
                },
                paths,
                config: Mutex::new(cfg),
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
                origin: Arc::new(Mutex::new(None)),
                open_when_ready: Mutex::new(false),
                last_client_refresh: Mutex::new(None),
                last_visual: Mutex::new(Some(TrayVisual::Starting)),
                latest_summary: Mutex::new(None),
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
                .icon(Image::from_bytes(icon_bytes(TrayVisual::Starting))?)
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
                remember_geometry(app, false);
                st.save_config();
                st.log("quitting colab-forge desktop app");
                st.sup.shutdown();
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
}
