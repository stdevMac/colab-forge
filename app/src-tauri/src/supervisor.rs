//! Daemon supervisor: spawns the bundled Node 22 sidecar running the Colab Forge
//! daemon on `127.0.0.1:<port>`, polls `GET /api/health`, auto-restarts on crash
//! with exponential backoff, and performs a graceful `SIGTERM` shutdown on quit
//! so active Colab GPUs and SSH tunnels stop cleanly before exiting.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::logs::RotatingLog;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Status {
    Starting,
    Running,
    Attention(String),
    Stopped,
}

#[derive(Clone, Debug)]
pub struct Snapshot {
    pub status: Status,
    pub port: u16,
    pub pid: Option<u32>,
    pub restarts: u32,
}

pub struct Config {
    pub node: PathBuf,
    pub daemon_dir: PathBuf,
    pub port: u16,
    pub extra_env: Vec<(String, String)>,
    pub daemon_log: Arc<RotatingLog>,
    pub app_log: Arc<RotatingLog>,
}

struct Inner {
    child: Option<Child>,
    /// Held open while daemon runs; dropping it closes the write end so
    /// `app/launcher.mjs` initiates a clean SIGTERM shutdown if the app exits.
    _stdin: Option<ChildStdin>,
    port: u16,
    status: Status,
    restarts: u32,
    stopping: bool,
    restart_requested: bool,
    terminating: bool,
    exited: bool,
}

type ChangeFn = Box<dyn Fn(Snapshot) + Send + Sync>;
type PortFn = Box<dyn Fn(u16, u16) + Send + Sync>;

pub struct Supervisor {
    cfg: Config,
    inner: Mutex<Inner>,
    wake: Condvar,
    on_change: ChangeFn,
    on_port: PortFn,
}

const HEALTH_TIMEOUT: Duration = Duration::from_secs(45);
const HEALTH_EVERY: Duration = Duration::from_secs(5);
const STABLE_AFTER: Duration = Duration::from_secs(60);
const MAX_BACKOFF_SECS: u64 = 30;
/// Grace window allowing Node's SIGTERM handler to stop active Colab GPUs & SSH
/// tunnels cleanly on Quit before escalating to process-group SIGKILL.
const TERM_GRACE: Duration = Duration::from_secs(10);

impl Supervisor {
    pub fn new(
        cfg: Config,
        on_change: impl Fn(Snapshot) + Send + Sync + 'static,
        on_port: impl Fn(u16, u16) + Send + Sync + 'static,
    ) -> Arc<Self> {
        let port = cfg.port;
        Arc::new(Self {
            cfg,
            inner: Mutex::new(Inner {
                child: None,
                _stdin: None,
                port,
                status: Status::Starting,
                restarts: 0,
                stopping: false,
                restart_requested: false,
                terminating: false,
                exited: false,
            }),
            wake: Condvar::new(),
            on_change: Box::new(on_change),
            on_port: Box::new(on_port),
        })
    }

    pub fn snapshot(&self) -> Snapshot {
        let g = self.inner.lock().unwrap();
        Snapshot {
            status: g.status.clone(),
            port: g.port,
            pid: g.child.as_ref().map(Child::id),
            restarts: g.restarts,
        }
    }

    pub fn base_url(&self) -> Option<String> {
        let snap = self.snapshot();
        (snap.status == Status::Running).then(|| format!("http://127.0.0.1:{}", snap.port))
    }

    fn set_status(&self, status: Status) {
        {
            let mut g = self.inner.lock().unwrap();
            if g.status == status {
                return;
            }
            g.status = status;
        }
        (self.on_change)(self.snapshot());
    }

    fn log(&self, line: &str) {
        self.cfg.app_log.line("supervisor", line);
    }

    pub fn start(self: &Arc<Self>) {
        let me = Arc::clone(self);
        std::thread::Builder::new()
            .name("daemon-supervisor".into())
            .spawn(move || me.run())
            .expect("spawn daemon supervisor thread");
    }

    pub fn request_restart(&self) {
        let mut g = self.inner.lock().unwrap();
        g.restart_requested = true;
        self.wake.notify_all();
    }

    /// Gracefully stop the supervised daemon with `SIGTERM` and wait cleanly for
    /// active Colab GPUs and tunnels to shut down before returning.
    pub fn shutdown(&self) {
        let child = {
            let mut g = self.inner.lock().unwrap();
            if g.stopping && g.exited && g.child.is_none() && !g.terminating {
                return;
            }
            g.stopping = true;
            g._stdin = None;
            let child = g.child.take();
            if child.is_some() {
                g.terminating = true;
            }
            self.wake.notify_all();
            child
        };
        if let Some(child) = child {
            self.log(&format!("shutdown: sending SIGTERM to pid {}", child.id()));
            if terminate(child) {
                self.log("shutdown: daemon exited cleanly");
            } else {
                self.log(&format!(
                    "shutdown: daemon did not exit within {}s; escalated to SIGKILL",
                    TERM_GRACE.as_secs()
                ));
            }
            let mut g = self.inner.lock().unwrap();
            g.terminating = false;
            g.exited = true;
            self.wake.notify_all();
        } else {
            let mut g = self.inner.lock().unwrap();
            while g.child.is_some() || g.terminating {
                g = self.wake.wait(g).unwrap();
            }
            g.exited = true;
        }
        self.set_status(Status::Stopped);
    }

    fn nap(&self, d: Duration) -> bool {
        let g = self.inner.lock().unwrap();
        if g.stopping || g.restart_requested {
            return true;
        }
        let (g, _) = self.wake.wait_timeout(g, d).unwrap();
        g.stopping || g.restart_requested
    }

    fn choose_port(&self) -> std::io::Result<u16> {
        let saved = self.inner.lock().unwrap().port;
        if saved != 0 {
            for _ in 0..12 {
                if port_free(saved) {
                    return Ok(saved);
                }
                std::thread::sleep(Duration::from_millis(250));
            }
        }
        let fresh = free_port()?;
        self.log(&format!("port {saved} unavailable, switching to {fresh}"));
        (self.on_port)(saved, fresh);
        Ok(fresh)
    }

    fn spawn_daemon(&self) -> std::io::Result<u32> {
        let port = self.choose_port()?;
        let launcher = self.cfg.daemon_dir.join("app").join("launcher.mjs");
        let entry = if launcher.exists() {
            "app/launcher.mjs"
        } else {
            "dist/src/server.js"
        };

        let mut cmd = Command::new(&self.cfg.node);
        cmd.arg(entry)
            .arg("--port")
            .arg(port.to_string())
            .current_dir(&self.cfg.daemon_dir)
            .env_clear()
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        own_process_group(&mut cmd);

        for key in PASS_ENV {
            if let Ok(val) = std::env::var(key) {
                cmd.env(key, val);
            }
        }
        cmd.env("PATH", daemon_path())
            .env("COLAB_FORGE_HOST", "127.0.0.1")
            .env("COLAB_FORGE_PORT", port.to_string())
            .env("COLAB_FORGE_PARENT_WATCH", "1")
            .env("LOG_LEVEL", "info");

        for (key, val) in &self.cfg.extra_env {
            cmd.env(key, val);
        }

        let mut g = self.inner.lock().unwrap();
        if g.stopping {
            return Err(std::io::Error::other("stopping"));
        }

        let mut child = cmd.spawn()?;
        let pid = child.id();
        if let Some(stdout) = child.stdout.take() {
            self.cfg.daemon_log.pump("daemon", stdout);
        }
        if let Some(stderr) = child.stderr.take() {
            self.cfg.daemon_log.pump("daemon", stderr);
        }
        g._stdin = child.stdin.take();
        g.child = Some(child);
        g.exited = false;
        g.port = port;
        drop(g);

        self.log(&format!("spawned pid {pid} ({entry}) on 127.0.0.1:{port}"));
        Ok(pid)
    }

    fn run(self: Arc<Self>) {
        let mut backoff: u64 = 1;
        loop {
            if self.inner.lock().unwrap().stopping {
                return;
            }
            self.set_status(Status::Starting);
            let pid = match self.spawn_daemon() {
                Ok(pid) => pid,
                Err(err) => {
                    if self.inner.lock().unwrap().stopping {
                        return;
                    }
                    self.log(&format!("spawn failed: {err}"));
                    self.set_status(Status::Attention(format!("Daemon failed to start ({err})")));
                    self.nap(Duration::from_secs(backoff));
                    self.inner.lock().unwrap().restart_requested = false;
                    backoff = (backoff * 2).min(MAX_BACKOFF_SECS);
                    continue;
                }
            };

            let started = Instant::now();
            let mut healthy_since: Option<Instant> = None;
            let mut last_check = Instant::now();
            let mut fails = 0u32;
            let reason: String;

            loop {
                let woke = self.nap(Duration::from_millis(250));
                let port;
                {
                    let mut g = self.inner.lock().unwrap();
                    if g.stopping {
                        return;
                    }
                    port = g.port;
                    if woke && g.restart_requested {
                        g.restart_requested = false;
                        let child = g.child.take();
                        g._stdin = None;
                        if child.is_some() {
                            g.terminating = true;
                        }
                        drop(g);
                        if let Some(c) = child {
                            terminate(c);
                            let mut g = self.inner.lock().unwrap();
                            g.terminating = false;
                            g.exited = true;
                            self.wake.notify_all();
                        }
                        reason = "restart requested".into();
                        backoff = 1;
                        break;
                    }
                    if let Some(c) = g.child.as_mut() {
                        if let Ok(Some(exit_status)) = c.try_wait() {
                            g.child = None;
                            g._stdin = None;
                            g.exited = true;
                            self.wake.notify_all();
                            reason = format!("daemon exited ({exit_status})");
                            break;
                        }
                    }
                }

                if healthy_since.is_none() {
                    if health(port) {
                        healthy_since = Some(Instant::now());
                        last_check = Instant::now();
                        self.log(&format!(
                            "pid {pid} healthy after {} ms",
                            started.elapsed().as_millis()
                        ));
                        self.set_status(Status::Running);
                    } else if started.elapsed() > HEALTH_TIMEOUT {
                        reason = format!(
                            "no response on /api/health within {} s",
                            HEALTH_TIMEOUT.as_secs()
                        );
                        self.kill_current();
                        break;
                    }
                } else if last_check.elapsed() >= HEALTH_EVERY {
                    last_check = Instant::now();
                    if health(port) {
                        fails = 0;
                    } else {
                        fails += 1;
                        self.log(&format!("health check failed ({fails}/3)"));
                        if fails >= 3 {
                            reason = "3 consecutive health checks failed".into();
                            self.kill_current();
                            break;
                        }
                    }
                }
            }

            if self.inner.lock().unwrap().stopping {
                return;
            }

            if healthy_since
                .map(|t| t.elapsed() >= STABLE_AFTER)
                .unwrap_or(false)
            {
                backoff = 1;
            }
            let wait = if reason == "restart requested" {
                0
            } else {
                backoff
            };
            self.inner.lock().unwrap().restarts += 1;
            self.log(&format!("pid {pid}: {reason}; restarting in {wait} s"));
            if wait > 0 {
                self.set_status(Status::Attention(format!(
                    "{reason}, restarting in {wait} s"
                )));
                self.nap(Duration::from_secs(wait));
                self.inner.lock().unwrap().restart_requested = false;
                backoff = (backoff * 2).min(MAX_BACKOFF_SECS);
            }
        }
    }

    fn kill_current(&self) {
        let child = {
            let mut g = self.inner.lock().unwrap();
            g._stdin = None;
            let child = g.child.take();
            if child.is_some() {
                g.terminating = true;
            }
            child
        };
        if let Some(c) = child {
            terminate(c);
            let mut g = self.inner.lock().unwrap();
            g.terminating = false;
            g.exited = true;
            self.wake.notify_all();
        }
    }
}

/// Gracefully terminate the daemon on Unix by sending `SIGTERM` directly to the
/// daemon PID first (so Node's `SIGTERM` handler can cleanly stop active Colab
/// GPUs without killing in-flight cleanup subprocesses), waiting up to
/// `TERM_GRACE` (10s) before escalating to `SIGKILL` / process-group teardown.
///
/// Returns `true` if the daemon exited cleanly within the grace period.
fn terminate(mut child: Child) -> bool {
    #[cfg(unix)]
    let pid = i32::try_from(child.id()).ok().filter(|&p| p > 0);
    #[cfg(unix)]
    if let Some(pid) = pid {
        unsafe {
            libc::kill(pid, libc::SIGTERM);
        }
    }

    let deadline = Instant::now() + TERM_GRACE;
    let mut exited = false;
    while Instant::now() < deadline {
        if let Ok(Some(_)) = child.try_wait() {
            exited = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }

    #[cfg(unix)]
    if let Some(pid) = pid {
        if !exited {
            unsafe {
                libc::kill(-pid, libc::SIGKILL);
                libc::kill(pid, libc::SIGKILL);
            }
        } else {
            // Reap any straggler descendants left behind after the daemon exited.
            unsafe {
                libc::kill(-pid, libc::SIGKILL);
            }
        }
    }
    #[cfg(not(unix))]
    if !exited {
        let _ = child.kill();
    }
    if !exited {
        let _ = child.wait();
    }
    exited
}

#[cfg(target_os = "macos")]
const PASS_ENV: &[&str] = &[
    "HOME",
    "USER",
    "LOGNAME",
    "TMPDIR",
    "LANG",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_CACHE_HOME",
];

#[cfg(all(unix, not(target_os = "macos")))]
const PASS_ENV: &[&str] = &[
    "HOME",
    "USER",
    "LOGNAME",
    "TMPDIR",
    "LANG",
    "XDG_RUNTIME_DIR",
    "XDG_DATA_HOME",
    "XDG_CONFIG_HOME",
    "XDG_CACHE_HOME",
    "DBUS_SESSION_BUS_ADDRESS",
];

#[cfg(windows)]
const PASS_ENV: &[&str] = &[
    "SystemRoot",
    "SystemDrive",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "USERNAME",
    "APPDATA",
    "LOCALAPPDATA",
];

/// PATH for the daemon and `colab-forge doctor`: ensures Homebrew, `~/.local/bin`
/// (where `uv tool install google-colab-cli` / `pipx` install `colab`), and system
/// directories are always searchable even when launched from Finder or LaunchAgent.
pub fn daemon_path() -> String {
    #[cfg(unix)]
    {
        let mut dirs: Vec<String> = Vec::new();
        if let Some(home) = dirs::home_dir() {
            for rel in [".local/bin", ".cargo/bin"] {
                dirs.push(home.join(rel).to_string_lossy().into_owned());
            }
        }
        #[cfg(target_os = "macos")]
        for d in [
            "/opt/homebrew/bin",
            "/opt/homebrew/sbin",
            "/usr/local/bin",
            "/usr/bin",
            "/bin",
            "/usr/sbin",
            "/sbin",
        ] {
            dirs.push(d.to_string());
        }
        #[cfg(not(target_os = "macos"))]
        for d in [
            "/usr/local/bin",
            "/usr/bin",
            "/bin",
            "/usr/local/sbin",
            "/usr/sbin",
            "/sbin",
            "/snap/bin",
        ] {
            dirs.push(d.to_string());
        }
        if let Ok(existing) = std::env::var("PATH") {
            for entry in existing.split(':') {
                if !entry.is_empty() && entry.starts_with('/') && !dirs.iter().any(|d| d == entry) {
                    dirs.push(entry.to_string());
                }
            }
        }
        dirs.join(":")
    }
    #[cfg(windows)]
    {
        std::env::var("PATH").unwrap_or_else(|_| r"C:\Windows\System32;C:\Windows".to_string())
    }
}

fn own_process_group(cmd: &mut Command) {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(windows)]
    let _ = cmd;
}

fn free_port() -> std::io::Result<u16> {
    Ok(TcpListener::bind("127.0.0.1:0")?.local_addr()?.port())
}

fn port_free(port: u16) -> bool {
    TcpListener::bind(("127.0.0.1", port)).is_ok()
}

/// Loopback `GET /api/health` check.
pub fn health(port: u16) -> bool {
    if port == 0 {
        return false;
    }
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(500)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
    let req = format!("GET /api/health HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\n\r\n");
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = Vec::new();
    let _ = stream.take(64 * 1024).read_to_end(&mut buf);
    health_body_ok(&String::from_utf8_lossy(&buf))
}

fn health_body_ok(raw: &str) -> bool {
    (raw.starts_with("HTTP/1.1 200") || raw.starts_with("HTTP/1.0 200"))
        && raw.contains("\"ok\":true")
        && raw.contains("\"service\":\"colab-forge\"")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn health_response_requires_200_ok_and_service_name() {
        let valid = "HTTP/1.1 200 OK\r\n\r\n{\"ok\":true,\"service\":\"colab-forge\",\"version\":\"0.1.0\"}";
        assert!(health_body_ok(valid));
        assert!(!health_body_ok(
            "HTTP/1.1 200 OK\r\n\r\n{\"ok\":true,\"service\":\"other\"}"
        ));
        assert!(!health_body_ok(
            "HTTP/1.1 503 Unavailable\r\n\r\n{\"ok\":true,\"service\":\"colab-forge\"}"
        ));
    }

    #[test]
    fn pass_env_never_forwards_secrets() {
        for key in PASS_ENV {
            let up = key.to_ascii_uppercase();
            assert!(
                !["KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL"]
                    .iter()
                    .any(|word| up.contains(word)),
                "{key} must not be forwarded"
            );
        }
    }

    #[test]
    fn daemon_path_includes_system_and_local_bin() {
        let path = daemon_path();
        #[cfg(unix)]
        {
            assert!(path.split(':').any(|d| d == "/usr/bin"), "{path}");
            assert!(
                path.split(':').any(|d| d.ends_with("/.local/bin")),
                "{path}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn terminate_sends_sigterm_directly_to_pid_for_clean_shutdown() {
        assert_eq!(TERM_GRACE, Duration::from_secs(10));
        let mut cmd = Command::new("/bin/sh");
        cmd.arg("-c")
            .arg("trap 'exit 0' TERM; while true; do sleep 0.05; done")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        own_process_group(&mut cmd);
        let child = cmd.spawn().expect("spawn test shell");
        // Give the shell a moment to register its SIGTERM trap.
        std::thread::sleep(Duration::from_millis(100));
        let started = Instant::now();
        let clean = terminate(child);
        assert!(clean, "child should exit cleanly on SIGTERM");
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "clean SIGTERM exit should not wait for full grace timeout"
        );
    }

    #[test]
    fn shutdown_waits_for_in_flight_termination() {
        let tmp = std::env::temp_dir().join(format!(
            "colab-forge-sup-test-{}",
            std::process::id()
        ));
        let secrets = Arc::new(Mutex::new(Vec::new()));
        let daemon_log = RotatingLog::new(tmp.join("daemon.log"), Arc::clone(&secrets));
        let app_log = RotatingLog::new(tmp.join("app.log"), secrets);
        let sup = Supervisor::new(
            Config {
                node: PathBuf::from("/usr/bin/true"),
                daemon_dir: tmp.clone(),
                port: 0,
                extra_env: vec![],
                daemon_log,
                app_log,
            },
            |_| {},
            |_, _| {},
        );

        {
            let mut g = sup.inner.lock().unwrap();
            g.terminating = true;
        }

        let sup_bg = Arc::clone(&sup);
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(150));
            let mut g = sup_bg.inner.lock().unwrap();
            g.terminating = false;
            g.exited = true;
            sup_bg.wake.notify_all();
        });

        let started = Instant::now();
        sup.shutdown();
        let elapsed = started.elapsed();
        releaser.join().unwrap();

        assert!(
            elapsed >= Duration::from_millis(120),
            "shutdown returned before in-flight termination finished ({elapsed:?})"
        );
        assert_eq!(sup.snapshot().status, Status::Stopped);
        let _ = std::fs::remove_dir_all(tmp);
    }
}
