//! Desktop app paths and persistent configuration under `~/.config/colab-forge/desktop.json`.
//!
//! Normal run:
//!   config_dir   ~/.config/colab-forge/
//!   desktop.json port (default 7860), autostart preference, first-run flag, window geometry
//!   logs/        ~/.config/colab-forge/logs/ (daemon.log, app.log, rotated)
//!   clients_home user's home directory (Claude Code, Cursor, Codex, Claude Desktop configs)
//!
//! Test run (`COLAB_FORGE_APP_HOME=<abs-dir>`): redirects config, logs, and client
//! configs underneath `<abs-dir>` so automated or manual tests never touch real user files.

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

pub const DEFAULT_PORT: u16 = 7860;
const MAX_CONFIG_BYTES: u64 = 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppPaths {
    pub config_dir: PathBuf,
    pub log_dir: PathBuf,
    pub clients_home: PathBuf,
    pub test_home: Option<PathBuf>,
}

impl AppPaths {
    /// Resolve desktop app directories using `COLAB_FORGE_APP_HOME` if set to an
    /// absolute path, otherwise `~/.config/colab-forge`.
    pub fn resolve() -> Self {
        let app_home = std::env::var("COLAB_FORGE_APP_HOME").ok();
        let home = dirs::home_dir().unwrap_or_else(|| PathBuf::from("/"));
        Self::resolve_with_home(app_home.as_deref(), home)
    }

    pub fn resolve_with_home(app_home_override: Option<&str>, home: PathBuf) -> Self {
        if let Some(raw) = app_home_override {
            let trimmed = raw.trim();
            if !trimmed.is_empty() && Path::new(trimmed).is_absolute() {
                let base = PathBuf::from(trimmed);
                return Self {
                    config_dir: base.join("config"),
                    log_dir: base.join("logs"),
                    clients_home: base.join("home"),
                    test_home: Some(base),
                };
            }
        }
        let config_dir = home.join(".config").join("colab-forge");
        let log_dir = config_dir.join("logs");
        Self {
            config_dir,
            log_dir,
            clients_home: home,
            test_home: None,
        }
    }

    pub fn config_file(&self) -> PathBuf {
        self.config_dir.join("desktop.json")
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct Geometry {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

fn default_port() -> u16 {
    DEFAULT_PORT
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct AppConfig {
    /// Loopback port for the local colab-forge daemon (default 7860).
    #[serde(default = "default_port")]
    pub port: u16,
    /// User preference for starting Colab Forge at OS login.
    pub autostart: bool,
    /// Whether the Web Studio has already been opened automatically on first run.
    pub first_run_done: bool,
    /// Last saved Web Studio window bounds.
    pub window: Option<Geometry>,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            port: DEFAULT_PORT,
            autostart: false,
            first_run_done: false,
            window: None,
        }
    }
}

fn refuse_symlink_file(path: &Path) -> std::io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("refusing symlink config file: {}", path.display()),
                ));
            }
            if !meta.is_file() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("expected regular config file: {}", path.display()),
                ));
            }
            Ok(())
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err),
    }
}

fn refuse_symlink_dir(dir: &Path) -> std::io::Result<()> {
    match fs::symlink_metadata(dir) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("refusing symlink config directory: {}", dir.display()),
                ));
            }
            if !meta.is_dir() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("expected config directory: {}", dir.display()),
                ));
            }
            Ok(())
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err),
    }
}

fn read_regular_file_capped(path: &Path, max_bytes: u64) -> Option<Vec<u8>> {
    if let Some(dir) = path.parent() {
        refuse_symlink_dir(dir).ok()?;
    }
    let meta = fs::symlink_metadata(path).ok()?;
    if meta.file_type().is_symlink() || !meta.is_file() || meta.len() > max_bytes {
        return None;
    }
    let mut opts = fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW);
    }
    let file = opts.open(path).ok()?;
    let opened_meta = file.metadata().ok()?;
    if !opened_meta.is_file() || opened_meta.len() > max_bytes {
        return None;
    }
    let mut bytes = Vec::with_capacity((opened_meta.len() as usize).min(64 * 1024));
    file.take(max_bytes + 1).read_to_end(&mut bytes).ok()?;
    if bytes.len() as u64 > max_bytes {
        return None;
    }
    Some(bytes)
}

impl AppConfig {
    pub fn load(path: &Path) -> Self {
        let mut cfg: Self = read_regular_file_capped(path, MAX_CONFIG_BYTES)
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .unwrap_or_default();
        if cfg.port == 0 {
            cfg.port = DEFAULT_PORT;
        }
        cfg
    }

    /// Atomic write (random owner-only temp file + rename), mode `0600` on Unix.
    /// Refuses symlinked config files or parent directories.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let dir = path
            .parent()
            .ok_or_else(|| std::io::Error::other("config path has no parent directory"))?;
        refuse_symlink_dir(dir)?;
        fs::create_dir_all(dir)?;
        refuse_symlink_dir(dir)?;
        refuse_symlink_file(path)?;

        let body = serde_json::to_vec_pretty(self).map_err(std::io::Error::other)?;
        let (tmp, mut file) = create_temp(dir)?;
        let write_res = file
            .write_all(&body)
            .and_then(|()| file.write_all(b"\n"))
            .and_then(|()| file.sync_all());
        drop(file);
        let commit_res = write_res
            .and_then(|()| refuse_symlink_file(path))
            .and_then(|()| fs::rename(&tmp, path));
        if let Err(err) = commit_res {
            let _ = fs::remove_file(&tmp);
            return Err(err);
        }
        Ok(())
    }
}

fn create_temp(dir: &Path) -> std::io::Result<(PathBuf, fs::File)> {
    use std::hash::{BuildHasher, Hasher};

    let mut last = None;
    for attempt in 0u32..8 {
        let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
        hasher.write_u32(std::process::id());
        hasher.write_u32(attempt);
        hasher.write_u128(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos(),
        );
        let tmp = dir.join(format!(".desktop.{:016x}.tmp", hasher.finish()));
        let mut opts = fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600).custom_flags(libc::O_NOFOLLOW);
        }
        match opts.open(&tmp) {
            Ok(file) => return Ok((tmp, file)),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => last = Some(err),
            Err(err) => return Err(err),
        }
    }
    Err(last.unwrap_or_else(|| std::io::Error::other("could not allocate temp config file")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "colab-forge-config-{label}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn defaults_use_port_7860_and_autostart_false() {
        let cfg = AppConfig::default();
        assert_eq!(cfg.port, 7860);
        assert!(!cfg.autostart);
        assert!(!cfg.first_run_done);
        assert_eq!(cfg.window, None);
    }

    #[test]
    fn load_missing_or_corrupt_file_returns_defaults() {
        let dir = temp_dir("fallback");
        let missing = dir.join("desktop.json");
        assert_eq!(AppConfig::load(&missing), AppConfig::default());

        fs::write(&missing, "{not valid json").unwrap();
        assert_eq!(AppConfig::load(&missing), AppConfig::default());

        // Port 0 in file is normalized back to default 7860.
        fs::write(&missing, r#"{"port":0,"autostart":true}"#).unwrap();
        let loaded = AppConfig::load(&missing);
        assert_eq!(loaded.port, 7860);
        assert!(loaded.autostart);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_and_load_roundtrip_persists_all_fields() {
        let dir = temp_dir("roundtrip");
        let path = dir.join("desktop.json");
        let cfg = AppConfig {
            port: 7910,
            autostart: true,
            first_run_done: true,
            window: Some(Geometry {
                x: 120.0,
                y: 80.0,
                width: 1280.0,
                height: 820.0,
            }),
        };
        cfg.save(&path).unwrap();
        let loaded = AppConfig::load(&path);
        assert_eq!(loaded, cfg);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn paths_resolve_default_and_override() {
        let home = PathBuf::from("/Users/tester");
        let default = AppPaths::resolve_with_home(None, home.clone());
        assert_eq!(
            default.config_file(),
            PathBuf::from("/Users/tester/.config/colab-forge/desktop.json")
        );
        assert_eq!(
            default.log_dir,
            PathBuf::from("/Users/tester/.config/colab-forge/logs")
        );
        assert_eq!(default.clients_home, home);
        assert!(default.test_home.is_none());

        let isolated = AppPaths::resolve_with_home(Some("/tmp/cf-sandbox"), home);
        assert_eq!(
            isolated.config_file(),
            PathBuf::from("/tmp/cf-sandbox/config/desktop.json")
        );
        assert_eq!(isolated.log_dir, PathBuf::from("/tmp/cf-sandbox/logs"));
        assert_eq!(isolated.clients_home, PathBuf::from("/tmp/cf-sandbox/home"));
        assert_eq!(isolated.test_home, Some(PathBuf::from("/tmp/cf-sandbox")));
    }

    #[cfg(unix)]
    #[test]
    fn load_and_save_refuse_symlink_config_and_parent() {
        let dir = temp_dir("symlink");
        let target = dir.join("real.json");
        fs::write(&target, r#"{"port":9999,"autostart":true}"#).unwrap();

        let link = dir.join("desktop.json");
        std::os::unix::fs::symlink(&target, &link).unwrap();

        // load() refuses symlink and returns defaults
        assert_eq!(AppConfig::load(&link), AppConfig::default());

        // save() refuses symlink and leaves target untouched
        let err = AppConfig {
            port: 8888,
            ..AppConfig::default()
        }
        .save(&link)
        .expect_err("saving to symlink must fail");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        assert_eq!(
            fs::read_to_string(&target).unwrap(),
            r#"{"port":9999,"autostart":true}"#
        );

        // save() refuses symlinked parent directory
        let real_dir = dir.join("real-dir");
        fs::create_dir_all(&real_dir).unwrap();
        let link_dir = dir.join("link-dir");
        std::os::unix::fs::symlink(&real_dir, &link_dir).unwrap();
        let err = AppConfig::default()
            .save(&link_dir.join("desktop.json"))
            .expect_err("saving into symlink dir must fail");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        assert!(!real_dir.join("desktop.json").exists());

        let _ = fs::remove_dir_all(&dir);
    }
}
