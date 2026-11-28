//! MCP client detection and one-click wiring via the bundled `colab-forge connect` CLI.
//!
//! Supported clients (matching `src/cli/connect.ts`):
//!   - `claude-code`    -> `~/.claude.json` (JSON)
//!   - `cursor`         -> `~/.cursor/mcp.json` (JSON)
//!   - `codex`          -> `~/.codex/config.toml` (TOML)
//!   - `claude-desktop` -> `claude_desktop_config.json` (JSON via mcp-remote)

use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};

pub const SERVER_NAME: &str = "colab-forge";
const MAX_CONFIG_BYTES: u64 = 5 * 1024 * 1024;
const MAX_CLI_OUTPUT_BYTES: u64 = 1024 * 1024;
const CLI_TIMEOUT: Duration = Duration::from_secs(15);

#[derive(Clone, Debug)]
struct CachedInspect {
    id: &'static str,
    mtime: SystemTime,
    len: u64,
    connected: bool,
    error: Option<String>,
}

fn inspect_cache() -> &'static Mutex<HashMap<PathBuf, CachedInspect>> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, CachedInspect>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClientSpec {
    pub id: &'static str,
    pub label: &'static str,
    pub restart_hint: &'static str,
}

pub const CLIENTS: [ClientSpec; 4] = [
    ClientSpec {
        id: "claude-code",
        label: "Claude Code",
        restart_hint: "Start a new Claude Code session to pick up the MCP server.",
    },
    ClientSpec {
        id: "cursor",
        label: "Cursor",
        restart_hint: "Reload or restart Cursor to refresh MCP tools.",
    },
    ClientSpec {
        id: "codex",
        label: "Codex",
        restart_hint: "Restart Codex CLI to reload ~/.codex/config.toml.",
    },
    ClientSpec {
        id: "claude-desktop",
        label: "Claude Desktop",
        restart_hint: "Quit and reopen Claude Desktop to reload MCP servers.",
    },
];

pub fn find_client(id: &str) -> Option<ClientSpec> {
    CLIENTS.iter().copied().find(|c| c.id == id)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClientStatus {
    pub id: &'static str,
    pub label: &'static str,
    pub config_path: PathBuf,
    pub installed: bool,
    pub connected: bool,
    pub error: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CliCommandResult {
    pub success: bool,
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
}

impl CliCommandResult {
    pub fn combined_output(&self) -> String {
        let out = self.stdout.trim();
        let err = self.stderr.trim();
        match (out.is_empty(), err.is_empty()) {
            (false, true) => out.to_string(),
            (true, false) => err.to_string(),
            (false, false) => format!("{out}\n\n{err}"),
            (true, true) => String::new(),
        }
    }
}

fn non_empty_env(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

/// Resolve the default MCP config file path for a client under `home`,
/// honoring `CLAUDE_CONFIG_DIR` and `CODEX_HOME` (matching `src/cli/connect.ts`).
pub fn config_path_for(id: &str, home: &Path) -> Option<PathBuf> {
    let claude_dir = non_empty_env("CLAUDE_CONFIG_DIR");
    let codex_home = non_empty_env("CODEX_HOME");
    config_path_for_with_env(id, home, claude_dir.as_deref(), codex_home.as_deref())
}

pub fn config_path_for_with_env(
    id: &str,
    home: &Path,
    claude_config_dir: Option<&str>,
    codex_home: Option<&str>,
) -> Option<PathBuf> {
    match id {
        "claude-code" => match claude_config_dir.map(str::trim).filter(|s| !s.is_empty()) {
            Some(dir) => Some(PathBuf::from(dir).join(".claude.json")),
            None => Some(home.join(".claude.json")),
        },
        "cursor" => Some(home.join(".cursor").join("mcp.json")),
        "codex" => match codex_home.map(str::trim).filter(|s| !s.is_empty()) {
            Some(dir) => Some(PathBuf::from(dir).join("config.toml")),
            None => Some(home.join(".codex").join("config.toml")),
        },
        "claude-desktop" => {
            #[cfg(target_os = "macos")]
            {
                Some(
                    home.join("Library")
                        .join("Application Support")
                        .join("Claude")
                        .join("claude_desktop_config.json"),
                )
            }
            #[cfg(target_os = "windows")]
            {
                let appdata = std::env::var("APPDATA")
                    .map(PathBuf::from)
                    .unwrap_or_else(|_| home.join("AppData").join("Roaming"));
                Some(appdata.join("Claude").join("claude_desktop_config.json"))
            }
            #[cfg(all(unix, not(target_os = "macos")))]
            {
                Some(
                    home.join(".config")
                        .join("Claude")
                        .join("claude_desktop_config.json"),
                )
            }
        }
        _ => None,
    }
}

fn client_installed(id: &str, home: &Path, config_path: &Path) -> bool {
    if fs::symlink_metadata(config_path).is_ok() {
        return true;
    }
    match id {
        "claude-code" => {
            let custom_dir = config_path.parent().is_some_and(|p| p != home && p.is_dir());
            custom_dir || home.join(".claude").is_dir()
        }
        _ => config_path.parent().is_some_and(|p| p.is_dir()),
    }
}

fn json_has_server(raw: &str, server_name: &str) -> Result<bool, String> {
    if raw.trim().is_empty() {
        return Ok(false);
    }
    let val: serde_json::Value =
        serde_json::from_str(raw).map_err(|e| format!("Invalid JSON: {e}"))?;
    let Some(obj) = val.as_object() else {
        return Err("Config root must be a JSON object.".to_string());
    };
    let Some(servers) = obj.get("mcpServers") else {
        return Ok(false);
    };
    let Some(map) = servers.as_object() else {
        return Err("\"mcpServers\" must be a JSON object.".to_string());
    };
    Ok(map.contains_key(server_name))
}

fn toml_has_server(raw: &str, server_name: &str) -> bool {
    let exact = format!("[mcp_servers.{server_name}]");
    let double_quoted = format!("[mcp_servers.\"{server_name}\"]");
    let single_quoted = format!("[mcp_servers.'{server_name}']");
    raw.lines().any(|line| {
        let stripped = line.split('#').next().unwrap_or("").trim();
        stripped == exact || stripped == double_quoted || stripped == single_quoted
    })
}

fn read_regular_config_capped(path: &Path) -> Result<String, String> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW);
    }
    let file = opts
        .open(path)
        .map_err(|err| format!("Unreadable config: {err}"))?;
    let meta = file
        .metadata()
        .map_err(|err| format!("Unreadable config metadata: {err}"))?;
    if !meta.is_file() {
        return Err("Config path is not a regular file.".to_string());
    }
    if meta.len() > MAX_CONFIG_BYTES {
        return Err(format!(
            "Config file exceeds {} MiB safety limit.",
            MAX_CONFIG_BYTES / (1024 * 1024)
        ));
    }
    let mut bytes = Vec::with_capacity((meta.len() as usize).min(64 * 1024));
    file.take(MAX_CONFIG_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|err| format!("Unreadable config: {err}"))?;
    if bytes.len() as u64 > MAX_CONFIG_BYTES {
        return Err(format!(
            "Config file exceeds {} MiB safety limit.",
            MAX_CONFIG_BYTES / (1024 * 1024)
        ));
    }
    String::from_utf8(bytes).map_err(|err| format!("Invalid UTF-8 in config: {err}"))
}

/// Inspect a single client's config file on disk, refusing symlinks and oversized files,
/// and caching parsed results by `(path, mtime, len)`.
pub fn inspect_client(spec: ClientSpec, home: &Path) -> ClientStatus {
    let config_path = config_path_for(spec.id, home).unwrap_or_else(|| home.join(".unknown"));
    inspect_client_at(spec, home, config_path)
}

fn inspect_client_at(spec: ClientSpec, home: &Path, config_path: PathBuf) -> ClientStatus {
    let installed = client_installed(spec.id, home, &config_path);

    let (connected, error) = match fs::symlink_metadata(&config_path) {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            inspect_cache().lock().unwrap().remove(&config_path);
            (false, None)
        }
        Err(err) => {
            inspect_cache().lock().unwrap().remove(&config_path);
            (false, Some(format!("Unreadable config: {err}")))
        }
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                inspect_cache().lock().unwrap().remove(&config_path);
                (false, Some("Refusing to read symlink config file.".to_string()))
            } else if !meta.is_file() {
                inspect_cache().lock().unwrap().remove(&config_path);
                (false, Some("Config path is not a regular file.".to_string()))
            } else if meta.len() > MAX_CONFIG_BYTES {
                inspect_cache().lock().unwrap().remove(&config_path);
                (
                    false,
                    Some(format!(
                        "Config file exceeds {} MiB safety limit.",
                        MAX_CONFIG_BYTES / (1024 * 1024)
                    )),
                )
            } else {
                let mtime = meta.modified().ok();
                let len = meta.len();
                if let Some(mt) = mtime {
                    let cache = inspect_cache().lock().unwrap();
                    if let Some(hit) = cache.get(&config_path) {
                        if hit.id == spec.id && hit.mtime == mt && hit.len == len {
                            return ClientStatus {
                                id: spec.id,
                                label: spec.label,
                                config_path,
                                installed,
                                connected: hit.connected,
                                error: hit.error.clone(),
                            };
                        }
                    }
                }

                let parsed = match read_regular_config_capped(&config_path) {
                    Ok(raw) => {
                        if spec.id == "codex" {
                            (toml_has_server(&raw, SERVER_NAME), None)
                        } else {
                            match json_has_server(&raw, SERVER_NAME) {
                                Ok(found) => (found, None),
                                Err(err) => (false, Some(err)),
                            }
                        }
                    }
                    Err(err) => (false, Some(err)),
                };

                if let Some(mt) = mtime {
                    let mut cache = inspect_cache().lock().unwrap();
                    if cache.len() >= 64 && !cache.contains_key(&config_path) {
                        cache.clear();
                    }
                    cache.insert(
                        config_path.clone(),
                        CachedInspect {
                            id: spec.id,
                            mtime: mt,
                            len,
                            connected: parsed.0,
                            error: parsed.1.clone(),
                        },
                    );
                }

                parsed
            }
        }
    };

    ClientStatus {
        id: spec.id,
        label: spec.label,
        config_path,
        installed,
        connected,
        error,
    }
}

/// Inspect all supported MCP clients under `home`.
pub fn list_clients(home: &Path) -> Vec<ClientStatus> {
    CLIENTS.iter().map(|spec| inspect_client(*spec, home)).collect()
}

/// Build the exact CLI argument vector passed to the bundled Node binary to invoke
/// `dist/src/cli.js connect <client>`.
pub fn build_connect_args(
    cli_entry: &Path,
    client_id: &str,
    mcp_url: &str,
    config_path: &Path,
    remove: bool,
) -> Vec<String> {
    let mut args = vec![
        cli_entry.to_string_lossy().into_owned(),
        "connect".to_string(),
        client_id.to_string(),
        "--config-path".to_string(),
        config_path.to_string_lossy().into_owned(),
    ];
    if remove {
        args.push("--remove".to_string());
    } else {
        args.push("--url".to_string());
        args.push(mcp_url.to_string());
    }
    args
}

#[derive(Clone, Debug)]
pub struct ClientBridge {
    pub node: PathBuf,
    pub daemon_dir: PathBuf,
    pub home: PathBuf,
}

impl ClientBridge {
    pub fn cli_entry(&self) -> PathBuf {
        self.daemon_dir.join("dist").join("src").join("cli.js")
    }

    pub fn list(&self) -> Vec<ClientStatus> {
        list_clients(&self.home)
    }

    pub fn connect(
        &self,
        client_id: &str,
        mcp_url: &str,
        remove: bool,
    ) -> Result<CliCommandResult, String> {
        let Some(config_path) = config_path_for(client_id, &self.home) else {
            return Err(format!("Unsupported client: {client_id}"));
        };
        let args = build_connect_args(&self.cli_entry(), client_id, mcp_url, &config_path, remove);
        self.run_cli(&args, None)
    }

    pub fn run_doctor(&self, path_env: &str) -> Result<CliCommandResult, String> {
        let args = vec![
            self.cli_entry().to_string_lossy().into_owned(),
            "doctor".to_string(),
        ];
        self.run_cli(&args, Some(path_env))
    }

    fn run_cli(
        &self,
        args: &[String],
        path_override: Option<&str>,
    ) -> Result<CliCommandResult, String> {
        self.run_cli_with_timeout(args, path_override, CLI_TIMEOUT)
    }

    fn run_cli_with_timeout(
        &self,
        args: &[String],
        path_override: Option<&str>,
        timeout: Duration,
    ) -> Result<CliCommandResult, String> {
        let mut cmd = Command::new(&self.node);
        cmd.args(args)
            .current_dir(&self.daemon_dir)
            .env_clear()
            .env("HOME", &self.home)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }

        for key in [
            "USER",
            "LOGNAME",
            "TMPDIR",
            "LANG",
            "XDG_CONFIG_HOME",
            "XDG_DATA_HOME",
            "CLAUDE_CONFIG_DIR",
            "CODEX_HOME",
        ] {
            if let Ok(val) = std::env::var(key) {
                cmd.env(key, val);
            }
        }
        cmd.env("PATH", path_override.unwrap_or("/usr/bin:/bin"));

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Could not execute bundled node CLI: {e}"))?;

        let stdout_pipe = child.stdout.take();
        let stderr_pipe = child.stderr.take();

        std::thread::scope(|scope| {
            let out_handle = scope.spawn(move || {
                let mut buf = Vec::new();
                if let Some(p) = stdout_pipe {
                    let _ = p.take(MAX_CLI_OUTPUT_BYTES).read_to_end(&mut buf);
                }
                buf
            });
            let err_handle = scope.spawn(move || {
                let mut buf = Vec::new();
                if let Some(p) = stderr_pipe {
                    let _ = p.take(MAX_CLI_OUTPUT_BYTES).read_to_end(&mut buf);
                }
                buf
            });

            let deadline = Instant::now() + timeout;
            let status = loop {
                match child.try_wait() {
                    Ok(Some(st)) => break Ok(st),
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
                            break Err(format!(
                                "Bundled node CLI timed out after {}s.",
                                timeout.as_secs().max(1)
                            ));
                        }
                        std::thread::sleep(Duration::from_millis(25));
                    }
                    Err(err) => {
                        let _ = child.kill();
                        let _ = child.wait();
                        break Err(format!("Failed waiting on bundled node CLI: {err}"));
                    }
                }
            };

            let stdout = out_handle.join().unwrap_or_default();
            let stderr = err_handle.join().unwrap_or_default();

            status.map(|st| CliCommandResult {
                success: st.success(),
                exit_code: st.code().unwrap_or(-1),
                stdout: String::from_utf8_lossy(&stdout).into_owned(),
                stderr: String::from_utf8_lossy(&stderr).into_owned(),
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_home(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "colab-forge-clients-{label}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn lists_all_four_supported_clients() {
        let ids: Vec<&str> = CLIENTS.iter().map(|c| c.id).collect();
        assert_eq!(ids, vec!["claude-code", "cursor", "codex", "claude-desktop"]);
        assert_eq!(find_client("cursor").unwrap().label, "Cursor");
        assert!(find_client("unknown").is_none());
    }

    #[test]
    fn detects_connected_and_installed_status_for_json_and_toml() {
        let home = temp_home("detect");
        // Initially nothing exists.
        let initial = list_clients(&home);
        assert_eq!(initial.len(), 4);
        assert!(initial.iter().all(|c| !c.connected && !c.installed && c.error.is_none()));

        // Configure Claude Code (connected)
        fs::write(
            home.join(".claude.json"),
            r#"{"mcpServers":{"colab-forge":{"type":"http","url":"http://127.0.0.1:7860/mcp"}}}"#,
        )
        .unwrap();

        // Configure Cursor (installed, not connected)
        fs::create_dir_all(home.join(".cursor")).unwrap();
        fs::write(home.join(".cursor/mcp.json"), r#"{"mcpServers":{}}"#).unwrap();

        // Configure Codex (connected via TOML)
        fs::create_dir_all(home.join(".codex")).unwrap();
        fs::write(
            home.join(".codex/config.toml"),
            "model = \"o3\"\n\n[mcp_servers.colab-forge]\nurl = \"http://127.0.0.1:7860/mcp\"\n",
        )
        .unwrap();

        let statuses = list_clients(&home);
        let by_id = |id: &str| statuses.iter().find(|c| c.id == id).unwrap().clone();

        assert!(by_id("claude-code").installed);
        assert!(by_id("claude-code").connected);

        assert!(by_id("cursor").installed);
        assert!(!by_id("cursor").connected);

        assert!(by_id("codex").installed);
        assert!(by_id("codex").connected);

        assert!(!by_id("claude-desktop").installed);
        assert!(!by_id("claude-desktop").connected);

        let _ = fs::remove_dir_all(&home);
    }

    #[test]
    fn builds_exact_cli_connect_and_remove_arguments() {
        let cli = Path::new("/app/Resources/daemon/dist/src/cli.js");
        let cfg = Path::new("/Users/me/.cursor/mcp.json");

        let add = build_connect_args(cli, "cursor", "http://127.0.0.1:7860/mcp", cfg, false);
        assert_eq!(
            add,
            vec![
                "/app/Resources/daemon/dist/src/cli.js",
                "connect",
                "cursor",
                "--config-path",
                "/Users/me/.cursor/mcp.json",
                "--url",
                "http://127.0.0.1:7860/mcp",
            ]
        );

        let rem = build_connect_args(cli, "cursor", "http://127.0.0.1:7860/mcp", cfg, true);
        assert_eq!(
            rem,
            vec![
                "/app/Resources/daemon/dist/src/cli.js",
                "connect",
                "cursor",
                "--config-path",
                "/Users/me/.cursor/mcp.json",
                "--remove",
            ]
        );
    }

    #[test]
    fn config_path_honors_claude_config_dir_and_codex_home() {
        let home = Path::new("/Users/tester");
        assert_eq!(
            config_path_for_with_env("claude-code", home, None, None),
            Some(PathBuf::from("/Users/tester/.claude.json"))
        );
        assert_eq!(
            config_path_for_with_env("claude-code", home, Some("/custom/claude"), None),
            Some(PathBuf::from("/custom/claude/.claude.json"))
        );
        assert_eq!(
            config_path_for_with_env("codex", home, None, None),
            Some(PathBuf::from("/Users/tester/.codex/config.toml"))
        );
        assert_eq!(
            config_path_for_with_env("codex", home, None, Some("/custom/codex")),
            Some(PathBuf::from("/custom/codex/config.toml"))
        );
        // Empty/whitespace env falls back cleanly to home defaults
        assert_eq!(
            config_path_for_with_env("claude-code", home, Some("   "), None),
            Some(PathBuf::from("/Users/tester/.claude.json"))
        );
        assert_eq!(
            config_path_for_with_env("codex", home, None, Some("")),
            Some(PathBuf::from("/Users/tester/.codex/config.toml"))
        );
    }

    #[cfg(unix)]
    #[test]
    fn inspect_refuses_symlinks_and_oversized_configs_and_caches_valid_reads() {
        let home = temp_home("safety-cache");
        let spec = find_client("cursor").unwrap();

        // Symlink refusal
        let secret_target = home.join("secret.json");
        fs::write(&secret_target, r#"{"mcpServers":{"colab-forge":{"url":"http://127.0.0.1:7860/mcp"}}}"#).unwrap();
        let cursor_dir = home.join(".cursor");
        fs::create_dir_all(&cursor_dir).unwrap();
        let link_cfg = cursor_dir.join("mcp.json");
        std::os::unix::fs::symlink(&secret_target, &link_cfg).unwrap();

        let status = inspect_client_at(spec, &home, link_cfg.clone());
        assert!(!status.connected);
        assert!(
            status
                .error
                .as_deref()
                .is_some_and(|e| e.contains("symlink")),
            "expected symlink error, got {:?}",
            status.error
        );

        // Oversized config refusal (> 5 MiB)
        fs::remove_file(&link_cfg).unwrap();
        let big = vec![b' '; (MAX_CONFIG_BYTES as usize) + 64];
        fs::write(&link_cfg, big).unwrap();
        let big_status = inspect_client_at(spec, &home, link_cfg.clone());
        assert!(!big_status.connected);
        assert!(
            big_status
                .error
                .as_deref()
                .is_some_and(|e| e.contains("5 MiB")),
            "expected size limit error, got {:?}",
            big_status.error
        );

        // Regular config: populates cache, then invalidates when file changes
        fs::write(&link_cfg, r#"{"mcpServers":{}}"#).unwrap();
        let first = inspect_client_at(spec, &home, link_cfg.clone());
        assert!(!first.connected);
        assert!(first.error.is_none());
        assert!(inspect_cache().lock().unwrap().contains_key(&link_cfg));

        let second = inspect_client_at(spec, &home, link_cfg.clone());
        assert_eq!(first, second);

        fs::write(
            &link_cfg,
            r#"{"mcpServers":{"colab-forge":{"url":"http://127.0.0.1:7860/mcp"}}}"#,
        )
        .unwrap();
        let third = inspect_client_at(spec, &home, link_cfg.clone());
        assert!(third.connected);
        assert!(third.error.is_none());

        let _ = fs::remove_dir_all(&home);
    }

    #[cfg(unix)]
    #[test]
    fn run_cli_enforces_bounded_timeout() {
        let home = temp_home("timeout");
        let bridge = ClientBridge {
            node: PathBuf::from("/bin/sleep"),
            daemon_dir: home.clone(),
            home: home.clone(),
        };
        let started = Instant::now();
        let err = bridge
            .run_cli_with_timeout(&["5".to_string()], None, Duration::from_millis(200))
            .expect_err("hung CLI must time out");
        assert!(err.contains("timed out"), "unexpected err: {err}");
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "timeout took too long: {:?}",
            started.elapsed()
        );
        let _ = fs::remove_dir_all(&home);
    }
}
