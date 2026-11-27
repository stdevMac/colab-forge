//! MCP client detection and one-click wiring via the bundled `colab-forge connect` CLI.
//!
//! Supported clients (matching `src/cli/connect.ts`):
//!   - `claude-code`    -> `~/.claude.json` (JSON)
//!   - `cursor`         -> `~/.cursor/mcp.json` (JSON)
//!   - `codex`          -> `~/.codex/config.toml` (TOML)
//!   - `claude-desktop` -> `claude_desktop_config.json` (JSON via mcp-remote)

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

pub const SERVER_NAME: &str = "colab-forge";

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

/// Resolve the default MCP config file path for a client under `home`.
pub fn config_path_for(id: &str, home: &Path) -> Option<PathBuf> {
    match id {
        "claude-code" => Some(home.join(".claude.json")),
        "cursor" => Some(home.join(".cursor").join("mcp.json")),
        "codex" => Some(home.join(".codex").join("config.toml")),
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
    if config_path.exists() {
        return true;
    }
    match id {
        "claude-code" => home.join(".claude").is_dir(),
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

/// Inspect a single client's config file on disk.
pub fn inspect_client(spec: ClientSpec, home: &Path) -> ClientStatus {
    let config_path = config_path_for(spec.id, home).unwrap_or_else(|| home.join(".unknown"));
    let installed = client_installed(spec.id, home, &config_path);

    let (connected, error) = match fs::read_to_string(&config_path) {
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
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => (false, None),
        Err(err) => (false, Some(format!("Unreadable config: {err}"))),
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
        let mut cmd = Command::new(&self.node);
        cmd.args(args)
            .current_dir(&self.daemon_dir)
            .env_clear()
            .env("HOME", &self.home)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        for key in ["USER", "LOGNAME", "TMPDIR", "LANG", "XDG_CONFIG_HOME", "XDG_DATA_HOME"] {
            if let Ok(val) = std::env::var(key) {
                cmd.env(key, val);
            }
        }
        cmd.env("PATH", path_override.unwrap_or("/usr/bin:/bin"));

        let out = cmd
            .output()
            .map_err(|e| format!("Could not execute bundled node CLI: {e}"))?;
        Ok(CliCommandResult {
            success: out.status.success(),
            exit_code: out.status.code().unwrap_or(-1),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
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
}
