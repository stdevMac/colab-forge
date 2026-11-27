import { useCallback, useEffect, useState } from "react";
import { type DoctorResponse, fetchDoctor } from "../api";

type SnippetClient = "claude-code" | "cursor" | "codex" | "antigravity";

export function ConnectSetup() {
  const origin =
    typeof window !== "undefined" && window.location.origin.startsWith("http")
      ? window.location.origin
      : "http://127.0.0.1:7860";
  const mcpUrl = `${origin.replace(/\/$/, "")}/mcp`;
  const openaiBaseUrl = `${origin.replace(/\/$/, "")}/v1`;

  const [clientTab, setClientTab] = useState<SnippetClient>("claude-code");
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [doctor, setDoctor] = useState<DoctorResponse | null>(null);
  const [doctorError, setDoctorError] = useState<string | null>(null);
  const [loadingDoctor, setLoadingDoctor] = useState(false);

  const loadDoctor = useCallback(async () => {
    setLoadingDoctor(true);
    setDoctorError(null);
    try {
      const res = await fetchDoctor();
      setDoctor(res);
    } catch (err: unknown) {
      setDoctorError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoadingDoctor(false);
    }
  }, []);

  useEffect(() => {
    void loadDoctor();
  }, [loadDoctor]);

  async function copyText(key: string, value: string) {
    try {
      await navigator.clipboard.writeText(value);
      setCopiedKey(key);
      window.setTimeout(() => setCopiedKey(null), 1600);
    } catch {
      // Clipboard API unavailable
    }
  }

  const snippets: Record<SnippetClient, { label: string; cli: string; config: string }> = {
    "claude-code": {
      label: "Claude Code (~/.claude.json)",
      cli: `colab-forge connect claude-code --url ${mcpUrl}`,
      config: JSON.stringify(
        {
          mcpServers: {
            "colab-forge": {
              type: "http",
              url: mcpUrl,
            },
          },
        },
        null,
        2,
      ),
    },
    cursor: {
      label: "Cursor (~/.cursor/mcp.json)",
      cli: `colab-forge connect cursor --url ${mcpUrl}`,
      config: JSON.stringify(
        {
          mcpServers: {
            "colab-forge": {
              url: mcpUrl,
            },
          },
        },
        null,
        2,
      ),
    },
    codex: {
      label: "Codex CLI (~/.codex/config.toml)",
      cli: `colab-forge connect codex --url ${mcpUrl}`,
      config: `[mcp_servers.colab-forge]\nurl = "${mcpUrl}"`,
    },
    antigravity: {
      label: "Antigravity / MCP Streamable HTTP",
      cli: `# Add Streamable HTTP MCP server pointing to ${mcpUrl}`,
      config: JSON.stringify(
        {
          mcpServers: {
            "colab-forge": {
              type: "http",
              url: mcpUrl,
            },
          },
        },
        null,
        2,
      ),
    },
  };

  const activeSnippet = snippets[clientTab];

  return (
    <div className="grid-equal">
      {/* Endpoints & Client Snippets */}
      <section className="card" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
        <div className="card-header" style={{ marginBottom: 0 }}>
          <div>
            <h2 className="card-title">Connect AI Clients &amp; SDKs</h2>
            <p className="card-sub">Loopback-only endpoints served from this machine.</p>
          </div>
        </div>

        <div className="field">
          <label htmlFor="mcp-url-box">MCP Streamable HTTP Endpoint</label>
          <div className="copy-row" id="mcp-url-box">
            <code>{mcpUrl}</code>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => void copyText("mcp", mcpUrl)}
            >
              {copiedKey === "mcp" ? "Copied" : "Copy"}
            </button>
          </div>
        </div>

        <div className="field">
          <label htmlFor="openai-url-box">OpenAI-Compatible Base URL</label>
          <div className="copy-row" id="openai-url-box">
            <code>{openaiBaseUrl}</code>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => void copyText("openai", openaiBaseUrl)}
            >
              {copiedKey === "openai" ? "Copied" : "Copy"}
            </button>
          </div>
        </div>

        <div className="segmented" role="tablist" aria-label="Client snippet">
          {(["claude-code", "cursor", "codex", "antigravity"] as const).map((id) => (
            <button
              key={id}
              type="button"
              className={clientTab === id ? "active" : ""}
              onClick={() => setClientTab(id)}
            >
              {id}
            </button>
          ))}
        </div>

        <div>
          <div className="chart-meta">
            <span>{activeSnippet.label}</span>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => void copyText("snippet", activeSnippet.config)}
            >
              {copiedKey === "snippet" ? "Copied!" : "Copy snippet"}
            </button>
          </div>
          <pre className="code-block">
            <code>{activeSnippet.config}</code>
          </pre>
        </div>

        <div className="field">
          <label htmlFor="cli-cmd">Or auto-configure with one command</label>
          <div className="copy-row" id="cli-cmd">
            <code>{activeSnippet.cli}</code>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => void copyText("cli", activeSnippet.cli)}
            >
              {copiedKey === "cli" ? "Copied" : "Copy"}
            </button>
          </div>
        </div>
      </section>

      {/* Doctor Onboarding Checklist */}
      <section className="card" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
        <div className="card-header" style={{ marginBottom: 0 }}>
          <div>
            <h2 className="card-title">Environment &amp; Doctor Checklist</h2>
            <p className="card-sub">Live status from GET /api/doctor</p>
          </div>
          <button
            type="button"
            className="btn btn-sm"
            disabled={loadingDoctor}
            onClick={() => void loadDoctor()}
          >
            {loadingDoctor ? "Checking..." : "Re-check"}
          </button>
        </div>

        {doctorError && <div className="banner error">{doctorError}</div>}

        {doctor && (
          <div className="checklist">
            <div className="check-item">
              <div>
                <strong>Node.js Runtime</strong>
                <div className="card-sub">
                  {doctor.nodeVersion} ({doctor.platform})
                </div>
              </div>
              <span className="badge ok">Ready</span>
            </div>

            <div className="check-item">
              <div>
                <strong>google-colab-cli (`colab`)</strong>
                <div className="card-sub">
                  {doctor.auth.colabInstalled
                    ? (doctor.auth.colabVersion ?? "Installed")
                    : "Run: uv tool install google-colab-cli"}
                </div>
              </div>
              <span className={`badge ${doctor.auth.colabInstalled ? "ok" : "danger"}`}>
                {doctor.auth.colabInstalled ? "Installed" : "Missing"}
              </span>
            </div>

            <div className="check-item">
              <div>
                <strong>Google Colab OAuth</strong>
                <div className="card-sub">
                  {doctor.auth.authenticated
                    ? (doctor.auth.email ?? "Signed in")
                    : "Run: colab auth login"}
                </div>
              </div>
              <span className={`badge ${doctor.auth.authenticated ? "ok" : "danger"}`}>
                {doctor.auth.authenticated ? "Signed in" : "Sign in needed"}
              </span>
            </div>

            <div className="check-item">
              <div>
                <strong>Dedicated Ed25519 SSH Key</strong>
                <div className="mono-truncate">
                  {doctor.auth.sshKeyPath ?? "~/.colab-forge/id_ed25519"}
                </div>
              </div>
              <span className={`badge ${doctor.auth.sshKeyReady ? "ok" : "warn"}`}>
                {doctor.auth.sshKeyReady ? "Ready" : "Auto-creates on boot"}
              </span>
            </div>

            {doctor.usage && (
              <div className="check-item">
                <div>
                  <strong>Compute Units Balance</strong>
                  <div className="card-sub">
                    {doctor.usage.balanceCu.toFixed(2)} CU remaining ·{" "}
                    {doctor.usage.burnRateCuHr.toFixed(2)} CU/hr · {doctor.usage.activeAssignments}{" "}
                    active
                  </div>
                </div>
                <span className="badge ok">Live</span>
              </div>
            )}
          </div>
        )}

        {doctor && doctor.auth.issues.length > 0 && (
          <div className="banner error">
            <strong>Action needed:</strong>
            <ul style={{ margin: "6px 0 0 18px", padding: 0 }}>
              {doctor.auth.issues.map((issue) => (
                <li key={issue}>{issue}</li>
              ))}
            </ul>
          </div>
        )}
      </section>
    </div>
  );
}
