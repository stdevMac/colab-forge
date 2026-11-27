import { useCallback, useEffect, useState } from "react";
import {
  type ClientStatusItem,
  type DoctorResponse,
  connectClientApi,
  disconnectClientApi,
  fetchClients,
  fetchDoctor,
} from "../api";
import { CheckIcon, CopyIcon, PlugIcon, RefreshIcon } from "./Icons";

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

  const [clients, setClients] = useState<ClientStatusItem[]>([]);
  const [busyClient, setBusyClient] = useState<string | null>(null);
  const [clientNotice, setClientNotice] = useState<string | null>(null);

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

  const loadClients = useCallback(async () => {
    try {
      const res = await fetchClients();
      setClients(res.clients);
    } catch {
      // Older daemon without /api/clients gracefully omits 1-click cards
    }
  }, []);

  useEffect(() => {
    void loadDoctor();
    void loadClients();
  }, [loadDoctor, loadClients]);

  async function copyText(key: string, value: string) {
    try {
      await navigator.clipboard.writeText(value);
      setCopiedKey(key);
      window.setTimeout(() => setCopiedKey(null), 1600);
    } catch {
      // Clipboard API unavailable
    }
  }

  async function handleToggleClient(item: ClientStatusItem) {
    setBusyClient(item.id);
    setClientNotice(null);
    try {
      const res = item.connected
        ? await disconnectClientApi(item.id)
        : await connectClientApi(item.id, mcpUrl);
      setClients(res.clients);
      setClientNotice(
        item.connected
          ? `Removed colab-forge from ${item.label} (${res.path}).`
          : `Connected ${item.label} in ${res.path}${res.backupPath ? " (backup saved)" : ""}. Restart client to load tools.`,
      );
    } catch (err: unknown) {
      setClientNotice(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyClient(null);
    }
  }

  const snippets: Record<SnippetClient, { label: string; cli?: string; config: string }> = {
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
      label: "Antigravity / Streamable HTTP MCP",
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
    <div className="view-stack">
      {/* One-Click Local Client Integration */}
      {clients.length > 0 && (
        <section className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">One-Click MCP Client Connect</h2>
              <p className="card-sub">
                Writes only the <code>colab-forge</code> entry and automatically backs up your
                existing config first.
              </p>
            </div>
            <button type="button" className="btn btn-xs" onClick={() => void loadClients()}>
              <RefreshIcon size={13} />
              <span>Refresh</span>
            </button>
          </div>

          {clientNotice && (
            <div className="banner info" style={{ marginBottom: 12 }}>
              {clientNotice}
            </div>
          )}

          <div className="client-connect-grid">
            {clients.map((item) => {
              const busy = busyClient === item.id;
              return (
                <div className={`client-card ${item.connected ? "connected" : ""}`} key={item.id}>
                  <div className="client-card-head">
                    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                      <PlugIcon size={15} />
                      <strong>{item.label}</strong>
                    </div>
                    <span className={`badge ${item.connected ? "ok" : ""}`}>
                      {item.connected ? "Connected" : "Not connected"}
                    </span>
                  </div>
                  <div className="mono-ellipsis" title={item.path}>
                    {item.path}
                  </div>
                  <button
                    type="button"
                    className={`btn btn-sm ${item.connected ? "" : "btn-primary"}`}
                    disabled={busy || Boolean(item.parseError)}
                    onClick={() => void handleToggleClient(item)}
                  >
                    {busy ? "Updating…" : item.connected ? "Disconnect" : `Connect ${item.label}`}
                  </button>
                </div>
              );
            })}
          </div>
        </section>
      )}

      <div className="grid-equal">
        {/* Endpoints & Manual Snippets */}
        <section className="card" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
          <div className="card-header" style={{ marginBottom: 0 }}>
            <div>
              <h2 className="card-title">Local Endpoints &amp; Snippets</h2>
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
                {copiedKey === "mcp" ? (
                  <>
                    <CheckIcon size={13} />
                    <span>Copied</span>
                  </>
                ) : (
                  <>
                    <CopyIcon size={13} />
                    <span>Copy</span>
                  </>
                )}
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
                {copiedKey === "openai" ? (
                  <>
                    <CheckIcon size={13} />
                    <span>Copied</span>
                  </>
                ) : (
                  <>
                    <CopyIcon size={13} />
                    <span>Copy</span>
                  </>
                )}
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

          {activeSnippet.cli && (
            <div className="field">
              <label htmlFor="cli-cmd">Or auto-configure from your terminal</label>
              <div className="copy-row" id="cli-cmd">
                <code className="nowrap-scroll">{activeSnippet.cli}</code>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => void copyText("cli", activeSnippet.cli ?? "")}
                >
                  {copiedKey === "cli" ? "Copied" : "Copy"}
                </button>
              </div>
            </div>
          )}
        </section>

        {/* Doctor Onboarding Checklist */}
        <section className="card" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
          <div className="card-header" style={{ marginBottom: 0 }}>
            <div>
              <h2 className="card-title">Environment &amp; Doctor Checklist</h2>
              <p className="card-sub">Live diagnostic check against your local Colab setup.</p>
            </div>
            <button
              type="button"
              className="btn btn-sm"
              disabled={loadingDoctor}
              onClick={() => void loadDoctor()}
            >
              <RefreshIcon size={13} />
              <span>{loadingDoctor ? "Checking…" : "Re-check"}</span>
            </button>
          </div>

          {doctorError && <div className="banner error">{doctorError}</div>}

          {loadingDoctor && !doctor ? (
            <div className="checklist">
              {[1, 2, 3, 4, 5].map((i) => (
                <div className="check-item skeleton-row" key={i}>
                  <div style={{ flex: 1, display: "flex", flexDirection: "column", gap: 6 }}>
                    <div className="skeleton-line w-40" />
                    <div className="skeleton-line w-60" />
                  </div>
                  <div className="skeleton-pill" />
                </div>
              ))}
            </div>
          ) : (
            doctor && (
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
                    <strong>
                      google-colab-cli (<code>colab</code>)
                    </strong>
                    <div className="card-sub">
                      {doctor.auth.colabInstalled
                        ? `Version ${doctor.auth.colabVersion ?? "installed"}`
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
                        ? (doctor.auth.email ?? "OAuth2 token cached in OS Keyring")
                        : "Run: colab usage (triggers browser sign-in)"}
                    </div>
                  </div>
                  <span className={`badge ${doctor.auth.authenticated ? "ok" : "danger"}`}>
                    {doctor.auth.authenticated ? "Signed in" : "Sign in needed"}
                  </span>
                </div>

                <div className="check-item">
                  <div style={{ minWidth: 0 }}>
                    <strong>Dedicated Ed25519 SSH Key</strong>
                    <div className="mono-ellipsis">
                      {doctor.auth.sshKeyPath ?? "~/.config/colab-forge/id_ed25519"}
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
                        {doctor.usage.burnRateCuHr.toFixed(2)} CU/hr ·{" "}
                        {doctor.usage.activeAssignments} active
                      </div>
                    </div>
                    <span className="badge ok">Live</span>
                  </div>
                )}
              </div>
            )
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
    </div>
  );
}
