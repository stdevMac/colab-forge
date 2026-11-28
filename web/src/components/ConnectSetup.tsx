import { useCallback, useEffect, useRef, useState } from "react";
import {
  type ClientStatusItem,
  type DoctorResponse,
  type SecretMetadata,
  connectClientApi,
  deleteSecret,
  disconnectClientApi,
  fetchClients,
  fetchDoctor,
  fetchSecrets,
  saveSecret,
} from "../api";
import { CheckIcon, CopyIcon, KeyIcon, PlugIcon, RefreshIcon, ShieldIcon } from "./Icons";
import { useToast } from "./Toast";

type SnippetClient = "claude-code" | "cursor" | "codex" | "antigravity";

interface ConnectSetupProps {
  refreshTrigger?: number;
}

const DEFAULT_SECRETS: readonly SecretMetadata[] = [
  {
    name: "HF_TOKEN",
    isSet: false,
    description: "Hugging Face token for gated models & private datasets",
  },
  {
    name: "WANDB_API_KEY",
    isSet: false,
    description: "Weights & Biases API key for training telemetry",
  },
];

function mergeSecrets(remote: SecretMetadata[]): SecretMetadata[] {
  const byName = new Map<string, SecretMetadata>();
  for (const def of DEFAULT_SECRETS) {
    byName.set(def.name, { ...def });
  }
  for (const item of remote) {
    const existing = byName.get(item.name);
    byName.set(item.name, {
      ...existing,
      ...item,
      description: item.description ?? existing?.description,
    });
  }
  return Array.from(byName.values());
}

export function ConnectSetup({ refreshTrigger = 0 }: ConnectSetupProps) {
  const { pushToast } = useToast();
  const [canonicalMcpUrl, setCanonicalMcpUrl] = useState<string | null>(null);
  const fallbackOrigin =
    typeof window !== "undefined" && window.location.origin.startsWith("http")
      ? window.location.origin
      : "http://127.0.0.1:7860";
  const mcpUrl = canonicalMcpUrl ?? `${fallbackOrigin.replace(/\/$/, "")}/mcp`;
  const canonicalOrigin = canonicalMcpUrl
    ? canonicalMcpUrl.replace(/\/mcp\/?$/, "")
    : fallbackOrigin.replace(/\/$/, "");
  const openaiBaseUrl = `${canonicalOrigin}/v1`;

  const [clientTab, setClientTab] = useState<SnippetClient>("claude-code");
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [doctor, setDoctor] = useState<DoctorResponse | null>(null);
  const [doctorError, setDoctorError] = useState<string | null>(null);
  const [loadingDoctor, setLoadingDoctor] = useState(false);

  const [clients, setClients] = useState<ClientStatusItem[]>([]);
  const [busyClient, setBusyClient] = useState<string | null>(null);
  const [clientNotice, setClientNotice] = useState<string | null>(null);

  // Local Secrets Vault state
  const [secrets, setSecrets] = useState<SecretMetadata[]>(() => mergeSecrets([]));
  const [secretDrafts, setSecretDrafts] = useState<Record<string, string>>({});
  const [busySecret, setBusySecret] = useState<string | null>(null);
  const [secretNotice, setSecretNotice] = useState<{ tone: "info" | "error"; text: string } | null>(
    null,
  );
  const [addingCustom, setAddingCustom] = useState(false);
  const [customKeyName, setCustomKeyName] = useState("");
  const [customKeyValue, setCustomKeyValue] = useState("");

  const copyTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
    };
  }, []);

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
      if (res.mcpUrl) {
        setCanonicalMcpUrl(res.mcpUrl);
      }
    } catch {
      // Older daemon without /api/clients gracefully omits 1-click cards
    }
  }, []);

  const loadSecrets = useCallback(async () => {
    try {
      const list = await fetchSecrets();
      setSecrets(mergeSecrets(list));
    } catch {
      // Keep default secret rows visible even if daemon is starting or older
    }
  }, []);

  useEffect(() => {
    void refreshTrigger;
    void loadDoctor();
    void loadClients();
    void loadSecrets();
  }, [loadDoctor, loadClients, loadSecrets, refreshTrigger]);

  async function copyText(key: string, value: string) {
    try {
      await navigator.clipboard.writeText(value);
      setCopiedKey(key);
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
      copyTimerRef.current = window.setTimeout(() => setCopiedKey(null), 1600);
      pushToast("Copied to clipboard", "ok", 2200);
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
        : await connectClientApi(item.id);
      setClients(res.clients);
      const notice = item.connected
        ? `Removed colab-forge from ${item.label} (${res.path}).`
        : `Connected ${item.label} in ${res.path}${res.backupPath ? " (backup saved)" : ""}. Restart client to load tools.`;
      setClientNotice(notice);
      pushToast(item.connected ? `Disconnected ${item.label}` : `Connected ${item.label}`, "ok");
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      setClientNotice(msg);
      pushToast(msg, "error");
    } finally {
      setBusyClient(null);
    }
  }

  async function handleSaveSecret(name: string, rawValue?: string) {
    const value = (rawValue ?? secretDrafts[name] ?? "").trim();
    if (!value) return;
    setBusySecret(name);
    setSecretNotice(null);
    try {
      const saved = await saveSecret(name, value);
      setSecrets((prev) => {
        const exists = prev.some((s) => s.name === saved.name);
        if (exists) {
          return prev.map((s) => (s.name === saved.name ? { ...s, ...saved, isSet: true } : s));
        }
        return [...prev, { ...saved, isSet: true }];
      });
      setSecretDrafts((prev) => ({ ...prev, [name]: "" }));
      setSecretNotice({
        tone: "info",
        text: `Saved ${saved.name} locally${saved.preview ? ` (${saved.preview})` : ""}.`,
      });
      pushToast(`Saved secret ${saved.name}`, "ok");
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      setSecretNotice({ tone: "error", text: msg });
      pushToast(msg, "error");
    } finally {
      setBusySecret(null);
    }
  }

  async function handleDeleteSecret(name: string) {
    setBusySecret(name);
    setSecretNotice(null);
    try {
      await deleteSecret(name);
      const isDefault = DEFAULT_SECRETS.some((d) => d.name === name);
      setSecrets((prev) =>
        isDefault
          ? prev.map((s) =>
              s.name === name
                ? { ...s, isSet: false, preview: undefined, updatedAt: undefined }
                : s,
            )
          : prev.filter((s) => s.name !== name),
      );
      setSecretDrafts((prev) => ({ ...prev, [name]: "" }));
      setSecretNotice({ tone: "info", text: `Cleared ${name} from local secrets vault.` });
      pushToast(`Cleared secret ${name}`, "info");
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      setSecretNotice({ tone: "error", text: msg });
      pushToast(msg, "error");
    } finally {
      setBusySecret(null);
    }
  }

  async function handleAddCustomSecret(e: React.FormEvent) {
    e.preventDefault();
    const key = customKeyName.trim().toUpperCase();
    const val = customKeyValue.trim();
    if (!key || !val) return;
    await handleSaveSecret(key, val);
    setCustomKeyName("");
    setCustomKeyValue("");
    setAddingCustom(false);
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
            <div className="card-header-text">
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

      {/* Local Secrets Vault */}
      <section className="card">
        <div className="card-header">
          <div className="card-header-text">
            <h2 className="card-title" style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <KeyIcon size={15} />
              <span>Local Secrets Vault</span>
            </h2>
            <p className="card-sub">
              Manage API tokens injected automatically into remote Colab GPU recipes.
            </p>
          </div>
          <div style={{ display: "flex", gap: 6, flexShrink: 0 }}>
            <button
              type="button"
              className="btn btn-xs"
              onClick={() => setAddingCustom((prev) => !prev)}
            >
              {addingCustom ? "Cancel" : "+ Custom Key"}
            </button>
            <button type="button" className="btn btn-xs" onClick={() => void loadSecrets()}>
              <RefreshIcon size={13} />
              <span>Refresh</span>
            </button>
          </div>
        </div>

        {secretNotice && (
          <div className={`banner ${secretNotice.tone}`} style={{ marginBottom: 12 }}>
            {secretNotice.text}
          </div>
        )}

        {addingCustom && (
          <form
            className="secret-custom-form"
            onSubmit={(e) => void handleAddCustomSecret(e)}
            style={{ marginBottom: 12 }}
          >
            <input
              type="text"
              className="input input-compact"
              placeholder="e.g. OPENAI_API_KEY"
              value={customKeyName}
              onChange={(e) => setCustomKeyName(e.target.value)}
              aria-label="Custom secret name"
              required
            />
            <input
              type="password"
              className="input"
              placeholder="Paste secret value…"
              value={customKeyValue}
              onChange={(e) => setCustomKeyValue(e.target.value)}
              aria-label="Custom secret value"
              required
            />
            <button
              type="submit"
              className="btn btn-primary btn-sm"
              disabled={!customKeyName.trim() || !customKeyValue.trim() || busySecret !== null}
            >
              Add Secret
            </button>
          </form>
        )}

        <div className="secrets-list">
          {secrets.map((secret) => {
            const draft = secretDrafts[secret.name] ?? "";
            const busy = busySecret === secret.name;
            return (
              <div className="secret-row" key={secret.name}>
                <div className="secret-row-head">
                  <div>
                    <div className="secret-name-line">
                      <code>{secret.name}</code>
                      <span className={`badge ${secret.isSet ? "ok" : ""}`}>
                        {secret.isSet
                          ? `Configured${secret.preview ? ` • ${secret.preview}` : ""}`
                          : "Not set"}
                      </span>
                    </div>
                    {secret.description && <div className="card-sub">{secret.description}</div>}
                  </div>
                </div>
                <div className="secret-controls">
                  <input
                    id={`secret-${secret.name}`}
                    type="password"
                    className="input"
                    value={draft}
                    onChange={(e) =>
                      setSecretDrafts((prev) => ({ ...prev, [secret.name]: e.target.value }))
                    }
                    placeholder={
                      secret.isSet ? "Enter new value to rotate…" : `Paste ${secret.name} value…`
                    }
                    aria-label={`${secret.name} value`}
                    autoComplete="off"
                  />
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    disabled={busy || !draft.trim()}
                    onClick={() => void handleSaveSecret(secret.name)}
                  >
                    {busy ? "Saving…" : "Save"}
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={busy || !secret.isSet}
                    onClick={() => void handleDeleteSecret(secret.name)}
                  >
                    Clear
                  </button>
                </div>
              </div>
            );
          })}
        </div>

        <div className="vault-note">
          <ShieldIcon size={14} style={{ flexShrink: 0 }} />
          <span>
            Secrets are stored locally at <code>~/.config/colab-forge/secrets.json</code> (
            <code>0600</code>), auto-injected into Colab recipes, and never returned in plaintext or
            written to job logs.
          </span>
        </div>
      </section>

      <div className="grid-equal">
        {/* Endpoints & Manual Snippets */}
        <section className="card" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
          <div className="card-header" style={{ marginBottom: 0 }}>
            <div className="card-header-text">
              <h2 className="card-title">Local Endpoints &amp; Snippets</h2>
              <p className="card-sub">Loopback-only endpoints served from this machine.</p>
            </div>
          </div>

          <div className="field">
            <span className="field-caption">MCP Streamable HTTP Endpoint</span>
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
            <span className="field-caption">OpenAI-Compatible Base URL</span>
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
                role="tab"
                aria-selected={clientTab === id}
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
              <span className="field-caption">Or auto-configure from your terminal</span>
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
            <div className="card-header-text">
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
