import { useEffect, useRef, useState } from "react";
import {
  type ArchivedOutputItem,
  type CostPolicy,
  type DaemonStatus,
  type JobRecord,
  type OrphanSession,
  type SessionRecord,
  fetchOutputs,
  isSafeOutputUrl,
  stopOrphanSession,
  syncColabSessions,
  updateCostPolicy,
} from "../api";
import type { GenAiSubTab } from "./GenAiStudio";
import {
  AlertIcon,
  AudioWaveIcon,
  ChevronIcon,
  FlameIcon,
  ImageIcon,
  MessageIcon,
  MicIcon,
  MusicIcon,
  RefreshIcon,
  ShieldIcon,
  SlidersIcon,
  StopIcon,
  TerminalIcon,
  VideoIcon,
} from "./Icons";
import { SessionCountdownBar } from "./SessionCountdown";
import { useToast } from "./Toast";
import type { StudioTab } from "./TopBar";

interface OverviewViewProps {
  status: DaemonStatus | null;
  authConfigured?: boolean;
  authReady?: boolean;
  onNavigate: (tab: StudioTab, opts?: { genAiTab?: GenAiSubTab; jobId?: string }) => void;
  onExtendSession: (name: string) => Promise<void>;
  onStopSession: (name: string) => Promise<void>;
  onOpenSessionLogs?: (session: SessionRecord) => void;
  onRefresh: () => Promise<void>;
}

const GPU_ESTIMATES = [
  { tier: "T4", vram: "15 GB", rate: 1.24, color: "#10b981" },
  { tier: "L4", vram: "23 GB", rate: 2.33, color: "#d97706" },
  { tier: "A100", vram: "40 GB", rate: 8.16, color: "#c2410c" },
  { tier: "G4", vram: "96 GB", rate: 10.05, color: "#64748b" },
];

function stateTone(state: JobRecord["state"]): string {
  if (state === "completed") return "ok";
  if (state === "failed" || state === "cancelled") return "danger";
  if (state === "running") return "accent";
  return "warn";
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function legacyOrphanToSession(orphan: OrphanSession): SessionRecord {
  const name = orphan.name || orphan.endpoint || "colab-runtime";
  const now = new Date().toISOString();
  return {
    name,
    recipeId: "colab-runtime",
    kind: "service",
    gpu: orphan.gpu ?? "CPU",
    status: "ready",
    stage: "attached",
    localPort: 0,
    remotePort: 8090,
    startedAt: orphan.startedAt ?? now,
    lastActivityAt: now,
    idleTimeoutSec: 0,
    estimatedCuSpent: 0,
    endpoint: orphan.endpoint ?? null,
    providerEndpoint: orphan.endpoint,
    managedBy: "imported",
    urls: {},
  };
}

export function OverviewView({
  status,
  authConfigured = true,
  authReady = true,
  onNavigate,
  onExtendSession,
  onStopSession,
  onOpenSessionLogs,
  onRefresh,
}: OverviewViewProps) {
  const { pushToast } = useToast();
  const [busySession, setBusySession] = useState<string | null>(null);
  const [syncingSessions, setSyncingSessions] = useState(false);
  const [sessionError, setSessionError] = useState<string | null>(null);
  const [outputs, setOutputs] = useState<ArchivedOutputItem[]>([]);
  const [editingPolicy, setEditingPolicy] = useState(false);
  const [policyDraft, setPolicyDraft] = useState<CostPolicy | null>(null);
  const [savingPolicy, setSavingPolicy] = useState(false);
  const [policySaved, setPolicySaved] = useState(false);
  const [policyError, setPolicyError] = useState<string | null>(null);

  const policyTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (policyTimerRef.current !== null) window.clearTimeout(policyTimerRef.current);
    };
  }, []);

  useEffect(() => {
    if (!authReady) return;
    void fetchOutputs(8)
      .then(setOutputs)
      .catch(() => {});
  }, [authReady]);

  const hasUsage = Boolean(status?.usage) && !status?.usageError && authConfigured;
  const balanceCu = status?.usage?.balanceCu ?? 0;
  const burnRate = status?.usage?.burnRateCuHr ?? 0;
  const policy = status?.policy;
  const trackedSessions = (status?.sessions ?? []).filter(
    (s) => s.status !== "stopped" && s.status !== "error",
  );
  const trackedKeys = new Set<string>();
  for (const s of trackedSessions) {
    trackedKeys.add(s.name);
    if (s.providerEndpoint) trackedKeys.add(s.providerEndpoint);
    if (s.endpoint) trackedKeys.add(s.endpoint);
  }
  const legacyOrphanTargets = new Set<string>();
  const legacySyncedSessions: SessionRecord[] = [];
  for (const orphan of status?.orphans ?? []) {
    const key = orphan.name || orphan.endpoint || "";
    if (!key || trackedKeys.has(key) || (orphan.endpoint && trackedKeys.has(orphan.endpoint))) {
      continue;
    }
    const converted = legacyOrphanToSession(orphan);
    legacyOrphanTargets.add(converted.name);
    legacySyncedSessions.push(converted);
  }
  const activeSessions = [...trackedSessions, ...legacySyncedSessions];
  const jobs = (status?.jobs ?? []).slice(0, 5);
  const showUsageError = Boolean(status?.usageError) && authConfigured;

  function openPolicyEditor() {
    if (!policy) return;
    setPolicyDraft({ ...policy });
    setEditingPolicy((prev) => !prev);
  }

  async function handleSavePolicy(e: React.FormEvent) {
    e.preventDefault();
    if (!policyDraft) return;
    setSavingPolicy(true);
    setPolicyError(null);
    try {
      await updateCostPolicy(policyDraft);
      await onRefresh();
      setEditingPolicy(false);
      setPolicySaved(true);
      pushToast("Cost Guard policy updated", "ok");
      if (policyTimerRef.current !== null) window.clearTimeout(policyTimerRef.current);
      policyTimerRef.current = window.setTimeout(() => setPolicySaved(false), 2000);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      setPolicyError(msg);
      pushToast(msg, "error");
    } finally {
      setSavingPolicy(false);
    }
  }

  async function handleExtendSessionClick(name: string) {
    setBusySession(name);
    setSessionError(null);
    try {
      await onExtendSession(name);
    } catch (err: unknown) {
      setSessionError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusySession(null);
    }
  }

  async function handleStopSessionClick(session: SessionRecord) {
    setBusySession(session.name);
    setSessionError(null);
    try {
      if (legacyOrphanTargets.has(session.name)) {
        await stopOrphanSession(session.providerEndpoint || session.name);
        pushToast(`Stopped runtime ${session.name}`, "ok");
        await onRefresh();
      } else {
        await onStopSession(session.name);
      }
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      setSessionError(msg);
      pushToast(msg, "error");
    } finally {
      setBusySession(null);
    }
  }

  async function handleSyncColabClick() {
    setSyncingSessions(true);
    setSessionError(null);
    try {
      const res = await syncColabSessions();
      await onRefresh();
      pushToast(
        res.sessions.length > 0
          ? `Synced ${res.sessions.length} live Colab runtime${res.sessions.length === 1 ? "" : "s"}`
          : "Colab runtimes synced — all GPUs asleep",
        "ok",
      );
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      setSessionError(msg);
      pushToast(msg, "error");
    } finally {
      setSyncingSessions(false);
    }
  }

  return (
    <div className="view-stack">
      {/* Hero Reserve & Cost Guard */}
      <section className="hero-card">
        <div className="hero-main">
          <div className="hero-eyebrow">
            <ShieldIcon size={14} />
            <span>Google Colab Compute Reserve</span>
            {policySaved && <span className="badge ok">Guardrails updated</span>}
          </div>

          {showUsageError && (
            <output className="banner warn">
              <AlertIcon size={14} style={{ flexShrink: 0 }} />
              <span>Could not refresh Colab usage balance: {status?.usageError}</span>
            </output>
          )}

          <div className="hero-balance-row">
            <div className="hero-balance">
              {hasUsage ? (
                <>
                  {balanceCu.toFixed(2)}
                  <span className="hero-balance-unit">CU</span>
                </>
              ) : (
                <>
                  <span>—</span>
                  <span className="hero-balance-unit">Connect Colab to view balance</span>
                </>
              )}
            </div>
            <div className="hero-burn-cluster">
              <span className={`pill-status ${burnRate > 0 ? "burning" : "idle"}`}>
                <span className={`live-dot ${burnRate > 0 ? "burning" : "idle"}`} />
                {!hasUsage
                  ? "Not connected"
                  : burnRate > 0
                    ? `${burnRate.toFixed(2)} CU/hr burning`
                    : "0.00 CU/hr · Idle"}
              </span>
              {policy && (
                <button type="button" className="btn btn-xs" onClick={openPolicyEditor}>
                  <SlidersIcon size={13} />
                  <span>Cost Guard</span>
                </button>
              )}
            </div>
          </div>

          <div className={`gpu-hours-grid ${!hasUsage ? "is-muted" : ""}`}>
            {GPU_ESTIMATES.map((g) => {
              const hours = Math.floor(balanceCu / g.rate);
              return (
                <div className="gpu-hour-chip" key={g.tier}>
                  <div className="gpu-hour-top">
                    <span className="gpu-hour-dot" style={{ background: g.color }} />
                    <strong>{g.tier}</strong>
                    <span className="gpu-hour-vram">{g.vram}</span>
                  </div>
                  <div className="gpu-hour-val">{hasUsage ? `~${hours} hrs` : "—"}</div>
                  <div className="gpu-hour-rate">{g.rate.toFixed(2)} CU/hr</div>
                </div>
              );
            })}
          </div>

          {editingPolicy && policyDraft && (
            <form className="policy-editor" onSubmit={(e) => void handleSavePolicy(e)}>
              {policyError && (
                <div className="banner error" style={{ marginBottom: 10 }}>
                  {policyError}
                </div>
              )}
              <div className="policy-editor-grid">
                <div className="field">
                  <label htmlFor="pol-floor">Balance Floor (CU)</label>
                  <input
                    id="pol-floor"
                    type="number"
                    min={0}
                    step={1}
                    className="input"
                    value={policyDraft.balanceFloorCu}
                    onChange={(e) =>
                      setPolicyDraft({
                        ...policyDraft,
                        balanceFloorCu: Number.parseFloat(e.target.value) || 0,
                      })
                    }
                  />
                </div>
                <div className="field">
                  <label htmlFor="pol-max">Max Spend / Session (CU)</label>
                  <input
                    id="pol-max"
                    type="number"
                    min={1}
                    step={1}
                    className="input"
                    value={policyDraft.maxSessionCu}
                    onChange={(e) =>
                      setPolicyDraft({
                        ...policyDraft,
                        maxSessionCu: Number.parseFloat(e.target.value) || 25,
                      })
                    }
                  />
                </div>
                <div className="field">
                  <label htmlFor="pol-idle">Default Idle Auto-Stop (sec)</label>
                  <input
                    id="pol-idle"
                    type="number"
                    min={30}
                    step={30}
                    className="input"
                    value={policyDraft.defaultServiceIdleSec}
                    onChange={(e) =>
                      setPolicyDraft({
                        ...policyDraft,
                        defaultServiceIdleSec: Number.parseInt(e.target.value, 10) || 600,
                      })
                    }
                  />
                </div>
              </div>
              <div className="policy-editor-actions">
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => setEditingPolicy(false)}
                >
                  Cancel
                </button>
                <button type="submit" className="btn btn-primary btn-sm" disabled={savingPolicy}>
                  {savingPolicy ? "Saving…" : "Save Guardrails"}
                </button>
              </div>
            </form>
          )}
        </div>
      </section>

      {/* Active GPU Rack */}
      <section className="card">
        <div className="card-header">
          <div className="card-header-text">
            <h2 className="card-title">Live GPU Rack</h2>
            <p className="card-sub">
              All live Google Colab runtimes are synced here automatically — inspect logs, extend
              timers, or stop any VM directly.
            </p>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <button
              type="button"
              className="btn btn-xs"
              disabled={syncingSessions}
              onClick={() => void handleSyncColabClick()}
              title="Sync live runtimes from Google Colab"
            >
              <RefreshIcon size={11} />
              <span>{syncingSessions ? "Syncing…" : "Sync Colab"}</span>
            </button>
            <span className={`badge ${activeSessions.length > 0 ? "warn" : "ok"}`}>
              {activeSessions.length} active
            </span>
          </div>
        </div>

        {sessionError && (
          <div className="banner error" style={{ marginBottom: 12 }}>
            {sessionError}
          </div>
        )}

        {activeSessions.length === 0 ? (
          <div className="empty-rack">
            <div className="empty-rack-title">All GPUs asleep · 0.00 CU/hr</div>
            <div className="card-sub">
              Launch a training run or use any GenAI Studio tool below — Colab Forge allocates the
              best available GPU automatically.
            </div>
          </div>
        ) : (
          <div className="rack-grid">
            {activeSessions.map((session) => {
              const busy = busySession === session.name;
              const isLegacyOnly = legacyOrphanTargets.has(session.name);
              return (
                <div className="rack-card" key={session.name}>
                  <div className="rack-card-top">
                    <div className="rack-card-title">
                      <span className="gpu-tag">{session.gpu}</span>
                      <strong>{session.recipeId}</strong>
                      <span className="badge accent">{session.stage ?? session.status}</span>
                      {session.managedBy === "imported" && (
                        <span className="badge" title="Synced from Google Colab">
                          synced
                        </span>
                      )}
                    </div>
                    <div className="rack-card-actions">
                      {onOpenSessionLogs && !isLegacyOnly && (
                        <button
                          type="button"
                          className="btn btn-xs"
                          onClick={() => onOpenSessionLogs(session)}
                          title={`View worker logs for ${session.name}`}
                        >
                          <TerminalIcon size={11} />
                          <span>Logs</span>
                        </button>
                      )}
                      {session.idleTimeoutSec > 0 && (
                        <button
                          type="button"
                          className="btn btn-xs"
                          disabled={busy}
                          onClick={() => void handleExtendSessionClick(session.name)}
                        >
                          +10m
                        </button>
                      )}
                      <button
                        type="button"
                        className="btn btn-danger btn-xs"
                        disabled={busy}
                        onClick={() => void handleStopSessionClick(session)}
                      >
                        <StopIcon size={11} />
                        <span>{busy ? "Stopping…" : "Stop"}</span>
                      </button>
                    </div>
                  </div>

                  {session.activeModel && (
                    <div className="rack-model-row">
                      <span className="rack-model-label">Model</span>
                      <span className="badge mono-badge" title={session.activeModel}>
                        {session.activeModel}
                      </span>
                    </div>
                  )}

                  <SessionCountdownBar session={session} />
                </div>
              );
            })}
          </div>
        )}
      </section>

      {/* Quick Launch Grid */}
      <section>
        <div className="section-heading">Quick Launch</div>
        <div className="launch-grid">
          <button type="button" className="launch-card" onClick={() => onNavigate("training")}>
            <div className="launch-icon tone-ember">
              <FlameIcon size={18} />
            </div>
            <div className="launch-body">
              <div className="launch-title">Fine-Tune a Model (LoRA)</div>
              <div className="launch-sub">
                QLoRA SFT or custom Python script · auto-pulls checkpoints &amp; stops GPU
              </div>
            </div>
            <ChevronIcon size={16} className="launch-arrow" />
          </button>

          <button
            type="button"
            className="launch-card"
            onClick={() => onNavigate("genai", { genAiTab: "image" })}
          >
            <div className="launch-icon tone-copper">
              <ImageIcon size={18} />
            </div>
            <div className="launch-body">
              <div className="launch-title">Image, Video &amp; Music Studio</div>
              <div className="launch-sub">
                Z-Image-Turbo, FLUX.1, MusicGen, Text-to-Video &amp; Qwen-VL on GPU
              </div>
            </div>
            <ChevronIcon size={16} className="launch-arrow" />
          </button>

          <button
            type="button"
            className="launch-card"
            onClick={() => onNavigate("genai", { genAiTab: "tts" })}
          >
            <div className="launch-icon tone-sage">
              <AudioWaveIcon size={18} />
            </div>
            <div className="launch-body">
              <div className="launch-title">Voice TTS, STT &amp; Embeddings</div>
              <div className="launch-sub">
                Kokoro speech, Whisper transcription &amp; batch vectors at 1.24 CU/hr
              </div>
            </div>
            <ChevronIcon size={16} className="launch-arrow" />
          </button>

          <button
            type="button"
            className="launch-card"
            onClick={() => onNavigate("genai", { genAiTab: "chat" })}
          >
            <div className="launch-icon tone-slate">
              <MessageIcon size={18} />
            </div>
            <div className="launch-body">
              <div className="launch-title">Open LLM Chat &amp; API</div>
              <div className="launch-sub">
                Stream open or abliterated weights behind local OpenAI /v1 &amp; MCP
              </div>
            </div>
            <ChevronIcon size={16} className="launch-arrow" />
          </button>
        </div>
      </section>

      {/* Recent Runs & Recent Media */}
      <div className="grid-equal">
        <section className="card">
          <div className="card-header">
            <div className="card-header-text">
              <h3 className="card-title">Recent Training Runs</h3>
              <p className="card-sub">Click any run to inspect metrics &amp; logs.</p>
            </div>
            <button type="button" className="btn btn-xs" onClick={() => onNavigate("training")}>
              View All
            </button>
          </div>
          {jobs.length === 0 ? (
            <div className="empty-mini">No training runs yet. Launch one in Training Studio.</div>
          ) : (
            <div className="mini-list">
              {jobs.map((job) => {
                const lastLoss =
                  job.latestMetrics?.loss ??
                  [...(job.metrics ?? [])].reverse().find((m) => typeof m.loss === "number")?.loss;
                return (
                  <button
                    key={job.jobId}
                    type="button"
                    className="mini-row"
                    onClick={() => onNavigate("training", { jobId: job.jobId })}
                  >
                    <div className="mini-row-left">
                      <span className={`badge ${stateTone(job.state)}`}>{job.state}</span>
                      <strong>{job.recipeId}</strong>
                      {job.gpu && <span className="gpu-tag sm">{job.gpu}</span>}
                    </div>
                    <div className="mini-row-right">
                      {typeof lastLoss === "number" && (
                        <span className="mono-dim">loss {lastLoss.toFixed(3)}</span>
                      )}
                      <ChevronIcon size={14} />
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </section>

        <section className="card">
          <div className="card-header">
            <div className="card-header-text">
              <h3 className="card-title">Recent Generated Outputs</h3>
              <p className="card-sub">
                Locally archived images, music, videos, audio, and transcripts.
              </p>
            </div>
            <button
              type="button"
              className="btn btn-xs"
              onClick={() => onNavigate("genai", { genAiTab: "image" })}
            >
              Open Studio
            </button>
          </div>
          {outputs.length === 0 ? (
            <div className="empty-mini">
              Generated images, music tracks, videos, voice clips, and transcripts will appear here
              automatically.
            </div>
          ) : (
            <div className="output-mini-grid">
              {outputs.slice(0, 6).map((item) => {
                const safeUrl = isSafeOutputUrl(item.url) ? item.url : null;
                if (item.kind === "music" || item.kind === "audio") {
                  const isMusic = item.kind === "music";
                  return (
                    <div className="output-mini-item is-media" key={item.relativePath}>
                      <div className="output-media-head">
                        <span className={`badge ${isMusic ? "accent" : "ok"}`}>
                          {isMusic ? <MusicIcon size={11} /> : <AudioWaveIcon size={11} />}
                          <span>{isMusic ? "music" : "audio"}</span>
                        </span>
                        <span className="output-mini-name" title={item.filename}>
                          {item.filename}
                        </span>
                        <span className="card-sub">{formatBytes(item.sizeBytes)}</span>
                      </div>
                      {safeUrl && (
                        /* biome-ignore lint/a11y/useMediaCaption: archived generated audio/music */
                        <audio
                          controls
                          preload="none"
                          src={safeUrl}
                          className="output-mini-audio"
                        />
                      )}
                    </div>
                  );
                }

                if (item.kind === "video") {
                  return (
                    <div className="output-mini-item is-media" key={item.relativePath}>
                      <div className="output-media-head">
                        <span className="badge accent">
                          <VideoIcon size={11} />
                          <span>video</span>
                        </span>
                        <span className="output-mini-name" title={item.filename}>
                          {item.filename}
                        </span>
                        <span className="card-sub">{formatBytes(item.sizeBytes)}</span>
                      </div>
                      {safeUrl && (
                        <video
                          controls
                          loop
                          playsInline
                          muted
                          preload="metadata"
                          src={safeUrl}
                          className="output-video-thumb"
                        />
                      )}
                    </div>
                  );
                }

                return (
                  <div className="output-mini-item" key={item.relativePath}>
                    {item.kind === "image" && safeUrl ? (
                      <a
                        href={safeUrl}
                        target="_blank"
                        rel="noreferrer"
                        className="output-thumb-link"
                        aria-label={`Open ${item.filename}`}
                      >
                        <img
                          src={safeUrl}
                          alt={item.filename}
                          className="output-thumb"
                          loading="lazy"
                          decoding="async"
                        />
                      </a>
                    ) : (
                      <div className="output-file-icon">
                        <MicIcon size={18} />
                      </div>
                    )}
                    <div className="output-mini-meta">
                      <div className="output-mini-name" title={item.filename}>
                        {item.filename}
                      </div>
                      <div className="card-sub">{formatBytes(item.sizeBytes)}</div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
