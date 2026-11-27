import { useEffect, useState } from "react";
import {
  type ArchivedOutputItem,
  type CostPolicy,
  type DaemonStatus,
  type JobRecord,
  type OrphanSession,
  type SessionRecord,
  fetchOutputs,
  stopOrphanSession,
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
  ShieldIcon,
  SlidersIcon,
  StopIcon,
  VideoIcon,
} from "./Icons";
import type { StudioTab } from "./TopBar";

interface OverviewViewProps {
  status: DaemonStatus | null;
  onNavigate: (tab: StudioTab, opts?: { genAiTab?: GenAiSubTab; jobId?: string }) => void;
  onExtendSession: (name: string) => Promise<void>;
  onStopSession: (name: string) => Promise<void>;
  onRefresh: () => Promise<void>;
}

const GPU_ESTIMATES = [
  { tier: "T4", vram: "15 GB", rate: 1.24, color: "#10b981" },
  { tier: "L4", vram: "23 GB", rate: 2.33, color: "#6366f1" },
  { tier: "A100", vram: "40 GB", rate: 8.16, color: "#8b5cf6" },
  { tier: "G4", vram: "96 GB", rate: 10.05, color: "#06b6d4" },
];

function computeRemaining(session: SessionRecord, nowMs: number): { label: string; pct: number } {
  if (session.idleTimeoutSec <= 0) {
    return { label: "auto-stop on finish", pct: 100 };
  }
  const deadlineMs = session.idleDeadlineAt ? Date.parse(session.idleDeadlineAt) : Number.NaN;
  const lastMs = Date.parse(session.lastActivityAt);
  const targetMs = !Number.isNaN(deadlineMs)
    ? deadlineMs
    : !Number.isNaN(lastMs)
      ? lastMs + session.idleTimeoutSec * 1000
      : Number.NaN;

  if (Number.isNaN(targetMs)) {
    return { label: `${session.idleTimeoutSec}s`, pct: 100 };
  }
  const remaining = Math.max(0, Math.round((targetMs - nowMs) / 1000));
  const mins = Math.floor(remaining / 60);
  const secs = remaining % 60;
  const pct = Math.max(0, Math.min(100, (remaining / session.idleTimeoutSec) * 100));
  return { label: `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`, pct };
}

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

function orphanTarget(orphan: OrphanSession): string {
  return orphan.name || orphan.endpoint || "";
}

export function OverviewView({
  status,
  onNavigate,
  onExtendSession,
  onStopSession,
  onRefresh,
}: OverviewViewProps) {
  const [nowMs, setNowMs] = useState(() => Date.now());
  const [busySession, setBusySession] = useState<string | null>(null);
  const [sessionError, setSessionError] = useState<string | null>(null);
  const [busyOrphan, setBusyOrphan] = useState<string | null>(null);
  const [orphanError, setOrphanError] = useState<string | null>(null);
  const [outputs, setOutputs] = useState<ArchivedOutputItem[]>([]);
  const [editingPolicy, setEditingPolicy] = useState(false);
  const [policyDraft, setPolicyDraft] = useState<CostPolicy | null>(null);
  const [savingPolicy, setSavingPolicy] = useState(false);
  const [policySaved, setPolicySaved] = useState(false);
  const [policyError, setPolicyError] = useState<string | null>(null);

  useEffect(() => {
    const id = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, []);

  useEffect(() => {
    void fetchOutputs(8)
      .then(setOutputs)
      .catch(() => {});
  }, []);

  const balanceCu = status?.usage?.balanceCu ?? 0;
  const burnRate = status?.usage?.burnRateCuHr ?? 0;
  const policy = status?.policy;
  const orphans = status?.orphans ?? [];
  const activeSessions = (status?.sessions ?? []).filter(
    (s) => s.status !== "stopped" && s.status !== "error",
  );
  const jobs = (status?.jobs ?? []).slice(0, 5);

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
      window.setTimeout(() => setPolicySaved(false), 2000);
    } catch (err: unknown) {
      setPolicyError(err instanceof Error ? err.message : String(err));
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

  async function handleStopSessionClick(name: string) {
    setBusySession(name);
    setSessionError(null);
    try {
      await onStopSession(name);
    } catch (err: unknown) {
      setSessionError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusySession(null);
    }
  }

  async function handleStopOrphan(orphan: OrphanSession) {
    const target = orphanTarget(orphan);
    if (!target) return;
    setBusyOrphan(target);
    setOrphanError(null);
    try {
      await stopOrphanSession(target);
      await onRefresh();
    } catch (err: unknown) {
      setOrphanError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyOrphan(null);
    }
  }

  return (
    <div className="view-stack">
      {/* Orphaned Colab GPU Alert Banner */}
      {orphans.length > 0 && (
        <section className="orphan-banner" role="alert">
          <div className="orphan-banner-head">
            <div className="orphan-banner-title">
              <AlertIcon size={16} />
              <strong>
                Orphaned Colab GPU{orphans.length === 1 ? "" : "s"} Detected ({orphans.length})
              </strong>
            </div>
            <span className="card-sub">
              Running on Google Colab outside active daemon sessions and still consuming Compute
              Units.
            </span>
          </div>

          {orphanError && <div className="banner error">{orphanError}</div>}

          <div className="orphan-list">
            {orphans.map((orphan) => {
              const target = orphanTarget(orphan);
              const busy = busyOrphan === target;
              return (
                <div className="orphan-row" key={target || `${orphan.gpu}-${orphan.status}`}>
                  <div className="orphan-row-meta">
                    {orphan.gpu && <span className="gpu-tag sm">{orphan.gpu}</span>}
                    <code className="mono-ellipsis" title={target}>
                      {orphan.name || orphan.endpoint}
                    </code>
                    {orphan.endpoint && orphan.name && orphan.endpoint !== orphan.name && (
                      <span className="card-sub mono-ellipsis" title={orphan.endpoint}>
                        {orphan.endpoint}
                      </span>
                    )}
                    <span className="badge warn">{orphan.status}</span>
                  </div>
                  <button
                    type="button"
                    className="btn btn-danger btn-xs"
                    disabled={busy || !target}
                    onClick={() => void handleStopOrphan(orphan)}
                  >
                    <StopIcon size={11} />
                    <span>{busy ? "Stopping…" : "Stop GPU"}</span>
                  </button>
                </div>
              );
            })}
          </div>
        </section>
      )}

      {/* Hero Reserve & Cost Guard */}
      <section className="hero-card">
        <div className="hero-main">
          <div className="hero-eyebrow">
            <ShieldIcon size={14} />
            <span>Google Colab Compute Reserve</span>
            {policySaved && <span className="badge ok">Guardrails updated</span>}
          </div>

          {status?.usageError && (
            <output className="banner warn">
              <AlertIcon size={14} style={{ flexShrink: 0 }} />
              <span>Could not refresh Colab usage balance: {status.usageError}</span>
            </output>
          )}

          <div className="hero-balance-row">
            <div className="hero-balance">
              {balanceCu.toFixed(2)}
              <span className="hero-balance-unit">CU</span>
            </div>
            <div className="hero-burn-cluster">
              <span className={`pill-status ${burnRate > 0 ? "burning" : "idle"}`}>
                <span className={`live-dot ${burnRate > 0 ? "burning" : "idle"}`} />
                {burnRate > 0 ? `${burnRate.toFixed(2)} CU/hr burning` : "0.00 CU/hr · Idle"}
              </span>
              {policy && (
                <button type="button" className="btn btn-xs" onClick={openPolicyEditor}>
                  <SlidersIcon size={13} />
                  <span>Cost Guard</span>
                </button>
              )}
            </div>
          </div>

          <div className="gpu-hours-grid">
            {GPU_ESTIMATES.map((g) => {
              const hours = Math.floor(balanceCu / g.rate);
              return (
                <div className="gpu-hour-chip" key={g.tier}>
                  <div className="gpu-hour-top">
                    <span className="gpu-hour-dot" style={{ background: g.color }} />
                    <strong>{g.tier}</strong>
                    <span className="gpu-hour-vram">{g.vram}</span>
                  </div>
                  <div className="gpu-hour-val">~{hours} hrs</div>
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
          <div>
            <h2 className="card-title">Live GPU Rack</h2>
            <p className="card-sub">
              Runtimes boot lazily on demand over private loopback SSH tunnels and shut down
              automatically when idle.
            </p>
          </div>
          <span className={`badge ${activeSessions.length > 0 ? "warn" : "ok"}`}>
            {activeSessions.length} active
          </span>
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
              const { label, pct } = computeRemaining(session, nowMs);
              const busy = busySession === session.name;
              return (
                <div className="rack-card" key={session.name}>
                  <div className="rack-card-top">
                    <div className="rack-card-title">
                      <span className="gpu-tag">{session.gpu}</span>
                      <strong>{session.recipeId}</strong>
                      <span className="badge accent">{session.stage ?? session.status}</span>
                      {session.activeModel && (
                        <span className="badge mono-badge" title={session.activeModel}>
                          {session.activeModel}
                        </span>
                      )}
                    </div>
                    <div className="rack-card-actions">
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
                        onClick={() => void handleStopSessionClick(session.name)}
                      >
                        <StopIcon size={11} />
                        <span>Stop</span>
                      </button>
                    </div>
                  </div>

                  <div className="rack-meta">
                    <span>
                      Tunnel{" "}
                      {session.localPort > 0 ? (
                        <code>127.0.0.1:{session.localPort}</code>
                      ) : (
                        <span className="card-sub">opening…</span>
                      )}
                    </span>
                    <span>
                      Auto-stop: <strong>{label}</strong>
                    </span>
                  </div>

                  {session.idleTimeoutSec > 0 && (
                    <div className="countdown-track">
                      <div className="countdown-fill" style={{ width: `${pct}%` }} />
                    </div>
                  )}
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
            <div className="launch-icon tone-indigo">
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
            <div className="launch-icon tone-cyan">
              <ImageIcon size={18} />
            </div>
            <div className="launch-body">
              <div className="launch-title">Image, Video &amp; Music Studio</div>
              <div className="launch-sub">FLUX.1, MusicGen, Text-to-Video &amp; Qwen-VL on GPU</div>
            </div>
            <ChevronIcon size={16} className="launch-arrow" />
          </button>

          <button
            type="button"
            className="launch-card"
            onClick={() => onNavigate("genai", { genAiTab: "tts" })}
          >
            <div className="launch-icon tone-emerald">
              <AudioWaveIcon size={18} />
            </div>
            <div className="launch-body">
              <div className="launch-title">Voice TTS &amp; Whisper STT</div>
              <div className="launch-sub">Kokoro speech &amp; GPU transcription at 1.24 CU/hr</div>
            </div>
            <ChevronIcon size={16} className="launch-arrow" />
          </button>

          <button
            type="button"
            className="launch-card"
            onClick={() => onNavigate("genai", { genAiTab: "chat" })}
          >
            <div className="launch-icon tone-violet">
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
            <div>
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
                  [...job.metrics].reverse().find((m) => typeof m.loss === "number")?.loss;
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
            <div>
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
                      {/* biome-ignore lint/a11y/useMediaCaption: archived generated audio/music */}
                      <audio controls preload="none" src={item.url} className="output-mini-audio" />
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
                      <video
                        controls
                        loop
                        playsInline
                        muted
                        preload="metadata"
                        src={item.url}
                        className="output-video-thumb"
                      />
                    </div>
                  );
                }

                return (
                  <div className="output-mini-item" key={item.relativePath}>
                    {item.kind === "image" ? (
                      <a
                        href={item.url}
                        target="_blank"
                        rel="noreferrer"
                        className="output-thumb-link"
                      >
                        <img src={item.url} alt={item.filename} className="output-thumb" />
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
