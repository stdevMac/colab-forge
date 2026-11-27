import { useEffect, useState } from "react";
import type { DaemonStatus, SessionRecord } from "../api";
import { ColdStartProgress, isSessionWaking } from "./ColdStartProgress";

export type StudioTab = "training" | "genai" | "connect";

interface TopBarProps {
  status: DaemonStatus | null;
  statusError: string | null;
  activeTab: StudioTab;
  onTabChange: (tab: StudioTab) => void;
  theme: "light" | "dark";
  onToggleTheme: () => void;
  onExtendSession: (name: string) => Promise<void>;
  onStopSession: (name: string) => Promise<void>;
  onStopAll: () => Promise<void>;
  stoppingAll: boolean;
}

function formatCountdown(session: SessionRecord, nowMs: number): string {
  if (session.idleTimeoutSec <= 0) {
    return "auto-stop on finish";
  }
  const lastMs = Date.parse(session.lastActivityAt);
  if (Number.isNaN(lastMs)) return `${session.idleTimeoutSec}s`;
  const remaining = Math.max(
    0,
    Math.round((lastMs + session.idleTimeoutSec * 1000 - nowMs) / 1000),
  );
  const mins = Math.floor(remaining / 60);
  const secs = remaining % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

export function TopBar({
  status,
  statusError,
  activeTab,
  onTabChange,
  theme,
  onToggleTheme,
  onExtendSession,
  onStopSession,
  onStopAll,
  stoppingAll,
}: TopBarProps) {
  const [nowMs, setNowMs] = useState(() => Date.now());
  const [busySession, setBusySession] = useState<string | null>(null);

  useEffect(() => {
    const id = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, []);

  const activeSessions = (status?.sessions ?? []).filter(
    (s) => s.status !== "stopped" && s.status !== "error",
  );
  const wakingSessions = activeSessions.filter((s) => isSessionWaking(s));
  const balanceCu = status?.usage?.balanceCu ?? 0;
  const burnRate = status?.usage?.burnRateCuHr ?? 0;

  return (
    <header className="topbar">
      <div className="topbar-inner">
        <div className="topbar-row">
          <div className="brand">
            <span className="brand-mark">CF</span>
            <div>
              <div className="brand-title">colab-forge</div>
              <div className="brand-sub">
                {status
                  ? `v${status.version} · loopback :${status.port}`
                  : "Connecting to daemon..."}
              </div>
            </div>
          </div>

          <div className="cost-metrics" aria-label="Cost Guard metrics">
            {statusError ? (
              <span className="badge danger">Daemon offline</span>
            ) : (
              <>
                <span className="metric-pill ok" title="Google Colab Compute Unit balance">
                  <span>Balance</span>
                  <strong>{balanceCu.toFixed(2)} CU</strong>
                </span>
                <span
                  className={`metric-pill ${burnRate > 0 ? "burning" : ""}`}
                  title="Current live burn rate"
                >
                  <span>Burn</span>
                  <strong>{burnRate.toFixed(2)} CU/hr</strong>
                </span>
                <span className="metric-pill" title="Active Colab GPU assignments">
                  <span>GPUs</span>
                  <strong>{activeSessions.length}</strong>
                </span>
              </>
            )}
          </div>

          <div className="topbar-actions">
            <button
              type="button"
              className="btn btn-sm"
              onClick={onToggleTheme}
              title="Toggle dark or light theme"
            >
              {theme === "dark" ? "Light mode" : "Dark mode"}
            </button>
            <button
              type="button"
              className="btn btn-danger btn-sm"
              disabled={stoppingAll}
              onClick={() => {
                void onStopAll();
              }}
            >
              {stoppingAll ? "Stopping..." : "Stop All GPUs"}
            </button>
          </div>
        </div>

        <div className="gpu-strip">
          <span className="gpu-strip-label">Active GPUs</span>
          {activeSessions.length === 0 ? (
            <span className="card-sub">
              Idle (0.00 CU/hr) — GPUs boot on demand and auto-stop cleanly.
            </span>
          ) : (
            activeSessions.map((session) => {
              const busy = busySession === session.name;
              return (
                <div className="gpu-pill" key={session.name}>
                  <span className="gpu-badge">{session.gpu}</span>
                  <span>{session.recipeId}</span>
                  <span className="badge">{session.stage ?? session.status}</span>
                  <span className="gpu-countdown" title="Auto-stop countdown">
                    {formatCountdown(session, nowMs)}
                  </span>
                  {session.idleTimeoutSec > 0 && (
                    <button
                      type="button"
                      className="pill-btn"
                      disabled={busy}
                      onClick={async () => {
                        setBusySession(session.name);
                        try {
                          await onExtendSession(session.name);
                        } finally {
                          setBusySession(null);
                        }
                      }}
                    >
                      +10m
                    </button>
                  )}
                  <button
                    type="button"
                    className="pill-btn danger"
                    disabled={busy}
                    title={`Stop ${session.name}`}
                    onClick={async () => {
                      setBusySession(session.name);
                      try {
                        await onStopSession(session.name);
                      } finally {
                        setBusySession(null);
                      }
                    }}
                  >
                    Stop
                  </button>
                </div>
              );
            })
          )}
        </div>

        {wakingSessions.map((session) => (
          <ColdStartProgress
            key={`wake-${session.name}`}
            recipeId={session.recipeId}
            session={session}
            compact
          />
        ))}
      </div>

      <nav className="nav-bar" aria-label="Studio navigation">
        <button
          type="button"
          className={`nav-tab ${activeTab === "training" ? "active" : ""}`}
          onClick={() => onTabChange("training")}
        >
          Training Studio
        </button>
        <button
          type="button"
          className={`nav-tab ${activeTab === "genai" ? "active" : ""}`}
          onClick={() => onTabChange("genai")}
        >
          GenAI Studio
        </button>
        <button
          type="button"
          className={`nav-tab ${activeTab === "connect" ? "active" : ""}`}
          onClick={() => onTabChange("connect")}
        >
          Connect &amp; Setup
        </button>
      </nav>
    </header>
  );
}
