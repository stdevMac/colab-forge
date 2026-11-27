import { useEffect, useState } from "react";
import type { DaemonStatus, SessionRecord } from "../api";
import { ColdStartProgress, isSessionWaking } from "./ColdStartProgress";
import { StopIcon } from "./Icons";

export type StudioTab = "overview" | "training" | "genai" | "recipes" | "connect";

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

const TAB_TITLES: Record<StudioTab, { title: string; subtitle: string }> = {
  overview: {
    title: "Overview",
    subtitle: "Compute reserve, live GPUs, and recent activity",
  },
  training: {
    title: "Training Studio",
    subtitle: "Fine-tune LoRA adapters or run custom GPU scripts with auto-teardown",
  },
  genai: {
    title: "GenAI Studio",
    subtitle: "On-demand Image, Music, Video, Vision, Speech, Transcribe, and Open LLM endpoints",
  },
  recipes: {
    title: "Recipes & GPUs",
    subtitle: "Built-in & custom YAML GPU workloads",
  },
  connect: {
    title: "Connect & Secrets",
    subtitle: "MCP client setup, Local Secrets Vault, OpenAI gateway URLs, and health checks",
  },
};

function formatCountdown(session: SessionRecord, nowMs: number): string {
  if (session.idleTimeoutSec <= 0) {
    return "auto-stop on finish";
  }
  const deadlineMs = session.idleDeadlineAt ? Date.parse(session.idleDeadlineAt) : Number.NaN;
  const lastMs = Date.parse(session.lastActivityAt);
  const targetMs = !Number.isNaN(deadlineMs)
    ? deadlineMs
    : !Number.isNaN(lastMs)
      ? lastMs + session.idleTimeoutSec * 1000
      : Number.NaN;
  if (Number.isNaN(targetMs)) return `${session.idleTimeoutSec}s`;
  const remaining = Math.max(0, Math.round((targetMs - nowMs) / 1000));
  const mins = Math.floor(remaining / 60);
  const secs = remaining % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

export function TopBar({
  status,
  statusError,
  activeTab,
  onExtendSession,
  onStopSession,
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
  const heading = TAB_TITLES[activeTab];

  return (
    <header className="workspace-header">
      <div className="workspace-header-bar" data-tauri-drag-region>
        <div className="workspace-heading" data-tauri-drag-region>
          <h1 className="workspace-title">{heading.title}</h1>
          <span className="workspace-sub">{heading.subtitle}</span>
        </div>

        <div className="workspace-header-right">
          {statusError ? (
            <span className="badge danger">Daemon offline</span>
          ) : activeSessions.length === 0 ? (
            <span className="header-idle-chip">
              <span className="live-dot idle" />
              <span>Idle · 0.00 CU/hr</span>
            </span>
          ) : (
            <div className="header-gpu-pills">
              {activeSessions.map((session) => {
                const busy = busySession === session.name;
                return (
                  <div className="gpu-pill" key={session.name}>
                    <span className="live-dot burning" />
                    <span className="gpu-badge">{session.gpu}</span>
                    <span className="gpu-pill-recipe">{session.recipeId}</span>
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
                      <StopIcon size={10} />
                      <span>Stop</span>
                    </button>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>

      {wakingSessions.length > 0 && (
        <div className="workspace-waking-strip">
          {wakingSessions.map((session) => (
            <ColdStartProgress
              key={`wake-${session.name}`}
              recipeId={session.recipeId}
              session={session}
              compact
            />
          ))}
        </div>
      )}
    </header>
  );
}
