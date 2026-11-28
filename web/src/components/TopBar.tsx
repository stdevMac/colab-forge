import { useEffect, useRef, useState } from "react";
import type { DaemonStatus, SessionRecord } from "../api";
import { ColdStartProgress, isSessionWaking } from "./ColdStartProgress";
import { ChevronDownIcon, StopIcon, TerminalIcon } from "./Icons";
import { SessionCountdown } from "./SessionCountdown";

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
  onOpenSessionLogs?: (session: SessionRecord) => void;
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
    subtitle: "On-demand Image, Music, Video, Vision, Speech, STT, Embeddings, and LLM endpoints",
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

const GPU_RATE_MAP: Record<string, number> = {
  T4: 1.24,
  L4: 2.33,
  A100: 8.16,
  G4: 10.05,
  H100: 15.0,
  CPU: 0.1,
};

function estimateTotalBurnRate(
  status: DaemonStatus | null,
  activeSessions: SessionRecord[],
): number {
  if (status?.usage && status.usage.burnRateCuHr > 0) {
    return status.usage.burnRateCuHr;
  }
  return activeSessions.reduce((acc, s) => acc + (GPU_RATE_MAP[s.gpu] ?? 0), 0);
}

export function TopBar({
  status,
  statusError,
  activeTab,
  onExtendSession,
  onStopSession,
  onOpenSessionLogs,
}: TopBarProps) {
  const [busySession, setBusySession] = useState<string | null>(null);
  const [popoverOpen, setPopoverOpen] = useState(false);
  const popoverWrapRef = useRef<HTMLDivElement | null>(null);

  const activeSessions = (status?.sessions ?? []).filter(
    (s) => s.status !== "stopped" && s.status !== "error",
  );
  const wakingSessions = activeSessions.filter((s) => isSessionWaking(s));
  const heading = TAB_TITLES[activeTab];

  // Auto-close popover if session count drops to <= 1
  useEffect(() => {
    if (activeSessions.length <= 1 && popoverOpen) {
      setPopoverOpen(false);
    }
  }, [activeSessions.length, popoverOpen]);

  // Close popover on Escape or outside pointer click
  useEffect(() => {
    if (!popoverOpen) return;
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") {
        setPopoverOpen(false);
      }
    }
    function onPointerDown(e: MouseEvent) {
      if (popoverWrapRef.current && !popoverWrapRef.current.contains(e.target as Node)) {
        setPopoverOpen(false);
      }
    }
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("mousedown", onPointerDown);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("mousedown", onPointerDown);
    };
  }, [popoverOpen]);

  async function handleExtend(name: string) {
    setBusySession(name);
    try {
      await onExtendSession(name);
    } finally {
      setBusySession(null);
    }
  }

  async function handleStop(name: string) {
    setBusySession(name);
    try {
      await onStopSession(name);
    } finally {
      setBusySession(null);
    }
  }

  const singleSession = activeSessions.length === 1 ? activeSessions[0]! : null;
  const totalBurnRate = estimateTotalBurnRate(status, activeSessions);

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
          ) : singleSession ? (
            <div className="gpu-pill" key={singleSession.name}>
              <span className="live-dot burning" />
              <span className="gpu-badge">{singleSession.gpu}</span>
              <span className="gpu-pill-recipe">{singleSession.recipeId}</span>
              <SessionCountdown session={singleSession} />
              {onOpenSessionLogs && (
                <button
                  type="button"
                  className="pill-btn"
                  title={`View worker logs for ${singleSession.name}`}
                  onClick={() => onOpenSessionLogs(singleSession)}
                >
                  <TerminalIcon size={10} />
                  <span>Logs</span>
                </button>
              )}
              {singleSession.idleTimeoutSec > 0 && (
                <button
                  type="button"
                  className="pill-btn"
                  disabled={busySession === singleSession.name}
                  onClick={() => void handleExtend(singleSession.name)}
                >
                  +10m
                </button>
              )}
              <button
                type="button"
                className="pill-btn danger"
                disabled={busySession === singleSession.name}
                title={`Stop ${singleSession.name}`}
                onClick={() => void handleStop(singleSession.name)}
              >
                <StopIcon size={10} />
                <span>Stop</span>
              </button>
            </div>
          ) : (
            <div className="gpu-popover-wrap" ref={popoverWrapRef}>
              <button
                type="button"
                className={`gpu-summary-pill ${popoverOpen ? "open" : ""}`}
                aria-expanded={popoverOpen}
                aria-haspopup="dialog"
                onClick={() => setPopoverOpen((prev) => !prev)}
              >
                <span className="live-dot burning" />
                <strong>{activeSessions.length} GPUs</strong>
                <span className="gpu-summary-sep" aria-hidden="true">
                  ·
                </span>
                <span className="gpu-summary-rate">{totalBurnRate.toFixed(2)} CU/hr</span>
                <ChevronDownIcon size={13} className="gpu-summary-chevron" />
              </button>

              {popoverOpen && (
                <dialog open className="gpu-popover" aria-label="Active GPU sessions">
                  <div className="gpu-popover-head">
                    <strong>Active GPU Sessions ({activeSessions.length})</strong>
                    <span className="mono-dim">{totalBurnRate.toFixed(2)} CU/hr</span>
                  </div>
                  <div className="gpu-popover-list">
                    {activeSessions.map((session) => {
                      const busy = busySession === session.name;
                      return (
                        <div className="gpu-popover-row" key={session.name}>
                          <div className="gpu-popover-meta">
                            <span className="gpu-tag sm">{session.gpu}</span>
                            <span className="gpu-pill-recipe">{session.recipeId}</span>
                            <SessionCountdown session={session} />
                          </div>
                          <div className="gpu-popover-actions">
                            {onOpenSessionLogs && (
                              <button
                                type="button"
                                className="pill-btn"
                                title={`View worker logs for ${session.name}`}
                                onClick={() => {
                                  setPopoverOpen(false);
                                  onOpenSessionLogs(session);
                                }}
                              >
                                <TerminalIcon size={10} />
                                <span>Logs</span>
                              </button>
                            )}
                            {session.idleTimeoutSec > 0 && (
                              <button
                                type="button"
                                className="pill-btn"
                                disabled={busy}
                                onClick={() => void handleExtend(session.name)}
                              >
                                +10m
                              </button>
                            )}
                            <button
                              type="button"
                              className="pill-btn danger"
                              disabled={busy}
                              title={`Stop ${session.name}`}
                              onClick={() => void handleStop(session.name)}
                            >
                              <StopIcon size={10} />
                              <span>Stop</span>
                            </button>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </dialog>
              )}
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
