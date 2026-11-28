import { useEffect, useRef, useState } from "react";
import type { DaemonStatus } from "../api";
import {
  FlameIcon,
  ForgeMark,
  LayersIcon,
  LockIcon,
  MoonIcon,
  OverviewIcon,
  PlugIcon,
  PowerIcon,
  SearchIcon,
  SparklesIcon,
  SunIcon,
} from "./Icons";
import type { StudioTab } from "./TopBar";

interface SidebarProps {
  status: DaemonStatus | null;
  statusError: string | null;
  authConfigured?: boolean;
  canLockStudio?: boolean;
  onLockStudio?: () => void;
  activeTab: StudioTab;
  onTabChange: (tab: StudioTab) => void;
  theme: "light" | "dark";
  onToggleTheme: () => void;
  onStopAll: () => Promise<void>;
  stoppingAll: boolean;
  isDesktopOverlay: boolean;
  onOpenCommandPalette?: () => void;
}

export function Sidebar({
  status,
  statusError,
  authConfigured = true,
  canLockStudio = false,
  onLockStudio,
  activeTab,
  onTabChange,
  theme,
  onToggleTheme,
  onStopAll,
  stoppingAll,
  isDesktopOverlay,
  onOpenCommandPalette,
}: SidebarProps) {
  const [confirmStopAll, setConfirmStopAll] = useState(false);
  const confirmTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (confirmTimerRef.current !== null) window.clearTimeout(confirmTimerRef.current);
    };
  }, []);

  const activeSessions = (status?.sessions ?? []).filter(
    (s) => s.status !== "stopped" && s.status !== "error",
  );
  const activeJobs = (status?.jobs ?? []).filter(
    (j) => j.state !== "completed" && j.state !== "failed" && j.state !== "cancelled",
  );
  const hasUsage = Boolean(status?.usage) && !status?.usageError && authConfigured;
  const balanceCu = status?.usage?.balanceCu ?? 0;
  const burnRate = status?.usage?.burnRateCuHr ?? 0;
  const isBurning = burnRate > 0 || activeSessions.length > 0;

  useEffect(() => {
    if (activeSessions.length === 0 && confirmStopAll) {
      setConfirmStopAll(false);
      if (confirmTimerRef.current !== null) {
        window.clearTimeout(confirmTimerRef.current);
        confirmTimerRef.current = null;
      }
    }
  }, [activeSessions.length, confirmStopAll]);

  function handleStopAllClick() {
    if (activeSessions.length > 0 && !confirmStopAll) {
      setConfirmStopAll(true);
      if (confirmTimerRef.current !== null) window.clearTimeout(confirmTimerRef.current);
      confirmTimerRef.current = window.setTimeout(() => {
        confirmTimerRef.current = null;
        setConfirmStopAll(false);
      }, 3000);
      return;
    }
    if (confirmTimerRef.current !== null) {
      window.clearTimeout(confirmTimerRef.current);
      confirmTimerRef.current = null;
    }
    setConfirmStopAll(false);
    void onStopAll();
  }

  const navItems: Array<{
    id: StudioTab;
    label: string;
    shortcut: string;
    icon: React.ReactNode;
    badge?: number | string;
    badgeTone?: "accent" | "warn";
  }> = [
    {
      id: "overview",
      label: "Overview",
      shortcut: "⌘1",
      icon: <OverviewIcon size={16} />,
    },
    {
      id: "training",
      label: "Training",
      shortcut: "⌘2",
      icon: <FlameIcon size={16} />,
      badge: activeJobs.length > 0 ? activeJobs.length : undefined,
      badgeTone: "warn",
    },
    {
      id: "genai",
      label: "GenAI Studio",
      shortcut: "⌘3",
      icon: <SparklesIcon size={16} />,
    },
    {
      id: "recipes",
      label: "Recipes & GPUs",
      shortcut: "⌘4",
      icon: <LayersIcon size={16} />,
      badge: activeSessions.length > 0 ? activeSessions.length : undefined,
      badgeTone: "accent",
    },
    {
      id: "connect",
      label: "Connect & Secrets",
      shortcut: "⌘5",
      icon: <PlugIcon size={16} />,
    },
  ];

  return (
    <aside className={`sidebar ${isDesktopOverlay ? "desktop-overlay" : ""}`}>
      {isDesktopOverlay && <div className="traffic-light-spacer" data-tauri-drag-region />}

      <div className="sidebar-top-bar">
        <div className="sidebar-brand" data-tauri-drag-region>
          <ForgeMark size={30} />
          <div className="sidebar-brand-text">
            <div className="sidebar-brand-title">Colab Forge</div>
            <div className="sidebar-brand-sub">
              {statusError ? (
                <span className="status-inline danger">Daemon offline</span>
              ) : status ? (
                <span className="status-inline">
                  <span className={`live-dot ${isBurning ? "burning" : "idle"}`} />v{status.version}
                  {" · "}:{status.port}
                </span>
              ) : (
                "Connecting…"
              )}
            </div>
          </div>
        </div>

        {/* Compact mobile/tablet utility cluster (hidden on desktop) */}
        <div className="sidebar-compact-utils">
          <span className="compact-cu-pill">
            {statusError || !hasUsage ? "—" : `${balanceCu.toFixed(1)} CU`}
          </span>
          {onOpenCommandPalette && (
            <button
              type="button"
              className="icon-btn"
              onClick={onOpenCommandPalette}
              aria-label="Open Command Palette"
              title="Quick Jump (⌘K)"
            >
              <SearchIcon size={14} />
            </button>
          )}
          <button
            type="button"
            className="icon-btn"
            onClick={onToggleTheme}
            title={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
            aria-label={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
          >
            {theme === "dark" ? <SunIcon size={15} /> : <MoonIcon size={15} />}
          </button>
        </div>
      </div>

      {onOpenCommandPalette && (
        <button
          type="button"
          className="sidebar-search-btn"
          onClick={onOpenCommandPalette}
          aria-label="Open Command Palette"
        >
          <SearchIcon size={14} />
          <span className="sidebar-search-label">Quick Jump…</span>
          <kbd className="kbd">⌘K</kbd>
        </button>
      )}

      <nav className="sidebar-nav" aria-label="Primary navigation">
        <div className="sidebar-section-label">Workspace</div>
        {navItems.map((item) => {
          const active = activeTab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              className={`sidebar-nav-item ${active ? "active" : ""}`}
              aria-current={active ? "page" : undefined}
              onClick={() => onTabChange(item.id)}
            >
              <span className="sidebar-nav-icon">{item.icon}</span>
              <span className="sidebar-nav-label">{item.label}</span>
              {item.badge !== undefined ? (
                <span className={`nav-count ${item.badgeTone ?? "accent"}`}>{item.badge}</span>
              ) : (
                <span className="nav-shortcut">{item.shortcut}</span>
              )}
            </button>
          );
        })}
      </nav>

      <div className="sidebar-footer">
        <div className={`cost-dock ${isBurning ? "burning" : ""}`}>
          <div className="cost-dock-head">
            <span className="cost-dock-label">
              <span className={`live-dot ${isBurning ? "burning" : "idle"}`} />
              {isBurning ? "GPU Active" : "Compute Credits"}
            </span>
            <span className="cost-dock-rate">
              {hasUsage ? `${burnRate.toFixed(2)} CU/hr` : "—"}
            </span>
          </div>

          <div className="cost-dock-balance">
            {statusError || !hasUsage ? "—" : balanceCu.toFixed(2)}
            {hasUsage && !statusError && <span className="cost-dock-unit">CU</span>}
          </div>

          <div className="cost-dock-sub">
            {activeSessions.length > 0
              ? `${activeSessions.length} active GPU${activeSessions.length === 1 ? "" : "s"} · auto-stops on idle`
              : hasUsage
                ? `≈ ${Math.round(balanceCu / 2.33)} hrs on L4 · zero idle spend`
                : "Connect Colab to view balance"}
          </div>

          <button
            type="button"
            className={`btn btn-sm cost-dock-stop ${
              confirmStopAll
                ? "btn-danger"
                : activeSessions.length > 0
                  ? "btn-danger pulse-danger"
                  : "btn-ghost-danger"
            }`}
            disabled={stoppingAll}
            onClick={handleStopAllClick}
          >
            <PowerIcon size={14} />
            <span>
              {stoppingAll
                ? "Stopping…"
                : confirmStopAll
                  ? `Confirm Stop All? (${activeSessions.length})`
                  : activeSessions.length > 0
                    ? `Stop All GPUs (${activeSessions.length})`
                    : "Stop All GPUs"}
            </span>
          </button>
        </div>

        <div className="sidebar-bottom-row">
          <span className="sidebar-loopback">127.0.0.1 loopback</span>
          <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
            {canLockStudio && onLockStudio && (
              <button
                type="button"
                className="btn btn-xs btn-ghost"
                onClick={onLockStudio}
                title="Lock Studio and clear browser auth session"
                aria-label="Lock Studio"
              >
                <LockIcon size={12} />
                <span>Lock Studio</span>
              </button>
            )}
            <button
              type="button"
              className="icon-btn"
              onClick={onToggleTheme}
              title={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
              aria-label={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
            >
              {theme === "dark" ? <SunIcon size={15} /> : <MoonIcon size={15} />}
            </button>
          </div>
        </div>
      </div>
    </aside>
  );
}
