import type { DaemonStatus } from "../api";
import {
  FlameIcon,
  ForgeMark,
  LayersIcon,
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
  activeTab,
  onTabChange,
  theme,
  onToggleTheme,
  onStopAll,
  stoppingAll,
  isDesktopOverlay,
  onOpenCommandPalette,
}: SidebarProps) {
  const activeSessions = (status?.sessions ?? []).filter(
    (s) => s.status !== "stopped" && s.status !== "error",
  );
  const activeJobs = (status?.jobs ?? []).filter(
    (j) => j.state !== "completed" && j.state !== "failed" && j.state !== "cancelled",
  );
  const balanceCu = status?.usage?.balanceCu ?? 0;
  const burnRate = status?.usage?.burnRateCuHr ?? 0;
  const isBurning = burnRate > 0 || activeSessions.length > 0;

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

      <div className="sidebar-brand" data-tauri-drag-region>
        <ForgeMark size={30} />
        <div className="sidebar-brand-text">
          <div className="sidebar-brand-title">Colab Forge</div>
          <div className="sidebar-brand-sub">
            {statusError ? (
              <span className="status-inline danger">Daemon offline</span>
            ) : status ? (
              <span className="status-inline">
                <span className={`live-dot ${isBurning ? "burning" : "idle"}`} />v{status.version} ·
                :{status.port}
              </span>
            ) : (
              "Connecting…"
            )}
          </div>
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
            <span className="cost-dock-rate">{burnRate.toFixed(2)} CU/hr</span>
          </div>

          <div className="cost-dock-balance">
            {statusError ? "—" : balanceCu.toFixed(2)}
            <span className="cost-dock-unit">CU</span>
          </div>

          <div className="cost-dock-sub">
            {activeSessions.length > 0
              ? `${activeSessions.length} active GPU${activeSessions.length === 1 ? "" : "s"} · auto-stops on idle`
              : `≈ ${Math.round(balanceCu / 2.33)} hrs on L4 · zero idle spend`}
          </div>

          <button
            type="button"
            className={`btn btn-sm cost-dock-stop ${activeSessions.length > 0 ? "btn-danger pulse-danger" : "btn-ghost-danger"}`}
            disabled={stoppingAll}
            onClick={() => {
              void onStopAll();
            }}
          >
            <PowerIcon size={14} />
            <span>
              {stoppingAll
                ? "Stopping…"
                : activeSessions.length > 0
                  ? `Stop All GPUs (${activeSessions.length})`
                  : "Stop All GPUs"}
            </span>
          </button>
        </div>

        <div className="sidebar-bottom-row">
          <span className="sidebar-loopback">127.0.0.1 loopback</span>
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
    </aside>
  );
}
