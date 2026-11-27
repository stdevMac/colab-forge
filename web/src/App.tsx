import { useCallback, useEffect, useState } from "react";
import { type DaemonStatus, extendSession, fetchStatus, stopAllSessions, stopSession } from "./api";
import { ConnectSetup } from "./components/ConnectSetup";
import { GenAiStudio, type GenAiSubTab } from "./components/GenAiStudio";
import { OnboardingBanner } from "./components/OnboardingBanner";
import { OverviewView } from "./components/OverviewView";
import { RecipesView } from "./components/RecipesView";
import { Sidebar } from "./components/Sidebar";
import { type StudioTab, TopBar } from "./components/TopBar";
import { TrainingStudio } from "./components/TrainingStudio";

declare global {
  interface Window {
    __COLAB_FORGE_DESKTOP__?: {
      platform?: string;
      overlayTitlebar?: boolean;
    };
  }
}

function initialTheme(): "light" | "dark" {
  if (typeof window === "undefined") return "dark";
  const saved = window.localStorage.getItem("colab-forge-theme");
  if (saved === "light" || saved === "dark") return saved;
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function detectDesktopOverlay(): boolean {
  if (typeof window === "undefined") return false;
  return Boolean(window.__COLAB_FORGE_DESKTOP__?.overlayTitlebar);
}

const TAB_SHORTCUTS: readonly StudioTab[] = ["overview", "training", "genai", "recipes", "connect"];

export function App() {
  const [theme, setTheme] = useState<"light" | "dark">(initialTheme);
  const [activeTab, setActiveTab] = useState<StudioTab>("overview");
  const [genAiSubTab, setGenAiSubTab] = useState<GenAiSubTab>("image");
  const [focusedJobId, setFocusedJobId] = useState<string | null>(null);
  const [status, setStatus] = useState<DaemonStatus | null>(null);
  const [statusError, setStatusError] = useState<string | null>(null);
  const [stoppingAll, setStoppingAll] = useState(false);
  const isDesktopOverlay = detectDesktopOverlay();

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    window.localStorage.setItem("colab-forge-theme", theme);
  }, [theme]);

  // Keyboard shortcuts: Cmd/Ctrl + 1..5 switch workspace views
  useEffect(() => {
    function onKeyDown(e: KeyboardEvent) {
      if (!(e.metaKey || e.ctrlKey) || e.shiftKey || e.altKey) return;
      const idx = Number.parseInt(e.key, 10) - 1;
      if (idx >= 0 && idx < TAB_SHORTCUTS.length) {
        e.preventDefault();
        setActiveTab(TAB_SHORTCUTS[idx]!);
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const refreshStatus = useCallback(async () => {
    try {
      const next = await fetchStatus();
      setStatus(next);
      setStatusError(null);
    } catch (err: unknown) {
      setStatusError(err instanceof Error ? err.message : String(err));
    }
  }, []);

  useEffect(() => {
    void refreshStatus();
    const id = window.setInterval(() => {
      void refreshStatus();
    }, 5000);
    return () => window.clearInterval(id);
  }, [refreshStatus]);

  function handleNavigate(tab: StudioTab, opts?: { genAiTab?: GenAiSubTab; jobId?: string }) {
    if (opts?.genAiTab) setGenAiSubTab(opts.genAiTab);
    if (opts?.jobId) setFocusedJobId(opts.jobId);
    setActiveTab(tab);
  }

  async function handleExtendSession(name: string) {
    await extendSession(name, 600);
    await refreshStatus();
  }

  async function handleStopSession(name: string) {
    await stopSession(name);
    await refreshStatus();
  }

  async function handleStopAll() {
    setStoppingAll(true);
    try {
      await stopAllSessions();
      await refreshStatus();
    } finally {
      setStoppingAll(false);
    }
  }

  return (
    <div className={`app-shell ${isDesktopOverlay ? "desktop-app" : ""}`}>
      <Sidebar
        status={status}
        statusError={statusError}
        activeTab={activeTab}
        onTabChange={setActiveTab}
        theme={theme}
        onToggleTheme={() => setTheme((prev) => (prev === "dark" ? "light" : "dark"))}
        onStopAll={handleStopAll}
        stoppingAll={stoppingAll}
        isDesktopOverlay={isDesktopOverlay}
      />

      <div className="workspace-column">
        <TopBar
          status={status}
          statusError={statusError}
          activeTab={activeTab}
          onTabChange={setActiveTab}
          theme={theme}
          onToggleTheme={() => setTheme((prev) => (prev === "dark" ? "light" : "dark"))}
          onExtendSession={handleExtendSession}
          onStopSession={handleStopSession}
          onStopAll={handleStopAll}
          stoppingAll={stoppingAll}
        />

        <main className="main-content">
          {statusError && (
            <div className="banner error">
              Could not reach colab-forge daemon ({statusError}). Start it with{" "}
              <code>colab-forge start</code>.
            </div>
          )}

          {!statusError && <OnboardingBanner onReady={refreshStatus} />}

          {activeTab === "overview" && (
            <OverviewView
              status={status}
              onNavigate={handleNavigate}
              onExtendSession={handleExtendSession}
              onStopSession={handleStopSession}
              onRefresh={refreshStatus}
            />
          )}
          {activeTab === "training" && (
            <TrainingStudio
              jobs={status?.jobs ?? []}
              onRefresh={refreshStatus}
              initialJobId={focusedJobId}
            />
          )}
          {activeTab === "genai" && (
            <GenAiStudio
              sessions={status?.sessions ?? []}
              onRefresh={refreshStatus}
              activeSubTab={genAiSubTab}
              onSubTabChange={setGenAiSubTab}
            />
          )}
          {activeTab === "recipes" && (
            <RecipesView
              sessions={status?.sessions ?? []}
              onRefresh={refreshStatus}
              onNavigate={handleNavigate}
            />
          )}
          {activeTab === "connect" && <ConnectSetup />}
        </main>
      </div>
    </div>
  );
}
