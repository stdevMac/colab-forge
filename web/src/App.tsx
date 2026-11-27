import { useCallback, useEffect, useState } from "react";
import { type DaemonStatus, extendSession, fetchStatus, stopAllSessions, stopSession } from "./api";
import { ConnectSetup } from "./components/ConnectSetup";
import { GenAiStudio } from "./components/GenAiStudio";
import { OnboardingBanner } from "./components/OnboardingBanner";
import { type StudioTab, TopBar } from "./components/TopBar";
import { TrainingStudio } from "./components/TrainingStudio";

function initialTheme(): "light" | "dark" {
  if (typeof window === "undefined") return "light";
  const saved = window.localStorage.getItem("colab-forge-theme");
  if (saved === "light" || saved === "dark") return saved;
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

export function App() {
  const [theme, setTheme] = useState<"light" | "dark">(initialTheme);
  const [activeTab, setActiveTab] = useState<StudioTab>("training");
  const [status, setStatus] = useState<DaemonStatus | null>(null);
  const [statusError, setStatusError] = useState<string | null>(null);
  const [stoppingAll, setStoppingAll] = useState(false);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    window.localStorage.setItem("colab-forge-theme", theme);
  }, [theme]);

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
    <div className="app-shell">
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

        {activeTab === "training" && (
          <TrainingStudio jobs={status?.jobs ?? []} onRefresh={refreshStatus} />
        )}
        {activeTab === "genai" && (
          <GenAiStudio sessions={status?.sessions ?? []} onRefresh={refreshStatus} />
        )}
        {activeTab === "connect" && <ConnectSetup />}
      </main>
    </div>
  );
}
