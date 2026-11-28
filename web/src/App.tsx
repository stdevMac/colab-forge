import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  type ActiveLoraAdapter,
  type AuthGateStatus,
  type DaemonStatus,
  type SessionRecord,
  extendSession,
  fetchAuthStatus,
  fetchStatus,
  logoutAuthSession,
  stopAllSessions,
  stopSession,
  subscribeUnauthorized,
} from "./api";
import { AuthGate } from "./components/AuthGate";
import { CommandPalette, type CommandPaletteAction } from "./components/CommandPalette";
import {
  AudioWaveIcon,
  EmbedIcon,
  EyeIcon,
  FlameIcon,
  ImageIcon,
  LayersIcon,
  MessageIcon,
  MicIcon,
  MoonIcon,
  MusicIcon,
  OverviewIcon,
  PlugIcon,
  PowerIcon,
  RefreshIcon,
  SparklesIcon,
  SunIcon,
  VideoIcon,
} from "./components/Icons";
import { OnboardingBanner } from "./components/OnboardingBanner";
import { OverviewView } from "./components/OverviewView";
import { Sidebar } from "./components/Sidebar";
import { ToastProvider, useToast } from "./components/Toast";
import { type StudioTab, TopBar } from "./components/TopBar";
import { WorkerLogDrawer } from "./components/WorkerLogDrawer";
import type { GenAiSubTab } from "./components/genai/ModelCatalog";

// Code-split non-Overview tabs to keep initial Overview bundle lean
const TrainingStudio = lazy(() =>
  import("./components/TrainingStudio").then((m) => ({ default: m.TrainingStudio })),
);
const GenAiStudio = lazy(() =>
  import("./components/GenAiStudio").then((m) => ({ default: m.GenAiStudio })),
);
const RecipesView = lazy(() =>
  import("./components/RecipesView").then((m) => ({ default: m.RecipesView })),
);
const ConnectSetup = lazy(() =>
  import("./components/ConnectSetup").then((m) => ({ default: m.ConnectSetup })),
);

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

function ViewSkeleton() {
  return (
    <div className="view-stack" aria-busy="true" aria-label="Loading view">
      <div className="card skeleton-card">
        <div className="skeleton-line w-40" />
        <div className="skeleton-line w-80" />
        <div className="skeleton-line w-60" />
      </div>
    </div>
  );
}

function AppShell() {
  const { pushToast } = useToast();
  const [theme, setTheme] = useState<"light" | "dark">(initialTheme);
  const [authChecked, setAuthChecked] = useState(false);
  const [authGate, setAuthGate] = useState<AuthGateStatus>({
    authRequired: false,
    authenticated: true,
  });
  const [activeTab, setActiveTab] = useState<StudioTab>("overview");
  const [genAiSubTab, setGenAiSubTab] = useState<GenAiSubTab>("image");
  const [focusedJobId, setFocusedJobId] = useState<string | null>(null);
  const [activeLora, setActiveLora] = useState<ActiveLoraAdapter | null>(null);
  const [logDrawerSession, setLogDrawerSession] = useState<SessionRecord | null>(null);
  const [status, setStatus] = useState<DaemonStatus | null>(null);
  const [statusError, setStatusError] = useState<string | null>(null);
  const [authConfigured, setAuthConfigured] = useState(true);
  const [stoppingAll, setStoppingAll] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [doctorRefreshTick, setDoctorRefreshTick] = useState(0);
  const isDesktopOverlay = detectDesktopOverlay();

  const inFlightRefreshRef = useRef<Promise<void> | null>(null);
  const isLocked = authGate.authRequired && !authGate.authenticated;

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    window.localStorage.setItem("colab-forge-theme", theme);
  }, [theme]);

  // Check daemon browser auth status on boot & react immediately to any 401
  const checkAuthGate = useCallback(async () => {
    try {
      const next = await fetchAuthStatus();
      setAuthGate(next);
    } catch {
      // Daemon offline — allow normal offline error banner to surface
      setAuthGate({ authRequired: false, authenticated: true });
    } finally {
      setAuthChecked(true);
    }
  }, []);

  useEffect(() => {
    void checkAuthGate();
  }, [checkAuthGate]);

  useEffect(() => {
    return subscribeUnauthorized(() => {
      setAuthGate({ authRequired: true, authenticated: false });
      setPaletteOpen(false);
      setLogDrawerSession(null);
    });
  }, []);

  // Keyboard shortcuts: Cmd/Ctrl + K opens Command Palette; Cmd/Ctrl + 1..5 switch workspace views
  useEffect(() => {
    if (isLocked) return;
    function onKeyDown(e: KeyboardEvent) {
      if (!(e.metaKey || e.ctrlKey) || e.shiftKey || e.altKey) return;
      if (e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((prev) => !prev);
        return;
      }
      const idx = Number.parseInt(e.key, 10) - 1;
      if (idx >= 0 && idx < TAB_SHORTCUTS.length) {
        e.preventDefault();
        setPaletteOpen(false);
        setActiveTab(TAB_SHORTCUTS[idx]!);
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [isLocked]);

  // Overlap-guarded status refresh
  const refreshStatus = useCallback(async () => {
    if (inFlightRefreshRef.current) {
      return inFlightRefreshRef.current;
    }
    const run = (async () => {
      try {
        const next = await fetchStatus();
        setStatus(next);
        setStatusError(null);
      } catch (err: unknown) {
        setStatusError(err instanceof Error ? err.message : String(err));
      } finally {
        inFlightRefreshRef.current = null;
      }
    })();
    inFlightRefreshRef.current = run;
    return run;
  }, []);

  // Visibility-aware 5s polling + instant refresh on tab focus (only when unlocked)
  useEffect(() => {
    if (!authChecked || isLocked) return;
    void refreshStatus();
    const id = window.setInterval(() => {
      if (!document.hidden) {
        void refreshStatus();
      }
    }, 5000);
    function onVisibilityChange() {
      if (!document.hidden) {
        void refreshStatus();
      }
    }
    document.addEventListener("visibilitychange", onVisibilityChange);
    return () => {
      window.clearInterval(id);
      document.removeEventListener("visibilitychange", onVisibilityChange);
    };
  }, [authChecked, isLocked, refreshStatus]);

  // Subscribe to live /api/events SSE stream (gracefully falls back to polling if unavailable)
  useEffect(() => {
    if (!authChecked || isLocked || typeof EventSource === "undefined") return;
    let closed = false;
    let debounceTimer: number | null = null;
    const es = new EventSource("/api/events");

    const scheduleRefresh = () => {
      if (closed || debounceTimer !== null) return;
      debounceTimer = window.setTimeout(() => {
        debounceTimer = null;
        if (!closed && !document.hidden) {
          void refreshStatus();
        }
      }, 250);
    };

    es.onmessage = scheduleRefresh;
    es.onerror = () => {
      closed = true;
      es.close();
    };

    return () => {
      closed = true;
      if (debounceTimer !== null) window.clearTimeout(debounceTimer);
      es.close();
    };
  }, [authChecked, isLocked, refreshStatus]);

  // Keep WorkerLogDrawer synced with latest session metadata while open
  const syncedLogSession = useMemo(() => {
    if (!logDrawerSession) return null;
    return status?.sessions.find((s) => s.name === logDrawerSession.name) ?? logDrawerSession;
  }, [logDrawerSession, status?.sessions]);

  const handleNavigate = useCallback(
    (tab: StudioTab, opts?: { genAiTab?: GenAiSubTab; jobId?: string }) => {
      if (opts?.genAiTab) setGenAiSubTab(opts.genAiTab);
      if (opts?.jobId) setFocusedJobId(opts.jobId);
      setActiveTab(tab);
    },
    [],
  );

  const handleTestLoraInChat = useCallback(
    (adapter: ActiveLoraAdapter) => {
      setActiveLora(adapter);
      setGenAiSubTab("chat");
      setActiveTab("genai");
      pushToast(`Loaded LoRA adapter "${adapter.loraName}" into LLM Chat`, "ok");
    },
    [pushToast],
  );

  const handleLockStudio = useCallback(() => {
    void (async () => {
      try {
        await logoutAuthSession();
      } catch {
        // ignore network errors while locking
      }
      setStatus(null);
      setLogDrawerSession(null);
      setPaletteOpen(false);
      setAuthGate({ authRequired: true, authenticated: false });
      pushToast("Studio locked", "info", 2200);
    })();
  }, [pushToast]);

  const handleToggleTheme = useCallback(() => {
    setTheme((prev) => (prev === "dark" ? "light" : "dark"));
  }, []);

  const handleExtendSession = useCallback(
    async (name: string) => {
      try {
        await extendSession(name, 600);
        pushToast(`Extended ${name} by +10 minutes`, "ok");
        await refreshStatus();
      } catch (err: unknown) {
        const msg = err instanceof Error ? err.message : String(err);
        pushToast(`Failed to extend ${name}: ${msg}`, "error");
        throw err;
      }
    },
    [pushToast, refreshStatus],
  );

  const handleStopSession = useCallback(
    async (name: string) => {
      try {
        await stopSession(name);
        pushToast(`Stopped GPU session ${name}`, "info");
        await refreshStatus();
      } catch (err: unknown) {
        const msg = err instanceof Error ? err.message : String(err);
        pushToast(`Failed to stop ${name}: ${msg}`, "error");
        throw err;
      }
    },
    [pushToast, refreshStatus],
  );

  const handleStopAll = useCallback(async () => {
    setStoppingAll(true);
    try {
      const res = await stopAllSessions();
      const count = res.stopped?.length ?? 0;
      pushToast(
        count > 0
          ? `Stopped ${count} active GPU session${count === 1 ? "" : "s"}`
          : "No active GPU sessions to stop",
        count > 0 ? "ok" : "info",
      );
      await refreshStatus();
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      pushToast(`Failed to stop sessions: ${msg}`, "error");
    } finally {
      setStoppingAll(false);
    }
  }, [pushToast, refreshStatus]);

  const paletteActions: CommandPaletteAction[] = useMemo(
    () => [
      {
        id: "nav-overview",
        label: "Overview",
        subtitle: "Compute reserve, live GPU rack, orphans, and recent outputs",
        section: "Navigation",
        keywords: "home dashboard credits balance",
        shortcut: "⌘1",
        icon: <OverviewIcon size={15} />,
        onSelect: () => handleNavigate("overview"),
      },
      {
        id: "nav-training",
        label: "Training Studio",
        subtitle: "Fine-tune LoRA adapters or run custom Python training scripts",
        section: "Navigation",
        keywords: "lora qlora sft fine-tune jobs",
        shortcut: "⌘2",
        icon: <FlameIcon size={15} />,
        onSelect: () => handleNavigate("training"),
      },
      {
        id: "nav-genai",
        label: "GenAI Studio",
        subtitle: "On-demand GPU image, music, video, vision, voice, embeddings, and LLM studio",
        section: "Navigation",
        keywords: "generate ai studio",
        shortcut: "⌘3",
        icon: <SparklesIcon size={15} />,
        onSelect: () => handleNavigate("genai"),
      },
      {
        id: "nav-recipes",
        label: "Recipes & GPUs",
        subtitle: "Browse built-in and custom YAML GPU recipes",
        section: "Navigation",
        keywords: "catalog yaml warm gpu",
        shortcut: "⌘4",
        icon: <LayersIcon size={15} />,
        onSelect: () => handleNavigate("recipes"),
      },
      {
        id: "nav-connect",
        label: "Connect & Secrets",
        subtitle: "MCP clients, Local Secrets Vault, OpenAI URLs, and Doctor",
        section: "Navigation",
        keywords: "mcp vault hf_token wandb doctor claude cursor codex",
        shortcut: "⌘5",
        icon: <PlugIcon size={15} />,
        onSelect: () => handleNavigate("connect"),
      },
      {
        id: "genai-image",
        label: "GenAI: Image Generation",
        subtitle: "Z-Image-Turbo, FLUX.1-schnell & SDXL-Turbo image studio",
        section: "GenAI Studio",
        keywords: "z-image flux sdxl picture art",
        icon: <ImageIcon size={15} />,
        onSelect: () => handleNavigate("genai", { genAiTab: "image" }),
      },
      {
        id: "genai-music",
        label: "GenAI: Music Generation",
        subtitle: "MusicGen stereo audio composer",
        section: "GenAI Studio",
        keywords: "musicgen lofi synthwave soundtrack audio",
        icon: <MusicIcon size={15} />,
        onSelect: () => handleNavigate("genai", { genAiTab: "music" }),
      },
      {
        id: "genai-video",
        label: "GenAI: Video Generation",
        subtitle: "Text-to-video MP4 rendering on GPU",
        section: "GenAI Studio",
        keywords: "mp4 animation wan ltx clip",
        icon: <VideoIcon size={15} />,
        onSelect: () => handleNavigate("genai", { genAiTab: "video" }),
      },
      {
        id: "genai-vision",
        label: "GenAI: Vision / VLM Analysis",
        subtitle: "Qwen-VL image understanding, OCR, and UI audit",
        section: "GenAI Studio",
        keywords: "vlm ocr screenshot describe qwen-vl",
        icon: <EyeIcon size={15} />,
        onSelect: () => handleNavigate("genai", { genAiTab: "vision" }),
      },
      {
        id: "genai-tts",
        label: "GenAI: Speech (Voice TTS)",
        subtitle: "Kokoro-82M voice synthesis",
        section: "GenAI Studio",
        keywords: "kokoro voice speak tts",
        icon: <AudioWaveIcon size={15} />,
        onSelect: () => handleNavigate("genai", { genAiTab: "tts" }),
      },
      {
        id: "genai-stt",
        label: "GenAI: Transcribe (Whisper STT)",
        subtitle: "GPU Whisper audio transcription",
        section: "GenAI Studio",
        keywords: "whisper stt audio transcribe",
        icon: <MicIcon size={15} />,
        onSelect: () => handleNavigate("genai", { genAiTab: "stt" }),
      },
      {
        id: "genai-embeddings",
        label: "GenAI: Text Embeddings",
        subtitle: "BGE, Qwen3-Embedding & cosine similarity matrix",
        section: "GenAI Studio",
        keywords: "embed vectors bge qwen3 similarity rag cosine",
        icon: <EmbedIcon size={15} />,
        onSelect: () => handleNavigate("genai", { genAiTab: "embeddings" }),
      },
      {
        id: "genai-chat",
        label: "GenAI: LLM Chat",
        subtitle: "Streaming standard, abliterated, or custom Hugging Face LLMs",
        section: "GenAI Studio",
        keywords: "chat llm qwen llama abliterated uncensored streaming",
        icon: <MessageIcon size={15} />,
        onSelect: () => handleNavigate("genai", { genAiTab: "chat" }),
      },
      {
        id: "act-theme",
        label: theme === "dark" ? "Switch to Light Theme" : "Switch to Dark Theme",
        subtitle: "Toggle Studio appearance",
        section: "Actions",
        keywords: "appearance dark light mode theme",
        icon: theme === "dark" ? <SunIcon size={15} /> : <MoonIcon size={15} />,
        onSelect: handleToggleTheme,
      },
      {
        id: "act-refresh",
        label: "Refresh Status & Doctor",
        subtitle: "Re-fetch daemon status, active GPUs, secrets, and Colab diagnostics",
        section: "Actions",
        keywords: "reload sync health check",
        icon: <RefreshIcon size={15} />,
        onSelect: () => {
          void refreshStatus();
          setDoctorRefreshTick((prev) => prev + 1);
          pushToast("Refreshed status & diagnostics", "info", 2000);
        },
      },
      {
        id: "act-stop-all",
        label: "Stop All GPUs",
        subtitle: "Immediately terminate all active Colab GPU sessions",
        section: "Actions",
        keywords: "kill shutdown stop emergency cost",
        icon: <PowerIcon size={15} />,
        danger: true,
        onSelect: () => {
          void handleStopAll();
        },
      },
    ],
    [handleNavigate, handleToggleTheme, refreshStatus, handleStopAll, pushToast, theme],
  );

  if (authChecked && isLocked) {
    return (
      <AuthGate
        onUnlocked={async () => {
          setAuthGate({ authRequired: true, authenticated: true });
          setStatusError(null);
          pushToast("Studio unlocked", "ok", 2200);
          await refreshStatus();
        }}
      />
    );
  }

  return (
    <div className={`app-shell ${isDesktopOverlay ? "desktop-app" : ""}`}>
      <Sidebar
        status={status}
        statusError={statusError}
        authConfigured={authConfigured}
        canLockStudio={authGate.authRequired && authGate.authenticated}
        onLockStudio={handleLockStudio}
        activeTab={activeTab}
        onTabChange={setActiveTab}
        theme={theme}
        onToggleTheme={handleToggleTheme}
        onStopAll={handleStopAll}
        stoppingAll={stoppingAll}
        isDesktopOverlay={isDesktopOverlay}
        onOpenCommandPalette={() => setPaletteOpen(true)}
      />

      <div className="workspace-column">
        <TopBar
          status={status}
          statusError={statusError}
          activeTab={activeTab}
          onTabChange={setActiveTab}
          theme={theme}
          onToggleTheme={handleToggleTheme}
          onExtendSession={handleExtendSession}
          onStopSession={handleStopSession}
          onOpenSessionLogs={setLogDrawerSession}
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

          {authChecked && !statusError && (
            <OnboardingBanner onReady={refreshStatus} onAuthStateChange={setAuthConfigured} />
          )}

          {activeTab === "overview" && (
            <OverviewView
              status={status}
              authConfigured={authConfigured}
              authReady={authChecked && !isLocked}
              onNavigate={handleNavigate}
              onExtendSession={handleExtendSession}
              onStopSession={handleStopSession}
              onOpenSessionLogs={setLogDrawerSession}
              onRefresh={refreshStatus}
            />
          )}

          <Suspense fallback={<ViewSkeleton />}>
            {activeTab === "training" && (
              <TrainingStudio
                jobs={status?.jobs ?? []}
                onRefresh={refreshStatus}
                initialJobId={focusedJobId}
                onTestLoraInChat={handleTestLoraInChat}
              />
            )}
            {activeTab === "genai" && (
              <GenAiStudio
                sessions={status?.sessions ?? []}
                authReady={authChecked && !isLocked}
                onRefresh={refreshStatus}
                activeSubTab={genAiSubTab}
                initialTab={genAiSubTab}
                onSubTabChange={setGenAiSubTab}
                activeLora={activeLora}
                onClearLora={() => setActiveLora(null)}
              />
            )}
            {activeTab === "recipes" && (
              <RecipesView
                sessions={status?.sessions ?? []}
                onRefresh={refreshStatus}
                onNavigate={handleNavigate}
              />
            )}
            {activeTab === "connect" && <ConnectSetup refreshTrigger={doctorRefreshTick} />}
          </Suspense>
        </main>
      </div>

      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        actions={paletteActions}
      />

      <WorkerLogDrawer session={syncedLogSession} onClose={() => setLogDrawerSession(null)} />
    </div>
  );
}

export function App() {
  return (
    <ToastProvider>
      <AppShell />
    </ToastProvider>
  );
}
