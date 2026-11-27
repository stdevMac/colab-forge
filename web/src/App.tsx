import { useCallback, useEffect, useMemo, useState } from "react";
import { type DaemonStatus, extendSession, fetchStatus, stopAllSessions, stopSession } from "./api";
import { CommandPalette, type CommandPaletteAction } from "./components/CommandPalette";
import { ConnectSetup } from "./components/ConnectSetup";
import { GenAiStudio, type GenAiSubTab } from "./components/GenAiStudio";
import {
  AudioWaveIcon,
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
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [doctorRefreshTick, setDoctorRefreshTick] = useState(0);
  const isDesktopOverlay = detectDesktopOverlay();

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    window.localStorage.setItem("colab-forge-theme", theme);
  }, [theme]);

  // Keyboard shortcuts: Cmd/Ctrl + K opens Command Palette; Cmd/Ctrl + 1..5 switch workspace views
  useEffect(() => {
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

  const handleNavigate = useCallback(
    (tab: StudioTab, opts?: { genAiTab?: GenAiSubTab; jobId?: string }) => {
      if (opts?.genAiTab) setGenAiSubTab(opts.genAiTab);
      if (opts?.jobId) setFocusedJobId(opts.jobId);
      setActiveTab(tab);
    },
    [],
  );

  const handleToggleTheme = useCallback(() => {
    setTheme((prev) => (prev === "dark" ? "light" : "dark"));
  }, []);

  async function handleExtendSession(name: string) {
    await extendSession(name, 600);
    await refreshStatus();
  }

  async function handleStopSession(name: string) {
    await stopSession(name);
    await refreshStatus();
  }

  const handleStopAll = useCallback(async () => {
    setStoppingAll(true);
    try {
      await stopAllSessions();
      await refreshStatus();
    } finally {
      setStoppingAll(false);
    }
  }, [refreshStatus]);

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
        subtitle: "On-demand GPU image, music, video, vision, voice, and LLM studio",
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
        subtitle: "FLUX.1-schnell & SDXL-Turbo image studio",
        section: "GenAI Studio",
        keywords: "flux sdxl picture art",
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
        keywords: "mp4 animation wan cogvideox clip",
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
    [handleNavigate, handleToggleTheme, refreshStatus, handleStopAll, theme],
  );

  return (
    <div className={`app-shell ${isDesktopOverlay ? "desktop-app" : ""}`}>
      <Sidebar
        status={status}
        statusError={statusError}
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
              initialTab={genAiSubTab}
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
          {activeTab === "connect" && <ConnectSetup refreshTrigger={doctorRefreshTick} />}
        </main>
      </div>

      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        actions={paletteActions}
      />
    </div>
  );
}
