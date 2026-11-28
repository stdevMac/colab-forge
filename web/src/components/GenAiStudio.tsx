import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  type ActiveLoraAdapter,
  type ArchivedOutputItem,
  type SessionRecord,
  fetchOutputs,
} from "../api";
import {
  AudioWaveIcon,
  EmbedIcon,
  EyeIcon,
  ImageIcon,
  MessageIcon,
  MicIcon,
  MusicIcon,
  VideoIcon,
} from "./Icons";
import { useToast } from "./Toast";
import { ChatPanel } from "./genai/ChatPanel";
import { EmbedPanel } from "./genai/EmbedPanel";
import { ImagePanel } from "./genai/ImagePanel";
import { MediaLightbox } from "./genai/MediaLightbox";
import {
  type GalleryItem,
  type GenAiSubTab,
  type GenAiTab,
  findActiveSession,
} from "./genai/ModelCatalog";
import { MusicPanel } from "./genai/MusicPanel";
import { SttPanel } from "./genai/SttPanel";
import { TtsPanel } from "./genai/TtsPanel";
import { VideoPanel } from "./genai/VideoPanel";
import { VisionPanel } from "./genai/VisionPanel";

export type { GenAiSubTab, GenAiTab };

interface GenAiStudioProps {
  sessions: SessionRecord[];
  authReady?: boolean;
  onRefresh: () => Promise<void>;
  activeSubTab?: GenAiSubTab;
  initialTab?: GenAiSubTab;
  onSubTabChange?: (tab: GenAiSubTab) => void;
  activeLora?: ActiveLoraAdapter | null;
  onClearLora?: () => void;
}

export function GenAiStudio({
  sessions,
  authReady = true,
  onRefresh,
  activeSubTab,
  initialTab,
  onSubTabChange,
  activeLora,
  onClearLora,
}: GenAiStudioProps) {
  const { pushToast } = useToast();
  const [internalTab, setInternalTab] = useState<GenAiSubTab>(initialTab ?? "image");
  const [archived, setArchived] = useState<ArchivedOutputItem[]>([]);
  const [lightbox, setLightbox] = useState<GalleryItem | null>(null);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [pendingSttPath, setPendingSttPath] = useState<string | null>(null);
  const [activeRequests, setActiveRequests] = useState(0);

  const copyTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
    };
  }, []);

  useEffect(() => {
    if (initialTab) {
      setInternalTab(initialTab);
    }
  }, [initialTab]);

  const currentTab = activeSubTab ?? internalTab;
  const setTab = useCallback(
    (next: GenAiSubTab) => {
      setInternalTab(next);
      onSubTabChange?.(next);
    },
    [onSubTabChange],
  );

  const reloadArchived = useCallback(() => {
    void fetchOutputs(24)
      .then(setArchived)
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (!authReady) return;
    reloadArchived();
  }, [authReady, reloadArchived]);

  const handleLoadingChange = useCallback((isLoading: boolean) => {
    setActiveRequests((prev) => Math.max(0, prev + (isLoading ? 1 : -1)));
  }, []);

  // Poll status smoothly while a cold-start or inference request is in flight
  useEffect(() => {
    if (activeRequests <= 0) return;
    const id = window.setInterval(() => {
      if (!document.hidden) {
        void onRefresh();
      }
    }, 2500);
    return () => window.clearInterval(id);
  }, [activeRequests, onRefresh]);

  const copyValue = useCallback(
    (key: string, value: string) => {
      void (async () => {
        try {
          await navigator.clipboard.writeText(value);
          setCopiedKey(key);
          if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
          copyTimerRef.current = window.setTimeout(() => setCopiedKey(null), 1600);
          pushToast("Copied to clipboard", "ok", 2200);
        } catch {
          // Clipboard API unavailable
        }
      })();
    },
    [pushToast],
  );

  const handleSendToStt = useCallback(
    (localPath: string) => {
      setPendingSttPath(localPath);
      setTab("stt");
    },
    [setTab],
  );

  const handleClearExternalSttPath = useCallback(() => {
    setPendingSttPath(null);
  }, []);

  const handleCloseLightbox = useCallback(() => {
    setLightbox(null);
  }, []);

  const imgSession = findActiveSession(sessions, "image-flux");
  const musicSession = findActiveSession(sessions, "music-gen");
  const videoSession = findActiveSession(sessions, "video-gen");
  const visionSession = findActiveSession(sessions, "vision-vlm");
  const ttsSession = findActiveSession(sessions, "voice-tts");
  const sttSession = findActiveSession(sessions, "whisper-stt");
  const embedSession = findActiveSession(sessions, "embed-serve");
  const chatSession = findActiveSession(sessions, "llm-serve");

  const { archivedImages, archivedAudio, archivedMusic, archivedVideos } = useMemo(() => {
    const images: GalleryItem[] = [];
    const audio: ArchivedOutputItem[] = [];
    const music: ArchivedOutputItem[] = [];
    const videos: ArchivedOutputItem[] = [];
    for (const a of archived) {
      if (a.kind === "image") {
        images.push({
          id: `disk-${a.relativePath}`,
          prompt: a.filename,
          src: a.url,
          localPath: a.localPath,
        });
      } else if (a.kind === "audio") {
        audio.push(a);
      } else if (a.kind === "music") {
        music.push(a);
      } else if (a.kind === "video") {
        videos.push(a);
      }
    }
    return {
      archivedImages: images,
      archivedAudio: audio,
      archivedMusic: music,
      archivedVideos: videos,
    };
  }, [archived]);

  const subTabs: Array<{
    id: GenAiSubTab;
    label: string;
    recipeId: string;
    icon: React.ReactNode;
    warm: boolean;
  }> = [
    {
      id: "image",
      label: "Image Generation",
      recipeId: "image-flux",
      icon: <ImageIcon size={15} />,
      warm: Boolean(imgSession),
    },
    {
      id: "music",
      label: "Music",
      recipeId: "music-gen",
      icon: <MusicIcon size={15} />,
      warm: Boolean(musicSession),
    },
    {
      id: "video",
      label: "Video",
      recipeId: "video-gen",
      icon: <VideoIcon size={15} />,
      warm: Boolean(videoSession),
    },
    {
      id: "vision",
      label: "Vision",
      recipeId: "vision-vlm",
      icon: <EyeIcon size={15} />,
      warm: Boolean(visionSession),
    },
    {
      id: "tts",
      label: "Voice TTS",
      recipeId: "voice-tts",
      icon: <AudioWaveIcon size={15} />,
      warm: Boolean(ttsSession),
    },
    {
      id: "stt",
      label: "Whisper STT",
      recipeId: "whisper-stt",
      icon: <MicIcon size={15} />,
      warm: Boolean(sttSession),
    },
    {
      id: "embeddings",
      label: "Embeddings",
      recipeId: "embed-serve",
      icon: <EmbedIcon size={15} />,
      warm: Boolean(embedSession),
    },
    {
      id: "chat",
      label: "LLM Chat",
      recipeId: "llm-serve",
      icon: <MessageIcon size={15} />,
      warm: Boolean(chatSession),
    },
  ];

  return (
    <div className={`view-stack ${currentTab === "chat" ? "view-stack-fill" : ""}`}>
      {/* Focused Sub-Workspace Switcher (8 Capabilities) */}
      <div className="studio-subnav" role="tablist" aria-label="GenAI capabilities">
        {subTabs.map((t) => (
          <button
            key={t.id}
            type="button"
            role="tab"
            aria-selected={currentTab === t.id}
            className={`studio-subtab ${currentTab === t.id ? "active" : ""}`}
            onClick={() => setTab(t.id)}
          >
            {t.icon}
            <span>{t.label}</span>
            <span
              className={`subtab-dot ${t.warm ? "warm" : ""}`}
              title={t.warm ? `${t.recipeId} is warm` : `${t.recipeId} is cold`}
            />
          </button>
        ))}
      </div>

      {currentTab === "image" && (
        <ImagePanel
          session={imgSession}
          archivedImages={archivedImages}
          onRefresh={onRefresh}
          onReloadArchived={reloadArchived}
          onLoadingChange={handleLoadingChange}
          onOpenLightbox={setLightbox}
          copiedKey={copiedKey}
          onCopy={copyValue}
        />
      )}

      {currentTab === "music" && (
        <MusicPanel
          session={musicSession}
          archivedMusic={archivedMusic}
          onRefresh={onRefresh}
          onReloadArchived={reloadArchived}
          onLoadingChange={handleLoadingChange}
          copiedKey={copiedKey}
          onCopy={copyValue}
        />
      )}

      {currentTab === "video" && (
        <VideoPanel
          session={videoSession}
          archivedVideos={archivedVideos}
          onRefresh={onRefresh}
          onReloadArchived={reloadArchived}
          onLoadingChange={handleLoadingChange}
          copiedKey={copiedKey}
          onCopy={copyValue}
        />
      )}

      {currentTab === "vision" && (
        <VisionPanel
          session={visionSession}
          archivedImages={archivedImages}
          onRefresh={onRefresh}
          onLoadingChange={handleLoadingChange}
          copiedKey={copiedKey}
          onCopy={copyValue}
        />
      )}

      {currentTab === "tts" && (
        <TtsPanel
          session={ttsSession}
          archivedAudio={archivedAudio}
          onRefresh={onRefresh}
          onReloadArchived={reloadArchived}
          onLoadingChange={handleLoadingChange}
          onSendToStt={handleSendToStt}
          copiedKey={copiedKey}
          onCopy={copyValue}
        />
      )}

      {currentTab === "stt" && (
        <SttPanel
          session={sttSession}
          externalFilePath={pendingSttPath}
          onClearExternalFilePath={handleClearExternalSttPath}
          onRefresh={onRefresh}
          onReloadArchived={reloadArchived}
          onLoadingChange={handleLoadingChange}
          copiedKey={copiedKey}
          onCopy={copyValue}
        />
      )}

      {currentTab === "embeddings" && (
        <EmbedPanel
          session={embedSession}
          onRefresh={onRefresh}
          onLoadingChange={handleLoadingChange}
          copiedKey={copiedKey}
          onCopy={copyValue}
        />
      )}

      {currentTab === "chat" && (
        <ChatPanel
          session={chatSession}
          activeLora={activeLora}
          onClearLora={onClearLora}
          onRefresh={onRefresh}
          onLoadingChange={handleLoadingChange}
          copiedKey={copiedKey}
          onCopy={copyValue}
        />
      )}

      <MediaLightbox
        item={lightbox}
        onClose={handleCloseLightbox}
        copiedKey={copiedKey}
        onCopy={copyValue}
      />
    </div>
  );
}
