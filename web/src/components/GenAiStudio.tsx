import { useCallback, useEffect, useRef, useState } from "react";
import {
  type ArchivedOutputItem,
  type ChatMessage,
  type MusicGenerationResult,
  type SessionRecord,
  type SpeechResult,
  type TranscriptionResult,
  type VideoGenerationResult,
  type VisionAnalysisResult,
  analyzeImage,
  fetchOutputs,
  fileToBase64,
  generateImage,
  generateMusic,
  generateSpeech,
  generateVideo,
  streamChatCompletion,
  transcribeAudio,
} from "../api";
import { ColdStartProgress } from "./ColdStartProgress";
import {
  AudioWaveIcon,
  CheckIcon,
  CopyIcon,
  EyeIcon,
  ImageIcon,
  MessageIcon,
  MicIcon,
  MusicIcon,
  StopIcon,
  VideoIcon,
  XIcon,
} from "./Icons";

export type GenAiSubTab = "image" | "music" | "video" | "vision" | "tts" | "stt" | "chat";
export type GenAiTab = GenAiSubTab;

interface GenAiStudioProps {
  sessions: SessionRecord[];
  onRefresh: () => Promise<void>;
  activeSubTab?: GenAiSubTab;
  initialTab?: GenAiSubTab;
  onSubTabChange?: (tab: GenAiSubTab) => void;
}

interface GalleryItem {
  id: string;
  prompt: string;
  src: string;
  localPath?: string;
}

const VOICE_OPTIONS = [
  { id: "af_heart", name: "Heart", meta: "US · Female · Warm" },
  { id: "af_bella", name: "Bella", meta: "US · Female · Crisp" },
  { id: "am_adam", name: "Adam", meta: "US · Male · Clear" },
  { id: "bf_emma", name: "Emma", meta: "UK · Female · Natural" },
];

const MUSIC_GENRE_CHIPS = [
  {
    label: "Lo-Fi Beats",
    prompt:
      "Chill lo-fi hip-hop beats with warm vinyl crackle, mellow Rhodes electric piano, and soft boom-bap drums",
  },
  {
    label: "Cyberpunk Synthwave",
    prompt:
      "Driving 1980s cyberpunk synthwave with pulsing analog bassline, neon arpeggios, and punchy gated reverb drums",
  },
  {
    label: "Cinematic Strings",
    prompt:
      "Sweeping cinematic orchestral strings building into an emotional film score crescendo with warm brass",
  },
  {
    label: "Warm Acoustic",
    prompt:
      "Intimate warm acoustic fingerstyle guitar with soft upright bass and gentle brushed percussion",
  },
];

const MUSIC_MODELS = ["facebook/musicgen-small", "facebook/musicgen-medium"] as const;

const VIDEO_RESOLUTIONS = ["512x320", "640x384", "512x512"] as const;
const VIDEO_FRAME_COUNTS = [17, 25, 41] as const;

const VISION_PROMPT_CHIPS = [
  {
    label: "Describe in detail",
    prompt:
      "Describe this image in detail, including subjects, setting, lighting, colors, and composition.",
  },
  {
    label: "Extract all text (OCR)",
    prompt: "Extract and transcribe all visible text in this image verbatim, preserving layout.",
  },
  {
    label: "Audit UI / layout",
    prompt:
      "Audit this UI screenshot for visual hierarchy, alignment, contrast, spacing, and UX issues.",
  },
];

const VISION_MODELS = [
  "Qwen/Qwen2.5-VL-3B-Instruct",
  "Qwen/Qwen2.5-VL-7B-Instruct",
  "huihui-ai/Huihui-Qwen3-VL-8B-Instruct-abliterated",
] as const;

const CHAT_STANDARD_MODELS = [
  "Qwen/Qwen2.5-7B-Instruct",
  "Qwen/Qwen2.5-3B-Instruct",
  "Qwen/Qwen2.5-1.5B-Instruct",
] as const;

const CHAT_ABLITERATED_MODELS = [
  "huihui-ai/Qwen3-8B-abliterated",
  "huihui-ai/Qwen3-4B-abliterated",
  "huihui-ai/Qwen2.5-0.5B-Instruct-abliterated-v3",
  "OehmJoa/Llama-3.2-3B-Instruct-abliterated",
] as const;

const CUSTOM_MODEL_SENTINEL = "__custom__";

function findActiveSession(sessions: SessionRecord[], recipeId: string): SessionRecord | undefined {
  return sessions.find(
    (item) => item.recipeId === recipeId && item.status !== "stopped" && item.status !== "error",
  );
}

function sessionStatusLabel(sessions: SessionRecord[], recipeId: string): string {
  const s = findActiveSession(sessions, recipeId);
  if (!s) return "Cold · lazy-boots on demand";
  return `Warm · ${s.gpu} (${s.stage ?? s.status})`;
}

export function GenAiStudio({
  sessions,
  onRefresh,
  activeSubTab,
  initialTab,
  onSubTabChange,
}: GenAiStudioProps) {
  const [internalTab, setInternalTab] = useState<GenAiSubTab>(initialTab ?? "image");

  useEffect(() => {
    if (initialTab) {
      setInternalTab(initialTab);
    }
  }, [initialTab]);

  const currentTab = activeSubTab ?? internalTab;
  const setTab = (next: GenAiSubTab) => {
    setInternalTab(next);
    onSubTabChange?.(next);
  };

  // Archived outputs from disk
  const [archived, setArchived] = useState<ArchivedOutputItem[]>([]);

  const reloadArchived = useCallback(() => {
    void fetchOutputs(24)
      .then(setArchived)
      .catch(() => {});
  }, []);

  useEffect(() => {
    reloadArchived();
  }, [reloadArchived]);

  // Image state
  const [imgPrompt, setImgPrompt] = useState(
    "A cinematic editorial photo of a glowing GPU forge in a minimalist studio",
  );
  const [imgSize, setImgSize] = useState("1024x1024");
  const [imgLoading, setImgLoading] = useState(false);
  const [imgError, setImgError] = useState<string | null>(null);
  const [gallery, setGallery] = useState<GalleryItem[]>([]);
  const [lightbox, setLightbox] = useState<GalleryItem | null>(null);

  // Music state
  const [musicPrompt, setMusicPrompt] = useState(
    "Chill lo-fi hip-hop beats with warm vinyl crackle, mellow Rhodes electric piano, and soft boom-bap drums",
  );
  const [musicDuration, setMusicDuration] = useState(8);
  const [musicModel, setMusicModel] = useState<string>(MUSIC_MODELS[0]);
  const [musicLoading, setMusicLoading] = useState(false);
  const [musicError, setMusicError] = useState<string | null>(null);
  const [musicResult, setMusicResult] = useState<MusicGenerationResult | null>(null);

  // Video state
  const [videoPrompt, setVideoPrompt] = useState(
    "Slow cinematic dolly shot across a sunlit alpine lake at dawn with soft mist rising over glassy water",
  );
  const [videoNegPrompt, setVideoNegPrompt] = useState("");
  const [videoResolution, setVideoResolution] = useState<string>(VIDEO_RESOLUTIONS[0]);
  const [videoFrames, setVideoFrames] = useState<number>(VIDEO_FRAME_COUNTS[1]);
  const [videoSteps, setVideoSteps] = useState(18);
  const [videoLoading, setVideoLoading] = useState(false);
  const [videoError, setVideoError] = useState<string | null>(null);
  const [videoResult, setVideoResult] = useState<VideoGenerationResult | null>(null);

  // Vision VLM state
  const [visionFile, setVisionFile] = useState<File | null>(null);
  const [visionPreviewUrl, setVisionPreviewUrl] = useState<string | null>(null);
  const [visionSelectedPath, setVisionSelectedPath] = useState<string | null>(null);
  const [visionDragOver, setVisionDragOver] = useState(false);
  const [visionPrompt, setVisionPrompt] = useState(
    "Describe this image in detail, including subjects, setting, lighting, colors, and composition.",
  );
  const [visionModel, setVisionModel] = useState<string>(VISION_MODELS[0]);
  const [visionLoading, setVisionLoading] = useState(false);
  const [visionError, setVisionError] = useState<string | null>(null);
  const [visionResult, setVisionResult] = useState<VisionAnalysisResult | null>(null);
  const visionFileInputRef = useRef<HTMLInputElement | null>(null);

  // Voice TTS state
  const [ttsText, setTtsText] = useState(
    "Hello from Colab Forge! Running Kokoro text-to-speech on an on-demand Colab GPU.",
  );
  const [ttsVoice, setTtsVoice] = useState("af_heart");
  const [ttsSpeed, setTtsSpeed] = useState("1.0");
  const [ttsLoading, setTtsLoading] = useState(false);
  const [ttsError, setTtsError] = useState<string | null>(null);
  const [speech, setSpeech] = useState<SpeechResult | null>(null);

  // Whisper STT state
  const [sttFile, setSttFile] = useState<File | null>(null);
  const [sttFilePath, setSttFilePath] = useState("");
  const [sttLanguage, setSttLanguage] = useState("");
  const [sttPrompt, setSttPrompt] = useState("");
  const [sttDragOver, setSttDragOver] = useState(false);
  const [sttLoading, setSttLoading] = useState(false);
  const [sttError, setSttError] = useState<string | null>(null);
  const [transcript, setTranscript] = useState<TranscriptionResult | null>(null);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // LLM Chat state
  const [chatModelSelect, setChatModelSelect] = useState<string>(CHAT_STANDARD_MODELS[0]);
  const [customChatModel, setCustomChatModel] = useState("");
  const [chatInput, setChatInput] = useState("");
  const [chatLoading, setChatLoading] = useState(false);
  const [chatError, setChatError] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const chatBottomRef = useRef<HTMLDivElement | null>(null);
  const chatAbortRef = useRef<AbortController | null>(null);

  const effectiveChatModel =
    chatModelSelect === CUSTOM_MODEL_SENTINEL
      ? customChatModel.trim() || CHAT_STANDARD_MODELS[0]
      : chatModelSelect;

  const anyLoading =
    imgLoading ||
    musicLoading ||
    videoLoading ||
    visionLoading ||
    ttsLoading ||
    sttLoading ||
    chatLoading;

  useEffect(() => {
    if (!anyLoading) return;
    const id = window.setInterval(() => {
      void onRefresh();
    }, 2000);
    return () => window.clearInterval(id);
  }, [anyLoading, onRefresh]);

  useEffect(() => {
    if (messages.length > 0) {
      chatBottomRef.current?.scrollIntoView({ behavior: "smooth" });
    }
  }, [messages.length]);

  useEffect(() => {
    return () => {
      chatAbortRef.current?.abort();
    };
  }, []);

  const imgSession = findActiveSession(sessions, "image-flux");
  const musicSession = findActiveSession(sessions, "music-gen");
  const videoSession = findActiveSession(sessions, "video-gen");
  const visionSession = findActiveSession(sessions, "vision-vlm");
  const ttsSession = findActiveSession(sessions, "voice-tts");
  const sttSession = findActiveSession(sessions, "whisper-stt");
  const chatSession = findActiveSession(sessions, "llm-serve");

  const archivedImages: GalleryItem[] = archived
    .filter((a) => a.kind === "image")
    .map((a) => ({
      id: `disk-${a.relativePath}`,
      prompt: a.filename,
      src: a.url,
      localPath: a.localPath,
    }));

  const combinedGallery = [
    ...gallery,
    ...archivedImages.filter((a) => !gallery.some((g) => g.localPath === a.localPath)),
  ];

  const archivedAudio = archived.filter((a) => a.kind === "audio");
  const archivedMusic = archived.filter((a) => a.kind === "music");
  const archivedVideos = archived.filter((a) => a.kind === "video");

  async function copyValue(key: string, value: string) {
    try {
      await navigator.clipboard.writeText(value);
      setCopiedKey(key);
      window.setTimeout(() => setCopiedKey(null), 1600);
    } catch {
      // Clipboard API unavailable
    }
  }

  function handleSelectVisionFile(file: File | null) {
    if (visionPreviewUrl?.startsWith("blob:")) {
      URL.revokeObjectURL(visionPreviewUrl);
    }
    setVisionFile(file);
    setVisionSelectedPath(null);
    setVisionError(null);
    if (file) {
      setVisionPreviewUrl(
        typeof URL.createObjectURL === "function" ? URL.createObjectURL(file) : null,
      );
    } else {
      setVisionPreviewUrl(null);
    }
  }

  function handleSelectArchivedVisionImage(item: GalleryItem) {
    if (!item.localPath) return;
    if (visionPreviewUrl?.startsWith("blob:")) {
      URL.revokeObjectURL(visionPreviewUrl);
    }
    setVisionFile(null);
    if (visionFileInputRef.current) visionFileInputRef.current.value = "";
    setVisionSelectedPath(item.localPath);
    setVisionPreviewUrl(item.src);
    setVisionError(null);
  }

  async function handleGenerateImage(e: React.FormEvent) {
    e.preventDefault();
    if (!imgPrompt.trim()) return;
    setImgLoading(true);
    setImgError(null);
    try {
      const result = await generateImage({ prompt: imgPrompt.trim(), size: imgSize });
      const items: GalleryItem[] = result.data
        .map((d, idx) => {
          const src = d.url ?? (d.b64_json ? `data:image/png;base64,${d.b64_json}` : "");
          return {
            id: `${result.created}-${idx}`,
            prompt: imgPrompt.trim(),
            src,
            localPath: d.local_path,
          };
        })
        .filter((i) => i.src.length > 0);
      setGallery((prev) => [...items, ...prev]);
      reloadArchived();
      await onRefresh();
    } catch (err: unknown) {
      setImgError(err instanceof Error ? err.message : String(err));
    } finally {
      setImgLoading(false);
    }
  }

  async function handleGenerateMusic(e: React.FormEvent) {
    e.preventDefault();
    if (!musicPrompt.trim()) return;
    setMusicLoading(true);
    setMusicError(null);
    try {
      const res = await generateMusic({
        prompt: musicPrompt.trim(),
        durationSec: musicDuration,
        model: musicModel,
      });
      setMusicResult(res);
      reloadArchived();
      await onRefresh();
    } catch (err: unknown) {
      setMusicError(err instanceof Error ? err.message : String(err));
    } finally {
      setMusicLoading(false);
    }
  }

  async function handleGenerateVideo(e: React.FormEvent) {
    e.preventDefault();
    if (!videoPrompt.trim()) return;
    setVideoLoading(true);
    setVideoError(null);
    try {
      const [wStr, hStr] = videoResolution.split("x");
      const width = Number.parseInt(wStr ?? "512", 10) || 512;
      const height = Number.parseInt(hStr ?? "320", 10) || 320;
      const res = await generateVideo({
        prompt: videoPrompt.trim(),
        negativePrompt: videoNegPrompt.trim() || undefined,
        width,
        height,
        numFrames: videoFrames,
        steps: videoSteps,
      });
      setVideoResult(res);
      reloadArchived();
      await onRefresh();
    } catch (err: unknown) {
      setVideoError(err instanceof Error ? err.message : String(err));
    } finally {
      setVideoLoading(false);
    }
  }

  async function handleAnalyzeImage(e: React.FormEvent) {
    e.preventDefault();
    if (!visionFile && !visionSelectedPath) {
      setVisionError("Please upload an image or pick a recently archived image.");
      return;
    }
    if (!visionPrompt.trim()) return;
    setVisionLoading(true);
    setVisionError(null);
    try {
      const res = visionFile
        ? await analyzeImage({
            imageBase64: await fileToBase64(visionFile),
            prompt: visionPrompt.trim(),
            model: visionModel,
          })
        : await analyzeImage({
            imagePath: visionSelectedPath ?? undefined,
            prompt: visionPrompt.trim(),
            model: visionModel,
          });
      setVisionResult(res);
      await onRefresh();
    } catch (err: unknown) {
      setVisionError(err instanceof Error ? err.message : String(err));
    } finally {
      setVisionLoading(false);
    }
  }

  async function handleGenerateSpeech(e: React.FormEvent) {
    e.preventDefault();
    if (!ttsText.trim()) return;
    setTtsLoading(true);
    setTtsError(null);
    try {
      if (speech?.blobUrl) {
        URL.revokeObjectURL(speech.blobUrl);
      }
      const res = await generateSpeech({
        input: ttsText.trim(),
        voice: ttsVoice,
        speed: Number.parseFloat(ttsSpeed) || 1.0,
      });
      setSpeech(res);
      reloadArchived();
      await onRefresh();
    } catch (err: unknown) {
      setTtsError(err instanceof Error ? err.message : String(err));
    } finally {
      setTtsLoading(false);
    }
  }

  async function handleTranscribeAudio(e: React.FormEvent) {
    e.preventDefault();
    if (!sttFile && !sttFilePath.trim()) {
      setSttError("Select an audio file or enter a local audio file path.");
      return;
    }
    setSttLoading(true);
    setSttError(null);
    try {
      const res = sttFile
        ? await transcribeAudio({
            audioBase64: await fileToBase64(sttFile),
            filename: sttFile.name,
            language: sttLanguage.trim() || undefined,
            prompt: sttPrompt.trim() || undefined,
          })
        : await transcribeAudio({
            filePath: sttFilePath.trim(),
            language: sttLanguage.trim() || undefined,
            prompt: sttPrompt.trim() || undefined,
          });
      setTranscript(res);
      reloadArchived();
      await onRefresh();
    } catch (err: unknown) {
      setSttError(err instanceof Error ? err.message : String(err));
    } finally {
      setSttLoading(false);
    }
  }

  async function handleSendChat(e: React.FormEvent) {
    e.preventDefault();
    if (!chatInput.trim() || chatLoading) return;
    const nextMessages: ChatMessage[] = [...messages, { role: "user", content: chatInput.trim() }];
    const assistantIndex = nextMessages.length;
    setMessages([...nextMessages, { role: "assistant", content: "" }]);
    setChatInput("");
    setChatLoading(true);
    setChatError(null);

    const controller = new AbortController();
    chatAbortRef.current = controller;
    let streamedAny = false;

    try {
      const finalReply = await streamChatCompletion({
        model: effectiveChatModel,
        messages: nextMessages,
        signal: controller.signal,
        onToken: (delta) => {
          streamedAny = true;
          setMessages((prev) => {
            const copy = [...prev];
            const target = copy[assistantIndex];
            if (target && target.role === "assistant") {
              copy[assistantIndex] = { ...target, content: target.content + delta };
            }
            return copy;
          });
        },
      });
      if (!streamedAny) {
        setMessages((prev) => {
          const copy = [...prev];
          if (copy[assistantIndex]?.role === "assistant") {
            copy[assistantIndex] = { role: "assistant", content: finalReply };
          }
          return copy;
        });
      }
      await onRefresh();
    } catch (err: unknown) {
      const isAbort =
        controller.signal.aborted || (err instanceof Error && err.name === "AbortError");
      if (isAbort) {
        if (!streamedAny) {
          setMessages((prev) => prev.slice(0, assistantIndex));
        }
      } else {
        setChatError(err instanceof Error ? err.message : String(err));
        if (!streamedAny) {
          setMessages((prev) => prev.slice(0, assistantIndex));
        }
      }
    } finally {
      if (chatAbortRef.current === controller) {
        chatAbortRef.current = null;
      }
      setChatLoading(false);
    }
  }

  function handleStopChat() {
    chatAbortRef.current?.abort();
  }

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
      id: "chat",
      label: "LLM Chat",
      recipeId: "llm-serve",
      icon: <MessageIcon size={15} />,
      warm: Boolean(chatSession),
    },
  ];

  return (
    <div className="view-stack">
      {/* Focused Sub-Workspace Switcher (7 Capabilities) */}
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

      {/* IMAGE GENERATION */}
      {currentTab === "image" && (
        <div className="grid-studio-split">
          <section className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">Image Generation</h2>
                <p className="card-sub">
                  <code>image-flux</code> · FLUX.1-schnell (L4/A100) / SDXL-Turbo (T4) · 1.24–2.33
                  CU/hr
                </p>
              </div>
              <span className={`badge ${imgSession ? "ok" : "accent"}`}>
                {sessionStatusLabel(sessions, "image-flux")}
              </span>
            </div>

            {imgError && (
              <div className="banner error" style={{ marginBottom: 12 }}>
                {imgError}
              </div>
            )}

            <form className="form-stack" onSubmit={(e) => void handleGenerateImage(e)}>
              <div className="field">
                <label htmlFor="img-prompt">Prompt</label>
                <textarea
                  id="img-prompt"
                  className="textarea"
                  rows={4}
                  value={imgPrompt}
                  onChange={(e) => setImgPrompt(e.target.value)}
                  required
                />
              </div>

              <div className="field">
                <label htmlFor="img-size">Resolution</label>
                <div className="segmented" style={{ width: "fit-content" }}>
                  {(["512x512", "768x768", "1024x1024"] as const).map((sz) => (
                    <button
                      key={sz}
                      type="button"
                      className={imgSize === sz ? "active" : ""}
                      onClick={() => setImgSize(sz)}
                    >
                      {sz.replace("x", " × ")}
                    </button>
                  ))}
                </div>
              </div>

              <button type="submit" className="btn btn-primary" disabled={imgLoading}>
                {imgLoading ? "Booting GPU & Generating…" : "Generate Image"}
              </button>
            </form>

            <ColdStartProgress
              recipeId="image-flux"
              session={imgSession}
              isRequestActive={imgLoading}
            />
          </section>

          <section className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">Image Gallery</h3>
                <p className="card-sub">
                  Automatically archived to <code>./outputs/</code> on your Mac.
                </p>
              </div>
              <span className="badge">{combinedGallery.length} saved</span>
            </div>

            {combinedGallery.length === 0 ? (
              <div className="empty-canvas">
                <ImageIcon size={28} />
                <strong>No images generated yet</strong>
                <span className="card-sub">
                  Enter a prompt on the left — your GPU boots automatically and stops when idle.
                </span>
              </div>
            ) : (
              <div className="image-gallery">
                {combinedGallery.map((item) => (
                  <div className="image-card" key={item.id}>
                    <button
                      type="button"
                      className="image-card-btn"
                      onClick={() => setLightbox(item)}
                      aria-label={`Preview ${item.prompt}`}
                    >
                      <img src={item.src} alt={item.prompt} />
                    </button>
                    <div className="image-card-meta">
                      <div className="image-card-prompt" title={item.prompt}>
                        {item.prompt}
                      </div>
                      {item.localPath && (
                        <div className="artifact-copy-inline" style={{ marginTop: 4 }}>
                          <span className="mono-ellipsis" title={item.localPath}>
                            {item.localPath}
                          </span>
                          <button
                            type="button"
                            className="btn btn-xs"
                            onClick={() => void copyValue(item.id, item.localPath ?? "")}
                          >
                            {copiedKey === item.id ? "Copied" : "Copy"}
                          </button>
                        </div>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </section>
        </div>
      )}

      {/* MUSIC GENERATION */}
      {currentTab === "music" && (
        <div className="grid-studio-split">
          <section className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">Music Generation</h2>
                <p className="card-sub">
                  <code>music-gen</code> · MusicGen on T4/L4 · POST /api/generate/music
                </p>
              </div>
              <span className={`badge ${musicSession ? "ok" : "accent"}`}>
                {sessionStatusLabel(sessions, "music-gen")}
              </span>
            </div>

            {musicError && (
              <div className="banner error" style={{ marginBottom: 12 }}>
                {musicError}
              </div>
            )}

            <form className="form-stack" onSubmit={(e) => void handleGenerateMusic(e)}>
              <div className="field">
                <label htmlFor="music-prompt">Music Prompt</label>
                <textarea
                  id="music-prompt"
                  className="textarea"
                  rows={4}
                  value={musicPrompt}
                  onChange={(e) => setMusicPrompt(e.target.value)}
                  placeholder="Describe genre, instruments, tempo, and mood…"
                  required
                />
                <div className="preset-row">
                  {MUSIC_GENRE_CHIPS.map((chip) => (
                    <button
                      key={chip.label}
                      type="button"
                      className={`preset-chip ${musicPrompt === chip.prompt ? "active" : ""}`}
                      onClick={() => setMusicPrompt(chip.prompt)}
                    >
                      {chip.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="field">
                <div className="field-label-row">
                  <label htmlFor="music-duration">Duration</label>
                  <span className="badge">{musicDuration}s</span>
                </div>
                <input
                  id="music-duration"
                  className="range-input"
                  type="range"
                  min={4}
                  max={20}
                  step={1}
                  value={musicDuration}
                  onChange={(e) => setMusicDuration(Number.parseInt(e.target.value, 10) || 8)}
                />
              </div>

              <div className="field">
                <label htmlFor="music-model">Model</label>
                <select
                  id="music-model"
                  className="select"
                  value={musicModel}
                  onChange={(e) => setMusicModel(e.target.value)}
                >
                  {MUSIC_MODELS.map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
              </div>

              <button type="submit" className="btn btn-primary" disabled={musicLoading}>
                {musicLoading ? "Booting GPU & Composing…" : "Generate Music"}
              </button>
            </form>

            <ColdStartProgress
              recipeId="music-gen"
              session={musicSession}
              isRequestActive={musicLoading}
            />
          </section>

          <section className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">Music Output</h3>
                <p className="card-sub">
                  Archived locally to <code>./outputs/music/</code> as lossless WAV.
                </p>
              </div>
              {musicResult && <span className="gpu-tag">{musicResult.gpu}</span>}
            </div>

            {musicResult ? (
              <div className="audio-result-card">
                <div className="audio-result-head">
                  <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                    <strong>{musicResult.filename}</strong>
                    <span className="badge accent">{musicResult.duration_sec.toFixed(1)}s</span>
                    <span className="badge">{(musicResult.sample_rate / 1000).toFixed(1)} kHz</span>
                  </div>
                  <div style={{ display: "flex", gap: 6 }}>
                    <a
                      href={musicResult.url}
                      download={musicResult.filename}
                      className="btn btn-xs"
                    >
                      Download
                    </a>
                    <a
                      href={musicResult.url}
                      target="_blank"
                      rel="noreferrer"
                      className="btn btn-xs"
                    >
                      Open
                    </a>
                  </div>
                </div>
                {/* biome-ignore lint/a11y/useMediaCaption: instrumental generated music */}
                <audio controls src={musicResult.url} style={{ width: "100%" }} />
                <div className="artifact-copy-inline">
                  <span className="mono-ellipsis" title={musicResult.local_path}>
                    {musicResult.local_path}
                  </span>
                  <button
                    type="button"
                    className="btn btn-xs"
                    onClick={() => void copyValue("music-path", musicResult.local_path)}
                  >
                    {copiedKey === "music-path" ? "Copied" : "Copy"}
                  </button>
                </div>
              </div>
            ) : (
              <div className="empty-canvas">
                <MusicIcon size={28} />
                <strong>No music track generated yet</strong>
                <span className="card-sub">
                  Pick a genre preset or describe a vibe — MusicGen composes stereo audio on GPU.
                </span>
              </div>
            )}

            {archivedMusic.length > 0 && (
              <div style={{ marginTop: 16 }}>
                <div className="section-heading">Recent Tracks on Disk</div>
                <div className="mini-list">
                  {archivedMusic.slice(0, 4).map((track) => (
                    <div className="audio-history-row" key={track.relativePath}>
                      <div className="audio-history-top">
                        <span className="mono-ellipsis">{track.filename}</span>
                        <a href={track.url} download={track.filename} className="btn btn-xs">
                          Download
                        </a>
                      </div>
                      {/* biome-ignore lint/a11y/useMediaCaption: archived instrumental music */}
                      <audio
                        controls
                        preload="none"
                        src={track.url}
                        style={{ width: "100%", height: 32 }}
                      />
                    </div>
                  ))}
                </div>
              </div>
            )}
          </section>
        </div>
      )}

      {/* VIDEO GENERATION */}
      {currentTab === "video" && (
        <div className="grid-studio-split">
          <section className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">Video Generation</h2>
                <p className="card-sub">
                  <code>video-gen</code> · Text-to-Video on L4/A100/G4 · POST /api/generate/video
                </p>
              </div>
              <span className={`badge ${videoSession ? "ok" : "accent"}`}>
                {sessionStatusLabel(sessions, "video-gen")}
              </span>
            </div>

            {videoError && (
              <div className="banner error" style={{ marginBottom: 12 }}>
                {videoError}
              </div>
            )}

            <form className="form-stack" onSubmit={(e) => void handleGenerateVideo(e)}>
              <div className="field">
                <label htmlFor="video-prompt">Video Prompt</label>
                <textarea
                  id="video-prompt"
                  className="textarea"
                  rows={4}
                  value={videoPrompt}
                  onChange={(e) => setVideoPrompt(e.target.value)}
                  placeholder="Describe motion, camera angle, lighting, and subject…"
                  required
                />
              </div>

              <div className="field">
                <label htmlFor="video-neg-prompt">Negative Prompt (optional)</label>
                <input
                  id="video-neg-prompt"
                  className="input"
                  value={videoNegPrompt}
                  onChange={(e) => setVideoNegPrompt(e.target.value)}
                  placeholder="blurry, distorted, low quality, flicker"
                />
              </div>

              <div className="form-row">
                <div className="field">
                  <label htmlFor="video-resolution">Resolution</label>
                  <select
                    id="video-resolution"
                    className="select"
                    value={videoResolution}
                    onChange={(e) => setVideoResolution(e.target.value)}
                  >
                    {VIDEO_RESOLUTIONS.map((res) => (
                      <option key={res} value={res}>
                        {res.replace("x", " × ")}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="field">
                  <label htmlFor="video-frames">Frames</label>
                  <select
                    id="video-frames"
                    className="select"
                    value={String(videoFrames)}
                    onChange={(e) =>
                      setVideoFrames(Number.parseInt(e.target.value, 10) || VIDEO_FRAME_COUNTS[1])
                    }
                  >
                    {VIDEO_FRAME_COUNTS.map((f) => (
                      <option key={f} value={f}>
                        {f} frames
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div className="field">
                <div className="field-label-row">
                  <label htmlFor="video-steps">Inference Steps</label>
                  <span className="badge">{videoSteps} steps</span>
                </div>
                <input
                  id="video-steps"
                  className="range-input"
                  type="range"
                  min={12}
                  max={30}
                  step={1}
                  value={videoSteps}
                  onChange={(e) => setVideoSteps(Number.parseInt(e.target.value, 10) || 18)}
                />
              </div>

              <button type="submit" className="btn btn-primary" disabled={videoLoading}>
                {videoLoading ? "Booting GPU & Rendering…" : "Generate Video"}
              </button>
            </form>

            <ColdStartProgress
              recipeId="video-gen"
              session={videoSession}
              isRequestActive={videoLoading}
            />
          </section>

          <section className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">Video Output</h3>
                <p className="card-sub">
                  Archived locally to <code>./outputs/videos/</code> as MP4.
                </p>
              </div>
              {videoResult && <span className="gpu-tag">{videoResult.gpu}</span>}
            </div>

            {videoResult ? (
              <div className="video-result-card">
                <div className="audio-result-head">
                  <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                    <span className="badge accent">{videoResult.frames} frames</span>
                    <span className="badge">{videoResult.fps} fps</span>
                    {videoResult.width > 0 && videoResult.height > 0 && (
                      <span className="badge">
                        {videoResult.width}×{videoResult.height}
                      </span>
                    )}
                    <span className="gpu-tag sm">{videoResult.gpu}</span>
                  </div>
                  <div style={{ display: "flex", gap: 6 }}>
                    <a
                      href={videoResult.url}
                      download={videoResult.filename}
                      className="btn btn-xs"
                    >
                      Download
                    </a>
                    <a
                      href={videoResult.url}
                      target="_blank"
                      rel="noreferrer"
                      className="btn btn-xs"
                    >
                      Open
                    </a>
                  </div>
                </div>
                <video
                  controls
                  loop
                  playsInline
                  muted
                  src={videoResult.url}
                  className="video-player"
                />
                <div className="artifact-copy-inline">
                  <span className="mono-ellipsis" title={videoResult.local_path}>
                    {videoResult.local_path}
                  </span>
                  <button
                    type="button"
                    className="btn btn-xs"
                    onClick={() => void copyValue("video-path", videoResult.local_path)}
                  >
                    {copiedKey === "video-path" ? "Copied" : "Copy"}
                  </button>
                </div>
              </div>
            ) : (
              <div className="empty-canvas">
                <VideoIcon size={28} />
                <strong>No video rendered yet</strong>
                <span className="card-sub">
                  Configure resolution and frame count on the left — rendered MP4 clips play inline.
                </span>
              </div>
            )}

            {archivedVideos.length > 0 && (
              <div style={{ marginTop: 16 }}>
                <div className="section-heading">Recent Videos on Disk</div>
                <div className="video-history-grid">
                  {archivedVideos.slice(0, 4).map((vid) => (
                    <div className="video-history-card" key={vid.relativePath}>
                      <video
                        controls
                        loop
                        playsInline
                        muted
                        preload="metadata"
                        src={vid.url}
                        className="video-history-player"
                      />
                      <div className="audio-history-top" style={{ padding: "6px 8px" }}>
                        <span className="mono-ellipsis" title={vid.filename}>
                          {vid.filename}
                        </span>
                        <a href={vid.url} download={vid.filename} className="btn btn-xs">
                          MP4
                        </a>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </section>
        </div>
      )}

      {/* VISION / VLM ANALYSIS */}
      {currentTab === "vision" && (
        <div className="grid-studio-split">
          <section className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">Vision Analysis (VLM)</h2>
                <p className="card-sub">
                  <code>vision-vlm</code> · Qwen-VL Multimodal on T4/L4/A100 · POST
                  /api/generate/vision
                </p>
              </div>
              <span className={`badge ${visionSession ? "ok" : "accent"}`}>
                {sessionStatusLabel(sessions, "vision-vlm")}
              </span>
            </div>

            {visionError && (
              <div className="banner error" style={{ marginBottom: 12 }}>
                {visionError}
              </div>
            )}

            <form className="form-stack" onSubmit={(e) => void handleAnalyzeImage(e)}>
              <div className="field">
                <label htmlFor="vision-file">Image Input (.png, .jpg, .webp)</label>
                <div
                  className={`dropzone ${visionDragOver ? "drag-over" : ""}`}
                  onDragOver={(e) => {
                    e.preventDefault();
                    setVisionDragOver(true);
                  }}
                  onDragLeave={() => setVisionDragOver(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setVisionDragOver(false);
                    const dropped = e.dataTransfer.files?.[0];
                    if (dropped) {
                      handleSelectVisionFile(dropped);
                    }
                  }}
                >
                  <input
                    ref={visionFileInputRef}
                    id="vision-file"
                    type="file"
                    accept="image/*,.png,.jpg,.jpeg,.webp"
                    style={{ display: "none" }}
                    onChange={(e) => {
                      const picked = e.target.files?.[0] ?? null;
                      handleSelectVisionFile(picked);
                    }}
                  />
                  {visionFile || visionSelectedPath ? (
                    <div className="vision-preview-wrap">
                      {visionPreviewUrl && (
                        <img
                          src={visionPreviewUrl}
                          alt={visionFile?.name ?? visionSelectedPath ?? "Selected preview"}
                          className="vision-preview-img"
                        />
                      )}
                      <div className="vision-preview-meta">
                        <strong className="mono-ellipsis">
                          {visionFile ? visionFile.name : visionSelectedPath}
                        </strong>
                        <div style={{ display: "flex", gap: 6, justifyContent: "center" }}>
                          <button
                            type="button"
                            className="btn btn-xs"
                            onClick={() => visionFileInputRef.current?.click()}
                          >
                            Replace image
                          </button>
                          <button
                            type="button"
                            className="btn btn-xs"
                            onClick={() => {
                              handleSelectVisionFile(null);
                              if (visionFileInputRef.current) visionFileInputRef.current.value = "";
                            }}
                          >
                            Clear
                          </button>
                        </div>
                      </div>
                    </div>
                  ) : (
                    <>
                      <EyeIcon size={22} />
                      <strong>Drop an image here to inspect</strong>
                      <span className="card-sub">Supports PNG, JPEG, WebP</span>
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => visionFileInputRef.current?.click()}
                      >
                        Browse Image
                      </button>
                    </>
                  )}
                </div>
              </div>

              {archivedImages.length > 0 && (
                <div className="field">
                  <span className="field-caption">Or pick a recently archived image</span>
                  <div className="vision-quickpick-grid">
                    {archivedImages.slice(0, 6).map((item) => {
                      const active = visionSelectedPath === item.localPath;
                      return (
                        <button
                          key={item.id}
                          type="button"
                          className={`vision-quickpick-btn ${active ? "active" : ""}`}
                          title={item.prompt}
                          onClick={() => handleSelectArchivedVisionImage(item)}
                        >
                          <img src={item.src} alt={item.prompt} />
                          <span className="mono-ellipsis">{item.prompt}</span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              <div className="field">
                <label htmlFor="vision-prompt">Question / Prompt</label>
                <textarea
                  id="vision-prompt"
                  className="textarea"
                  rows={3}
                  value={visionPrompt}
                  onChange={(e) => setVisionPrompt(e.target.value)}
                  required
                />
                <div className="preset-row">
                  {VISION_PROMPT_CHIPS.map((chip) => (
                    <button
                      key={chip.label}
                      type="button"
                      className={`preset-chip ${visionPrompt === chip.prompt ? "active" : ""}`}
                      onClick={() => setVisionPrompt(chip.prompt)}
                    >
                      {chip.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="field">
                <label htmlFor="vision-model">Vision Model</label>
                <select
                  id="vision-model"
                  className="select"
                  value={visionModel}
                  onChange={(e) => setVisionModel(e.target.value)}
                >
                  {VISION_MODELS.map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
              </div>

              <button
                type="submit"
                className="btn btn-primary"
                disabled={visionLoading || (!visionFile && !visionSelectedPath)}
              >
                {visionLoading ? "Booting GPU & Analyzing…" : "Analyze Image"}
              </button>
            </form>

            <ColdStartProgress
              recipeId="vision-vlm"
              session={visionSession}
              isRequestActive={visionLoading}
            />
          </section>

          <section className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">VLM Analysis</h3>
                <p className="card-sub">Multimodal response from GPU Vision-Language model.</p>
              </div>
              {visionResult && (
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => void copyValue("vision-text", visionResult.text)}
                >
                  {copiedKey === "vision-text" ? (
                    <>
                      <CheckIcon size={13} />
                      <span>Copied!</span>
                    </>
                  ) : (
                    <>
                      <CopyIcon size={13} />
                      <span>Copy Response</span>
                    </>
                  )}
                </button>
              )}
            </div>

            {visionResult ? (
              <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
                  <span className="gpu-tag sm">{visionResult.gpu}</span>
                  <span className="badge accent">{visionResult.model}</span>
                  {visionResult.width > 0 && visionResult.height > 0 && (
                    <span className="badge">
                      {visionResult.width}×{visionResult.height}
                    </span>
                  )}
                  {visionResult.elapsed_sec > 0 && (
                    <span className="badge">{visionResult.elapsed_sec.toFixed(1)}s</span>
                  )}
                </div>
                <div className="transcript-box vision-response-box">{visionResult.text}</div>
              </div>
            ) : (
              <div className="empty-canvas">
                <EyeIcon size={28} />
                <strong>No image analyzed yet</strong>
                <span className="card-sub">
                  Upload a screenshot, photo, or archived image to run OCR, UI audits, or visual QA.
                </span>
              </div>
            )}
          </section>
        </div>
      )}

      {/* VOICE TTS */}
      {currentTab === "tts" && (
        <div className="grid-studio-split">
          <section className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">Voice TTS</h2>
                <p className="card-sub">
                  <code>voice-tts</code> · Kokoro-82M on T4 (1.24 CU/hr) · POST /v1/audio/speech
                </p>
              </div>
              <span className={`badge ${ttsSession ? "ok" : "accent"}`}>
                {sessionStatusLabel(sessions, "voice-tts")}
              </span>
            </div>

            {ttsError && (
              <div className="banner error" style={{ marginBottom: 12 }}>
                {ttsError}
              </div>
            )}

            <form className="form-stack" onSubmit={(e) => void handleGenerateSpeech(e)}>
              <div className="field">
                <label htmlFor="tts-input">Text to Synthesize</label>
                <textarea
                  id="tts-input"
                  className="textarea"
                  rows={4}
                  value={ttsText}
                  onChange={(e) => setTtsText(e.target.value)}
                  required
                />
              </div>

              <div className="field">
                <label htmlFor="tts-voice-grid">Voice</label>
                <div className="voice-grid" id="tts-voice-grid">
                  {VOICE_OPTIONS.map((v) => (
                    <button
                      key={v.id}
                      type="button"
                      className={`voice-card ${ttsVoice === v.id ? "active" : ""}`}
                      onClick={() => setTtsVoice(v.id)}
                    >
                      <strong>{v.name}</strong>
                      <span>{v.meta}</span>
                    </button>
                  ))}
                </div>
              </div>

              <div className="field">
                <div className="field-label-row">
                  <label htmlFor="tts-speed">Playback Speed</label>
                  <span className="badge">{ttsSpeed}x</span>
                </div>
                <input
                  id="tts-speed"
                  className="range-input"
                  type="range"
                  min="0.5"
                  max="2.0"
                  step="0.1"
                  value={ttsSpeed}
                  onChange={(e) => setTtsSpeed(e.target.value)}
                />
              </div>

              <button type="submit" className="btn btn-primary" disabled={ttsLoading}>
                {ttsLoading ? "Booting GPU & Synthesizing…" : "Synthesize Speech"}
              </button>
            </form>

            <ColdStartProgress
              recipeId="voice-tts"
              session={ttsSession}
              isRequestActive={ttsLoading}
            />
          </section>

          <section className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">Audio Output</h3>
                <p className="card-sub">Play generated speech or send directly to Whisper STT.</p>
              </div>
            </div>

            {speech ? (
              <div className="audio-result-card">
                <div className="audio-result-head">
                  <strong>Latest Clip ({ttsVoice})</strong>
                  {speech.localPath && (
                    <button
                      type="button"
                      className="btn btn-xs"
                      onClick={() => {
                        setSttFile(null);
                        setSttFilePath(speech.localPath ?? "");
                        setTab("stt");
                      }}
                    >
                      Send to Whisper STT →
                    </button>
                  )}
                </div>
                {/* biome-ignore lint/a11y/useMediaCaption: synthetic TTS audio clip */}
                <audio controls src={speech.blobUrl} style={{ width: "100%" }} />
                {speech.localPath && (
                  <div className="artifact-copy-inline">
                    <span className="mono-ellipsis" title={speech.localPath}>
                      {speech.localPath}
                    </span>
                    <button
                      type="button"
                      className="btn btn-xs"
                      onClick={() => void copyValue("tts-path", speech.localPath ?? "")}
                    >
                      {copiedKey === "tts-path" ? "Copied" : "Copy"}
                    </button>
                  </div>
                )}
              </div>
            ) : (
              <div className="empty-canvas">
                <AudioWaveIcon size={28} />
                <strong>Ready to synthesize</strong>
                <span className="card-sub">
                  Pick a voice and hit Synthesize Speech — archived WAV clips appear here.
                </span>
              </div>
            )}

            {archivedAudio.length > 0 && (
              <div style={{ marginTop: 16 }}>
                <div className="section-heading">Recent Clips on Disk</div>
                <div className="mini-list">
                  {archivedAudio.slice(0, 4).map((clip) => (
                    <div className="audio-history-row" key={clip.relativePath}>
                      <div className="audio-history-top">
                        <span className="mono-ellipsis">{clip.filename}</span>
                        <button
                          type="button"
                          className="btn btn-xs"
                          onClick={() => {
                            setSttFile(null);
                            setSttFilePath(clip.localPath);
                            setTab("stt");
                          }}
                        >
                          Transcribe
                        </button>
                      </div>
                      {/* biome-ignore lint/a11y/useMediaCaption: archived synthetic audio */}
                      <audio
                        controls
                        preload="none"
                        src={clip.url}
                        style={{ width: "100%", height: 32 }}
                      />
                    </div>
                  ))}
                </div>
              </div>
            )}
          </section>
        </div>
      )}

      {/* WHISPER STT */}
      {currentTab === "stt" && (
        <div className="grid-studio-split">
          <section className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">Whisper STT</h2>
                <p className="card-sub">
                  <code>whisper-stt</code> · GPU Whisper on T4/L4 (1.24 CU/hr) · POST
                  /v1/audio/transcriptions
                </p>
              </div>
              <span className={`badge ${sttSession ? "ok" : "accent"}`}>
                {sessionStatusLabel(sessions, "whisper-stt")}
              </span>
            </div>

            {sttError && (
              <div className="banner error" style={{ marginBottom: 12 }}>
                {sttError}
              </div>
            )}

            <form className="form-stack" onSubmit={(e) => void handleTranscribeAudio(e)}>
              <div className="field">
                <label htmlFor="stt-file">Audio File (.wav, .mp3, .m4a, .ogg, .flac)</label>
                <div
                  className={`dropzone ${sttDragOver ? "drag-over" : ""}`}
                  onDragOver={(e) => {
                    e.preventDefault();
                    setSttDragOver(true);
                  }}
                  onDragLeave={() => setSttDragOver(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setSttDragOver(false);
                    const dropped = e.dataTransfer.files?.[0];
                    if (dropped) {
                      setSttFile(dropped);
                      setSttError(null);
                    }
                  }}
                >
                  <input
                    ref={fileInputRef}
                    id="stt-file"
                    type="file"
                    accept=".wav,.mp3,.m4a,.ogg,.flac,audio/*"
                    style={{ display: "none" }}
                    onChange={(e) => {
                      const picked = e.target.files?.[0] ?? null;
                      setSttFile(picked);
                      setSttError(null);
                    }}
                  />
                  {sttFile ? (
                    <>
                      <strong>{sttFile.name}</strong>
                      <span className="card-sub">{(sttFile.size / 1024).toFixed(1)} KB</span>
                      <div style={{ display: "flex", gap: 6 }}>
                        <button
                          type="button"
                          className="btn btn-xs"
                          onClick={() => fileInputRef.current?.click()}
                        >
                          Replace file
                        </button>
                        <button
                          type="button"
                          className="btn btn-xs"
                          onClick={() => {
                            setSttFile(null);
                            if (fileInputRef.current) fileInputRef.current.value = "";
                          }}
                        >
                          Clear file
                        </button>
                      </div>
                    </>
                  ) : (
                    <>
                      <MicIcon size={22} />
                      <strong>Drop an audio file here</strong>
                      <span className="card-sub">Supports .wav, .mp3, .m4a, .ogg, .flac</span>
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => fileInputRef.current?.click()}
                      >
                        Browse Audio File
                      </button>
                    </>
                  )}
                </div>
              </div>

              <div className="field">
                <label htmlFor="stt-filepath">Or Local Audio File Path</label>
                <input
                  id="stt-filepath"
                  className="input"
                  value={sttFilePath}
                  onChange={(e) => {
                    setSttFilePath(e.target.value);
                    setSttError(null);
                  }}
                  placeholder="./outputs/voice-sample.wav"
                />
              </div>

              <div className="form-row">
                <div className="field">
                  <label htmlFor="stt-language">Language Code (optional)</label>
                  <input
                    id="stt-language"
                    className="input"
                    value={sttLanguage}
                    onChange={(e) => setSttLanguage(e.target.value)}
                    placeholder="auto (e.g. en, es, fr)"
                  />
                </div>
                <div className="field">
                  <label htmlFor="stt-prompt">Prompt Hint (optional)</label>
                  <input
                    id="stt-prompt"
                    className="input"
                    value={sttPrompt}
                    onChange={(e) => setSttPrompt(e.target.value)}
                    placeholder="Domain vocabulary…"
                  />
                </div>
              </div>

              <button
                type="submit"
                className="btn btn-primary"
                disabled={sttLoading || (!sttFile && !sttFilePath.trim())}
              >
                {sttLoading ? "Booting GPU & Transcribing…" : "Transcribe Audio"}
              </button>
            </form>

            <ColdStartProgress
              recipeId="whisper-stt"
              session={sttSession}
              isRequestActive={sttLoading}
            />
          </section>

          <section className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">Transcript</h3>
                <p className="card-sub">Copy or archive results directly from GPU Whisper.</p>
              </div>
              {transcript && (
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => void copyValue("transcript", transcript.text)}
                >
                  {copiedKey === "transcript" ? (
                    <>
                      <CheckIcon size={13} />
                      <span>Copied!</span>
                    </>
                  ) : (
                    <>
                      <CopyIcon size={13} />
                      <span>Copy Transcript</span>
                    </>
                  )}
                </button>
              )}
            </div>

            {transcript ? (
              <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                  {transcript.language && (
                    <span className="badge accent">Language: {transcript.language}</span>
                  )}
                  {typeof transcript.duration === "number" && (
                    <span className="badge">{transcript.duration.toFixed(1)}s</span>
                  )}
                  <span className="badge">
                    {transcript.text.trim().split(/\s+/).filter(Boolean).length} words
                  </span>
                </div>
                <div className="transcript-box">{transcript.text}</div>
                {transcript.local_path && (
                  <div className="artifact-copy-inline">
                    <span className="mono-ellipsis" title={transcript.local_path}>
                      Archived: {transcript.local_path}
                    </span>
                    <button
                      type="button"
                      className="btn btn-xs"
                      onClick={() => void copyValue("stt-path", transcript.local_path ?? "")}
                    >
                      {copiedKey === "stt-path" ? "Copied!" : "Copy Path"}
                    </button>
                  </div>
                )}
              </div>
            ) : (
              <div className="empty-canvas">
                <MicIcon size={28} />
                <strong>No transcript yet</strong>
                <span className="card-sub">
                  Drop an audio file or send a clip from Voice TTS to transcribe on GPU.
                </span>
              </div>
            )}
          </section>
        </div>
      )}

      {/* LLM CHAT — Streaming OpenAI Chat Workspace */}
      {currentTab === "chat" && (
        <section className="card chat-workspace-card">
          <div className="card-header" style={{ marginBottom: 0 }}>
            <div>
              <h2 className="card-title">Open LLM Chat</h2>
              <p className="card-sub">
                <code>llm-serve</code> · Streaming OpenAI <code>/v1/chat/completions</code> ·
                T4/L4/A100/G4
              </p>
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
              <span className={`badge ${chatSession ? "ok" : "accent"}`}>
                {sessionStatusLabel(sessions, "llm-serve")}
              </span>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setMessages([])}
                disabled={messages.length === 0 || chatLoading}
              >
                Clear Thread
              </button>
            </div>
          </div>

          <div className="chat-model-bar">
            <label htmlFor="chat-model-select" className="chat-model-label">
              Model
            </label>
            <select
              id="chat-model-select"
              className="select chat-model-select"
              value={chatModelSelect}
              onChange={(e) => setChatModelSelect(e.target.value)}
            >
              <optgroup label="Standard Models">
                {CHAT_STANDARD_MODELS.map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
              </optgroup>
              <optgroup label="Abliterated / Uncensored">
                {CHAT_ABLITERATED_MODELS.map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
              </optgroup>
              <optgroup label="Custom">
                <option value={CUSTOM_MODEL_SENTINEL}>Custom HF model…</option>
              </optgroup>
            </select>

            {chatModelSelect === CUSTOM_MODEL_SENTINEL && (
              <input
                id="chat-model-input"
                className="input input-compact"
                style={{ maxWidth: 320 }}
                value={customChatModel}
                onChange={(e) => setCustomChatModel(e.target.value)}
                placeholder="org/repo-name (e.g. mistralai/Mistral-7B-Instruct-v0.3)"
                aria-label="Custom Hugging Face model ID"
              />
            )}
          </div>

          {chatError && <div className="banner error">{chatError}</div>}

          <ColdStartProgress
            recipeId="llm-serve"
            session={chatSession}
            isRequestActive={chatLoading}
          />

          <div className="chat-thread-full">
            {messages.length === 0 ? (
              <div className="empty-canvas">
                <MessageIcon size={28} />
                <strong>Start a streaming conversation on Colab GPU</strong>
                <span className="card-sub">
                  Pick any standard, abliterated, or custom Hugging Face model — tokens stream live
                  over SSE from <code>http://127.0.0.1:7860/v1</code>.
                </span>
              </div>
            ) : (
              messages.map((m, idx) => (
                <div key={`${m.role}-${idx}`} className={`chat-bubble-wrap ${m.role}`}>
                  <div className={`chat-msg ${m.role}`}>
                    <div className="chat-msg-role">
                      {m.role === "user" ? "You" : effectiveChatModel.split("/").pop()}
                    </div>
                    <div>
                      {m.content ||
                        (chatLoading && idx === messages.length - 1 ? "Streaming…" : "")}
                    </div>
                  </div>
                </div>
              ))
            )}
            <div ref={chatBottomRef} />
          </div>

          <form className="chat-composer" onSubmit={(e) => void handleSendChat(e)}>
            <input
              className="input"
              value={chatInput}
              onChange={(e) => setChatInput(e.target.value)}
              placeholder="Ask the GPU-hosted model anything…"
              aria-label="Chat message"
            />
            {chatLoading ? (
              <button type="button" className="btn btn-danger" onClick={handleStopChat}>
                <StopIcon size={12} />
                <span>Stop</span>
              </button>
            ) : (
              <button type="submit" className="btn btn-primary" disabled={!chatInput.trim()}>
                Send
              </button>
            )}
          </form>
        </section>
      )}

      {/* Lightbox Modal for Image Preview */}
      {lightbox && (
        <div
          className="modal-backdrop"
          onClick={(e) => {
            if (e.target === e.currentTarget) setLightbox(null);
          }}
          onKeyDown={(e) => {
            if (e.key === "Escape") setLightbox(null);
          }}
        >
          <dialog open className="lightbox-dialog" aria-modal="true" aria-label="Image preview">
            <div className="lightbox-head">
              <strong className="mono-ellipsis">{lightbox.prompt}</strong>
              <button
                type="button"
                className="icon-btn"
                onClick={() => setLightbox(null)}
                aria-label="Close preview"
              >
                <XIcon size={16} />
              </button>
            </div>
            <img src={lightbox.src} alt={lightbox.prompt} className="lightbox-img" />
            {lightbox.localPath && (
              <div className="lightbox-foot">
                <code className="mono-ellipsis">{lightbox.localPath}</code>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => void copyValue("lb-path", lightbox.localPath ?? "")}
                >
                  {copiedKey === "lb-path" ? "Copied!" : "Copy Local Path"}
                </button>
              </div>
            )}
          </dialog>
        </div>
      )}
    </div>
  );
}
