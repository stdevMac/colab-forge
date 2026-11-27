import { useEffect, useRef, useState } from "react";
import {
  type ArchivedOutputItem,
  type ChatMessage,
  type SessionRecord,
  type SpeechResult,
  type TranscriptionResult,
  fetchOutputs,
  fileToBase64,
  generateImage,
  generateSpeech,
  sendChatCompletion,
  transcribeAudio,
} from "../api";
import { ColdStartProgress } from "./ColdStartProgress";
import {
  AudioWaveIcon,
  CheckIcon,
  CopyIcon,
  ImageIcon,
  MessageIcon,
  MicIcon,
  XIcon,
} from "./Icons";

export type GenAiSubTab = "image" | "tts" | "stt" | "chat";

interface GenAiStudioProps {
  sessions: SessionRecord[];
  onRefresh: () => Promise<void>;
  activeSubTab?: GenAiSubTab;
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

const CHAT_PRESETS = [
  "Qwen/Qwen2.5-0.5B-Instruct",
  "Qwen/Qwen2.5-3B-Instruct",
  "Qwen/Qwen2.5-7B-Instruct",
];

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
  onSubTabChange,
}: GenAiStudioProps) {
  const [internalTab, setInternalTab] = useState<GenAiSubTab>("image");
  const currentTab = activeSubTab ?? internalTab;
  const setTab = (next: GenAiSubTab) => {
    setInternalTab(next);
    onSubTabChange?.(next);
  };

  // Archived outputs from disk
  const [archived, setArchived] = useState<ArchivedOutputItem[]>([]);

  // Image state
  const [imgPrompt, setImgPrompt] = useState(
    "A cinematic editorial photo of a glowing GPU forge in a minimalist studio",
  );
  const [imgSize, setImgSize] = useState("1024x1024");
  const [imgLoading, setImgLoading] = useState(false);
  const [imgError, setImgError] = useState<string | null>(null);
  const [gallery, setGallery] = useState<GalleryItem[]>([]);
  const [lightbox, setLightbox] = useState<GalleryItem | null>(null);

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
  const [chatModel, setChatModel] = useState("Qwen/Qwen2.5-0.5B-Instruct");
  const [chatInput, setChatInput] = useState("");
  const [chatLoading, setChatLoading] = useState(false);
  const [chatError, setChatError] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const chatBottomRef = useRef<HTMLDivElement | null>(null);

  const anyLoading = imgLoading || ttsLoading || sttLoading || chatLoading;

  useEffect(() => {
    void fetchOutputs(24)
      .then(setArchived)
      .catch(() => {});
  }, []);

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

  const imgSession = findActiveSession(sessions, "image-flux");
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

  async function copyValue(key: string, value: string) {
    try {
      await navigator.clipboard.writeText(value);
      setCopiedKey(key);
      window.setTimeout(() => setCopiedKey(null), 1600);
    } catch {
      // Clipboard API unavailable
    }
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
      await onRefresh();
    } catch (err: unknown) {
      setImgError(err instanceof Error ? err.message : String(err));
    } finally {
      setImgLoading(false);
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
      await onRefresh();
    } catch (err: unknown) {
      setSttError(err instanceof Error ? err.message : String(err));
    } finally {
      setSttLoading(false);
    }
  }

  async function handleSendChat(e: React.FormEvent) {
    e.preventDefault();
    if (!chatInput.trim()) return;
    const nextMessages: ChatMessage[] = [...messages, { role: "user", content: chatInput.trim() }];
    setMessages(nextMessages);
    setChatInput("");
    setChatLoading(true);
    setChatError(null);
    try {
      const reply = await sendChatCompletion({
        model: chatModel.trim() || "Qwen/Qwen2.5-0.5B-Instruct",
        messages: nextMessages,
      });
      setMessages((prev) => [...prev, { role: "assistant", content: reply }]);
      await onRefresh();
    } catch (err: unknown) {
      setChatError(err instanceof Error ? err.message : String(err));
    } finally {
      setChatLoading(false);
    }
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
      {/* Focused Sub-Workspace Switcher */}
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

      {/* LLM CHAT — Full-Height Modern Chat Workspace (Zero Empty Void!) */}
      {currentTab === "chat" && (
        <section className="card chat-workspace-card">
          <div className="card-header" style={{ marginBottom: 0 }}>
            <div>
              <h2 className="card-title">Open LLM Chat</h2>
              <p className="card-sub">
                <code>llm-serve</code> · OpenAI-compatible <code>/v1/chat/completions</code> ·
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
                disabled={messages.length === 0}
              >
                Clear Thread
              </button>
            </div>
          </div>

          <div className="chat-model-bar">
            <label htmlFor="chat-model-input" className="chat-model-label">
              Model
            </label>
            <input
              id="chat-model-input"
              className="input input-compact"
              style={{ maxWidth: 280 }}
              value={chatModel}
              onChange={(e) => setChatModel(e.target.value)}
              placeholder="Hugging Face model ID"
            />
            <div className="preset-row" style={{ marginTop: 0 }}>
              {CHAT_PRESETS.map((m) => (
                <button
                  key={m}
                  type="button"
                  className={`preset-chip ${chatModel === m ? "active" : ""}`}
                  onClick={() => setChatModel(m)}
                >
                  {m.split("/")[1]}
                </button>
              ))}
            </div>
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
                <strong>Start a conversation on Colab GPU</strong>
                <span className="card-sub">
                  Your local <code>http://127.0.0.1:7860/v1</code> OpenAI endpoint powers this chat
                  and any external coding harness.
                </span>
              </div>
            ) : (
              messages.map((m, idx) => (
                <div key={`${m.role}-${idx}`} className={`chat-bubble-wrap ${m.role}`}>
                  <div className={`chat-msg ${m.role}`}>
                    <div className="chat-msg-role">
                      {m.role === "user" ? "You" : chatModel.split("/").pop()}
                    </div>
                    <div>{m.content}</div>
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
            <button
              type="submit"
              className="btn btn-primary"
              disabled={chatLoading || !chatInput.trim()}
            >
              {chatLoading ? "Thinking…" : "Send"}
            </button>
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
