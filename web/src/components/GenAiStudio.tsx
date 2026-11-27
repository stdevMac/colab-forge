import { useEffect, useRef, useState } from "react";
import {
  type ChatMessage,
  type SessionRecord,
  type SpeechResult,
  type TranscriptionResult,
  fileToBase64,
  generateImage,
  generateSpeech,
  sendChatCompletion,
  transcribeAudio,
} from "../api";
import { ColdStartProgress } from "./ColdStartProgress";

interface GenAiStudioProps {
  sessions: SessionRecord[];
  onRefresh: () => Promise<void>;
}

interface GalleryItem {
  id: string;
  prompt: string;
  src: string;
  localPath?: string;
}

function findActiveSession(sessions: SessionRecord[], recipeId: string): SessionRecord | undefined {
  return sessions.find(
    (item) => item.recipeId === recipeId && item.status !== "stopped" && item.status !== "error",
  );
}

function sessionStatusLabel(sessions: SessionRecord[], recipeId: string): string {
  const s = findActiveSession(sessions, recipeId);
  if (!s) return "Cold (will lazy-boot on request)";
  return `${s.gpu} · ${s.status}${s.stage ? ` (${s.stage})` : ""}`;
}

export function GenAiStudio({ sessions, onRefresh }: GenAiStudioProps) {
  // Image state
  const [imgPrompt, setImgPrompt] = useState(
    "A cinematic editorial photo of a glowing GPU forge in a minimalist studio",
  );
  const [imgSize, setImgSize] = useState("1024x1024");
  const [imgLoading, setImgLoading] = useState(false);
  const [imgError, setImgError] = useState<string | null>(null);
  const [gallery, setGallery] = useState<GalleryItem[]>([]);

  // Voice TTS state
  const [ttsText, setTtsText] = useState(
    "Hello from colab-forge! Running Kokoro text-to-speech on an on-demand Colab GPU.",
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
  const [copiedSttKey, setCopiedSttKey] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // LLM Chat state
  const [chatModel, setChatModel] = useState("Qwen/Qwen2.5-7B-Instruct");
  const [chatInput, setChatInput] = useState("");
  const [chatLoading, setChatLoading] = useState(false);
  const [chatError, setChatError] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);

  const anyLoading = imgLoading || ttsLoading || sttLoading || chatLoading;

  // Poll status more frequently while a request is cold-starting a GPU
  useEffect(() => {
    if (!anyLoading) return;
    const id = window.setInterval(() => {
      void onRefresh();
    }, 2000);
    return () => window.clearInterval(id);
  }, [anyLoading, onRefresh]);

  const imgSession = findActiveSession(sessions, "image-flux");
  const ttsSession = findActiveSession(sessions, "voice-tts");
  const sttSession = findActiveSession(sessions, "whisper-stt");
  const chatSession = findActiveSession(sessions, "llm-serve");

  async function copySttText(key: string, value: string) {
    try {
      await navigator.clipboard.writeText(value);
      setCopiedSttKey(key);
      window.setTimeout(() => setCopiedSttKey(null), 1600);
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
        model: chatModel.trim() || "Qwen/Qwen2.5-7B-Instruct",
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

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      <div className="grid-equal">
        {/* Image Generator */}
        <section className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Image Generation (image-flux)</h2>
              <p className="card-sub">POST /v1/images/generations · L4/A100/T4</p>
            </div>
            <span className="badge accent">{sessionStatusLabel(sessions, "image-flux")}</span>
          </div>

          {imgError && (
            <div className="banner error" style={{ marginBottom: 10 }}>
              {imgError}
            </div>
          )}

          <form className="form-stack" onSubmit={(e) => void handleGenerateImage(e)}>
            <div className="field">
              <label htmlFor="img-prompt">Prompt</label>
              <textarea
                id="img-prompt"
                className="textarea"
                value={imgPrompt}
                onChange={(e) => setImgPrompt(e.target.value)}
                required
              />
            </div>
            <div className="form-row">
              <div className="field">
                <label htmlFor="img-size">Resolution</label>
                <select
                  id="img-size"
                  className="select"
                  value={imgSize}
                  onChange={(e) => setImgSize(e.target.value)}
                >
                  <option value="1024x1024">1024 × 1024</option>
                  <option value="768x768">768 × 768</option>
                  <option value="512x512">512 × 512</option>
                </select>
              </div>
              <div className="field" style={{ justifyContent: "flex-end" }}>
                <button type="submit" className="btn btn-primary" disabled={imgLoading}>
                  {imgLoading ? "Booting / Generating..." : "Generate Image"}
                </button>
              </div>
            </div>
          </form>

          <ColdStartProgress
            recipeId="image-flux"
            session={imgSession}
            isRequestActive={imgLoading}
          />

          {gallery.length > 0 && (
            <div className="image-gallery">
              {gallery.map((item) => (
                <div className="image-card" key={item.id}>
                  <img src={item.src} alt={item.prompt} />
                  <div className="image-card-meta">
                    <div style={{ marginBottom: 4 }}>{item.prompt}</div>
                    {item.localPath && <div className="mono-truncate">{item.localPath}</div>}
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>

        {/* Voice TTS */}
        <section className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Voice TTS (voice-tts)</h2>
              <p className="card-sub">POST /v1/audio/speech · Kokoro on T4 (1.24 CU/hr)</p>
            </div>
            <span className="badge accent">{sessionStatusLabel(sessions, "voice-tts")}</span>
          </div>

          {ttsError && (
            <div className="banner error" style={{ marginBottom: 10 }}>
              {ttsError}
            </div>
          )}

          <form className="form-stack" onSubmit={(e) => void handleGenerateSpeech(e)}>
            <div className="field">
              <label htmlFor="tts-input">Text to Synthesize</label>
              <textarea
                id="tts-input"
                className="textarea"
                value={ttsText}
                onChange={(e) => setTtsText(e.target.value)}
                required
              />
            </div>
            <div className="form-row">
              <div className="field">
                <label htmlFor="tts-voice">Voice</label>
                <select
                  id="tts-voice"
                  className="select"
                  value={ttsVoice}
                  onChange={(e) => setTtsVoice(e.target.value)}
                >
                  <option value="af_heart">af_heart (US Female)</option>
                  <option value="af_bella">af_bella (US Female)</option>
                  <option value="am_adam">am_adam (US Male)</option>
                  <option value="bf_emma">bf_emma (UK Female)</option>
                </select>
              </div>
              <div className="field">
                <label htmlFor="tts-speed">Speed ({ttsSpeed}x)</label>
                <input
                  id="tts-speed"
                  className="input"
                  type="range"
                  min="0.5"
                  max="2.0"
                  step="0.1"
                  value={ttsSpeed}
                  onChange={(e) => setTtsSpeed(e.target.value)}
                />
              </div>
            </div>
            <button type="submit" className="btn btn-primary" disabled={ttsLoading}>
              {ttsLoading ? "Booting / Synthesizing..." : "Synthesize Speech"}
            </button>
          </form>

          <ColdStartProgress
            recipeId="voice-tts"
            session={ttsSession}
            isRequestActive={ttsLoading}
          />

          {speech && (
            <div style={{ marginTop: 14, display: "flex", flexDirection: "column", gap: 6 }}>
              {/* biome-ignore lint/a11y/useMediaCaption: synthetic TTS audio clip */}
              <audio controls src={speech.blobUrl} style={{ width: "100%" }} />
              {speech.localPath && (
                <div className="mono-truncate">Saved locally: {speech.localPath}</div>
              )}
            </div>
          )}
        </section>
      </div>

      <div className="grid-equal">
        {/* Audio Transcription (Whisper STT) */}
        <section className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Whisper STT (Audio Transcription)</h2>
              <p className="card-sub">POST /v1/audio/transcriptions · T4/L4 (faster-whisper)</p>
            </div>
            <span className="badge accent">{sessionStatusLabel(sessions, "whisper-stt")}</span>
          </div>

          {sttError && (
            <div className="banner error" style={{ marginBottom: 10 }}>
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
                  placeholder="Domain vocabulary or context..."
                />
              </div>
            </div>

            <button
              type="submit"
              className="btn btn-primary"
              disabled={sttLoading || (!sttFile && !sttFilePath.trim())}
            >
              {sttLoading ? "Booting / Transcribing..." : "Transcribe Audio"}
            </button>
          </form>

          <ColdStartProgress
            recipeId="whisper-stt"
            session={sttSession}
            isRequestActive={sttLoading}
          />

          {transcript && (
            <div style={{ marginTop: 14, display: "flex", flexDirection: "column", gap: 8 }}>
              <div className="chart-meta" style={{ marginBottom: 0 }}>
                <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                  <strong>Transcript</strong>
                  {transcript.language && <span className="badge">{transcript.language}</span>}
                  {typeof transcript.duration === "number" && (
                    <span className="badge">{transcript.duration.toFixed(1)}s</span>
                  )}
                </div>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => void copySttText("transcript", transcript.text)}
                >
                  {copiedSttKey === "transcript" ? "Copied!" : "Copy Transcript"}
                </button>
              </div>
              <div className="transcript-box">{transcript.text}</div>
              {transcript.local_path && (
                <div className="artifact-copy-inline">
                  <span className="mono-truncate">Archived: {transcript.local_path}</span>
                  <button
                    type="button"
                    className="btn btn-xs"
                    onClick={() => void copySttText("path", transcript.local_path ?? "")}
                  >
                    {copiedSttKey === "path" ? "Copied!" : "Copy Path"}
                  </button>
                </div>
              )}
            </div>
          )}
        </section>

        {/* Quick LLM Chat */}
        <section className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Quick LLM Chat (llm-serve)</h2>
              <p className="card-sub">POST /v1/chat/completions · OpenAI-compatible vLLM worker</p>
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <span className="badge accent">{sessionStatusLabel(sessions, "llm-serve")}</span>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setMessages([])}
                disabled={messages.length === 0}
              >
                Clear
              </button>
            </div>
          </div>

          {chatError && (
            <div className="banner error" style={{ marginBottom: 10 }}>
              {chatError}
            </div>
          )}

          <div className="chat-thread">
            {messages.length === 0 ? (
              <span className="card-sub">
                Send a message below to test your Colab-hosted OpenAI chat endpoint.
              </span>
            ) : (
              messages.map((m, idx) => (
                <div key={`${m.role}-${idx}`} className={`chat-msg ${m.role}`}>
                  {m.content}
                </div>
              ))
            )}
          </div>

          <form
            onSubmit={(e) => void handleSendChat(e)}
            style={{ display: "flex", gap: 8, flexWrap: "wrap" }}
          >
            <input
              className="input"
              style={{ width: 220 }}
              value={chatModel}
              onChange={(e) => setChatModel(e.target.value)}
              aria-label="Model ID"
              placeholder="Model ID"
            />
            <input
              className="input"
              style={{ flex: 1, minWidth: 180 }}
              value={chatInput}
              onChange={(e) => setChatInput(e.target.value)}
              placeholder="Ask the GPU-hosted model anything..."
              aria-label="Chat message"
            />
            <button type="submit" className="btn btn-primary" disabled={chatLoading}>
              {chatLoading ? "Thinking..." : "Send"}
            </button>
          </form>

          <ColdStartProgress
            recipeId="llm-serve"
            session={chatSession}
            isRequestActive={chatLoading}
          />
        </section>
      </div>
    </div>
  );
}
