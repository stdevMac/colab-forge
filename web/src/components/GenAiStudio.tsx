import { useState } from "react";
import {
  type ChatMessage,
  type SessionRecord,
  type SpeechResult,
  generateImage,
  generateSpeech,
  sendChatCompletion,
} from "../api";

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

function sessionStatusLabel(sessions: SessionRecord[], recipeId: string): string {
  const s = sessions.find((item) => item.recipeId === recipeId && item.status !== "stopped");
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

  // LLM Chat state
  const [chatModel, setChatModel] = useState("Qwen/Qwen2.5-7B-Instruct");
  const [chatInput, setChatInput] = useState("");
  const [chatLoading, setChatLoading] = useState(false);
  const [chatError, setChatError] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);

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

          {imgLoading && (
            <div className="banner info" style={{ marginTop: 12 }}>
              Cold-starting GPU if idle (usually 20–45s first run, &lt;5s while warm)...
            </div>
          )}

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
            style={{ flex: 1, minWidth: 220 }}
            value={chatInput}
            onChange={(e) => setChatInput(e.target.value)}
            placeholder="Ask the GPU-hosted model anything..."
            aria-label="Chat message"
          />
          <button type="submit" className="btn btn-primary" disabled={chatLoading}>
            {chatLoading ? "Thinking..." : "Send"}
          </button>
        </form>
      </section>
    </div>
  );
}
