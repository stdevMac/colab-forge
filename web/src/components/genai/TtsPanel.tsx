import { memo, useEffect, useRef, useState } from "react";
import {
  type ArchivedOutputItem,
  type SessionRecord,
  type SpeechResult,
  generateSpeech,
  isSafeOutputUrl,
} from "../../api";
import { ColdStartProgress } from "../ColdStartProgress";
import { ErrorBanner } from "../ErrorBanner";
import { ForgeSelect, type ForgeSelectOption } from "../ForgeSelect";
import { AudioWaveIcon } from "../Icons";
import {
  KOKORO_VOICES,
  TTS_MODELS,
  isSubmitShortcut,
  modelToSelectOption,
  sessionStatusLabel,
} from "./ModelCatalog";
import { ModelFormulaStrip } from "./ModelFormulaStrip";

const TTS_MODEL_OPTIONS: readonly ForgeSelectOption[] = TTS_MODELS.map((m) =>
  modelToSelectOption(m),
);

const KOKORO_VOICE_OPTIONS: readonly ForgeSelectOption[] = KOKORO_VOICES.map((v) => ({
  value: v.id,
  label: `${v.name} (${v.id})`,
  description: v.meta,
  group: v.language,
  badge: v.gender,
  keywords: `${v.id} ${v.name} ${v.language} ${v.gender} ${v.meta}`,
}));

interface TtsPanelProps {
  session: SessionRecord | undefined;
  archivedAudio: ArchivedOutputItem[];
  onRefresh: () => Promise<void>;
  onReloadArchived: () => void;
  onLoadingChange: (loading: boolean) => void;
  onSendToStt: (localPath: string) => void;
  copiedKey: string | null;
  onCopy: (key: string, value: string) => void;
}

export const TtsPanel = memo(function TtsPanel({
  session,
  archivedAudio,
  onRefresh,
  onReloadArchived,
  onLoadingChange,
  onSendToStt,
  copiedKey,
  onCopy,
}: TtsPanelProps) {
  const [model, setModel] = useState<string>(TTS_MODELS[0].id);
  const [text, setText] = useState(
    "Hello from Colab Forge! Running Kokoro text-to-speech on an on-demand Colab GPU.",
  );
  const [voice, setVoice] = useState("af_heart");
  const [speed, setSpeed] = useState("1.0");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [speech, setSpeech] = useState<SpeechResult | null>(null);
  const formRef = useRef<HTMLFormElement | null>(null);
  const blobUrlRef = useRef<string | null>(null);

  const selectedFormula = TTS_MODELS.find((m) => m.id === model) ?? TTS_MODELS[0];
  const isKokoro = model === "hexgrad/Kokoro-82M";

  // Always revoke generated speech blob URL on unmount
  useEffect(() => {
    return () => {
      if (blobUrlRef.current?.startsWith("blob:")) {
        URL.revokeObjectURL(blobUrlRef.current);
        blobUrlRef.current = null;
      }
    };
  }, []);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!text.trim() || loading) return;
    setLoading(true);
    onLoadingChange(true);
    setError(null);
    try {
      const res = await generateSpeech({
        model,
        input: text.trim(),
        voice,
        speed: Number.parseFloat(speed) || 1.0,
      });
      if (blobUrlRef.current?.startsWith("blob:")) {
        URL.revokeObjectURL(blobUrlRef.current);
      }
      blobUrlRef.current = res.blobUrl;
      setSpeech(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
      onLoadingChange(false);
      onReloadArchived();
      void onRefresh();
    }
  }

  return (
    <div className="grid-studio-split">
      <section className="card">
        <div className="card-header">
          <div className="card-header-text">
            <h2 className="card-title">Voice TTS</h2>
            <p className="card-sub">
              Kokoro-82M (EN, ES, JA, ZH) &amp; Bark Small neural audio synthesis.
            </p>
          </div>
          <span className={`badge ${session ? "ok" : "accent"}`}>
            {sessionStatusLabel(session)}
          </span>
        </div>

        <ErrorBanner error={error} style={{ marginBottom: 12 }} />

        <form ref={formRef} className="form-stack" onSubmit={(e) => void handleSubmit(e)}>
          <div className="field">
            <label htmlFor="tts-model">TTS Engine &amp; Formula</label>
            <ForgeSelect
              id="tts-model"
              value={model}
              onChange={setModel}
              options={TTS_MODEL_OPTIONS}
              ariaLabel="TTS engine"
            />
            <ModelFormulaStrip model={selectedFormula} />
          </div>

          <div className="field">
            <label htmlFor="tts-input">Text to Synthesize</label>
            <textarea
              id="tts-input"
              className="textarea"
              rows={4}
              value={text}
              onChange={(e) => setText(e.target.value)}
              onKeyDown={(e) => {
                if (isSubmitShortcut(e)) {
                  e.preventDefault();
                  formRef.current?.requestSubmit();
                }
              }}
              placeholder={
                model === "suno/bark-small"
                  ? "Hello! [laughs] Bark supports expressive cues like [sighs] and [music]."
                  : "Enter text to synthesize on GPU…"
              }
              required
            />
          </div>

          {isKokoro ? (
            <div className="field">
              <label htmlFor="tts-voice">Kokoro Voice (11 Voices · 4 Verified Languages)</label>
              <ForgeSelect
                id="tts-voice"
                value={voice}
                onChange={setVoice}
                options={KOKORO_VOICE_OPTIONS}
                ariaLabel="Kokoro voice"
                searchPlaceholder="Search voices by name, language, or ID…"
              />
            </div>
          ) : (
            <div className="card-sub">
              Tip: Include inline tags like [laughter], [sighs], or [music] for expressive Bark
              output.
            </div>
          )}

          <div className="field">
            <div className="field-label-row">
              <label htmlFor="tts-speed">Playback Speed</label>
              <span className="badge">{speed}x</span>
            </div>
            <input
              id="tts-speed"
              className="range-input"
              type="range"
              min="0.5"
              max="2.0"
              step="0.1"
              value={speed}
              onChange={(e) => setSpeed(e.target.value)}
            />
          </div>

          <div className="cta-row">
            <button type="submit" className="btn btn-primary" disabled={loading}>
              {loading ? "Booting GPU & Synthesizing…" : "Synthesize Speech"}
            </button>
            <span className="cta-hint">~1.24 CU/hr on T4 · ⌘↵ to run</span>
          </div>
        </form>

        <ColdStartProgress recipeId="voice-tts" session={session} isRequestActive={loading} />
      </section>

      <section className="card">
        <div className="card-header">
          <div className="card-header-text">
            <h3 className="card-title">Audio Output</h3>
            <p className="card-sub">Play generated speech or send directly to Whisper STT.</p>
          </div>
        </div>

        {speech ? (
          <div className="audio-result-card">
            <div className="audio-result-head">
              <strong>Latest Clip ({voice})</strong>
              {speech.localPath && (
                <button
                  type="button"
                  className="btn btn-xs"
                  onClick={() => onSendToStt(speech.localPath ?? "")}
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
                  onClick={() => onCopy("tts-path", speech.localPath ?? "")}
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
              {archivedAudio.slice(0, 4).map((clip) => {
                if (!isSafeOutputUrl(clip.url)) return null;
                return (
                  <div className="audio-history-row" key={clip.relativePath}>
                    <div className="audio-history-top">
                      <span className="mono-ellipsis">{clip.filename}</span>
                      <button
                        type="button"
                        className="btn btn-xs"
                        onClick={() => onSendToStt(clip.localPath)}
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
                );
              })}
            </div>
          </div>
        )}
      </section>
    </div>
  );
});
