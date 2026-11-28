import { memo, useEffect, useRef, useState } from "react";
import { type SessionRecord, type TranscriptionResult, transcribeAudio } from "../../api";
import { ColdStartProgress } from "../ColdStartProgress";
import { ErrorBanner } from "../ErrorBanner";
import { ForgeSelect } from "../ForgeSelect";
import { CheckIcon, CopyIcon, MicIcon } from "../Icons";
import { STT_MODELS, modelToSelectOption, sessionStatusLabel } from "./ModelCatalog";
import { ModelFormulaStrip } from "./ModelFormulaStrip";

const STT_SELECT_OPTIONS = STT_MODELS.map((m) => modelToSelectOption(m));

interface SttPanelProps {
  session: SessionRecord | undefined;
  externalFilePath: string | null;
  onClearExternalFilePath: () => void;
  onRefresh: () => Promise<void>;
  onReloadArchived: () => void;
  onLoadingChange: (loading: boolean) => void;
  copiedKey: string | null;
  onCopy: (key: string, value: string) => void;
}

export const SttPanel = memo(function SttPanel({
  session,
  externalFilePath,
  onClearExternalFilePath,
  onRefresh,
  onReloadArchived,
  onLoadingChange,
  copiedKey,
  onCopy,
}: SttPanelProps) {
  const [model, setModel] = useState<string>(STT_MODELS[0].id);
  const [file, setFile] = useState<File | null>(null);
  const [filePath, setFilePath] = useState("");
  const [language, setLanguage] = useState("");
  const [prompt, setPrompt] = useState("");
  const [dragOver, setDragOver] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [transcript, setTranscript] = useState<TranscriptionResult | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const selectedFormula = STT_MODELS.find((m) => m.id === model) ?? STT_MODELS[0];

  useEffect(() => {
    if (externalFilePath) {
      setFile(null);
      if (fileInputRef.current) fileInputRef.current.value = "";
      setFilePath(externalFilePath);
      setError(null);
      onClearExternalFilePath();
    }
  }, [externalFilePath, onClearExternalFilePath]);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!file && !filePath.trim()) {
      setError("Select an audio file or enter a local audio file path.");
      return;
    }
    if (loading) return;
    setLoading(true);
    onLoadingChange(true);
    setError(null);
    try {
      const res = file
        ? await transcribeAudio({
            file,
            filename: file.name,
            model,
            language: language.trim() || undefined,
            prompt: prompt.trim() || undefined,
          })
        : await transcribeAudio({
            filePath: filePath.trim(),
            model,
            language: language.trim() || undefined,
            prompt: prompt.trim() || undefined,
          });
      setTranscript(res);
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
            <h2 className="card-title">Whisper STT</h2>
            <p className="card-sub">
              Whisper Large v3 Turbo, NVIDIA Parakeet TDT &amp; Whisper Small on GPU.
            </p>
          </div>
          <span className={`badge ${session ? "ok" : "accent"}`}>
            {sessionStatusLabel(session)}
          </span>
        </div>

        <ErrorBanner error={error} style={{ marginBottom: 12 }} />

        <form className="form-stack" onSubmit={(e) => void handleSubmit(e)}>
          <div className="field">
            <label htmlFor="stt-model">ASR Model &amp; Formula</label>
            <ForgeSelect
              id="stt-model"
              value={model}
              onChange={setModel}
              options={STT_SELECT_OPTIONS}
              ariaLabel="Speech-to-text model"
              searchPlaceholder="Search Whisper, Parakeet, or Qwen3-ASR…"
            />
            <ModelFormulaStrip model={selectedFormula} />
          </div>
          <div className="field">
            <label htmlFor="stt-file">Audio File (.wav, .mp3, .m4a, .ogg, .flac)</label>
            <div
              className={`dropzone ${dragOver ? "drag-over" : ""}`}
              onDragOver={(e) => {
                e.preventDefault();
                setDragOver(true);
              }}
              onDragLeave={() => setDragOver(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragOver(false);
                const dropped = e.dataTransfer.files?.[0];
                if (dropped) {
                  setFile(dropped);
                  setError(null);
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
                  setFile(picked);
                  setError(null);
                }}
              />
              {file ? (
                <>
                  <strong>{file.name}</strong>
                  <span className="card-sub">{(file.size / 1024).toFixed(1)} KB</span>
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
                        setFile(null);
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
                  <span className="card-sub">
                    Supports .wav, .mp3, .m4a, .ogg, .flac (up to 50 MB via multipart)
                  </span>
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
              value={filePath}
              onChange={(e) => {
                setFilePath(e.target.value);
                setError(null);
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
                value={language}
                onChange={(e) => setLanguage(e.target.value)}
                placeholder="auto (e.g. en, es, fr)"
              />
            </div>
            <div className="field">
              <label htmlFor="stt-prompt">Prompt Hint (optional)</label>
              <input
                id="stt-prompt"
                className="input"
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                placeholder="Domain vocabulary…"
              />
            </div>
          </div>

          <div className="cta-row">
            <button
              type="submit"
              className="btn btn-primary"
              disabled={loading || (!file && !filePath.trim())}
            >
              {loading ? "Booting GPU & Transcribing…" : "Transcribe Audio"}
            </button>
            <span className="cta-hint">~1.24 CU/hr on T4 · auto-stops on idle</span>
          </div>
        </form>

        <ColdStartProgress recipeId="whisper-stt" session={session} isRequestActive={loading} />
      </section>

      <section className="card">
        <div className="card-header">
          <div className="card-header-text">
            <h3 className="card-title">Transcript</h3>
            <p className="card-sub">Copy or archive results directly from GPU Whisper.</p>
          </div>
          {transcript && (
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => onCopy("transcript", transcript.text)}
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
                  onClick={() => onCopy("stt-path", transcript.local_path ?? "")}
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
  );
});
