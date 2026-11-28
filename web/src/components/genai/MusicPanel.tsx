import { memo, useRef, useState } from "react";
import {
  type ArchivedOutputItem,
  type MusicGenerationResult,
  type SessionRecord,
  generateMusic,
  isSafeOutputUrl,
} from "../../api";
import { ColdStartProgress } from "../ColdStartProgress";
import { ErrorBanner } from "../ErrorBanner";
import { ForgeSelect } from "../ForgeSelect";
import { MusicIcon } from "../Icons";
import {
  MUSIC_GENRE_CHIPS,
  MUSIC_MODELS,
  isSubmitShortcut,
  modelToSelectOption,
  sessionStatusLabel,
} from "./ModelCatalog";
import { ModelFormulaStrip } from "./ModelFormulaStrip";

const MUSIC_SELECT_OPTIONS = MUSIC_MODELS.map((m) => modelToSelectOption(m));

interface MusicPanelProps {
  session: SessionRecord | undefined;
  archivedMusic: ArchivedOutputItem[];
  onRefresh: () => Promise<void>;
  onReloadArchived: () => void;
  onLoadingChange: (loading: boolean) => void;
  copiedKey: string | null;
  onCopy: (key: string, value: string) => void;
}

export const MusicPanel = memo(function MusicPanel({
  session,
  archivedMusic,
  onRefresh,
  onReloadArchived,
  onLoadingChange,
  copiedKey,
  onCopy,
}: MusicPanelProps) {
  const [prompt, setPrompt] = useState(
    "Chill lo-fi hip-hop beats with warm vinyl crackle, mellow Rhodes electric piano, and soft boom-bap drums",
  );
  const [duration, setDuration] = useState(8);
  const [model, setModel] = useState<string>(MUSIC_MODELS[0].id);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<MusicGenerationResult | null>(null);
  const formRef = useRef<HTMLFormElement | null>(null);

  const selectedFormula = MUSIC_MODELS.find((m) => m.id === model) ?? MUSIC_MODELS[0];

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!prompt.trim() || loading) return;
    setLoading(true);
    onLoadingChange(true);
    setError(null);
    try {
      const res = await generateMusic({
        prompt: prompt.trim(),
        durationSec: duration,
        model,
      });
      setResult(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
      onLoadingChange(false);
      onReloadArchived();
      void onRefresh();
    }
  }

  const safeResultUrl = result && isSafeOutputUrl(result.url) ? result.url : null;

  return (
    <div className="grid-studio-split">
      <section className="card">
        <div className="card-header">
          <div className="card-header-text">
            <h2 className="card-title">Music Generation</h2>
            <p className="card-sub">True stereo MusicGen, Mono Fast &amp; AudioLDM 2 on demand.</p>
          </div>
          <span className={`badge ${session ? "ok" : "accent"}`}>
            {sessionStatusLabel(session)}
          </span>
        </div>

        <ErrorBanner error={error} style={{ marginBottom: 12 }} />

        <form ref={formRef} className="form-stack" onSubmit={(e) => void handleSubmit(e)}>
          <div className="field">
            <label htmlFor="music-prompt">Music Prompt</label>
            <textarea
              id="music-prompt"
              className="textarea"
              rows={4}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              onKeyDown={(e) => {
                if (isSubmitShortcut(e)) {
                  e.preventDefault();
                  formRef.current?.requestSubmit();
                }
              }}
              placeholder="Describe genre, instruments, tempo, and mood…"
              required
            />
            <div className="preset-row">
              {MUSIC_GENRE_CHIPS.map((chip) => (
                <button
                  key={chip.label}
                  type="button"
                  className={`preset-chip ${prompt === chip.prompt ? "active" : ""}`}
                  onClick={() => setPrompt(chip.prompt)}
                >
                  {chip.label}
                </button>
              ))}
            </div>
          </div>

          <div className="field">
            <div className="field-label-row">
              <label htmlFor="music-duration">Duration</label>
              <span className="badge">{duration}s</span>
            </div>
            <input
              id="music-duration"
              className="range-input"
              type="range"
              min={4}
              max={20}
              step={1}
              value={duration}
              onChange={(e) => setDuration(Number.parseInt(e.target.value, 10) || 8)}
            />
          </div>

          <div className="field">
            <label htmlFor="music-model">Model &amp; Formula</label>
            <ForgeSelect
              id="music-model"
              value={model}
              onChange={setModel}
              options={MUSIC_SELECT_OPTIONS}
              ariaLabel="Music model"
            />
            <ModelFormulaStrip model={selectedFormula} />
          </div>

          <div className="cta-row">
            <button type="submit" className="btn btn-primary" disabled={loading}>
              {loading ? "Booting GPU & Composing…" : "Generate Music"}
            </button>
            <span className="cta-hint">~1.24 CU/hr on T4 · ⌘↵ to run</span>
          </div>
        </form>

        <ColdStartProgress recipeId="music-gen" session={session} isRequestActive={loading} />
      </section>

      <section className="card">
        <div className="card-header">
          <div className="card-header-text">
            <h3 className="card-title">Music Output</h3>
            <p className="card-sub">
              Archived locally to <code>./outputs/music/</code> as lossless WAV.
            </p>
          </div>
          {result && <span className="gpu-tag">{result.gpu}</span>}
        </div>

        {result && safeResultUrl ? (
          <div className="audio-result-card">
            <div className="audio-result-head">
              <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                <strong>{result.filename}</strong>
                <span className="badge accent">{result.duration_sec.toFixed(1)}s</span>
                <span className="badge">{(result.sample_rate / 1000).toFixed(1)} kHz</span>
              </div>
              <div style={{ display: "flex", gap: 6 }}>
                <a href={safeResultUrl} download={result.filename} className="btn btn-xs">
                  Download
                </a>
                <a href={safeResultUrl} target="_blank" rel="noreferrer" className="btn btn-xs">
                  Open
                </a>
              </div>
            </div>
            {/* biome-ignore lint/a11y/useMediaCaption: instrumental generated music */}
            <audio controls src={safeResultUrl} style={{ width: "100%" }} />
            <div className="artifact-copy-inline">
              <span className="mono-ellipsis" title={result.local_path}>
                {result.local_path}
              </span>
              <button
                type="button"
                className="btn btn-xs"
                onClick={() => onCopy("music-path", result.local_path)}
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
              {archivedMusic.slice(0, 4).map((track) => {
                if (!isSafeOutputUrl(track.url)) return null;
                return (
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
                );
              })}
            </div>
          </div>
        )}
      </section>
    </div>
  );
});
