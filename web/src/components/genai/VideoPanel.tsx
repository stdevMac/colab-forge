import { memo, useRef, useState } from "react";
import {
  type ArchivedOutputItem,
  type SessionRecord,
  type VideoGenerationResult,
  generateVideo,
  isSafeOutputUrl,
} from "../../api";
import { ColdStartProgress } from "../ColdStartProgress";
import { ErrorBanner } from "../ErrorBanner";
import { ForgeSelect, type ForgeSelectOption } from "../ForgeSelect";
import { VideoIcon } from "../Icons";
import {
  VIDEO_FRAME_COUNTS,
  VIDEO_MODELS,
  VIDEO_RESOLUTIONS,
  isSubmitShortcut,
  modelToSelectOption,
  sessionStatusLabel,
} from "./ModelCatalog";
import { ModelFormulaStrip } from "./ModelFormulaStrip";

const VIDEO_SELECT_OPTIONS: readonly ForgeSelectOption[] = VIDEO_MODELS.map((m) =>
  modelToSelectOption(m),
);

const VIDEO_RES_OPTIONS: readonly ForgeSelectOption[] = VIDEO_RESOLUTIONS.map((res) => {
  const [w, h] = res.split("x");
  const isSquare = w === h;
  return {
    value: res,
    label: res.replace("x", " × "),
    badge: isSquare ? "1:1" : "16:10",
  };
});

const VIDEO_FRAMES_OPTIONS: readonly ForgeSelectOption[] = VIDEO_FRAME_COUNTS.map((f) => ({
  value: String(f),
  label: `${f} frames`,
  badge: `~${(f / 16).toFixed(1)}s`,
}));

interface VideoPanelProps {
  session: SessionRecord | undefined;
  archivedVideos: ArchivedOutputItem[];
  onRefresh: () => Promise<void>;
  onReloadArchived: () => void;
  onLoadingChange: (loading: boolean) => void;
  copiedKey: string | null;
  onCopy: (key: string, value: string) => void;
}

export const VideoPanel = memo(function VideoPanel({
  session,
  archivedVideos,
  onRefresh,
  onReloadArchived,
  onLoadingChange,
  copiedKey,
  onCopy,
}: VideoPanelProps) {
  const [prompt, setPrompt] = useState(
    "Slow cinematic dolly shot across a sunlit alpine lake at dawn with soft mist rising over glassy water",
  );
  const [negPrompt, setNegPrompt] = useState("");
  const [model, setModel] = useState<string>(VIDEO_MODELS[0].id);
  const [resolution, setResolution] = useState<string>(VIDEO_MODELS[0].defaultResolution);
  const [frames, setFrames] = useState<number>(VIDEO_MODELS[0].defaultFrames);
  const [steps, setSteps] = useState<number>(VIDEO_MODELS[0].defaultSteps);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<VideoGenerationResult | null>(null);
  const formRef = useRef<HTMLFormElement | null>(null);

  const selectedFormula = VIDEO_MODELS.find((m) => m.id === model) ?? VIDEO_MODELS[0];

  function handleModelChange(nextModelId: string) {
    setModel(nextModelId);
    const spec = VIDEO_MODELS.find((m) => m.id === nextModelId);
    if (spec) {
      setResolution(spec.defaultResolution);
      setFrames(spec.defaultFrames);
      setSteps(spec.defaultSteps);
    }
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!prompt.trim() || loading) return;
    setLoading(true);
    onLoadingChange(true);
    setError(null);
    try {
      const [wStr, hStr] = resolution.split("x");
      const width = Number.parseInt(wStr ?? "512", 10) || 512;
      const height = Number.parseInt(hStr ?? "320", 10) || 320;
      const res = await generateVideo({
        prompt: prompt.trim(),
        negativePrompt: negPrompt.trim() || undefined,
        width,
        height,
        numFrames: frames,
        steps,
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
            <h2 className="card-title">Video Generation</h2>
            <p className="card-sub">
              Wan 2.1 1.3B &amp; LTX-Video 0.9.5 text-to-video MP4 rendering.
            </p>
          </div>
          <span className={`badge ${session ? "ok" : "accent"}`}>
            {sessionStatusLabel(session)}
          </span>
        </div>

        <ErrorBanner error={error} style={{ marginBottom: 12 }} />

        <form ref={formRef} className="form-stack" onSubmit={(e) => void handleSubmit(e)}>
          <div className="field">
            <label htmlFor="video-model">Video Model &amp; Formula</label>
            <ForgeSelect
              id="video-model"
              value={model}
              onChange={handleModelChange}
              options={VIDEO_SELECT_OPTIONS}
              ariaLabel="Video model"
            />
            <ModelFormulaStrip model={selectedFormula} />
          </div>

          <div className="field">
            <label htmlFor="video-prompt">Video Prompt</label>
            <textarea
              id="video-prompt"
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
              placeholder="Describe motion, camera angle, lighting, and subject…"
              required
            />
          </div>

          <div className="field">
            <label htmlFor="video-neg-prompt">Negative Prompt (optional)</label>
            <input
              id="video-neg-prompt"
              className="input"
              value={negPrompt}
              onChange={(e) => setNegPrompt(e.target.value)}
              placeholder="blurry, distorted, low quality, flicker"
            />
          </div>

          <div className="form-row">
            <div className="field">
              <label htmlFor="video-resolution">Resolution</label>
              <ForgeSelect
                id="video-resolution"
                value={resolution}
                onChange={setResolution}
                options={VIDEO_RES_OPTIONS}
                ariaLabel="Video resolution"
              />
            </div>

            <div className="field">
              <label htmlFor="video-frames">Frames</label>
              <ForgeSelect
                id="video-frames"
                value={String(frames)}
                onChange={(val) => setFrames(Number.parseInt(val, 10) || VIDEO_FRAME_COUNTS[1])}
                options={VIDEO_FRAMES_OPTIONS}
                ariaLabel="Video frames"
              />
            </div>
          </div>

          <div className="field">
            <div className="field-label-row">
              <label htmlFor="video-steps">Inference Steps</label>
              <span className="badge">{steps} steps</span>
            </div>
            <input
              id="video-steps"
              className="range-input"
              type="range"
              min={10}
              max={50}
              step={1}
              value={steps}
              onChange={(e) => setSteps(Number.parseInt(e.target.value, 10) || 18)}
            />
          </div>

          <div className="cta-row">
            <button type="submit" className="btn btn-primary" disabled={loading}>
              {loading ? "Booting GPU & Rendering…" : "Generate Video"}
            </button>
            <span className="cta-hint">~2.33 CU/hr on L4 · ⌘↵ to run</span>
          </div>
        </form>

        <ColdStartProgress recipeId="video-gen" session={session} isRequestActive={loading} />
      </section>

      <section className="card">
        <div className="card-header">
          <div className="card-header-text">
            <h3 className="card-title">Video Output</h3>
            <p className="card-sub">
              Archived locally to <code>./outputs/videos/</code> as MP4.
            </p>
          </div>
          {result && <span className="gpu-tag">{result.gpu}</span>}
        </div>

        {result && safeResultUrl ? (
          <div className="video-result-card">
            <div className="audio-result-head">
              <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                <span className="badge accent">{result.frames} frames</span>
                <span className="badge">{result.fps} fps</span>
                {result.width > 0 && result.height > 0 && (
                  <span className="badge">
                    {result.width}×{result.height}
                  </span>
                )}
                <span className="gpu-tag sm">{result.gpu}</span>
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
            <video controls loop playsInline muted src={safeResultUrl} className="video-player" />
            <div className="artifact-copy-inline">
              <span className="mono-ellipsis" title={result.local_path}>
                {result.local_path}
              </span>
              <button
                type="button"
                className="btn btn-xs"
                onClick={() => onCopy("video-path", result.local_path)}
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
              {archivedVideos.slice(0, 4).map((vid) => {
                if (!isSafeOutputUrl(vid.url)) return null;
                return (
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
                );
              })}
            </div>
          </div>
        )}
      </section>
    </div>
  );
});
