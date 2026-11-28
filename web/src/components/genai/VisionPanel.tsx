import { memo, useEffect, useRef, useState } from "react";
import { type SessionRecord, type VisionAnalysisResult, analyzeImage } from "../../api";
import { ColdStartProgress } from "../ColdStartProgress";
import { ErrorBanner } from "../ErrorBanner";
import { ForgeSelect, type ForgeSelectOption } from "../ForgeSelect";
import { CheckIcon, CopyIcon, EyeIcon } from "../Icons";
import {
  ALL_VISION_MODELS,
  type GalleryItem,
  VISION_MODELS,
  VISION_PROMPT_CHIPS,
  isSubmitShortcut,
  modelToSelectOption,
  sessionStatusLabel,
} from "./ModelCatalog";
import { ModelFormulaStrip } from "./ModelFormulaStrip";

const VISION_SELECT_OPTIONS: readonly ForgeSelectOption[] = VISION_MODELS.map((m) =>
  modelToSelectOption(m),
);

const MAX_VISION_FILE_BYTES = 25 * 1024 * 1024;

interface VisionPanelProps {
  session: SessionRecord | undefined;
  archivedImages: GalleryItem[];
  onRefresh: () => Promise<void>;
  onLoadingChange: (loading: boolean) => void;
  copiedKey: string | null;
  onCopy: (key: string, value: string) => void;
}

export const VisionPanel = memo(function VisionPanel({
  session,
  archivedImages,
  onRefresh,
  onLoadingChange,
  copiedKey,
  onCopy,
}: VisionPanelProps) {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [selectedPath, setSelectedPath] = useState<string | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [prompt, setPrompt] = useState(
    "Describe this image in detail, including subjects, setting, lighting, colors, and composition.",
  );
  const [model, setModel] = useState<string>(VISION_MODELS[0].id);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<VisionAnalysisResult | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const formRef = useRef<HTMLFormElement | null>(null);
  const blobUrlRef = useRef<string | null>(null);

  // Revoke any active ObjectURL on unmount to prevent memory leaks
  useEffect(() => {
    return () => {
      if (blobUrlRef.current?.startsWith("blob:")) {
        URL.revokeObjectURL(blobUrlRef.current);
        blobUrlRef.current = null;
      }
    };
  }, []);

  const selectedFormula = ALL_VISION_MODELS.find((m) => m.id === model) ?? VISION_MODELS[0];

  function revokeCurrentBlob() {
    if (blobUrlRef.current?.startsWith("blob:")) {
      URL.revokeObjectURL(blobUrlRef.current);
      blobUrlRef.current = null;
    }
  }

  function handleSelectFile(nextFile: File | null) {
    revokeCurrentBlob();
    if (nextFile && nextFile.size > MAX_VISION_FILE_BYTES) {
      const sizeMb = (nextFile.size / (1024 * 1024)).toFixed(1);
      setFile(null);
      setSelectedPath(null);
      setPreviewUrl(null);
      if (fileInputRef.current) fileInputRef.current.value = "";
      setError(
        `Image exceeds the 25 MB upload limit (${sizeMb} MB). Please choose a smaller image or pick an archived output.`,
      );
      return;
    }
    setFile(nextFile);
    setSelectedPath(null);
    setError(null);
    if (nextFile && typeof URL.createObjectURL === "function") {
      const nextUrl = URL.createObjectURL(nextFile);
      blobUrlRef.current = nextUrl;
      setPreviewUrl(nextUrl);
    } else {
      setPreviewUrl(null);
    }
  }

  function handleSelectArchivedImage(item: GalleryItem) {
    if (!item.localPath) return;
    revokeCurrentBlob();
    setFile(null);
    if (fileInputRef.current) fileInputRef.current.value = "";
    setSelectedPath(item.localPath);
    setPreviewUrl(item.src);
    setError(null);
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!file && !selectedPath) {
      setError("Please upload an image or pick a recently archived image.");
      return;
    }
    if (!prompt.trim() || loading) return;
    setLoading(true);
    onLoadingChange(true);
    setError(null);
    try {
      const res = file
        ? await analyzeImage({
            file,
            prompt: prompt.trim(),
            model,
          })
        : await analyzeImage({
            imagePath: selectedPath ?? undefined,
            prompt: prompt.trim(),
            model,
          });
      setResult(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
      onLoadingChange(false);
      void onRefresh();
    }
  }

  return (
    <div className="grid-studio-split">
      <section className="card">
        <div className="card-header">
          <div className="card-header-text">
            <h2 className="card-title">Vision Analysis (VLM)</h2>
            <p className="card-sub">
              Multimodal OCR, UI audits &amp; visual QA with Qwen2.5-VL 3B &amp; Qwen3-VL 4B.
            </p>
          </div>
          <span className={`badge ${session ? "ok" : "accent"}`}>
            {sessionStatusLabel(session)}
          </span>
        </div>

        <ErrorBanner error={error} style={{ marginBottom: 12 }} />

        <form ref={formRef} className="form-stack" onSubmit={(e) => void handleSubmit(e)}>
          <div className="field">
            <label htmlFor="vision-file">Image Input (.png, .jpg, .webp)</label>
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
                  handleSelectFile(dropped);
                }
              }}
            >
              <input
                ref={fileInputRef}
                id="vision-file"
                type="file"
                accept="image/*,.png,.jpg,.jpeg,.webp"
                style={{ display: "none" }}
                onChange={(e) => {
                  const picked = e.target.files?.[0] ?? null;
                  handleSelectFile(picked);
                }}
              />
              {file || selectedPath ? (
                <div className="vision-preview-wrap">
                  {previewUrl && (
                    <img
                      src={previewUrl}
                      alt={file?.name ?? selectedPath ?? "Selected preview"}
                      className="vision-preview-img"
                    />
                  )}
                  <div className="vision-preview-meta">
                    <strong className="mono-ellipsis">{file ? file.name : selectedPath}</strong>
                    <div style={{ display: "flex", gap: 6, justifyContent: "center" }}>
                      <button
                        type="button"
                        className="btn btn-xs"
                        onClick={() => fileInputRef.current?.click()}
                      >
                        Replace image
                      </button>
                      <button
                        type="button"
                        className="btn btn-xs"
                        onClick={() => {
                          handleSelectFile(null);
                          if (fileInputRef.current) fileInputRef.current.value = "";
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
                  <span className="card-sub">Supports PNG, JPEG, WebP (up to 25 MB)</span>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => fileInputRef.current?.click()}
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
                  const active = selectedPath === item.localPath;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      className={`vision-quickpick-btn ${active ? "active" : ""}`}
                      title={item.prompt}
                      onClick={() => handleSelectArchivedImage(item)}
                    >
                      <img src={item.src} alt={item.prompt} loading="lazy" decoding="async" />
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
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              onKeyDown={(e) => {
                if (isSubmitShortcut(e)) {
                  e.preventDefault();
                  formRef.current?.requestSubmit();
                }
              }}
              required
            />
            <div className="preset-row">
              {VISION_PROMPT_CHIPS.map((chip) => (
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
            <label htmlFor="vision-model">Vision Model &amp; Formula</label>
            <ForgeSelect
              id="vision-model"
              value={model}
              onChange={setModel}
              options={VISION_SELECT_OPTIONS}
              ariaLabel="Vision model"
              searchPlaceholder="Search VLMs by name, GPU, or repo…"
            />
            <ModelFormulaStrip model={selectedFormula} />
          </div>

          <div className="cta-row">
            <button
              type="submit"
              className="btn btn-primary"
              disabled={loading || (!file && !selectedPath)}
            >
              {loading ? "Booting GPU & Analyzing…" : "Analyze Image"}
            </button>
            <span className="cta-hint">~1.24–2.33 CU/hr · ⌘↵ to run</span>
          </div>
        </form>

        <ColdStartProgress recipeId="vision-vlm" session={session} isRequestActive={loading} />
      </section>

      <section className="card">
        <div className="card-header">
          <div className="card-header-text">
            <h3 className="card-title">VLM Analysis</h3>
            <p className="card-sub">Multimodal response from GPU Vision-Language model.</p>
          </div>
          {result && (
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => onCopy("vision-text", result.text)}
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

        {result ? (
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
              <span className="gpu-tag sm">{result.gpu}</span>
              <span className="badge accent">{result.model}</span>
              {result.width > 0 && result.height > 0 && (
                <span className="badge">
                  {result.width}×{result.height}
                </span>
              )}
              {result.elapsed_sec > 0 && (
                <span className="badge">{result.elapsed_sec.toFixed(1)}s</span>
              )}
            </div>
            <div className="transcript-box vision-response-box">{result.text}</div>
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
  );
});
