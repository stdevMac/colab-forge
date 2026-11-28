import { memo, useMemo, useRef, useState } from "react";
import { type SessionRecord, generateImage, isSafeOutputUrl } from "../../api";
import { ColdStartProgress } from "../ColdStartProgress";
import { ErrorBanner } from "../ErrorBanner";
import { ForgeSelect } from "../ForgeSelect";
import { ImageIcon } from "../Icons";
import {
  type GalleryItem,
  IMAGE_MODELS,
  isSubmitShortcut,
  modelToSelectOption,
  sessionStatusLabel,
} from "./ModelCatalog";
import { ModelFormulaStrip } from "./ModelFormulaStrip";

const IMAGE_SELECT_OPTIONS = IMAGE_MODELS.map((m) => modelToSelectOption(m));

interface ImagePanelProps {
  session: SessionRecord | undefined;
  archivedImages: GalleryItem[];
  onRefresh: () => Promise<void>;
  onReloadArchived: () => void;
  onLoadingChange: (loading: boolean) => void;
  onOpenLightbox: (item: GalleryItem) => void;
  copiedKey: string | null;
  onCopy: (key: string, value: string) => void;
}

export const ImagePanel = memo(function ImagePanel({
  session,
  archivedImages,
  onRefresh,
  onReloadArchived,
  onLoadingChange,
  onOpenLightbox,
  copiedKey,
  onCopy,
}: ImagePanelProps) {
  const [prompt, setPrompt] = useState(
    "A cinematic editorial photo of a glowing GPU forge in a minimalist studio",
  );
  const [model, setModel] = useState<string>(IMAGE_MODELS[0].id);
  const [size, setSize] = useState("1024x1024");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [gallery, setGallery] = useState<GalleryItem[]>([]);
  const formRef = useRef<HTMLFormElement | null>(null);

  const selectedFormula = IMAGE_MODELS.find((m) => m.id === model) ?? IMAGE_MODELS[0];

  const combinedGallery = useMemo(() => {
    const seenPaths = new Set(gallery.map((g) => g.localPath).filter(Boolean));
    return [
      ...gallery,
      ...archivedImages.filter((a) => !a.localPath || !seenPaths.has(a.localPath)),
    ];
  }, [gallery, archivedImages]);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!prompt.trim() || loading) return;
    setLoading(true);
    onLoadingChange(true);
    setError(null);
    try {
      const result = await generateImage({
        prompt: prompt.trim(),
        size,
        model,
      });
      const items: GalleryItem[] = result.data
        .map((d, idx) => {
          const candidate = d.url ?? (d.b64_json ? `data:image/png;base64,${d.b64_json}` : "");
          const src = isSafeOutputUrl(candidate, { allowDataImage: true }) ? candidate : "";
          return {
            id: `${result.created}-${idx}`,
            prompt: prompt.trim(),
            src,
            localPath: d.local_path,
          };
        })
        .filter((i) => i.src.length > 0);
      setGallery((prev) => [...items, ...prev]);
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
            <h2 className="card-title">Image Generation</h2>
            <p className="card-sub">
              Z-Image-Turbo, Sana Sprint (1024px) &amp; SDXL-Turbo on demand.
            </p>
          </div>
          <span className={`badge ${session ? "ok" : "accent"}`}>
            {sessionStatusLabel(session)}
          </span>
        </div>

        <ErrorBanner error={error} style={{ marginBottom: 12 }} />

        <form ref={formRef} className="form-stack" onSubmit={(e) => void handleSubmit(e)}>
          <div className="field">
            <label htmlFor="img-model">Model &amp; Formula</label>
            <ForgeSelect
              id="img-model"
              value={model}
              onChange={setModel}
              options={IMAGE_SELECT_OPTIONS}
              ariaLabel="Image model"
            />
            <ModelFormulaStrip model={selectedFormula} />
          </div>

          <div className="field">
            <label htmlFor="img-prompt">Prompt</label>
            <textarea
              id="img-prompt"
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
              required
            />
          </div>

          <div className="field">
            <span className="field-caption" id="img-size-label">
              Resolution
            </span>
            <fieldset
              className="segmented segmented-fieldset"
              aria-labelledby="img-size-label"
              style={{ width: "fit-content" }}
            >
              {(["512x512", "768x768", "1024x1024"] as const).map((sz) => (
                <button
                  key={sz}
                  type="button"
                  aria-pressed={size === sz}
                  className={size === sz ? "active" : ""}
                  onClick={() => setSize(sz)}
                >
                  {sz.replace("x", " × ")}
                </button>
              ))}
            </fieldset>
          </div>

          <div className="cta-row">
            <button type="submit" className="btn btn-primary" disabled={loading}>
              {loading ? "Booting GPU & Generating…" : "Generate Image"}
            </button>
            <span className="cta-hint">~2.33 CU/hr on L4 · ⌘↵ to run</span>
          </div>
        </form>

        <ColdStartProgress recipeId="image-flux" session={session} isRequestActive={loading} />
      </section>

      <section className="card">
        <div className="card-header">
          <div className="card-header-text">
            <h3 className="card-title">Image Gallery</h3>
            <p className="card-sub">
              Automatically archived locally to <code>./outputs/</code>.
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
                  onClick={() => onOpenLightbox(item)}
                  aria-label={`Preview ${item.prompt}`}
                >
                  <img src={item.src} alt={item.prompt} loading="lazy" decoding="async" />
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
                        onClick={() => onCopy(item.id, item.localPath ?? "")}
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
  );
});
