import { memo, useMemo, useRef, useState } from "react";
import { type EmbeddingsResult, type SessionRecord, createEmbeddings } from "../../api";
import { ColdStartProgress } from "../ColdStartProgress";
import { ErrorBanner } from "../ErrorBanner";
import { ForgeSelect } from "../ForgeSelect";
import { CheckIcon, CopyIcon, EmbedIcon } from "../Icons";
import {
  EMBED_DIMENSION_OPTIONS,
  EMBED_MODELS,
  EMBED_PRESETS,
  isSubmitShortcut,
  modelToSelectOption,
  sessionStatusLabel,
} from "./ModelCatalog";
import { ModelFormulaStrip } from "./ModelFormulaStrip";

const EMBED_SELECT_OPTIONS = EMBED_MODELS.map((m) => modelToSelectOption(m));

interface EmbedPanelProps {
  session: SessionRecord | undefined;
  onRefresh: () => Promise<void>;
  onLoadingChange: (loading: boolean) => void;
  copiedKey: string | null;
  onCopy: (key: string, value: string) => void;
}

export function cosineSimilarity(a: readonly number[], b: readonly number[]): number {
  const len = Math.min(a.length, b.length);
  if (len === 0) return 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < len; i++) {
    const va = a[i]!;
    const vb = b[i]!;
    dot += va * vb;
    normA += va * va;
    normB += vb * vb;
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom > 0 ? dot / denom : 0;
}

function vectorNorm(vec: readonly number[]): number {
  let sum = 0;
  for (let i = 0; i < vec.length; i++) {
    sum += vec[i]! * vec[i]!;
  }
  return Math.sqrt(sum);
}

export const EmbedPanel = memo(function EmbedPanel({
  session,
  onRefresh,
  onLoadingChange,
  copiedKey,
  onCopy,
}: EmbedPanelProps) {
  const [batchText, setBatchText] = useState<string>(EMBED_PRESETS[0].lines);
  const [model, setModel] = useState<string>(EMBED_MODELS[0].id);
  const [targetDimensions, setTargetDimensions] = useState<string>("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<{ texts: string[]; response: EmbeddingsResult } | null>(
    null,
  );
  const [hoveredCell, setHoveredCell] = useState<{
    row: number;
    col: number;
    score: number;
  } | null>(null);
  const formRef = useRef<HTMLFormElement | null>(null);

  const selectedFormula = EMBED_MODELS.find((m) => m.id === model) ?? EMBED_MODELS[0];

  const parsedLines = useMemo(
    () =>
      batchText
        .split(/\r?\n/)
        .map((l) => l.trim())
        .filter((l) => l.length > 0),
    [batchText],
  );

  const similarityMatrix = useMemo(() => {
    if (!result || result.response.data.length < 2) return null;
    const sorted = [...result.response.data].sort((a, b) => a.index - b.index);
    const n = Math.min(sorted.length, 12);
    const rows: Array<{
      rowIndex: number;
      rowId: string;
      label: string;
      cells: Array<{ cellId: string; colIndex: number; score: number }>;
    }> = [];
    for (let i = 0; i < n; i++) {
      const cells: Array<{ cellId: string; colIndex: number; score: number }> = [];
      for (let j = 0; j < n; j++) {
        cells.push({
          cellId: `sim-${sorted[i]!.index}-${sorted[j]!.index}`,
          colIndex: j,
          score: cosineSimilarity(sorted[i]!.embedding, sorted[j]!.embedding),
        });
      }
      rows.push({
        rowIndex: i,
        rowId: `sim-row-${sorted[i]!.index}`,
        label: result.texts[i] ?? `#${i + 1}`,
        cells,
      });
    }
    return rows;
  }, [result]);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (parsedLines.length === 0 || loading) return;
    setLoading(true);
    onLoadingChange(true);
    setError(null);
    setHoveredCell(null);
    try {
      const parsedDims = targetDimensions ? Number.parseInt(targetDimensions, 10) : undefined;
      const res = await createEmbeddings({
        input: parsedLines,
        model,
        ...(parsedDims && Number.isFinite(parsedDims) ? { dimensions: parsedDims } : {}),
      });
      setResult({ texts: parsedLines, response: res });
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
      onLoadingChange(false);
      void onRefresh();
    }
  }

  const orderedVectors = useMemo(
    () => (result ? [...result.response.data].sort((a, b) => a.index - b.index) : []),
    [result],
  );
  const dimensions = orderedVectors[0]?.embedding.length ?? 0;

  return (
    <div className="grid-studio-split">
      <section className="card">
        <div className="card-header">
          <div className="card-header-text">
            <h2 className="card-title">Text Embeddings</h2>
            <p className="card-sub">
              OpenAI-compatible batch vectors &amp; cosine similarity on T4/L4.
            </p>
          </div>
          <span className={`badge ${session ? "ok" : "accent"}`}>
            {sessionStatusLabel(session)}
          </span>
        </div>

        <ErrorBanner error={error} style={{ marginBottom: 12 }} />

        <form ref={formRef} className="form-stack" onSubmit={(e) => void handleSubmit(e)}>
          <div className="field">
            <label htmlFor="embed-model">Embedding Model &amp; Formula</label>
            <ForgeSelect
              id="embed-model"
              value={model}
              onChange={setModel}
              options={EMBED_SELECT_OPTIONS}
              ariaLabel="Embedding model"
              searchPlaceholder="Search BGE, Qwen3-Embedding, Gemma, Arctic…"
            />
            <ModelFormulaStrip model={selectedFormula} />
          </div>

          <div className="field">
            <label htmlFor="embed-dimensions">Output Dimensions (MRL Truncation)</label>
            <ForgeSelect
              id="embed-dimensions"
              value={targetDimensions}
              onChange={setTargetDimensions}
              options={EMBED_DIMENSION_OPTIONS}
              ariaLabel="Embedding dimensions"
            />
          </div>

          <div className="field">
            <div className="field-label-row">
              <label htmlFor="embed-input">Texts to Embed (one per line)</label>
              <span className="badge">
                {parsedLines.length} text{parsedLines.length === 1 ? "" : "s"}
              </span>
            </div>
            <textarea
              id="embed-input"
              className="textarea"
              rows={6}
              value={batchText}
              onChange={(e) => setBatchText(e.target.value)}
              onKeyDown={(e) => {
                if (isSubmitShortcut(e)) {
                  e.preventDefault();
                  formRef.current?.requestSubmit();
                }
              }}
              placeholder="Enter one or more sentences (one per line) to generate vectors and compare similarity…"
              required
            />
            <div className="preset-row">
              {EMBED_PRESETS.map((preset) => (
                <button
                  key={preset.label}
                  type="button"
                  className={`preset-chip ${batchText === preset.lines ? "active" : ""}`}
                  onClick={() => setBatchText(preset.lines)}
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>

          <div className="cta-row">
            <button
              type="submit"
              className="btn btn-primary"
              disabled={loading || parsedLines.length === 0}
            >
              {loading ? "Booting GPU & Embedding…" : "Generate Embeddings"}
            </button>
            <span className="cta-hint">~1.24 CU/hr on T4 · ⌘↵ to run</span>
          </div>
        </form>

        <ColdStartProgress recipeId="embed-serve" session={session} isRequestActive={loading} />
      </section>

      <section className="card">
        <div className="card-header">
          <div className="card-header-text">
            <h3 className="card-title">Vectors &amp; Similarity Matrix</h3>
            <p className="card-sub">
              Inspect embedding dimensions, L2 norms, and pairwise cosine similarity.
            </p>
          </div>
          {result && (
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => onCopy("embed-json", JSON.stringify(result.response, null, 2))}
            >
              {copiedKey === "embed-json" ? (
                <>
                  <CheckIcon size={13} />
                  <span>Copied!</span>
                </>
              ) : (
                <>
                  <CopyIcon size={13} />
                  <span>Copy JSON</span>
                </>
              )}
            </button>
          )}
        </div>

        {result ? (
          <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
              <span className="badge accent">{result.response.model}</span>
              <span className="badge ok">{dimensions} dims</span>
              <span className="badge">
                {orderedVectors.length} vector{orderedVectors.length === 1 ? "" : "s"}
              </span>
              {result.response.usage && (
                <span className="badge">{result.response.usage.total_tokens} tokens</span>
              )}
            </div>

            {similarityMatrix && (
              <div className="embed-matrix-box">
                <div className="chart-meta">
                  <strong>Pairwise Cosine Similarity</strong>
                  {hoveredCell ? (
                    <span className="chart-readout">
                      #{hoveredCell.row + 1} ↔ #{hoveredCell.col + 1}:{" "}
                      <strong>{hoveredCell.score.toFixed(4)}</strong>
                    </span>
                  ) : (
                    <span className="card-sub">Hover cells to compare text pairs</span>
                  )}
                </div>
                <div className="embed-matrix-scroll">
                  <table
                    className="embed-matrix-table"
                    aria-label="Pairwise cosine similarity matrix"
                  >
                    <thead>
                      <tr>
                        <th aria-label="Row" />
                        {similarityMatrix.map((entry) => (
                          <th key={`col-${entry.rowId}`} scope="col" title={entry.label}>
                            #{entry.rowIndex + 1}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {similarityMatrix.map((row) => (
                        <tr key={row.rowId}>
                          <th scope="row" title={row.label}>
                            #{row.rowIndex + 1}
                          </th>
                          {row.cells.map((cell) => {
                            const intensity = Math.max(0, Math.min(1, (cell.score + 1) / 2));
                            const isSelf = row.rowIndex === cell.colIndex;
                            return (
                              <td
                                key={cell.cellId}
                                className={`embed-matrix-cell ${isSelf ? "is-self" : ""}`}
                                style={{
                                  backgroundColor: isSelf
                                    ? "var(--surface-3)"
                                    : `color-mix(in srgb, var(--accent) ${Math.round(intensity * 34)}%, var(--surface))`,
                                }}
                                title={`#${row.rowIndex + 1} vs #${cell.colIndex + 1}: ${cell.score.toFixed(4)}`}
                                onMouseEnter={() =>
                                  setHoveredCell({
                                    row: row.rowIndex,
                                    col: cell.colIndex,
                                    score: cell.score,
                                  })
                                }
                                onMouseLeave={() => setHoveredCell(null)}
                              >
                                {cell.score.toFixed(2)}
                              </td>
                            );
                          })}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            <div className="embed-vectors-list">
              {orderedVectors.map((item, idx) => {
                const text = result.texts[item.index] ?? result.texts[idx] ?? `Item #${idx + 1}`;
                const preview = item.embedding
                  .slice(0, 6)
                  .map((v) => v.toFixed(4))
                  .join(", ");
                const norm = vectorNorm(item.embedding);
                return (
                  <div className="embed-vector-row" key={`vec-${item.index}`}>
                    <div className="embed-vector-head">
                      <span className="gpu-tag sm">#{idx + 1}</span>
                      <span className="embed-vector-text" title={text}>
                        {text}
                      </span>
                      <span className="mono-dim">‖v‖={norm.toFixed(3)}</span>
                    </div>
                    <code className="embed-vector-preview">
                      [{preview}
                      {item.embedding.length > 6 ? `, … +${item.embedding.length - 6} dims` : ""}]
                    </code>
                  </div>
                );
              })}
            </div>
          </div>
        ) : (
          <div className="empty-canvas">
            <EmbedIcon size={28} />
            <strong>No embeddings generated yet</strong>
            <span className="card-sub">
              Enter multiple lines on the left to compute normalized dense vectors and inspect their
              pairwise semantic similarity.
            </span>
          </div>
        )}
      </section>
    </div>
  );
});
