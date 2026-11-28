import { memo, useId, useMemo, useState } from "react";
import type { JobMetricPoint, JobState } from "../api";

interface LossChartProps {
  metrics: JobMetricPoint[];
  jobState?: JobState;
}

interface PlottedPoint {
  x: number;
  y: number;
  step: number;
  loss: number;
  lr?: number;
  gpuMemGb?: number;
}

const CHART_W = 580;
const CHART_H = 176;
const PAD_X = 48;
const PAD_RIGHT = 18;
const PAD_TOP = 14;
const PAD_BOTTOM = 24;
const INNER_W = CHART_W - PAD_X - PAD_RIGHT;
const INNER_H = CHART_H - PAD_TOP - PAD_BOTTOM;
const BASELINE_Y = PAD_TOP + INNER_H;
const MAX_PLOTTED_POINTS = 200;

type ValidPoint = JobMetricPoint & { loss: number };

/** Downsample large metric arrays to at most `maxPoints`, preserving first, last, and bucket extrema. */
function downsamplePoints(points: ValidPoint[], maxPoints: number): ValidPoint[] {
  if (points.length <= maxPoints) return points;
  const result: ValidPoint[] = [points[0]!];
  const interiorCount = points.length - 2;
  const bucketPairs = Math.max(1, Math.floor((maxPoints - 2) / 2));
  const bucketSize = interiorCount / bucketPairs;

  for (let b = 0; b < bucketPairs; b++) {
    const start = 1 + Math.floor(b * bucketSize);
    const end = Math.min(points.length - 1, 1 + Math.floor((b + 1) * bucketSize));
    if (start >= end) continue;
    let minIdx = start;
    let maxIdx = start;
    let minVal = points[start]!.loss;
    let maxVal = minVal;
    for (let i = start + 1; i < end; i++) {
      const val = points[i]!.loss;
      if (val < minVal) {
        minVal = val;
        minIdx = i;
      }
      if (val > maxVal) {
        maxVal = val;
        maxIdx = i;
      }
    }
    if (minIdx === maxIdx) {
      result.push(points[minIdx]!);
    } else if (minIdx < maxIdx) {
      result.push(points[minIdx]!, points[maxIdx]!);
    } else {
      result.push(points[maxIdx]!, points[minIdx]!);
    }
  }

  result.push(points[points.length - 1]!);
  return result;
}

interface StaticChartLayerProps {
  gradId: string;
  minLoss: number;
  maxLoss: number;
  lossSpan: number;
  minStep: number;
  maxStep: number;
  coords: PlottedPoint[];
  linePoints: string;
  areaPath: string;
  showStaticDots: boolean;
}

/** Static memoized SVG base layer so hovering/keyboard scrubbing never reconciles the polyline or grid. */
const StaticChartLayer = memo(function StaticChartLayer({
  gradId,
  maxLoss,
  lossSpan,
  minStep,
  maxStep,
  coords,
  linePoints,
  areaPath,
  showStaticDots,
}: StaticChartLayerProps) {
  return (
    <>
      <defs>
        <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="var(--chart-line)" stopOpacity="0.28" />
          <stop offset="100%" stopColor="var(--chart-line)" stopOpacity="0.01" />
        </linearGradient>
      </defs>

      {[0, 0.5, 1].map((frac) => {
        const y = PAD_TOP + frac * INNER_H;
        const val = maxLoss - frac * lossSpan;
        return (
          <g key={frac}>
            <line
              x1={PAD_X}
              y1={y}
              x2={CHART_W - PAD_RIGHT}
              y2={y}
              stroke="var(--chart-grid)"
              strokeDasharray={frac === 1 ? undefined : "3 3"}
              strokeWidth="1"
            />
            <text
              x={PAD_X - 8}
              y={y + 3.5}
              textAnchor="end"
              fontSize="10"
              fill="var(--text-3)"
              fontFamily="var(--font-mono)"
            >
              {val.toFixed(2)}
            </text>
          </g>
        );
      })}

      {coords.length > 1 && <path d={areaPath} fill={`url(#${gradId})`} />}

      <polyline
        fill="none"
        stroke="var(--chart-line)"
        strokeWidth="2.2"
        strokeLinejoin="round"
        strokeLinecap="round"
        points={linePoints}
      />

      {showStaticDots &&
        coords.map((c) => (
          <circle
            key={`dot-${c.step}`}
            cx={c.x}
            cy={c.y}
            r={2.8}
            fill="var(--chart-line)"
            pointerEvents="none"
          />
        ))}

      <text
        x={PAD_X}
        y={CHART_H - 4}
        fontSize="10"
        fill="var(--text-3)"
        fontFamily="var(--font-mono)"
      >
        step {minStep}
      </text>
      <text
        x={CHART_W - PAD_RIGHT}
        y={CHART_H - 4}
        textAnchor="end"
        fontSize="10"
        fill="var(--text-3)"
        fontFamily="var(--font-mono)"
      >
        step {maxStep}
      </text>
    </>
  );
});

export const LossChart = memo(function LossChart({ metrics, jobState }: LossChartProps) {
  const gradId = useId();
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const computed = useMemo(() => {
    const valid: ValidPoint[] = [];
    let minLoss = Number.POSITIVE_INFINITY;
    let maxLoss = Number.NEGATIVE_INFINITY;
    let minStep = Number.POSITIVE_INFINITY;
    let maxStep = Number.NEGATIVE_INFINITY;

    for (let i = 0; i < metrics.length; i++) {
      const m = metrics[i]!;
      if (typeof m.loss !== "number" || !Number.isFinite(m.loss)) continue;
      const point = m as ValidPoint;
      valid.push(point);
      if (point.loss < minLoss) minLoss = point.loss;
      if (point.loss > maxLoss) maxLoss = point.loss;
      if (point.step < minStep) minStep = point.step;
      if (point.step > maxStep) maxStep = point.step;
    }

    if (valid.length === 0) {
      return null;
    }

    const lossSpan = Math.max(maxLoss - minLoss, 1e-4);
    const effectiveMaxStep = Math.max(maxStep, minStep + 1);
    const stepSpan = Math.max(effectiveMaxStep - minStep, 1);

    const sampled = downsamplePoints(valid, MAX_PLOTTED_POINTS);
    const coords: PlottedPoint[] = sampled.map((p) => ({
      x: PAD_X + ((p.step - minStep) / stepSpan) * INNER_W,
      y: PAD_TOP + (1 - (p.loss - minLoss) / lossSpan) * INNER_H,
      step: p.step,
      loss: p.loss,
      lr: p.lr,
      gpuMemGb: p.gpuMemGb,
    }));

    const linePoints = coords.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");
    const areaPath =
      coords.length > 1
        ? [
            `M ${coords[0]!.x.toFixed(1)} ${BASELINE_Y.toFixed(1)}`,
            ...coords.map((c) => `L ${c.x.toFixed(1)} ${c.y.toFixed(1)}`),
            `L ${coords[coords.length - 1]!.x.toFixed(1)} ${BASELINE_Y.toFixed(1)}`,
            "Z",
          ].join(" ")
        : "";

    const hitColumns = coords.map((c, idx) => {
      const prevX = idx > 0 ? coords[idx - 1]!.x : PAD_X;
      const nextX = idx < coords.length - 1 ? coords[idx + 1]!.x : CHART_W - PAD_RIGHT;
      const left = idx === 0 ? PAD_X : (prevX + c.x) / 2;
      const right = idx === coords.length - 1 ? CHART_W - PAD_RIGHT : (c.x + nextX) / 2;
      return {
        idx,
        step: c.step,
        loss: c.loss,
        x: left,
        width: Math.max(2, right - left),
      };
    });

    const first = valid[0]!;
    const latest = valid[valid.length - 1]!;
    const deltaPct =
      first.loss > 0 ? (((latest.loss - first.loss) / first.loss) * 100).toFixed(1) : null;

    return {
      totalCount: valid.length,
      downsampled: sampled.length < valid.length,
      minLoss,
      maxLoss,
      lossSpan,
      minStep,
      maxStep: effectiveMaxStep,
      coords,
      hitColumns,
      linePoints,
      areaPath,
      first,
      latest,
      deltaPct,
    };
  }, [metrics]);

  if (!computed) {
    const emptyStatus =
      jobState === "failed"
        ? "Run ended with an error before recording step metrics."
        : jobState === "cancelled"
          ? "Run was cancelled before step metrics were recorded."
          : jobState === "completed"
            ? "Completed without structured loss metrics."
            : "Waiting for training metrics…";
    return (
      <div className="chart-box">
        <div className="chart-meta">
          <strong>Loss Curve</strong>
          <span>{emptyStatus}</span>
        </div>
        <div className="chart-empty">
          <span className="card-sub">
            {jobState === "failed" || jobState === "cancelled"
              ? "Inspect the error details or log stream below for diagnostics."
              : 'Structured step events ({"event":"step","loss":…}) plot live here as training runs.'}
          </span>
        </div>
      </div>
    );
  }

  const safeHoverIdx =
    hoverIdx !== null && hoverIdx >= 0 && hoverIdx < computed.coords.length ? hoverIdx : null;
  const activePoint = safeHoverIdx !== null ? computed.coords[safeHoverIdx]! : null;

  function handleKeyDown(e: React.KeyboardEvent<SVGSVGElement>) {
    if (!computed || computed.coords.length === 0) return;
    const lastIdx = computed.coords.length - 1;
    if (e.key === "ArrowRight") {
      e.preventDefault();
      setHoverIdx((prev) => (prev === null ? 0 : Math.min(lastIdx, prev + 1)));
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      setHoverIdx((prev) => (prev === null ? lastIdx : Math.max(0, prev - 1)));
    } else if (e.key === "Home") {
      e.preventDefault();
      setHoverIdx(0);
    } else if (e.key === "End") {
      e.preventDefault();
      setHoverIdx(lastIdx);
    } else if (e.key === "Escape") {
      setHoverIdx(null);
    }
  }

  return (
    <div className="chart-box">
      <div className="chart-meta">
        <span>
          <strong>Loss Curve</strong>{" "}
          <span className="chart-steps-pill">
            {computed.totalCount.toLocaleString()} step{computed.totalCount === 1 ? "" : "s"}
          </span>
          {computed.deltaPct && Number(computed.deltaPct) < 0 && (
            <span className="chart-delta-pill">{computed.deltaPct}%</span>
          )}
        </span>
        {activePoint ? (
          <span className="chart-readout" aria-live="polite">
            Step <strong>{activePoint.step}</strong> · Loss{" "}
            <strong>{activePoint.loss.toFixed(4)}</strong>
            {typeof activePoint.gpuMemGb === "number"
              ? ` · VRAM ${activePoint.gpuMemGb.toFixed(2)} GB`
              : ""}
          </span>
        ) : (
          <span>
            Start <strong>{computed.first.loss.toFixed(4)}</strong> · Min{" "}
            <strong>{computed.minLoss.toFixed(4)}</strong> · Latest{" "}
            <strong>{computed.latest.loss.toFixed(4)}</strong>
          </span>
        )}
      </div>

      <svg
        viewBox={`0 0 ${CHART_W} ${CHART_H}`}
        width="100%"
        height={CHART_H}
        role="img"
        /* biome-ignore lint/a11y/noNoninteractiveTabindex: keyboard arrow scrubbing on loss chart */
        tabIndex={0}
        className="loss-chart-svg"
        aria-label={
          activePoint
            ? `Training loss curve: step ${activePoint.step}, loss ${activePoint.loss.toFixed(4)}. Use Left and Right arrow keys to inspect steps.`
            : `Training loss curve across ${computed.totalCount} steps. Press Left or Right arrow keys to inspect individual steps.`
        }
        onMouseLeave={() => setHoverIdx(null)}
        onBlur={() => setHoverIdx(null)}
        onKeyDown={handleKeyDown}
      >
        <StaticChartLayer
          gradId={gradId}
          minLoss={computed.minLoss}
          maxLoss={computed.maxLoss}
          lossSpan={computed.lossSpan}
          minStep={computed.minStep}
          maxStep={computed.maxStep}
          coords={computed.coords}
          linePoints={computed.linePoints}
          areaPath={computed.areaPath}
          showStaticDots={computed.coords.length <= 40}
        />

        {/* Dynamic hover/focus cursor overlay */}
        {activePoint && (
          <g className="chart-cursor-overlay" pointerEvents="none">
            <line
              x1={activePoint.x}
              y1={PAD_TOP}
              x2={activePoint.x}
              y2={BASELINE_Y}
              stroke="var(--chart-line)"
              strokeOpacity="0.45"
              strokeWidth="1.2"
              strokeDasharray="3 3"
            />
            <circle
              cx={activePoint.x}
              cy={activePoint.y}
              r={5}
              fill="var(--surface)"
              stroke="var(--chart-line)"
              strokeWidth="2.4"
            />
          </g>
        )}

        {/* Full-height invisible hit columns for effortless hover scrubbing */}
        <g className="chart-hit-layer">
          {computed.hitColumns.map((col) => (
            <rect
              key={`hit-${col.idx}`}
              data-hit-step={col.step}
              x={col.x}
              y={PAD_TOP}
              width={col.width}
              height={INNER_H}
              fill="transparent"
              style={{ cursor: "crosshair" }}
              onMouseEnter={() => setHoverIdx(col.idx)}
            >
              <title>{`step ${col.step}: loss ${col.loss.toFixed(4)}`}</title>
            </rect>
          ))}
        </g>
      </svg>
    </div>
  );
});
