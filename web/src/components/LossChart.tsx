import { useId, useState } from "react";
import type { JobMetricPoint, JobState } from "../api";

interface LossChartProps {
  metrics: JobMetricPoint[];
  jobState?: JobState;
}

export function LossChart({ metrics, jobState }: LossChartProps) {
  const gradId = useId();
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const points = metrics.filter(
    (m): m is JobMetricPoint & { loss: number } => typeof m.loss === "number",
  );

  if (points.length === 0) {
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

  const width = 580;
  const height = 176;
  const padX = 48;
  const padTop = 14;
  const padBottom = 24;
  const innerW = width - padX - 18;
  const innerH = height - padTop - padBottom;

  const losses = points.map((p) => p.loss);
  const steps = points.map((p) => p.step);
  const minLoss = Math.min(...losses);
  const maxLoss = Math.max(...losses);
  const lossSpan = Math.max(maxLoss - minLoss, 1e-4);

  const minStep = Math.min(...steps);
  const maxStep = Math.max(...steps, minStep + 1);
  const stepSpan = Math.max(maxStep - minStep, 1);

  const coords = points.map((p) => {
    const x = padX + ((p.step - minStep) / stepSpan) * innerW;
    const y = padTop + (1 - (p.loss - minLoss) / lossSpan) * innerH;
    return { x, y, step: p.step, loss: p.loss, lr: p.lr, gpuMemGb: p.gpuMemGb };
  });

  const linePoints = coords.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");
  const baselineY = padTop + innerH;
  const areaPath = [
    `M ${coords[0]!.x.toFixed(1)} ${baselineY.toFixed(1)}`,
    ...coords.map((c) => `L ${c.x.toFixed(1)} ${c.y.toFixed(1)}`),
    `L ${coords[coords.length - 1]!.x.toFixed(1)} ${baselineY.toFixed(1)}`,
    "Z",
  ].join(" ");

  const latest = points[points.length - 1]!;
  const first = points[0]!;
  const activePoint = hoverIdx !== null ? coords[hoverIdx] : null;
  const deltaPct =
    first.loss > 0 ? (((latest.loss - first.loss) / first.loss) * 100).toFixed(1) : null;

  return (
    <div className="chart-box">
      <div className="chart-meta">
        <span>
          <strong>Loss Curve</strong>{" "}
          <span className="chart-steps-pill">
            {points.length} step{points.length === 1 ? "" : "s"}
          </span>
          {deltaPct && Number(deltaPct) < 0 && (
            <span className="chart-delta-pill">{deltaPct}%</span>
          )}
        </span>
        {activePoint ? (
          <span className="chart-readout">
            Step <strong>{activePoint.step}</strong> · Loss{" "}
            <strong>{activePoint.loss.toFixed(4)}</strong>
            {typeof activePoint.gpuMemGb === "number"
              ? ` · VRAM ${activePoint.gpuMemGb.toFixed(2)} GB`
              : ""}
          </span>
        ) : (
          <span>
            Start <strong>{first.loss.toFixed(4)}</strong> · Min{" "}
            <strong>{minLoss.toFixed(4)}</strong> · Latest <strong>{latest.loss.toFixed(4)}</strong>
          </span>
        )}
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        width="100%"
        height="176"
        role="img"
        aria-label="Training loss curve"
        onMouseLeave={() => setHoverIdx(null)}
      >
        <defs>
          <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="var(--chart-line)" stopOpacity="0.28" />
            <stop offset="100%" stopColor="var(--chart-line)" stopOpacity="0.01" />
          </linearGradient>
        </defs>

        {[0, 0.5, 1].map((frac) => {
          const y = padTop + frac * innerH;
          const val = maxLoss - frac * lossSpan;
          return (
            <g key={frac}>
              <line
                x1={padX}
                y1={y}
                x2={width - 18}
                y2={y}
                stroke="var(--chart-grid)"
                strokeDasharray={frac === 1 ? undefined : "3 3"}
                strokeWidth="1"
              />
              <text
                x={padX - 8}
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
          strokeWidth="2.4"
          strokeLinejoin="round"
          strokeLinecap="round"
          points={linePoints}
        />

        {coords.map((c, idx) => {
          const hovered = hoverIdx === idx;
          return (
            <g key={c.step} onMouseEnter={() => setHoverIdx(idx)} style={{ cursor: "pointer" }}>
              {hovered && (
                <line
                  x1={c.x}
                  y1={padTop}
                  x2={c.x}
                  y2={baselineY}
                  stroke="var(--chart-line)"
                  strokeOpacity="0.35"
                  strokeWidth="1"
                />
              )}
              <circle
                cx={c.x}
                cy={c.y}
                r={hovered ? 5 : 3.2}
                fill={hovered ? "var(--surface)" : "var(--chart-line)"}
                stroke="var(--chart-line)"
                strokeWidth={hovered ? 2.4 : 0}
              >
                <title>{`step ${c.step}: loss ${c.loss.toFixed(4)}`}</title>
              </circle>
            </g>
          );
        })}

        <text
          x={padX}
          y={height - 4}
          fontSize="10"
          fill="var(--text-3)"
          fontFamily="var(--font-mono)"
        >
          step {minStep}
        </text>
        <text
          x={width - 18}
          y={height - 4}
          textAnchor="end"
          fontSize="10"
          fill="var(--text-3)"
          fontFamily="var(--font-mono)"
        >
          step {maxStep}
        </text>
      </svg>
    </div>
  );
}
