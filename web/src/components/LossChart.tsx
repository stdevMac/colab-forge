import type { JobMetricPoint } from "../api";

interface LossChartProps {
  metrics: JobMetricPoint[];
}

export function LossChart({ metrics }: LossChartProps) {
  const points = metrics.filter(
    (m): m is JobMetricPoint & { loss: number } => typeof m.loss === "number",
  );

  if (points.length === 0) {
    return (
      <div className="chart-box">
        <div className="chart-meta">
          <span>Loss Curve</span>
          <span>Waiting for training metrics...</span>
        </div>
        <div
          style={{ height: 140, display: "flex", alignItems: "center", justifyContent: "center" }}
        >
          <span className="card-sub">
            Structured JSON step metrics ({'{"event":"step","loss":...}'}) plot live here.
          </span>
        </div>
      </div>
    );
  }

  const width = 560;
  const height = 160;
  const padX = 44;
  const padY = 16;
  const innerW = width - padX * 2;
  const innerH = height - padY * 2;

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
    const y = padY + (1 - (p.loss - minLoss) / lossSpan) * innerH;
    return { x, y, step: p.step, loss: p.loss };
  });

  const polyline = coords.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");
  const latest = points[points.length - 1]!;
  const first = points[0]!;

  return (
    <div className="chart-box">
      <div className="chart-meta">
        <span>
          <strong>Loss Curve</strong> ({points.length} step{points.length === 1 ? "" : "s"})
        </span>
        <span>
          Start: <strong>{first.loss.toFixed(4)}</strong> · Min:{" "}
          <strong>{minLoss.toFixed(4)}</strong> · Latest: <strong>{latest.loss.toFixed(4)}</strong>
        </span>
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        width="100%"
        height="160"
        role="img"
        aria-label="Training loss curve"
      >
        {/* Horizontal gridlines */}
        {[0, 0.5, 1].map((frac) => {
          const y = padY + frac * innerH;
          const val = maxLoss - frac * lossSpan;
          return (
            <g key={frac}>
              <line
                x1={padX}
                y1={y}
                x2={width - padX}
                y2={y}
                stroke="var(--chart-grid)"
                strokeWidth="1"
              />
              <text
                x={padX - 6}
                y={y + 4}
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

        {/* Line */}
        <polyline
          fill="none"
          stroke="var(--chart-line)"
          strokeWidth="2.2"
          strokeLinejoin="round"
          strokeLinecap="round"
          points={polyline}
        />

        {/* Points */}
        {coords.map((c) => (
          <circle key={c.step} cx={c.x} cy={c.y} r="3" fill="var(--chart-line)">
            <title>{`step ${c.step}: loss ${c.loss.toFixed(4)}`}</title>
          </circle>
        ))}

        {/* Step axis labels */}
        <text
          x={padX}
          y={height - 2}
          fontSize="10"
          fill="var(--text-3)"
          fontFamily="var(--font-mono)"
        >
          step {minStep}
        </text>
        <text
          x={width - padX}
          y={height - 2}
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
