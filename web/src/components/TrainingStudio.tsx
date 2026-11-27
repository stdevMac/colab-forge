import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  type GpuTier,
  type JobLogEntry,
  type JobMetricPoint,
  type JobRecord,
  type JobSseEvent,
  type PreflightDatasetResult,
  cancelJob,
  fetchJob,
  preflightDataset,
  submitJob,
} from "../api";
import { CheckIcon, CopyIcon, PlayIcon } from "./Icons";
import { LossChart } from "./LossChart";

interface TrainingStudioProps {
  jobs: JobRecord[];
  onRefresh: () => Promise<void>;
  initialJobId?: string | null;
}

const VALID_GPUS: readonly GpuTier[] = ["CPU", "T4", "L4", "A100", "G4", "H100"];
const GPU_SELECTOR_OPTIONS: Array<{ tier: GpuTier; vram: string; rate: string }> = [
  { tier: "T4", vram: "15 GB", rate: "1.24/hr" },
  { tier: "L4", vram: "23 GB", rate: "2.33/hr" },
  { tier: "A100", vram: "40 GB", rate: "8.16/hr" },
  { tier: "G4", vram: "96 GB", rate: "10.05/hr" },
];
const MODEL_PRESETS = [
  { label: "Qwen2.5 0.5B", id: "Qwen/Qwen2.5-0.5B-Instruct" },
  { label: "Qwen2.5 3B", id: "Qwen/Qwen2.5-3B-Instruct" },
  { label: "Qwen2.5 7B", id: "Qwen/Qwen2.5-7B-Instruct" },
  { label: "Llama 3.2 3B", id: "meta-llama/Llama-3.2-3B-Instruct" },
];
const SAMPLE_DATASET_PATH = "examples/sample_sft.jsonl";

function parseGpus(text: string): GpuTier[] | undefined {
  const list = text
    .split(",")
    .map((s) => s.trim().toUpperCase())
    .filter((s): s is GpuTier => (VALID_GPUS as readonly string[]).includes(s));
  return list.length > 0 ? list : undefined;
}

function toggleGpuInCsv(csv: string, tier: GpuTier): string {
  const current = parseGpus(csv) ?? [];
  const next = current.includes(tier) ? current.filter((t) => t !== tier) : [...current, tier];
  return (next.length > 0 ? next : [tier]).join(",");
}

function stateBadgeClass(state: JobRecord["state"]): string {
  if (state === "completed") return "ok";
  if (state === "failed" || state === "cancelled") return "danger";
  if (state === "running" || state === "uploading" || state === "downloading") return "accent";
  return "warn";
}

function isTerminal(state: JobRecord["state"]): boolean {
  return state === "completed" || state === "failed" || state === "cancelled";
}

function resolveArtifactPath(job: JobRecord): string {
  return job.artifactsDir?.trim() || `./runs/${job.jobId}/`;
}

function logKey(entry: JobLogEntry): string {
  return `${entry.timestamp}|${entry.stream}|${entry.line}`;
}

function dedupeLogs(existing: JobLogEntry[], incoming: JobLogEntry[]): JobLogEntry[] {
  const seen = new Set(existing.map(logKey));
  const merged = [...existing];
  for (const item of incoming) {
    const key = logKey(item);
    if (!seen.has(key)) {
      seen.add(key);
      merged.push(item);
    }
  }
  return merged.slice(-500);
}

/** Clean noisy tqdm carriage-return bars & format JSON step lines for human readability. */
function formatDisplayLog(entry: JobLogEntry, cleanMode: boolean): { text: string; tone: string } {
  const raw = entry.line;
  if (!cleanMode) {
    return { text: raw, tone: entry.stream };
  }

  // Pretty-print structured JSON progress lines
  if (raw.trimStart().startsWith("{") && raw.includes('"event"')) {
    try {
      const obj = JSON.parse(raw) as Record<string, unknown>;
      if (obj.event === "step") {
        const parts = [`Step ${obj.step}${obj.max_steps ? `/${obj.max_steps}` : ""}`];
        if (typeof obj.loss === "number") parts.push(`loss=${obj.loss.toFixed(4)}`);
        if (typeof obj.lr === "number") parts.push(`lr=${obj.lr.toExponential(1)}`);
        if (typeof obj.gpu_mem_gb === "number") parts.push(`VRAM=${obj.gpu_mem_gb.toFixed(2)} GB`);
        return { text: `▸ ${parts.join("  ·  ")}`, tone: "metric" };
      }
      if (obj.event === "completed") {
        return { text: "✓ Training completed — syncing output artifacts", tone: "ok" };
      }
    } catch {
      // fall through
    }
  }

  // Collapse repeated tqdm \r progress bar segments to the final segment
  if (raw.includes("it/s]") || raw.includes("s/it]") || raw.includes("█")) {
    const segments = raw
      .split(/\r|(?=\d+%\|)/)
      .map((s) => s.trim())
      .filter(Boolean);
    const last = segments[segments.length - 1] ?? raw;
    return { text: last, tone: "muted" };
  }

  return { text: raw, tone: entry.stream };
}

function extractErrorHeadline(rawError: string): string {
  const lines = rawError
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  for (let i = lines.length - 1; i >= 0; i--) {
    const line = lines[i]!;
    if (/Error:|Exception:|Failed|not implemented/i.test(line)) {
      return line.slice(0, 180);
    }
  }
  return (lines[lines.length - 1] ?? rawError).slice(0, 180);
}

export function TrainingStudio({ jobs, onRefresh, initialJobId }: TrainingStudioProps) {
  const [mode, setMode] = useState<"train-sft-lora" | "train-script">("train-sft-lora");

  // LoRA form state
  const [model, setModel] = useState("Qwen/Qwen2.5-3B-Instruct");
  const [dataset, setDataset] = useState("yahma/alpaca-cleaned");
  const [loraGpu, setLoraGpu] = useState("L4,A100,G4,T4");
  const [maxSteps, setMaxSteps] = useState("50");
  const [loraR, setLoraR] = useState("16");
  const [learningRate, setLearningRate] = useState("2e-4");
  const [batchSize, setBatchSize] = useState("2");
  const [use4bit, setUse4bit] = useState(true);

  // Pre-flight dataset validation state
  const [preflightLoading, setPreflightLoading] = useState(false);
  const [preflightResult, setPreflightResult] = useState<PreflightDatasetResult | null>(null);

  // Script form state
  const [entrypoint, setEntrypoint] = useState("examples/tiny_train.py");
  const [projectDir, setProjectDir] = useState("");
  const [dataDir, setDataDir] = useState("");
  const [scriptArgs, setScriptArgs] = useState("");
  const [scriptGpu, setScriptGpu] = useState("T4,L4,A100");
  const [keepAlive, setKeepAlive] = useState(false);

  // Selected / streaming job state
  const [selectedJobId, setSelectedJobId] = useState<string | null>(initialJobId ?? null);
  const [liveLogs, setLiveLogs] = useState<JobLogEntry[]>([]);
  const [liveMetrics, setLiveMetrics] = useState<JobMetricPoint[]>([]);
  const [liveJobDetail, setLiveJobDetail] = useState<JobRecord | null>(null);
  const [cleanLogs, setCleanLogs] = useState(true);
  const [errorExpanded, setErrorExpanded] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [cancellingJobId, setCancellingJobId] = useState<string | null>(null);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const consoleRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (initialJobId) {
      setSelectedJobId(initialJobId);
    }
  }, [initialJobId]);

  const activeJobId = selectedJobId ?? jobs[0]?.jobId ?? null;
  const selectedJob = useMemo(() => {
    const fromList = jobs.find((j) => j.jobId === activeJobId) ?? null;
    if (liveJobDetail && liveJobDetail.jobId === activeJobId) {
      return {
        ...fromList,
        ...liveJobDetail,
        metrics:
          liveMetrics.length > 0 ? liveMetrics : (liveJobDetail.metrics ?? fromList?.metrics ?? []),
      };
    }
    return fromList;
  }, [jobs, activeJobId, liveJobDetail, liveMetrics]);

  const runPreflightCheck = useCallback(async (targetDataset: string) => {
    const trimmed = targetDataset.trim();
    if (!trimmed) {
      setPreflightResult(null);
      return;
    }
    setPreflightLoading(true);
    try {
      const res = await preflightDataset(trimmed);
      setPreflightResult(res);
    } catch {
      setPreflightResult(null);
    } finally {
      setPreflightLoading(false);
    }
  }, []);

  function handleQuickFillSample() {
    setDataset(SAMPLE_DATASET_PATH);
    setMaxSteps("10");
    setError(null);
    void runPreflightCheck(SAMPLE_DATASET_PATH);
  }

  async function copyText(key: string, value: string) {
    try {
      await navigator.clipboard.writeText(value);
      setCopiedKey(key);
      window.setTimeout(() => setCopiedKey(null), 1600);
    } catch {
      // Clipboard API unavailable
    }
  }

  // Connect EventSource when activeJobId changes (with strict log deduplication)
  useEffect(() => {
    setErrorExpanded(false);
    if (!activeJobId) {
      setLiveLogs([]);
      setLiveMetrics([]);
      setLiveJobDetail(null);
      return;
    }

    let cancelled = false;
    let reachedTerminal = false;
    setLiveLogs([]);
    setLiveMetrics([]);

    void fetchJob(activeJobId)
      .then((detail) => {
        if (cancelled) return;
        reachedTerminal = isTerminal(detail.state);
        setLiveJobDetail(detail);
        setLiveLogs((prev) => dedupeLogs(prev, detail.logs ?? []));
        setLiveMetrics((prev) => (prev.length >= detail.metrics.length ? prev : detail.metrics));
      })
      .catch(() => {
        // SSE will still deliver updates if job exists
      });

    if (typeof EventSource === "undefined") {
      return () => {
        cancelled = true;
      };
    }

    const es = new EventSource(`/api/jobs/${encodeURIComponent(activeJobId)}/events`);

    es.onmessage = (msg) => {
      if (cancelled) return;
      try {
        const evt = JSON.parse(msg.data) as JobSseEvent;
        const payload =
          evt.data && typeof evt.data === "object" ? (evt.data as Record<string, unknown>) : null;

        if (evt.type === "log") {
          const entry: JobLogEntry = {
            timestamp: evt.timestamp,
            stream:
              payload?.stream === "stderr" || payload?.stream === "system"
                ? payload.stream
                : "stdout",
            line: typeof payload?.line === "string" ? payload.line : String(evt.data ?? ""),
          };
          setLiveLogs((prev) => dedupeLogs(prev, [entry]));
        } else if (evt.type === "metric" && payload && typeof payload.step === "number") {
          const point: JobMetricPoint = {
            step: payload.step,
            maxSteps: typeof payload.maxSteps === "number" ? payload.maxSteps : undefined,
            loss: typeof payload.loss === "number" ? payload.loss : undefined,
            lr: typeof payload.lr === "number" ? payload.lr : undefined,
            gpuMemGb: typeof payload.gpuMemGb === "number" ? payload.gpuMemGb : undefined,
            timestamp: evt.timestamp,
          };
          setLiveMetrics((prev) => {
            const idx = prev.findIndex((p) => p.step === point.step);
            if (idx >= 0) {
              const next = [...prev];
              next[idx] = point;
              return next;
            }
            return [...prev, point];
          });
        } else if (evt.type === "state" || evt.type === "done" || evt.type === "error") {
          void fetchJob(activeJobId)
            .then((detail) => {
              if (!cancelled) {
                reachedTerminal = isTerminal(detail.state);
                setLiveJobDetail(detail);
                if (detail.metrics.length > 0) setLiveMetrics(detail.metrics);
              }
            })
            .catch(() => {});
          void onRefresh();
          if (evt.type === "done" || evt.type === "error") {
            reachedTerminal = true;
            es.close();
          }
        }
      } catch {
        // ignore malformed SSE chunk
      }
    };

    es.onerror = () => {
      if (reachedTerminal) {
        es.close();
      }
    };

    return () => {
      cancelled = true;
      es.close();
    };
  }, [activeJobId, onRefresh]);

  useEffect(() => {
    if (liveLogs.length === 0) return;
    const el = consoleRef.current;
    if (el) {
      el.scrollTop = el.scrollHeight;
    }
  }, [liveLogs.length]);

  async function handleLaunch(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      const payload =
        mode === "train-sft-lora"
          ? {
              recipeId: "train-sft-lora",
              gpuPreferences: parseGpus(loraGpu),
              keepAlive,
              params: {
                model: model.trim(),
                dataset: dataset.trim(),
                maxSteps: Number.parseInt(maxSteps, 10) || 50,
                loraR: Number.parseInt(loraR, 10) || 16,
                learningRate: Number.parseFloat(learningRate) || 2e-4,
                batchSize: Number.parseInt(batchSize, 10) || 2,
                use4bit,
              },
            }
          : {
              recipeId: "train-script",
              gpuPreferences: parseGpus(scriptGpu),
              keepAlive,
              params: {
                entrypoint: entrypoint.trim(),
                ...(projectDir.trim() ? { projectDir: projectDir.trim() } : {}),
                ...(dataDir.trim() ? { dataDir: dataDir.trim() } : {}),
                args: scriptArgs.trim() ? scriptArgs.trim().split(/\s+/) : [],
              },
            };

      const created = await submitJob(payload);
      setSelectedJobId(created.jobId);
      await onRefresh();
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  }

  async function handleCancel(jobId: string) {
    setCancellingJobId(jobId);
    setError(null);
    try {
      await cancelJob(jobId);
      await onRefresh();
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setCancellingJobId(null);
    }
  }

  const selectedArtifactPath = selectedJob ? resolveArtifactPath(selectedJob) : null;
  const activeGpuCsv = mode === "train-sft-lora" ? loraGpu : scriptGpu;
  const selectedGpuList = parseGpus(activeGpuCsv) ?? [];

  return (
    <div className="view-stack">
      <div className="grid-training">
        {/* Launch Form Card */}
        <section className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Launch Training Job</h2>
              <p className="card-sub">Downloads checkpoints locally and stops the VM on exit.</p>
            </div>
            <div className="segmented" role="tablist" aria-label="Training recipe">
              <button
                type="button"
                className={mode === "train-sft-lora" ? "active" : ""}
                onClick={() => setMode("train-sft-lora")}
              >
                LoRA SFT
              </button>
              <button
                type="button"
                className={mode === "train-script" ? "active" : ""}
                onClick={() => setMode("train-script")}
              >
                Python Script
              </button>
            </div>
          </div>

          {error && (
            <div className="banner error" style={{ marginBottom: 12 }}>
              {error}
            </div>
          )}

          <form className="form-stack" onSubmit={(e) => void handleLaunch(e)}>
            {mode === "train-sft-lora" ? (
              <>
                <div className="field">
                  <label htmlFor="lora-model">Base Hugging Face Model</label>
                  <input
                    id="lora-model"
                    className="input"
                    value={model}
                    onChange={(e) => setModel(e.target.value)}
                    required
                  />
                  <div className="preset-row">
                    {MODEL_PRESETS.map((p) => (
                      <button
                        key={p.id}
                        type="button"
                        className={`preset-chip ${model === p.id ? "active" : ""}`}
                        onClick={() => setModel(p.id)}
                      >
                        {p.label}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="field">
                  <div className="field-label-row">
                    <label htmlFor="lora-dataset">Dataset (HF ID or local .jsonl path)</label>
                    <button
                      type="button"
                      className="btn btn-xs"
                      onClick={handleQuickFillSample}
                      title="Fill examples/sample_sft.jsonl with 10 fast smoke-test steps"
                    >
                      Use Sample Dataset
                    </button>
                  </div>
                  <div className="input-action-row">
                    <input
                      id="lora-dataset"
                      className="input"
                      value={dataset}
                      onChange={(e) => {
                        setDataset(e.target.value);
                        setPreflightResult(null);
                      }}
                      onBlur={() => void runPreflightCheck(dataset)}
                      required
                    />
                    <button
                      type="button"
                      className="btn btn-sm"
                      disabled={preflightLoading || !dataset.trim()}
                      onClick={() => void runPreflightCheck(dataset)}
                    >
                      {preflightLoading ? "Checking…" : "Check"}
                    </button>
                  </div>

                  {preflightResult && !preflightResult.unsupported && (
                    <div className="preflight-status">
                      {preflightResult.ok ? (
                        preflightResult.isLocal ? (
                          <span className="badge ok">
                            Valid JSONL
                            {typeof preflightResult.lineCount === "number"
                              ? ` · ${preflightResult.lineCount} examples`
                              : ""}
                            {preflightResult.format ? ` (${preflightResult.format})` : ""}
                          </span>
                        ) : (
                          <span className="badge accent">
                            Hugging Face dataset (validated on remote)
                          </span>
                        )
                      ) : (
                        <div className="preflight-error" role="alert">
                          Pre-flight error: {preflightResult.error ?? "Invalid dataset"}
                        </div>
                      )}
                    </div>
                  )}
                </div>

                <div className="form-row">
                  <div className="field">
                    <label htmlFor="lora-steps">Max Steps</label>
                    <input
                      id="lora-steps"
                      className="input"
                      type="number"
                      min={1}
                      value={maxSteps}
                      onChange={(e) => setMaxSteps(e.target.value)}
                    />
                  </div>
                  <div className="field">
                    <label htmlFor="lora-r">LoRA Rank (r)</label>
                    <input
                      id="lora-r"
                      className="input"
                      type="number"
                      min={1}
                      value={loraR}
                      onChange={(e) => setLoraR(e.target.value)}
                    />
                  </div>
                </div>
                <div className="form-row">
                  <div className="field">
                    <label htmlFor="lora-lr">Learning Rate</label>
                    <input
                      id="lora-lr"
                      className="input"
                      value={learningRate}
                      onChange={(e) => setLearningRate(e.target.value)}
                    />
                  </div>
                  <div className="field">
                    <label htmlFor="lora-batch">Batch Size</label>
                    <input
                      id="lora-batch"
                      className="input"
                      type="number"
                      min={1}
                      value={batchSize}
                      onChange={(e) => setBatchSize(e.target.value)}
                    />
                  </div>
                </div>

                <div className="field">
                  <label htmlFor="lora-gpu">GPU Fallback Chain (click to toggle)</label>
                  <div className="gpu-selector-grid">
                    {GPU_SELECTOR_OPTIONS.map((opt) => {
                      const active = selectedGpuList.includes(opt.tier);
                      return (
                        <button
                          key={opt.tier}
                          type="button"
                          className={`gpu-select-chip ${active ? "active" : ""}`}
                          onClick={() => setLoraGpu((prev) => toggleGpuInCsv(prev, opt.tier))}
                        >
                          <strong>{opt.tier}</strong>
                          <span>
                            {opt.vram} · {opt.rate}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                  <input
                    id="lora-gpu"
                    className="input input-compact"
                    value={loraGpu}
                    onChange={(e) => setLoraGpu(e.target.value)}
                    placeholder="L4,A100,G4,T4"
                  />
                </div>

                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={use4bit}
                    onChange={(e) => setUse4bit(e.target.checked)}
                  />
                  <span>Enable 4-bit QLoRA quantization (fits larger models on L4/T4)</span>
                </label>
              </>
            ) : (
              <>
                <div className="field">
                  <label htmlFor="script-entry">Entrypoint Script (.py)</label>
                  <input
                    id="script-entry"
                    className="input"
                    value={entrypoint}
                    onChange={(e) => setEntrypoint(e.target.value)}
                    placeholder="examples/tiny_train.py"
                    required
                  />
                </div>
                <div className="field">
                  <label htmlFor="script-project">Project Directory (optional)</label>
                  <input
                    id="script-project"
                    className="input"
                    value={projectDir}
                    onChange={(e) => setProjectDir(e.target.value)}
                    placeholder="./my-trainer"
                  />
                </div>
                <div className="field">
                  <label htmlFor="script-data">Dataset Directory (optional)</label>
                  <input
                    id="script-data"
                    className="input"
                    value={dataDir}
                    onChange={(e) => setDataDir(e.target.value)}
                    placeholder="./data"
                  />
                </div>
                <div className="field">
                  <label htmlFor="script-gpu">GPU Fallback Chain</label>
                  <div className="gpu-selector-grid">
                    {GPU_SELECTOR_OPTIONS.map((opt) => {
                      const active = selectedGpuList.includes(opt.tier);
                      return (
                        <button
                          key={opt.tier}
                          type="button"
                          className={`gpu-select-chip ${active ? "active" : ""}`}
                          onClick={() => setScriptGpu((prev) => toggleGpuInCsv(prev, opt.tier))}
                        >
                          <strong>{opt.tier}</strong>
                          <span>
                            {opt.vram} · {opt.rate}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                  <input
                    id="script-gpu"
                    className="input input-compact"
                    value={scriptGpu}
                    onChange={(e) => setScriptGpu(e.target.value)}
                  />
                </div>
                <div className="field">
                  <label htmlFor="script-args">Script Arguments (optional)</label>
                  <input
                    id="script-args"
                    className="input"
                    value={scriptArgs}
                    onChange={(e) => setScriptArgs(e.target.value)}
                    placeholder="--epochs 3"
                  />
                </div>
              </>
            )}

            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={keepAlive}
                onChange={(e) => setKeepAlive(e.target.checked)}
              />
              <span>Keep VM alive after completion (default: immediate auto-stop)</span>
            </label>

            <button type="submit" className="btn btn-primary" disabled={submitting}>
              <PlayIcon size={13} />
              <span>{submitting ? "Submitting Job…" : `Launch ${mode}`}</span>
            </button>
          </form>
        </section>

        {/* Live Telemetry & Logs Card */}
        <section className="card monitor-card">
          <div className="card-header" style={{ marginBottom: 0 }}>
            <div style={{ minWidth: 0, flex: 1 }}>
              <div className="monitor-title-row">
                <h2 className="card-title">
                  {selectedJob ? `Job ${selectedJob.jobId}` : "Live Training Monitor"}
                </h2>
                {selectedJob && (
                  <span className={`badge ${stateBadgeClass(selectedJob.state)}`}>
                    {selectedJob.state}
                  </span>
                )}
              </div>
              {selectedJob && selectedArtifactPath ? (
                <div className="artifact-copy-inline" style={{ marginTop: 4 }}>
                  <span className="gpu-tag sm">{selectedJob.gpu ?? "GPU"}</span>
                  <span className="card-sub">{selectedJob.recipeId}</span>
                  <code className="mono-ellipsis" title={selectedArtifactPath}>
                    {selectedArtifactPath}
                  </code>
                  <button
                    type="button"
                    className="btn btn-xs"
                    aria-label={`Copy artifact path for ${selectedJob.jobId}`}
                    onClick={() => void copyText("selected-artifact", selectedArtifactPath)}
                  >
                    {copiedKey === "selected-artifact" ? "Copied!" : "Copy"}
                  </button>
                </div>
              ) : (
                <p className="card-sub" style={{ marginTop: 2 }}>
                  Launch a job or select one from history to inspect live loss &amp; SSE logs.
                </p>
              )}
            </div>
            {selectedJob && !isTerminal(selectedJob.state) && (
              <button
                type="button"
                className="btn btn-danger btn-sm"
                disabled={cancellingJobId === selectedJob.jobId}
                onClick={() => void handleCancel(selectedJob.jobId)}
              >
                {cancellingJobId === selectedJob.jobId ? "Cancelling…" : "Cancel Job"}
              </button>
            )}
          </div>

          {/* Capped collapsible error drawer (never blows out layout!) */}
          {selectedJob?.error && (
            <div className="error-drawer">
              <div className="error-drawer-head">
                <div className="error-drawer-summary" title={selectedJob.error}>
                  <strong>Run Failed:</strong> {extractErrorHeadline(selectedJob.error)}
                </div>
                <div style={{ display: "flex", gap: 6, flexShrink: 0 }}>
                  <button
                    type="button"
                    className="btn btn-xs"
                    onClick={() => void copyText("job-err", selectedJob.error ?? "")}
                  >
                    {copiedKey === "job-err" ? "Copied" : "Copy Error"}
                  </button>
                  <button
                    type="button"
                    className="btn btn-xs"
                    onClick={() => setErrorExpanded((prev) => !prev)}
                  >
                    {errorExpanded ? "Collapse" : "Details"}
                  </button>
                </div>
              </div>
              {errorExpanded && <pre className="error-drawer-body">{selectedJob.error}</pre>}
            </div>
          )}

          <LossChart metrics={selectedJob?.metrics ?? liveMetrics} jobState={selectedJob?.state} />

          <div className="log-section">
            <div className="chart-meta">
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <strong>Live SSE Log Stream</strong>
                <span className="chart-steps-pill">{liveLogs.length} lines</span>
              </div>
              <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <button
                  type="button"
                  className="btn btn-xs"
                  onClick={() => setCleanLogs((prev) => !prev)}
                >
                  {cleanLogs ? "Raw logs" : "Clean view"}
                </button>
                {liveLogs.length > 0 && (
                  <button
                    type="button"
                    className="btn btn-xs"
                    onClick={() =>
                      void copyText("all-logs", liveLogs.map((l) => l.line).join("\n"))
                    }
                  >
                    {copiedKey === "all-logs" ? (
                      <>
                        <CheckIcon size={12} />
                        <span>Copied</span>
                      </>
                    ) : (
                      <>
                        <CopyIcon size={12} />
                        <span>Copy</span>
                      </>
                    )}
                  </button>
                )}
              </div>
            </div>
            <div className="log-console" ref={consoleRef} aria-live="polite">
              {liveLogs.length === 0 ? (
                <div className="log-empty">No log output yet.</div>
              ) : (
                liveLogs.map((entry, idx) => {
                  const formatted = formatDisplayLog(entry, cleanLogs);
                  return (
                    <div key={`${entry.timestamp}-${idx}`} className={`log-line ${formatted.tone}`}>
                      {formatted.text}
                    </div>
                  );
                })
              )}
            </div>
          </div>
        </section>
      </div>

      {/* Job History Table */}
      <section className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">Job History</h3>
            <p className="card-sub">
              Click any run to inspect its loss curve, cleaned logs, and local checkpoints.
            </p>
          </div>
          <span className="badge">{jobs.length} total</span>
        </div>

        {jobs.length === 0 ? (
          <div className="empty-mini">No training jobs yet. Launch your first run above.</div>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Job ID</th>
                  <th>Recipe</th>
                  <th>State</th>
                  <th>GPU</th>
                  <th className="nowrap">Final Loss</th>
                  <th>Artifacts</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {jobs.map((job) => {
                  const lastLoss =
                    job.latestMetrics?.loss ??
                    [...job.metrics].reverse().find((m) => typeof m.loss === "number")?.loss;
                  const artifactPath = resolveArtifactPath(job);
                  const copyKey = `row-artifact-${job.jobId}`;
                  return (
                    <tr
                      key={job.jobId}
                      tabIndex={0}
                      className={job.jobId === activeJobId ? "selected" : ""}
                      onClick={() => setSelectedJobId(job.jobId)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" || e.key === " ") {
                          e.preventDefault();
                          setSelectedJobId(job.jobId);
                        }
                      }}
                    >
                      <td className="nowrap">
                        <code className="job-id-code" title={job.jobId}>
                          {job.jobId.length > 14 ? `${job.jobId.slice(0, 12)}…` : job.jobId}
                        </code>
                      </td>
                      <td className="nowrap">
                        <span className="recipe-pill">{job.recipeId}</span>
                      </td>
                      <td className="nowrap">
                        <span className={`badge ${stateBadgeClass(job.state)}`}>{job.state}</span>
                      </td>
                      <td className="nowrap">
                        {job.gpu ? <span className="gpu-tag sm">{job.gpu}</span> : "—"}
                      </td>
                      <td className="nowrap mono-dim">
                        {typeof lastLoss === "number" ? lastLoss.toFixed(4) : "—"}
                      </td>
                      <td>
                        <div className="artifact-cell">
                          <span className="mono-ellipsis" title={artifactPath}>
                            {artifactPath}
                          </span>
                          <button
                            type="button"
                            className="btn btn-xs"
                            aria-label={`Copy path for ${job.jobId}`}
                            onClick={(e) => {
                              e.stopPropagation();
                              void copyText(copyKey, artifactPath);
                            }}
                          >
                            {copiedKey === copyKey ? "Copied!" : "Copy"}
                          </button>
                        </div>
                      </td>
                      <td className="nowrap">
                        {!isTerminal(job.state) ? (
                          <button
                            type="button"
                            className="btn btn-danger btn-xs"
                            disabled={cancellingJobId === job.jobId}
                            onClick={(e) => {
                              e.stopPropagation();
                              void handleCancel(job.jobId);
                            }}
                          >
                            {cancellingJobId === job.jobId ? "Cancelling…" : "Cancel"}
                          </button>
                        ) : (
                          <span className="card-sub">Inspect</span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
