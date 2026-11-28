import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  type ActiveLoraAdapter,
  type GpuTier,
  type JobArtifactsResponse,
  type JobLogEntry,
  type JobMetricPoint,
  type JobRecord,
  type JobSseEvent,
  type PreflightDatasetResult,
  cancelJob,
  fetchJob,
  fetchJobArtifacts,
  jobArtifactDownloadUrl,
  preflightDataset,
  submitJob,
} from "../api";
import { ErrorBanner } from "./ErrorBanner";
import { ForgeSelect, type ForgeSelectOption } from "./ForgeSelect";
import { CheckIcon, CopyIcon, DownloadIcon, MessageIcon, PlayIcon } from "./Icons";
import { LossChart } from "./LossChart";
import { useToast } from "./Toast";
import { CUSTOM_MODEL_SENTINEL, SFT_BASE_MODELS, modelToSelectOption } from "./genai/ModelCatalog";
import { ModelFormulaStrip } from "./genai/ModelFormulaStrip";

const LORA_MODEL_SELECT_OPTIONS: readonly ForgeSelectOption[] = [
  ...SFT_BASE_MODELS.map((m) => modelToSelectOption(m)),
  {
    value: CUSTOM_MODEL_SENTINEL,
    label: "Custom Hugging Face repo…",
    description: "Enter any causal LM org/repo-name (untested)",
    group: "Custom / Untested",
    badge: "Custom",
    tag: "Custom / Untested",
    tagTone: "warn",
    keywords: "custom huggingface repo model untested",
  },
];

interface TrainingStudioProps {
  jobs: JobRecord[];
  onRefresh: () => Promise<void>;
  initialJobId?: string | null;
  onTestLoraInChat?: (adapter: ActiveLoraAdapter) => void;
}

function formatArtifactBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

const VALID_GPUS: readonly GpuTier[] = ["CPU", "T4", "L4", "A100", "G4", "H100"];
const GPU_SELECTOR_OPTIONS: Array<{ tier: GpuTier; vram: string; rate: string }> = [
  { tier: "T4", vram: "15 GB", rate: "1.24/hr" },
  { tier: "L4", vram: "23 GB", rate: "2.33/hr" },
  { tier: "A100", vram: "40 GB", rate: "8.16/hr" },
  { tier: "G4", vram: "96 GB", rate: "10.05/hr" },
];
const SAMPLE_DATASET_PATH = "examples/sample_sft.jsonl";
const MAX_CONSOLE_LOGS = 500;
const DUPLICATE_TIMESTAMP_WINDOW_MS = 2500;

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

/**
 * Normalized content key for O(1) SSE + fetchJob log deduplication.
 * Structured JSON step/completed events get a canonical event key so minor timestamp skew
 * between `job.logs` persistence and SSE emission never duplicates step lines.
 */
export function normalizedLogContentKey(entry: JobLogEntry): {
  key: string;
  singleton: boolean;
} {
  const trimmed = entry.line.trim();
  if (trimmed.startsWith("{") && trimmed.includes('"event"')) {
    try {
      const obj = JSON.parse(trimmed) as Record<string, unknown>;
      if (obj.event === "step" && typeof obj.step === "number") {
        return { key: `evt:step:${obj.step}`, singleton: true };
      }
      if (obj.event === "completed") {
        return { key: "evt:completed", singleton: true };
      }
    } catch {
      // fall through
    }
  }
  return { key: `${entry.stream}|${trimmed}`, singleton: false };
}

class LogDeduper {
  private exactKeys = new Set<string>();
  private singletonKeys = new Set<string>();
  private recentByContent = new Map<string, number[]>();

  reset(): void {
    this.exactKeys.clear();
    this.singletonKeys.clear();
    this.recentByContent.clear();
  }

  /** Returns true if the entry is new and should be appended; false if duplicate. */
  accept(entry: JobLogEntry): boolean {
    const exact = `${entry.timestamp}|${entry.stream}|${entry.line}`;
    if (this.exactKeys.has(exact)) return false;

    const { key, singleton } = normalizedLogContentKey(entry);
    if (singleton) {
      if (this.singletonKeys.has(key)) return false;
      this.singletonKeys.add(key);
      this.exactKeys.add(exact);
      return true;
    }

    const tsMs = Date.parse(entry.timestamp);
    if (Number.isFinite(tsMs)) {
      const prevTimes = this.recentByContent.get(key);
      if (prevTimes) {
        for (let i = prevTimes.length - 1; i >= 0; i--) {
          if (Math.abs(tsMs - prevTimes[i]!) <= DUPLICATE_TIMESTAMP_WINDOW_MS) {
            this.exactKeys.add(exact);
            return false;
          }
        }
        prevTimes.push(tsMs);
        if (prevTimes.length > 8) prevTimes.shift();
      } else {
        this.recentByContent.set(key, [tsMs]);
      }
    }

    this.exactKeys.add(exact);
    return true;
  }
}

interface FormattedLogLine {
  id: string;
  raw: string;
  stream: JobLogEntry["stream"];
  cleanText: string;
  cleanTone: string;
}

/** Clean noisy tqdm carriage-return bars & format JSON step lines once per log arrival. */
function formatDisplayLogOnce(entry: JobLogEntry, seq: number): FormattedLogLine {
  const raw = entry.line;
  let cleanText = raw;
  let cleanTone: string = entry.stream;

  if (raw.trimStart().startsWith("{") && raw.includes('"event"')) {
    try {
      const obj = JSON.parse(raw) as Record<string, unknown>;
      if (obj.event === "step") {
        const parts = [`Step ${obj.step}${obj.max_steps ? `/${obj.max_steps}` : ""}`];
        if (typeof obj.loss === "number") parts.push(`loss=${obj.loss.toFixed(4)}`);
        if (typeof obj.lr === "number") parts.push(`lr=${obj.lr.toExponential(1)}`);
        if (typeof obj.gpu_mem_gb === "number") parts.push(`VRAM=${obj.gpu_mem_gb.toFixed(2)} GB`);
        cleanText = `▸ ${parts.join("  ·  ")}`;
        cleanTone = "metric";
      } else if (obj.event === "completed") {
        cleanText = "✓ Training completed — syncing output artifacts";
        cleanTone = "ok";
      }
    } catch {
      // fall through
    }
  } else if (raw.includes("it/s]") || raw.includes("s/it]") || raw.includes("█")) {
    const segments = raw
      .split(/\r|(?=\d+%\|)/)
      .map((s) => s.trim())
      .filter(Boolean);
    cleanText = segments[segments.length - 1] ?? raw;
    cleanTone = "muted";
  }

  return {
    id: `${entry.timestamp}-${seq}`,
    raw,
    stream: entry.stream,
    cleanText,
    cleanTone,
  };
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

const LogConsoleCard = memo(function LogConsoleCard({
  logs,
  cleanLogs,
  onToggleClean,
  copiedKey,
  onCopyLogs,
}: {
  logs: FormattedLogLine[];
  cleanLogs: boolean;
  onToggleClean: () => void;
  copiedKey: string | null;
  onCopyLogs: () => void;
}) {
  const consoleRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (logs.length === 0) return;
    const el = consoleRef.current;
    if (el) {
      el.scrollTop = el.scrollHeight;
    }
  }, [logs.length]);

  return (
    <div className="log-section">
      <div className="chart-meta">
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <strong>Live SSE Log Stream</strong>
          <span className="chart-steps-pill">{logs.length} lines</span>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <button type="button" className="btn btn-xs" onClick={onToggleClean}>
            {cleanLogs ? "Raw logs" : "Clean view"}
          </button>
          {logs.length > 0 && (
            <button type="button" className="btn btn-xs" onClick={onCopyLogs}>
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
        {logs.length === 0 ? (
          <div className="log-empty">No log output yet.</div>
        ) : (
          logs.map((item) => (
            <div key={item.id} className={`log-line ${cleanLogs ? item.cleanTone : item.stream}`}>
              {cleanLogs ? item.cleanText : item.raw}
            </div>
          ))
        )}
      </div>
    </div>
  );
});

const JobHistoryTable = memo(function JobHistoryTable({
  jobs,
  activeJobId,
  cancellingJobId,
  copiedKey,
  onSelectJob,
  onCopyPath,
  onCancelJob,
}: {
  jobs: JobRecord[];
  activeJobId: string | null;
  cancellingJobId: string | null;
  copiedKey: string | null;
  onSelectJob: (jobId: string) => void;
  onCopyPath: (copyKey: string, path: string) => void;
  onCancelJob: (jobId: string) => void;
}) {
  return (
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
                  [...(job.metrics ?? [])].reverse().find((m) => typeof m.loss === "number")?.loss;
                const artifactPath = resolveArtifactPath(job);
                const copyKey = `row-artifact-${job.jobId}`;
                const isSelected = job.jobId === activeJobId;
                return (
                  <tr
                    key={job.jobId}
                    tabIndex={0}
                    className={isSelected ? "selected" : ""}
                    onClick={() => onSelectJob(job.jobId)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        onSelectJob(job.jobId);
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
                            onCopyPath(copyKey, artifactPath);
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
                            onCancelJob(job.jobId);
                          }}
                        >
                          {cancellingJobId === job.jobId ? "Cancelling…" : "Cancel"}
                        </button>
                      ) : (
                        <button
                          type="button"
                          className={`btn btn-xs ${isSelected ? "btn-ghost-active" : "btn-ghost"}`}
                          onClick={(e) => {
                            e.stopPropagation();
                            onSelectJob(job.jobId);
                          }}
                        >
                          {isSelected ? "Inspecting" : "Inspect"}
                        </button>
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
  );
});

export function TrainingStudio({
  jobs,
  onRefresh,
  initialJobId,
  onTestLoraInChat,
}: TrainingStudioProps) {
  const { pushToast } = useToast();
  const [mode, setMode] = useState<"train-sft-lora" | "train-script">("train-sft-lora");

  // LoRA form state
  const [modelSelect, setModelSelect] = useState<string>(SFT_BASE_MODELS[0].id);
  const [customModel, setCustomModel] = useState("");
  const [dataset, setDataset] = useState("yahma/alpaca-cleaned");
  const [textField, setTextField] = useState("");
  const [loraGpu, setLoraGpu] = useState("L4,A100,G4,T4");
  const [maxSteps, setMaxSteps] = useState("50");
  const [loraR, setLoraR] = useState("16");
  const [learningRate, setLearningRate] = useState("2e-4");
  const [batchSize, setBatchSize] = useState("2");
  const [use4bit, setUse4bit] = useState(true);
  const [useRslora, setUseRslora] = useState(false);
  const [neftuneNoiseAlpha, setNeftuneNoiseAlpha] = useState("");

  const effectiveModel =
    modelSelect === CUSTOM_MODEL_SENTINEL
      ? customModel.trim() || SFT_BASE_MODELS[0].id
      : modelSelect;
  const selectedLoraFormula =
    modelSelect === CUSTOM_MODEL_SENTINEL
      ? null
      : (SFT_BASE_MODELS.find((m) => m.id === modelSelect) ?? SFT_BASE_MODELS[0]);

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
  const [liveLogs, setLiveLogs] = useState<FormattedLogLine[]>([]);
  const [liveMetrics, setLiveMetrics] = useState<JobMetricPoint[]>([]);
  const [liveJobDetail, setLiveJobDetail] = useState<JobRecord | null>(null);
  const [jobArtifacts, setJobArtifacts] = useState<JobArtifactsResponse | null>(null);
  const [loadingArtifacts, setLoadingArtifacts] = useState(false);
  const [cleanLogs, setCleanLogs] = useState(true);
  const [errorExpanded, setErrorExpanded] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [cancellingJobId, setCancellingJobId] = useState<string | null>(null);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const deduperRef = useRef<LogDeduper>(new LogDeduper());
  const logSeqRef = useRef(0);
  const pendingLogsRef = useRef<FormattedLogLine[]>([]);
  const logRafRef = useRef<number | null>(null);
  const copyTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
      if (logRafRef.current !== null) window.cancelAnimationFrame(logRafRef.current);
    };
  }, []);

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

  // Fetch local checkpoints & artifacts when inspecting a completed job
  const selectedJobState = selectedJob?.state;
  const selectedJobKey = selectedJob?.jobId ?? null;
  useEffect(() => {
    if (!selectedJobKey || selectedJobState !== "completed") {
      setJobArtifacts(null);
      setLoadingArtifacts(false);
      return;
    }
    let cancelled = false;
    setLoadingArtifacts(true);
    void fetchJobArtifacts(selectedJobKey)
      .then((res) => {
        if (!cancelled) {
          setJobArtifacts(res && Array.isArray(res.files) ? res : null);
        }
      })
      .catch(() => {
        if (!cancelled) setJobArtifacts(null);
      })
      .finally(() => {
        if (!cancelled) setLoadingArtifacts(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedJobKey, selectedJobState]);

  const runPreflightCheck = useCallback(async (targetDataset: string, targetTextField?: string) => {
    const trimmed = targetDataset.trim();
    if (!trimmed) {
      setPreflightResult(null);
      return;
    }
    setPreflightLoading(true);
    try {
      const res = await preflightDataset(trimmed, targetTextField?.trim() || undefined);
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
    void runPreflightCheck(SAMPLE_DATASET_PATH, textField);
  }

  const copyText = useCallback(
    async (key: string, value: string) => {
      try {
        await navigator.clipboard.writeText(value);
        setCopiedKey(key);
        if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
        copyTimerRef.current = window.setTimeout(() => setCopiedKey(null), 1600);
        pushToast("Copied to clipboard", "ok", 2200);
      } catch {
        // Clipboard API unavailable
      }
    },
    [pushToast],
  );

  // Connect EventSource when activeJobId changes (O(1) dedupe + rAF batching + no initial replay storm)
  useEffect(() => {
    setErrorExpanded(false);
    deduperRef.current.reset();
    pendingLogsRef.current = [];
    if (logRafRef.current !== null) {
      window.cancelAnimationFrame(logRafRef.current);
      logRafRef.current = null;
    }

    if (!activeJobId) {
      setLiveLogs([]);
      setLiveMetrics([]);
      setLiveJobDetail(null);
      return;
    }

    let cancelled = false;
    let reachedTerminal = false;
    let lastKnownState: string | null = null;
    let sawInitialSseState = false;
    setLiveLogs([]);
    setLiveMetrics([]);

    const flushPendingLogs = () => {
      logRafRef.current = null;
      if (cancelled || pendingLogsRef.current.length === 0) return;
      const batch = pendingLogsRef.current;
      pendingLogsRef.current = [];
      setLiveLogs((prev) => {
        const next = prev.length === 0 ? batch : [...prev, ...batch];
        return next.length > MAX_CONSOLE_LOGS ? next.slice(-MAX_CONSOLE_LOGS) : next;
      });
    };

    const enqueueLogs = (entries: JobLogEntry[], immediate = false) => {
      const accepted: FormattedLogLine[] = [];
      for (const entry of entries) {
        if (deduperRef.current.accept(entry)) {
          accepted.push(formatDisplayLogOnce(entry, ++logSeqRef.current));
        }
      }
      if (accepted.length === 0) return;

      if (immediate) {
        if (pendingLogsRef.current.length > 0) {
          accepted.unshift(...pendingLogsRef.current);
          pendingLogsRef.current = [];
        }
        if (logRafRef.current !== null) {
          window.cancelAnimationFrame(logRafRef.current);
          logRafRef.current = null;
        }
        setLiveLogs((prev) => {
          const next = prev.length === 0 ? accepted : [...prev, ...accepted];
          return next.length > MAX_CONSOLE_LOGS ? next.slice(-MAX_CONSOLE_LOGS) : next;
        });
        return;
      }

      pendingLogsRef.current.push(...accepted);
      if (logRafRef.current === null) {
        if (typeof window.requestAnimationFrame === "function") {
          logRafRef.current = window.requestAnimationFrame(flushPendingLogs);
        } else {
          flushPendingLogs();
        }
      }
    };

    void fetchJob(activeJobId)
      .then((detail) => {
        if (cancelled) return;
        lastKnownState = detail.state;
        reachedTerminal = isTerminal(detail.state);
        setLiveJobDetail(detail);
        enqueueLogs(detail.logs ?? [], true);
        setLiveMetrics((prev) =>
          prev.length >= (detail.metrics?.length ?? 0) ? prev : (detail.metrics ?? []),
        );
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
            timestamp: typeof payload?.timestamp === "string" ? payload.timestamp : evt.timestamp,
            stream:
              payload?.stream === "stderr" || payload?.stream === "system"
                ? payload.stream
                : "stdout",
            line: typeof payload?.line === "string" ? payload.line : String(evt.data ?? ""),
          };
          enqueueLogs([entry], false);
        } else if (evt.type === "metric" && payload && typeof payload.step === "number") {
          const point: JobMetricPoint = {
            step: payload.step,
            maxSteps: typeof payload.maxSteps === "number" ? payload.maxSteps : undefined,
            loss: typeof payload.loss === "number" ? payload.loss : undefined,
            lr: typeof payload.lr === "number" ? payload.lr : undefined,
            gpuMemGb: typeof payload.gpuMemGb === "number" ? payload.gpuMemGb : undefined,
            timestamp: typeof payload.timestamp === "string" ? payload.timestamp : evt.timestamp,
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
        } else if (evt.type === "state") {
          const incomingState = typeof payload?.state === "string" ? payload.state : null;
          // Skip redundant fetchJob + onRefresh on the initial SSE replay state event
          if (!sawInitialSseState) {
            sawInitialSseState = true;
            if (incomingState) lastKnownState = incomingState;
            return;
          }
          if (incomingState && incomingState !== lastKnownState) {
            lastKnownState = incomingState;
            setLiveJobDetail((prev) =>
              prev ? { ...prev, state: incomingState as JobRecord["state"] } : prev,
            );
            void onRefresh();
          }
        } else if (evt.type === "done" || evt.type === "error") {
          reachedTerminal = true;
          flushPendingLogs();
          void fetchJob(activeJobId)
            .then((detail) => {
              if (!cancelled) {
                setLiveJobDetail(detail);
                enqueueLogs(detail.logs ?? [], true);
                if (detail.metrics.length > 0) setLiveMetrics(detail.metrics);
              }
            })
            .catch(() => {});
          void onRefresh();
          es.close();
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
      if (logRafRef.current !== null) {
        window.cancelAnimationFrame(logRafRef.current);
        logRafRef.current = null;
      }
      es.close();
    };
  }, [activeJobId, onRefresh]);

  async function handleLaunch(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      const parsedNeftune = neftuneNoiseAlpha.trim()
        ? Number.parseFloat(neftuneNoiseAlpha.trim())
        : undefined;
      const payload =
        mode === "train-sft-lora"
          ? {
              recipeId: "train-sft-lora",
              gpuPreferences: parseGpus(loraGpu),
              keepAlive,
              params: {
                model: effectiveModel,
                dataset: dataset.trim(),
                ...(textField.trim() ? { textField: textField.trim() } : {}),
                maxSteps: Number.parseInt(maxSteps, 10) || 50,
                loraR: Number.parseInt(loraR, 10) || 16,
                learningRate: Number.parseFloat(learningRate) || 2e-4,
                batchSize: Number.parseInt(batchSize, 10) || 2,
                use4bit,
                ...(useRslora ? { useRslora: true } : {}),
                ...(parsedNeftune !== undefined &&
                Number.isFinite(parsedNeftune) &&
                parsedNeftune > 0
                  ? { neftuneNoiseAlpha: parsedNeftune }
                  : {}),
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
      pushToast(`Submitted ${created.recipeId} (${created.jobId.slice(0, 10)})`, "ok");
      await onRefresh();
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      setError(msg);
      pushToast(msg, "error");
    } finally {
      setSubmitting(false);
    }
  }

  const handleCancel = useCallback(
    async (jobId: string) => {
      setCancellingJobId(jobId);
      setError(null);
      try {
        await cancelJob(jobId);
        pushToast(`Cancelled job ${jobId.slice(0, 10)}`, "info");
        await onRefresh();
      } catch (err: unknown) {
        const msg = err instanceof Error ? err.message : String(err);
        setError(msg);
        pushToast(msg, "error");
      } finally {
        setCancellingJobId(null);
      }
    },
    [onRefresh, pushToast],
  );

  const handleCopyAllLogs = useCallback(() => {
    void copyText("all-logs", liveLogs.map((l) => l.raw).join("\n"));
  }, [copyText, liveLogs]);

  const handleToggleClean = useCallback(() => {
    setCleanLogs((prev) => !prev);
  }, []);

  const selectedArtifactPath = selectedJob ? resolveArtifactPath(selectedJob) : null;
  const activeGpuCsv = mode === "train-sft-lora" ? loraGpu : scriptGpu;
  const selectedGpuList = parseGpus(activeGpuCsv) ?? [];

  return (
    <div className="view-stack">
      <div className="grid-training">
        {/* Launch Form Card */}
        <section className="card">
          <div className="card-header">
            <div className="card-header-text">
              <h2 className="card-title">Launch Training Job</h2>
              <p className="card-sub">Downloads checkpoints locally and stops the VM on exit.</p>
            </div>
            <div className="segmented" role="tablist" aria-label="Training recipe">
              <button
                type="button"
                role="tab"
                aria-selected={mode === "train-sft-lora"}
                className={mode === "train-sft-lora" ? "active" : ""}
                onClick={() => setMode("train-sft-lora")}
              >
                LoRA SFT
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={mode === "train-script"}
                className={mode === "train-script" ? "active" : ""}
                onClick={() => setMode("train-script")}
              >
                Python Script
              </button>
            </div>
          </div>

          <ErrorBanner error={error} style={{ marginBottom: 12 }} />

          <form className="form-stack" onSubmit={(e) => void handleLaunch(e)}>
            {mode === "train-sft-lora" ? (
              <>
                <div className="field">
                  <label htmlFor="lora-model-select">Base Hugging Face Model</label>
                  <ForgeSelect
                    id="lora-model-select"
                    value={modelSelect}
                    onChange={setModelSelect}
                    options={LORA_MODEL_SELECT_OPTIONS}
                    ariaLabel="Base Hugging Face model"
                    searchPlaceholder="Search Qwen, Gemma 4, Mistral, Llama…"
                  />
                  {selectedLoraFormula && <ModelFormulaStrip model={selectedLoraFormula} />}
                  {modelSelect === CUSTOM_MODEL_SENTINEL && (
                    <input
                      id="lora-model"
                      className="input"
                      value={customModel}
                      onChange={(e) => setCustomModel(e.target.value)}
                      placeholder="org/repo-name (e.g. Qwen/Qwen3-8B)"
                      aria-label="Custom Hugging Face base model"
                      required
                    />
                  )}
                </div>

                <div className="field">
                  <div className="field-label-row">
                    <label htmlFor="lora-dataset">Dataset (HF ID or local .jsonl / .csv)</label>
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
                      onBlur={() => void runPreflightCheck(dataset, textField)}
                      required
                    />
                    <button
                      type="button"
                      className="btn btn-sm"
                      disabled={preflightLoading || !dataset.trim()}
                      onClick={() => void runPreflightCheck(dataset, textField)}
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

                <div className="field">
                  <label htmlFor="lora-text-field">Custom Text Column (optional)</label>
                  <input
                    id="lora-text-field"
                    className="input input-compact"
                    value={textField}
                    onChange={(e) => setTextField(e.target.value)}
                    placeholder="Auto-detect messages / prompt / text"
                  />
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
                  <label htmlFor="lora-gpu">GPU Fallback Priority (click in order)</label>
                  <div className="gpu-selector-grid">
                    {GPU_SELECTOR_OPTIONS.map((opt) => {
                      const rank = selectedGpuList.indexOf(opt.tier);
                      const active = rank >= 0;
                      return (
                        <button
                          key={opt.tier}
                          type="button"
                          aria-pressed={active}
                          className={`gpu-select-chip ${active ? "active" : ""}`}
                          onClick={() => setLoraGpu((prev) => toggleGpuInCsv(prev, opt.tier))}
                        >
                          <span className="gpu-chip-head">
                            {active && <span className="gpu-priority-badge">#{rank + 1}</span>}
                            <strong>{opt.tier}</strong>
                          </span>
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
                    aria-label="Custom GPU fallback order"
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

                <details className="training-advanced-box">
                  <summary>Advanced Hyperparameters (rsLoRA &amp; NEFTune)</summary>
                  <div className="training-advanced-body">
                    <label className="checkbox-row" htmlFor="lora-rslora">
                      <input
                        id="lora-rslora"
                        type="checkbox"
                        checked={useRslora}
                        onChange={(e) => setUseRslora(e.target.checked)}
                      />
                      <span>
                        Enable <strong>rsLoRA</strong> (Rank-Stabilized LoRA scaling for higher
                        ranks)
                      </span>
                    </label>
                    <div className="field">
                      <label htmlFor="lora-neftune">NEFTune Noise Alpha (optional)</label>
                      <input
                        id="lora-neftune"
                        className="input input-compact"
                        type="number"
                        min={0}
                        max={50}
                        step="0.5"
                        value={neftuneNoiseAlpha}
                        onChange={(e) => setNeftuneNoiseAlpha(e.target.value)}
                        placeholder="Off (recommended: 5 for instruction SFT)"
                      />
                    </div>
                  </div>
                </details>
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
                  <label htmlFor="script-gpu">GPU Fallback Priority (click in order)</label>
                  <div className="gpu-selector-grid">
                    {GPU_SELECTOR_OPTIONS.map((opt) => {
                      const rank = selectedGpuList.indexOf(opt.tier);
                      const active = rank >= 0;
                      return (
                        <button
                          key={opt.tier}
                          type="button"
                          aria-pressed={active}
                          className={`gpu-select-chip ${active ? "active" : ""}`}
                          onClick={() => setScriptGpu((prev) => toggleGpuInCsv(prev, opt.tier))}
                        >
                          <span className="gpu-chip-head">
                            {active && <span className="gpu-priority-badge">#{rank + 1}</span>}
                            <strong>{opt.tier}</strong>
                          </span>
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
                    aria-label="Custom GPU fallback order"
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
              <span>
                {submitting
                  ? "Submitting Job…"
                  : mode === "train-sft-lora"
                    ? "Start LoRA Fine-Tuning"
                    : "Run Python Script"}
              </span>
            </button>
          </form>
        </section>

        {/* Live Telemetry & Logs Card */}
        <section className="card monitor-card">
          <div className="card-header" style={{ marginBottom: 0 }}>
            <div className="card-header-text">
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

          <LogConsoleCard
            logs={liveLogs}
            cleanLogs={cleanLogs}
            onToggleClean={handleToggleClean}
            copiedKey={copiedKey}
            onCopyLogs={handleCopyAllLogs}
          />

          {/* Artifacts & Checkpoints Browser (completed jobs) */}
          {selectedJob?.state === "completed" && (
            <div className="artifacts-panel">
              <div className="artifacts-panel-head">
                <div>
                  <div className="artifacts-panel-title">
                    <strong>Artifacts &amp; Checkpoints</strong>
                    {jobArtifacts && (
                      <span className="chart-steps-pill">
                        {jobArtifacts.files.length} file{jobArtifacts.files.length === 1 ? "" : "s"}
                      </span>
                    )}
                    {jobArtifacts?.isLoraAdapter && <span className="badge ok">LoRA Adapter</span>}
                  </div>
                  <span className="card-sub">
                    Downloaded locally and ready to inspect, export, or load directly in Chat.
                  </span>
                </div>

                {jobArtifacts?.isLoraAdapter && onTestLoraInChat && (
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    onClick={() => {
                      const rawBase = selectedJob.params?.baseModel ?? selectedJob.params?.model;
                      const baseModel =
                        typeof rawBase === "string" && rawBase.trim().length > 0
                          ? rawBase.trim()
                          : undefined;
                      const suffix = selectedJob.jobId.replace(/[^a-zA-Z0-9._-]/g, "").slice(-6);
                      onTestLoraInChat({
                        loraPath: jobArtifacts.artifactsDir,
                        loraName: `lora-${suffix || "adapter"}`,
                        baseModel,
                      });
                    }}
                  >
                    <MessageIcon size={13} />
                    <span>Test LoRA in Chat →</span>
                  </button>
                )}
              </div>

              {loadingArtifacts ? (
                <div className="empty-mini">Scanning local artifacts…</div>
              ) : !jobArtifacts || jobArtifacts.files.length === 0 ? (
                <div className="empty-mini">No downloadable artifact files found yet.</div>
              ) : (
                <div className="artifacts-file-list">
                  {jobArtifacts.files.map((file) => (
                    <div className="artifact-file-row" key={file.path}>
                      <code className="mono-ellipsis" title={file.path}>
                        {file.path}
                      </code>
                      <span className="mono-dim">{formatArtifactBytes(file.sizeBytes)}</span>
                      <a
                        href={jobArtifactDownloadUrl(selectedJob.jobId, file.path)}
                        download={file.path.split("/").pop() || file.path}
                        className="btn btn-xs"
                        aria-label={`Download ${file.path}`}
                      >
                        <DownloadIcon size={12} />
                        <span>Download</span>
                      </a>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </section>
      </div>

      <JobHistoryTable
        jobs={jobs}
        activeJobId={activeJobId}
        cancellingJobId={cancellingJobId}
        copiedKey={copiedKey}
        onSelectJob={setSelectedJobId}
        onCopyPath={(k, p) => void copyText(k, p)}
        onCancelJob={(id) => void handleCancel(id)}
      />
    </div>
  );
}
