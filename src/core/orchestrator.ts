import { createHash } from "node:crypto";
import { EventEmitter } from "node:events";
import { lstat, mkdir, readdir, realpath } from "node:fs/promises";
import path from "node:path";
import pino, { type Logger } from "pino";
import { ulid } from "ulid";
import { CURATED_EMBED_MODELS } from "../../recipes/embed-serve.js";
import { CURATED_IMAGE_MODELS, resolveImageModel } from "../../recipes/image-flux.js";
import { CURATED_LLM_MODELS } from "../../recipes/llm-serve.js";
import { CURATED_MUSIC_MODELS } from "../../recipes/music-gen.js";
import { assertSafeEnvVars } from "../../recipes/train-script.js";
import { CURATED_VIDEO_MODELS } from "../../recipes/video-gen.js";
import { CURATED_VISION_MODELS } from "../../recipes/vision-vlm.js";
import { CURATED_TTS_MODELS } from "../../recipes/voice-tts.js";
import { CURATED_STT_MODELS } from "../../recipes/whisper-stt.js";
import { getAppVersion } from "../http/version.js";
import {
  type ComputeProvider,
  ProviderError,
  type ProvisionResult,
  type RunScriptResult,
  type TunnelHandle,
} from "../providers/base.js";
import {
  type CostGuard,
  CostGuardError,
  type ProvisionReservation,
  assertSafeIdleTimeoutSec,
} from "./cost-guard.js";
import {
  PreflightValidationError,
  type RecipeBuildContext,
  type RecipePlugin,
  type SerializedRecipeSpec,
} from "./recipe-api.js";
import type { RecipeRegistry } from "./recipes/registry.js";
import { SecretsStore, redactSensitiveParams, redactSensitiveText } from "./secrets-store.js";
import { type StateStore, compactMetricPoints } from "./state-store.js";
import {
  type AccountUsage,
  type AuthStatus,
  type CostPolicy,
  DEFAULT_COST_POLICY,
  DEFAULT_DAEMON_PORT,
  DEFAULT_REMOTE_PORT,
  type DaemonStatus,
  GPU_SPECS,
  type GpuTier,
  type JobLogEntry,
  type JobLogStream,
  type JobMetricPoint,
  type JobRecord,
  type JobState,
  type OrphanSession,
  type SessionRecord,
  type TraySummary,
} from "./types.js";

export class ServiceConflictError extends Error {
  readonly statusCode = 409;
  readonly code = "SERVICE_BUSY_MODEL_MISMATCH";

  constructor(message: string) {
    super(message);
    this.name = "ServiceConflictError";
  }
}

export class InvalidRequestError extends Error {
  readonly statusCode = 400;
  readonly code: string;

  constructor(message: string, code = "INVALID_REQUEST") {
    super(message);
    this.name = "InvalidRequestError";
    this.code = code;
  }
}

export class NotFoundError extends Error {
  readonly statusCode = 404;
  readonly code = "NOT_FOUND";

  constructor(message: string) {
    super(message);
    this.name = "NotFoundError";
  }
}

export interface SessionLogsResult {
  sessionName: string;
  lines: string[];
  truncated: boolean;
}

export interface JobArtifactFile {
  path: string;
  sizeBytes: number;
  mtimeIso: string;
}

export interface JobArtifactsResult {
  jobId: string;
  artifactsDir: string;
  isLoraAdapter: boolean;
  files: JobArtifactFile[];
}

export interface ResolvedJobArtifactFile {
  realPath: string;
  sizeBytes: number;
  fileName: string;
}

export interface OrchestratorOptions {
  provider: ComputeProvider;
  registry: RecipeRegistry;
  costGuard: CostGuard;
  stateStore: StateStore;
  secretsStore?: SecretsStore;
  configDir?: string;
  runsDir?: string;
  outputsDir?: string;
  watchdogIntervalMs?: number;
  healthPollIntervalMs?: number;
  healthTimeoutMs?: number;
  workerLivenessCheckIntervalMs?: number;
  logger?: Logger;
}

export interface EnsureServiceOptions {
  gpuPreferences?: GpuTier[];
  params?: Record<string, unknown>;
  idleTimeoutSec?: number;
  waitOnBusy?: boolean;
}

export interface SubmitJobOptions {
  gpuPreferences?: GpuTier[];
  keepAlive?: boolean;
  waitOnBusy?: boolean;
}

export interface JobEvent {
  type: "state" | "log" | "metric" | "done" | "error";
  jobId: string;
  timestamp: string;
  data: unknown;
}

export interface StatusEvent {
  type: "session_dead" | "session_stopped" | "orphans_updated";
  timestamp: string;
  data: unknown;
}

interface ManagedSession {
  record: SessionRecord;
  tunnel?: TunnelHandle;
  bootReservedUntil?: number;
  activeConfigParams?: Record<string, unknown>;
}

interface InFlightService {
  promise: Promise<SessionRecord>;
  abortController: AbortController;
  sessionName: string;
  recipeId: string;
}

const DEFAULT_WATCHDOG_INTERVAL_MS = 15_000;
const DEFAULT_HEALTH_POLL_INTERVAL_MS = 500;
const DEFAULT_HEALTH_TIMEOUT_MS = 420_000;
const DEFAULT_WORKER_LIVENESS_CHECK_INTERVAL_MS = 20_000;
const MAX_IN_MEMORY_LOGS = 2000;
export const MAX_IN_MEMORY_METRICS = 2000;
export const MAX_EXTEND_SECONDS = 3600;
export const MAX_EXTEND_HORIZON_SEC = 86_400;
const MAX_ARTIFACT_FILES = 500;
const REATTACH_HEALTH_TIMEOUT_MS = 5_000;
const METRIC_PERSIST_INTERVAL_MS = 2_000;
const ORPHAN_CACHE_TTL_MS = 15_000;
const IN_FLIGHT_ABORT_WAIT_MS = 5_000;
const BOOT_RESERVATION_MS = 2_000;
const TERMINAL_JOB_STATES = new Set<JobState>(["completed", "failed", "cancelled"]);
const SERVICE_CONFIG_PARAM_KEYS = [
  "model",
  "backend",
  "quantization",
  "voice",
  "defaultVoice",
  "modelSize",
  "dtype",
  "maxModelLen",
  "computeType",
  "maxLength",
  "dimensions",
  "normalize",
  "trustRemoteCode",
  "langCode",
  "gpuMemoryUtilization",
  "defaultSteps",
  "defaultDurationSec",
  "loraPath",
  "loraName",
  "extraArgs",
] as const;

const BUILTIN_RECIPE_ALLOWED_SECRETS: Readonly<Record<string, readonly string[]>> = {
  "train-sft-lora": ["HF_TOKEN", "WANDB_API_KEY"],
  "image-flux": ["HF_TOKEN"],
  "llm-serve": ["HF_TOKEN"],
  "music-gen": ["HF_TOKEN"],
  "video-gen": ["HF_TOKEN"],
  "vision-vlm": ["HF_TOKEN"],
  "embed-serve": ["HF_TOKEN"],
  "whisper-stt": ["HF_TOKEN"],
  "voice-tts": ["HF_TOKEN"],
  "train-script": [],
};

export function appendCappedMetric(
  metrics: JobMetricPoint[],
  point: JobMetricPoint,
  maxPoints = MAX_IN_MEMORY_METRICS,
): void {
  metrics.push(point);
  if (metrics.length > maxPoints) {
    // Compact down to half capacity when hitting the ceiling so compaction is O(1) amortized
    // while strictly preserving both the first and latest metric points.
    const target = Math.max(2, Math.floor(maxPoints / 2));
    const compacted = compactMetricPoints(metrics, Math.min(maxPoints, target));
    metrics.splice(0, metrics.length, ...compacted);
  }
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => {
    const timer = setTimeout(resolve, ms);
    timer.unref();
  });
}

async function sleepWithSignal(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) {
    throw new ProviderError("Operation cancelled", { code: "CANCELLED", retryable: false });
  }
  await new Promise<void>((resolve, reject) => {
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    timer.unref();
    const onAbort = () => {
      clearTimeout(timer);
      reject(new ProviderError("Operation cancelled", { code: "CANCELLED", retryable: false }));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

export const TECHNICAL_LOG_DELIMITER = "\n--- Technical Log ---\n";

const KNOWN_MODEL_MIN_VRAM_GB: ReadonlyMap<string, number> = new Map(
  [
    ...CURATED_IMAGE_MODELS,
    ...CURATED_LLM_MODELS,
    ...CURATED_VIDEO_MODELS,
    ...CURATED_MUSIC_MODELS,
    ...CURATED_VISION_MODELS,
    ...CURATED_TTS_MODELS,
    ...CURATED_STT_MODELS,
    ...CURATED_EMBED_MODELS,
  ].map((m) => [m.id.toLowerCase(), m.minVramGb]),
);

/**
 * Resolves the minimum required GPU VRAM (GB) for a known curated or heavy custom model.
 * Models requiring >= 16 GB VRAM / >= 20 GB host RAM are prevented from falling back onto T4.
 */
export function resolveModelMinVramGb(modelId?: string): number | undefined {
  if (!modelId) return undefined;
  const cleaned = modelId.trim().toLowerCase();
  if (!cleaned || cleaned === "auto") return undefined;

  const known = KNOWN_MODEL_MIN_VRAM_GB.get(cleaned);
  if (known !== undefined) return known;

  // Heavy diffusion models (FLUX.1/2, HiDream, Qwen-Image) exceed T4's 12.7 GB host RAM.
  if (/flux\.[12]|hidream|qwen-image/i.test(cleaned)) {
    return 16;
  }
  // Very large >=24B custom models require L4/A100/G4 even with quantization.
  const largeParamMatch = cleaned.match(/(?:^|[^0-9])(2[4-9]|[3-9]\d)b(?:$|[^0-9a-z])/i);
  if (largeParamMatch) {
    return 24;
  }
  return undefined;
}

/**
 * Filters undersized GPU tiers (such as T4 with 15.4 GB VRAM / 12.7 GB RAM) out of
 * `gpuPreferences` before calling `provider.provision()` for heavy models (>= 16 GB VRAM).
 */
export function filterCompatibleGpuPreferences(
  gpuPreferences: readonly GpuTier[],
  modelId?: string,
): { gpus: GpuTier[]; filteredOut: GpuTier[]; minVramGb?: number } {
  const minVramGb = resolveModelMinVramGb(modelId);
  if (minVramGb === undefined || minVramGb < 16) {
    return {
      gpus: [...gpuPreferences],
      filteredOut: [],
      ...(minVramGb !== undefined ? { minVramGb } : {}),
    };
  }

  const gpus: GpuTier[] = [];
  const filteredOut: GpuTier[] = [];
  for (const tier of gpuPreferences) {
    const spec = GPU_SPECS[tier];
    if (spec && spec.vramGb >= minVramGb) {
      gpus.push(tier);
    } else {
      filteredOut.push(tier);
    }
  }
  return { gpus, filteredOut, minVramGb };
}

/**
 * Extracts a crisp, human-readable 1-line summary from a remote Python worker log
 * (stripping FutureWarning/DeprecationWarning/traceback noise) and appends the raw log
 * after `TECHNICAL_LOG_DELIMITER` so Web Studio `<ErrorBanner>` collapses it cleanly.
 */
export function extractCleanWorkerError(rawLog: string, fallbackHeadline: string): string {
  const trimmedLog = rawLog.trim();
  if (!trimmedLog) {
    return fallbackHeadline;
  }

  const lines = trimmedLog
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0)
    .filter(
      (line) =>
        !/\b(FutureWarning|DeprecationWarning|UserWarning)\b/.test(line) &&
        !line.startsWith("warnings.warn(") &&
        !line.startsWith("Traceback (most recent call last):") &&
        !/^File ".*", line \d+/.test(line) &&
        !/^[~^]+$/.test(line),
    );

  let summary: string | undefined;

  // Priority 1: Explicit [colab-forge] ERROR: line (scan bottom-up so latest wins)
  for (let i = lines.length - 1; i >= 0; i -= 1) {
    const m = lines[i]!.match(/^\[colab-forge\]\s*ERROR:\s*(.+)$/i);
    if (m?.[1]?.trim()) {
      summary = m[1].trim();
      break;
    }
  }

  // Priority 2: CUDA OOM
  if (!summary) {
    for (let i = lines.length - 1; i >= 0; i -= 1) {
      if (/cuda out of memory|outofmemoryerror/i.test(lines[i]!)) {
        summary = "GPU ran out of memory (CUDA OOM). Try a smaller model or a larger GPU tier.";
        break;
      }
    }
  }

  // Priority 3: Hugging Face gated repo / 401 auth error
  if (!summary) {
    for (let i = lines.length - 1; i >= 0; i -= 1) {
      if (
        /401 client error|gatedrepoerror|cannot access gated repo|\bgated repo\b/i.test(lines[i]!)
      ) {
        summary =
          "This Hugging Face model requires access approval and a valid HF_TOKEN (Settings → Secrets).";
        break;
      }
    }
  }

  // Priority 4: Concrete Python exception lines (RuntimeError / ValueError / ModuleNotFoundError / etc.)
  if (!summary) {
    for (let i = lines.length - 1; i >= 0; i -= 1) {
      const m = lines[i]!.match(
        /^(RuntimeError|ValueError|ModuleNotFoundError|ImportError|OSError|MemoryError)(?::\s*(.*))?$/,
      );
      if (m) {
        summary = m[2]?.trim() ? `${m[1]}: ${m[2].trim()}` : m[1];
        break;
      }
    }
  }

  const headline = summary ?? fallbackHeadline;
  return `${headline}${TECHNICAL_LOG_DELIMITER}${trimmedLog}`;
}

function errorMessage(err: unknown): string {
  return redactSensitiveText(err instanceof Error ? err.message : String(err));
}

function hashConfigEntries(entries: Record<string, unknown>): string {
  const sorted: Record<string, unknown> = {};
  for (const key of SERVICE_CONFIG_PARAM_KEYS) {
    if (entries[key] !== undefined) {
      sorted[key] = entries[key];
    }
  }
  return createHash("sha256").update(JSON.stringify(sorted)).digest("hex").slice(0, 16);
}

function computeServiceConfig(
  recipe: RecipePlugin,
  params: Record<string, unknown>,
  vramGb?: number,
): {
  activeModel?: string;
  configKey: string;
  activeConfigParams: Record<string, unknown>;
} {
  let activeModel =
    typeof params.model === "string" && params.model.trim().length > 0
      ? params.model.trim()
      : undefined;

  if (recipe.spec.id === "image-flux" && (!activeModel || activeModel === "auto")) {
    activeModel = resolveImageModel(
      { model: activeModel },
      { vramGb: vramGb ?? GPU_SPECS[recipe.spec.gpuPreferences[0] ?? "L4"].vramGb },
    );
  }

  const activeConfigParams: Record<string, unknown> = {};
  for (const key of SERVICE_CONFIG_PARAM_KEYS) {
    if (key === "model") {
      if (activeModel !== undefined) {
        activeConfigParams.model = activeModel;
      }
      continue;
    }
    if (params[key] !== undefined) {
      activeConfigParams[key] = params[key];
    }
  }

  const configKey = hashConfigEntries(activeConfigParams);
  return { activeModel, configKey, activeConfigParams };
}

function computeWatchdogIntervalMs(policyIdleSec: number): number {
  return policyIdleSec > 0 && policyIdleSec < 60
    ? Math.min(DEFAULT_WATCHDOG_INTERVAL_MS, Math.max(2_000, policyIdleSec * 200))
    : DEFAULT_WATCHDOG_INTERVAL_MS;
}

function isAbortError(err: unknown, signal?: AbortSignal): boolean {
  if (signal?.aborted) return true;
  if (err instanceof ProviderError && err.code === "CANCELLED") return true;
  if (err instanceof Error && (err.name === "AbortError" || /cancel/i.test(err.message))) {
    return true;
  }
  return false;
}

function fallbackParseProgressLine(
  line: string,
): (Partial<JobMetricPoint> & Record<string, unknown>) | null {
  const trimmed = line.trim();
  if (!trimmed.startsWith("{") || !trimmed.endsWith("}")) return null;
  try {
    const parsed = JSON.parse(trimmed) as Record<string, unknown>;
    if (typeof parsed.step === "number" && Number.isFinite(parsed.step)) {
      const point: Partial<JobMetricPoint> & Record<string, unknown> = {
        ...parsed,
        step: Math.max(0, Math.trunc(parsed.step)),
      };
      if (typeof parsed.max_steps === "number" && parsed.maxSteps === undefined) {
        point.maxSteps = Math.max(1, Math.trunc(parsed.max_steps));
      }
      if (typeof parsed.gpu_mem_gb === "number" && parsed.gpuMemGb === undefined) {
        point.gpuMemGb = parsed.gpu_mem_gb;
      }
      return point;
    }
  } catch {
    return null;
  }
  return null;
}

export class Orchestrator {
  public readonly secretsStore: SecretsStore;

  private readonly provider: ComputeProvider;
  private readonly registry: RecipeRegistry;
  private readonly costGuard: CostGuard;
  private readonly stateStore: StateStore;
  private readonly runsDir: string;
  private readonly outputsDir: string;
  private readonly explicitWatchdogIntervalMs?: number;
  private watchdogIntervalMs: number;
  private readonly healthPollIntervalMs: number;
  private readonly healthTimeoutMs: number;
  private readonly workerLivenessCheckIntervalMs: number;
  private readonly logger: Logger;
  private readonly startedAtMs = Date.now();

  private readonly sessions = new Map<string, ManagedSession>();
  private readonly inFlightServices = new Map<string, InFlightService>();
  private readonly inFlightJobSessions = new Set<string>();
  private readonly jobPromises = new Map<string, Promise<JobRecord>>();
  private readonly jobAborts = new Map<string, AbortController>();
  private readonly jobEvents = new EventEmitter();
  private readonly statusEvents = new EventEmitter();
  private watchdogTimer: NodeJS.Timeout | null = null;
  private idleCheckInFlight = false;
  private policyIdleOverridden = false;
  private cachedOrphans: OrphanSession[] = [];
  private lastOrphansCheckedAtMs = 0;
  private inFlightOrphans: Promise<OrphanSession[]> | null = null;

  constructor(opts: OrchestratorOptions) {
    this.provider = opts.provider;
    this.registry = opts.registry;
    this.costGuard = opts.costGuard;
    this.stateStore = opts.stateStore;
    this.secretsStore = opts.secretsStore ?? new SecretsStore(opts.configDir);
    this.runsDir = opts.runsDir ?? path.resolve(process.cwd(), "runs");
    this.outputsDir = opts.outputsDir ?? path.resolve(process.cwd(), "outputs");
    const policyIdleSec = opts.costGuard.getPolicy().defaultServiceIdleSec;
    this.explicitWatchdogIntervalMs = opts.watchdogIntervalMs;
    this.watchdogIntervalMs = opts.watchdogIntervalMs ?? computeWatchdogIntervalMs(policyIdleSec);
    this.healthPollIntervalMs = opts.healthPollIntervalMs ?? DEFAULT_HEALTH_POLL_INTERVAL_MS;
    this.healthTimeoutMs = opts.healthTimeoutMs ?? DEFAULT_HEALTH_TIMEOUT_MS;
    this.workerLivenessCheckIntervalMs =
      opts.workerLivenessCheckIntervalMs ?? DEFAULT_WORKER_LIVENESS_CHECK_INTERVAL_MS;
    this.logger = opts.logger ?? pino({ enabled: false });
    this.jobEvents.setMaxListeners(100);
    this.statusEvents.setMaxListeners(100);
  }

  async init(): Promise<void> {
    await this.secretsStore.load().catch((err) => {
      this.logger.warn({ err: errorMessage(err) }, "failed to load secrets store");
    });

    // Reconcile any stale non-terminal jobs left behind by a previous daemon shutdown.
    const now = new Date().toISOString();
    const persistedJobs = this.stateStore.listJobs();
    for (const job of persistedJobs) {
      if (!TERMINAL_JOB_STATES.has(job.state) && !this.jobPromises.has(job.jobId)) {
        const reconciled: JobRecord = {
          ...job,
          state: "failed",
          error: "Interrupted by previous daemon shutdown",
          finishedAt: now,
          updatedAt: now,
        };
        await this.stateStore.saveJob(reconciled);
      }
    }

    // Reconcile persisted sessions against live provider sessions:
    // re-attach healthy live service sessions, prune dead ones so refreshOrphans() surfaces any ghosts.
    await this.reconcilePersistedSessions().catch((err) => {
      this.logger.warn({ err: errorMessage(err) }, "failed to reconcile persisted sessions");
    });

    await this.refreshOrphans(true).catch(() => undefined);
  }

  private async reconcilePersistedSessions(): Promise<void> {
    const persisted = this.stateStore.listPersistedSessions();
    if (persisted.length === 0) {
      return;
    }

    const liveList = await this.provider.listSessions().catch(() => null);
    if (liveList === null) {
      return;
    }

    const liveByName = new Map(liveList.map((s) => [s.name, s]));

    for (const saved of persisted) {
      if (this.sessions.has(saved.name)) {
        continue;
      }

      const live = liveByName.get(saved.name);
      if (!live) {
        await this.stateStore.deleteSession(saved.name).catch(() => undefined);
        continue;
      }

      if (saved.kind !== "service") {
        // Interrupted job VMs are dropped from sessions.json so refreshOrphans() surfaces them cleanly.
        await this.stateStore.deleteSession(saved.name).catch(() => undefined);
        continue;
      }

      const recipe = this.registry.get(saved.recipeId);
      const remotePort = saved.remotePort || recipe?.spec.remotePort || DEFAULT_REMOTE_PORT;
      const healthPath = recipe?.spec.healthPath ?? "/health";
      const normalizedHealthPath = healthPath.startsWith("/") ? healthPath : `/${healthPath}`;
      const gpu = live.gpu ?? saved.gpu;

      let tunnel: TunnelHandle | undefined;
      try {
        this.provider.adoptSession?.(saved.name, gpu);
        tunnel = await this.provider.openTunnel(saved.name, remotePort, undefined, {
          onDead: (reason) => {
            this.handleTunnelDead(saved.name, reason);
          },
        });

        const healthUrl = `${tunnel.url.replace(/\/$/, "")}${normalizedHealthPath}`;
        const res = await fetch(healthUrl, {
          method: "GET",
          signal: AbortSignal.timeout(REATTACH_HEALTH_TIMEOUT_MS),
        });
        if (!res.ok) {
          throw new Error(`Health check returned HTTP ${res.status}`);
        }

        const restored: SessionRecord = {
          ...saved,
          gpu,
          status: "ready",
          stage: "ready",
          localPort: tunnel.localPort,
          remotePort,
          endpoint: tunnel.url,
          inFlightRequests: 0,
          urls: {
            base: tunnel.url,
            health: healthUrl,
          },
        };
        const managed: ManagedSession = {
          record: restored,
          tunnel,
          ...(restored.activeModel ? { activeConfigParams: { model: restored.activeModel } } : {}),
        };
        this.sessions.set(restored.name, managed);
        await this.stateStore.saveSession(restored).catch(() => undefined);
        this.logger.info(
          { sessionName: restored.name, recipeId: restored.recipeId, gpu },
          "Re-attached to live persisted Colab service session",
        );
      } catch (err) {
        if (tunnel) {
          await tunnel.close().catch(() => undefined);
        }
        await this.stateStore.deleteSession(saved.name).catch(() => undefined);
        this.logger.warn(
          { sessionName: saved.name, err: errorMessage(err) },
          "Persisted session unreachable on restart; dropping to orphan tracking",
        );
      }
    }
  }

  getRunsDir(): string {
    return this.runsDir;
  }

  getOutputsDir(): string {
    return this.outputsDir;
  }

  getCostGuard(): CostGuard {
    return this.costGuard;
  }

  async updatePolicy(patch: Partial<CostPolicy>): Promise<CostPolicy> {
    const updated = this.costGuard.updatePolicy(patch);
    if (patch.defaultServiceIdleSec !== undefined) {
      this.policyIdleOverridden = true;
    }
    await this.stateStore.savePolicy(updated);

    if (this.explicitWatchdogIntervalMs === undefined) {
      const nextIntervalMs = computeWatchdogIntervalMs(updated.defaultServiceIdleSec);
      if (nextIntervalMs !== this.watchdogIntervalMs) {
        this.watchdogIntervalMs = nextIntervalMs;
        if (this.watchdogTimer !== null) {
          this.stopWatchdog();
          this.startWatchdog();
        }
      }
    }

    return updated;
  }

  getWatchdogIntervalMs(): number {
    return this.watchdogIntervalMs;
  }

  listRecipes(): SerializedRecipeSpec[] {
    return this.registry.listSerialized();
  }

  async checkAuth(): Promise<AuthStatus> {
    return this.provider.checkAuth();
  }

  async getUsage(forceRefresh = false): Promise<AccountUsage> {
    return this.costGuard.getUsage(forceRefresh);
  }

  listSessions(): SessionRecord[] {
    const nowMs = Date.now();
    return [...this.sessions.values()].map((managed) => this.snapshotSession(managed, nowMs));
  }

  getOrphans(): OrphanSession[] {
    return this.cachedOrphans.map((o) => ({ ...o }));
  }

  async refreshOrphans(force = false): Promise<OrphanSession[]> {
    const nowMs = Date.now();
    if (!force && nowMs - this.lastOrphansCheckedAtMs < ORPHAN_CACHE_TTL_MS) {
      return this.getOrphans();
    }

    if (!force && this.inFlightOrphans !== null) {
      return this.inFlightOrphans.then((list) => list.map((o) => ({ ...o })));
    }

    const request = (async (): Promise<OrphanSession[]> => {
      const providerSessions = await this.provider.listSessions();
      const trackedNames = new Set<string>(this.sessions.keys());
      for (const entry of this.inFlightServices.values()) {
        trackedNames.add(entry.sessionName);
      }
      for (const jobSession of this.inFlightJobSessions) {
        trackedNames.add(jobSession);
      }

      const orphans: OrphanSession[] = [];
      for (const s of providerSessions) {
        const isTracked =
          trackedNames.has(s.name) || (s.endpoint !== undefined && trackedNames.has(s.endpoint));
        if (s.orphaned === true || !isTracked) {
          orphans.push({
            name: s.name,
            ...(s.gpu ? { gpu: s.gpu } : {}),
            status: s.status,
            ...(s.endpoint ? { endpoint: s.endpoint } : {}),
            ...(s.startedAt ? { startedAt: s.startedAt } : {}),
          });
        }
      }

      this.cachedOrphans = orphans;
      this.lastOrphansCheckedAtMs = Date.now();
      return this.getOrphans();
    })().finally(() => {
      if (this.inFlightOrphans === request) {
        this.inFlightOrphans = null;
      }
    });

    this.inFlightOrphans = request;
    return request;
  }

  async stopOrphan(endpointOrName: string): Promise<void> {
    if (this.provider.stopOrphan) {
      await this.provider.stopOrphan(endpointOrName);
    } else {
      await this.provider.stop(endpointOrName);
    }
    this.cachedOrphans = this.cachedOrphans.filter(
      (o) => o.endpoint !== endpointOrName && o.name !== endpointOrName,
    );
    this.costGuard.invalidateUsageCache();
    await this.refreshOrphans(true).catch(() => undefined);
    this.emitStatusEvent("orphans_updated", { orphans: this.getOrphans() });
  }

  getSession(nameOrRecipeId: string): SessionRecord | undefined {
    const managed = this.findManagedSession(nameOrRecipeId);
    return managed ? this.snapshotSession(managed) : undefined;
  }

  getJob(jobId: string): JobRecord | undefined {
    return this.stateStore.getJob(jobId);
  }

  listJobs(limit?: number): JobRecord[] {
    return this.stateStore.listJobs(limit);
  }

  listJobSummaries(limit?: number): JobRecord[] {
    return this.stateStore.listJobSummaries(limit);
  }

  async getSessionLogs(sessionName: string, lines = 120): Promise<SessionLogsResult> {
    const managed = this.findManagedSession(sessionName);
    if (!managed) {
      throw new NotFoundError(`Session "${sessionName}" not found`);
    }

    const clampedLines = Math.min(
      500,
      Math.max(1, Number.isFinite(lines) ? Math.trunc(lines) : 120),
    );
    const script = `tail -n ${clampedLines + 1} /tmp/colab_forge_worker.log 2>/dev/null || true`;
    const res = await this.provider.runRemoteScript(managed.record.name, script, {
      timeoutMs: 12_000,
    });

    const raw = res.stdout.replace(/\r?\n$/, "");
    const splitLines = raw.length > 0 ? raw.split(/\r?\n/) : [];
    const truncated = splitLines.length > clampedLines;
    const kept = truncated ? splitLines.slice(-clampedLines) : splitLines;
    const redactedLines = kept.map((line) => this.redactText(line));

    return {
      sessionName: managed.record.name,
      lines: redactedLines,
      truncated,
    };
  }

  async listJobArtifacts(jobId: string): Promise<JobArtifactsResult> {
    const job = this.stateStore.getJob(jobId);
    if (!job) {
      throw new NotFoundError(`Job "${jobId}" not found`);
    }

    let rootStat: Awaited<ReturnType<typeof lstat>>;
    try {
      rootStat = await lstat(job.artifactsDir);
    } catch (err) {
      if ((err as NodeJS.ErrnoException)?.code === "ENOENT") {
        return {
          jobId,
          artifactsDir: job.artifactsDir,
          isLoraAdapter: false,
          files: [],
        };
      }
      throw err;
    }

    if (rootStat.isSymbolicLink() || !rootStat.isDirectory()) {
      return {
        jobId,
        artifactsDir: job.artifactsDir,
        isLoraAdapter: false,
        files: [],
      };
    }

    const realRoot = await realpath(job.artifactsDir);
    const rootPrefix = realRoot.endsWith(path.sep) ? realRoot : `${realRoot}${path.sep}`;
    const files: JobArtifactFile[] = [];
    let isLoraAdapter = false;

    const walk = async (currentDir: string, relPrefix: string): Promise<void> => {
      if (files.length >= MAX_ARTIFACT_FILES) return;
      const entries = await readdir(currentDir);
      entries.sort((a, b) => a.localeCompare(b));
      for (const name of entries) {
        if (files.length >= MAX_ARTIFACT_FILES) return;
        const fullPath = path.join(currentDir, name);
        let st: Awaited<ReturnType<typeof lstat>>;
        try {
          st = await lstat(fullPath);
        } catch {
          continue;
        }
        if (st.isSymbolicLink()) {
          continue;
        }
        let realEntry: string;
        try {
          realEntry = await realpath(fullPath);
        } catch {
          continue;
        }
        if (!realEntry.startsWith(rootPrefix)) {
          continue;
        }

        const relPosix = relPrefix ? `${relPrefix}/${name}` : name;
        if (st.isDirectory()) {
          await walk(fullPath, relPosix);
        } else if (st.isFile()) {
          if (name === "adapter_config.json") {
            isLoraAdapter = true;
          }
          files.push({
            path: relPosix,
            sizeBytes: st.size,
            mtimeIso: st.mtime.toISOString(),
          });
        }
      }
    };

    await walk(realRoot, "");
    files.sort((a, b) => a.path.localeCompare(b.path));

    return {
      jobId,
      artifactsDir: job.artifactsDir,
      isLoraAdapter,
      files,
    };
  }

  async resolveJobArtifactFile(jobId: string, relPath: string): Promise<ResolvedJobArtifactFile> {
    const job = this.stateStore.getJob(jobId);
    if (!job) {
      throw new NotFoundError(`Job "${jobId}" not found`);
    }

    if (
      typeof relPath !== "string" ||
      relPath.length === 0 ||
      relPath.includes("\0") ||
      relPath.includes("\\") ||
      relPath.startsWith("/")
    ) {
      throw new InvalidRequestError("Invalid artifact path.", "INVALID_ARTIFACT_PATH");
    }

    const segments = relPath.split("/");
    if (segments.some((seg) => seg.length === 0 || seg === "." || seg === "..")) {
      throw new InvalidRequestError(
        "Invalid artifact path: traversal segments are disallowed.",
        "INVALID_ARTIFACT_PATH",
      );
    }

    let rootStat: Awaited<ReturnType<typeof lstat>>;
    try {
      rootStat = await lstat(job.artifactsDir);
    } catch (err) {
      if ((err as NodeJS.ErrnoException)?.code === "ENOENT") {
        throw new NotFoundError(`Artifacts directory for job "${jobId}" not found`);
      }
      throw err;
    }
    if (rootStat.isSymbolicLink() || !rootStat.isDirectory()) {
      throw new InvalidRequestError("Refused symlink artifacts directory.", "SYMLINK_REJECTED");
    }

    const realRoot = await realpath(job.artifactsDir);
    const rootPrefix = realRoot.endsWith(path.sep) ? realRoot : `${realRoot}${path.sep}`;

    let current = realRoot;
    let finalStat: Awaited<ReturnType<typeof lstat>> | undefined;
    for (let i = 0; i < segments.length; i += 1) {
      const seg = segments[i]!;
      current = path.join(current, seg);
      let st: Awaited<ReturnType<typeof lstat>>;
      try {
        st = await lstat(current);
      } catch (err) {
        if ((err as NodeJS.ErrnoException)?.code === "ENOENT") {
          throw new NotFoundError(`Artifact "${relPath}" not found for job "${jobId}"`);
        }
        throw err;
      }

      if (st.isSymbolicLink()) {
        throw new InvalidRequestError(
          `Refused symlink in artifact path "${relPath}".`,
          "SYMLINK_REJECTED",
        );
      }

      const isLast = i === segments.length - 1;
      if (!isLast && !st.isDirectory()) {
        throw new NotFoundError(`Artifact "${relPath}" not found for job "${jobId}"`);
      }
      if (isLast) {
        if (!st.isFile()) {
          throw new InvalidRequestError(`Artifact "${relPath}" is not a regular file.`);
        }
        finalStat = st;
      }
    }

    const fileRealPath = await realpath(current);
    if (!fileRealPath.startsWith(rootPrefix)) {
      throw new InvalidRequestError(
        `Artifact path "${relPath}" escapes job artifacts directory.`,
        "INVALID_ARTIFACT_PATH",
      );
    }

    if (!finalStat) {
      throw new NotFoundError(`Artifact "${relPath}" not found for job "${jobId}"`);
    }

    return {
      realPath: fileRealPath,
      sizeBytes: Number(finalStat.size),
      fileName: path.basename(fileRealPath),
    };
  }

  subscribeJobEvents(jobId: string, listener: (event: JobEvent) => void): () => void {
    this.jobEvents.on(jobId, listener);
    return () => {
      this.jobEvents.off(jobId, listener);
    };
  }

  subscribeStatusEvents(listener: (event: StatusEvent) => void): () => void {
    this.statusEvents.on("status", listener);
    return () => {
      this.statusEvents.off("status", listener);
    };
  }

  async ensureService(recipeId: string, opts: EnsureServiceOptions = {}): Promise<SessionRecord> {
    const recipe = this.registry.require(recipeId);
    if (recipe.spec.kind !== "service") {
      throw new InvalidRequestError(
        `Recipe "${recipeId}" is a ${recipe.spec.kind}, not a service.`,
        "INVALID_WORKLOAD_KIND",
      );
    }
    if (opts.idleTimeoutSec !== undefined) {
      assertSafeIdleTimeoutSec(opts.idleTimeoutSec, "idleTimeoutSec");
    }

    const existingInFlight = this.inFlightServices.get(recipeId);
    if (existingInFlight) {
      const session = await existingInFlight.promise;
      const managedAfterBoot = this.sessions.get(session.name);
      const mismatchInfo = this.checkServiceConfigMismatch(recipe, session, opts, managedAfterBoot);
      if (!mismatchInfo.mismatch) {
        this.touchSession(session.name);
        return this.getSession(session.name) ?? session;
      }
      // Re-evaluate once the in-flight boot completes if caller explicitly requested a different config/GPU.
      return this.ensureService(recipeId, opts);
    }

    const existing = this.findReadyService(recipeId);
    let sessionToStop: string | null = null;
    let sessionToHotSwap: ManagedSession | null = null;
    if (existing) {
      const overCap = this.costGuard.isSessionOverCap(existing.record);
      const mismatchInfo = this.checkServiceConfigMismatch(recipe, existing.record, opts, existing);

      if (!overCap && !mismatchInfo.mismatch) {
        this.touchSession(existing.record.name);
        return this.snapshotSession(existing);
      }

      const inFlightCount = existing.record.inFlightRequests ?? 0;
      const isBootReserved =
        existing.bootReservedUntil !== undefined && Date.now() < existing.bootReservedUntil;
      if (mismatchInfo.mismatch && (inFlightCount > 0 || isBootReserved)) {
        const requestedDesc =
          typeof opts.params?.model === "string" && opts.params.model.trim()
            ? opts.params.model.trim()
            : mismatchInfo.gpuMismatch
              ? `GPU [${(opts.gpuPreferences ?? []).join(", ")}]`
              : "requested configuration";
        const busyReason =
          inFlightCount > 0
            ? `handling ${inFlightCount} in-flight request(s)`
            : "completing startup for an active request";
        throw new ServiceConflictError(
          `Service "${recipeId}" is currently busy ${busyReason} with model "${existing.record.activeModel}" and cannot switch to "${requestedDesc}". Wait for active requests to finish or stop the session first.`,
        );
      }

      const requestedGpus = opts.gpuPreferences;
      const gpuCompatible =
        !requestedGpus || requestedGpus.length === 0 || requestedGpus.includes(existing.record.gpu);

      if (!overCap && mismatchInfo.mismatch && gpuCompatible && existing.tunnel?.isOpen()) {
        sessionToHotSwap = existing;
      } else {
        sessionToStop = existing.record.name;
      }
    }

    // Register the in-flight slot synchronously BEFORE awaiting hotSwap/stopSession/bootService
    // so concurrent callers serialize cleanly onto the same switch or reboot cycle.
    const abortController = new AbortController();
    const sessionName =
      sessionToHotSwap?.record.name ?? `cf-${recipe.spec.id}-${ulid().slice(-8).toLowerCase()}`;

    const bootPromise = (async () => {
      if (sessionToHotSwap) {
        return this.hotSwapService(sessionToHotSwap, recipe, opts, abortController);
      }
      if (sessionToStop) {
        await this.teardownSession(sessionToStop);
      }
      return this.bootService(recipe, opts, sessionName, abortController);
    })().finally(() => {
      const current = this.inFlightServices.get(recipeId);
      if (current?.promise === bootPromise) {
        this.inFlightServices.delete(recipeId);
      }
    });

    this.inFlightServices.set(recipeId, {
      promise: bootPromise,
      abortController,
      sessionName,
      recipeId,
    });
    return bootPromise;
  }

  async submitJob(
    recipeId: string,
    params: Record<string, unknown> = {},
    opts: SubmitJobOptions = {},
  ): Promise<JobRecord> {
    const recipe = this.registry.require(recipeId);
    if (recipe.spec.kind !== "job") {
      throw new InvalidRequestError(
        `Recipe "${recipeId}" is a ${recipe.spec.kind}, not a job.`,
        "INVALID_WORKLOAD_KIND",
      );
    }

    const validatedParams = recipe.spec.paramsSchema.parse(params) as Record<string, unknown>;
    await recipe.preflight?.(validatedParams);

    const gpuPreferences =
      opts.gpuPreferences && opts.gpuPreferences.length > 0
        ? opts.gpuPreferences
        : recipe.spec.gpuPreferences;

    const reservation = await this.costGuard.reserveProvision(gpuPreferences);

    try {
      const jobId = ulid();
      const now = new Date().toISOString();
      const artifactsDir = path.join(this.runsDir, jobId);
      const vaultSecretValues = Object.values(
        await this.secretsStore.getAll().catch(() => ({}) as Record<string, string>),
      );

      const job: JobRecord = {
        jobId,
        recipeId: recipe.spec.id,
        state: "queued",
        params: redactSensitiveParams(validatedParams, vaultSecretValues),
        metrics: [],
        progress: 0,
        artifactsDir,
        createdAt: now,
        updatedAt: now,
        logs: [],
      };

      await this.stateStore.saveJob(job, { immediate: true });
      const initialSnapshot = structuredClone(job);

      const abortController = new AbortController();
      this.jobAborts.set(jobId, abortController);

      const runPromise = Promise.resolve()
        .then(() =>
          this.executeJob(
            job,
            recipe,
            validatedParams,
            gpuPreferences,
            opts,
            abortController,
            reservation,
          ),
        )
        .finally(() => {
          reservation.release();
          this.jobAborts.delete(jobId);
          this.jobPromises.delete(jobId);
        });

      this.jobPromises.set(jobId, runPromise);
      void runPromise.catch(() => undefined);

      return initialSnapshot;
    } catch (err) {
      reservation.release();
      throw err;
    }
  }

  async waitForJob(jobId: string): Promise<JobRecord> {
    const active = this.jobPromises.get(jobId);
    if (active) {
      return active;
    }
    const stored = this.stateStore.getJob(jobId);
    if (!stored) {
      throw new Error(`Unknown job "${jobId}"`);
    }
    return stored;
  }

  async cancelJob(jobId: string): Promise<JobRecord | undefined> {
    const job = this.stateStore.getJob(jobId);
    if (!job) return undefined;

    if (TERMINAL_JOB_STATES.has(job.state)) {
      return job;
    }

    const controller = this.jobAborts.get(jobId);
    if (controller) {
      controller.abort(new Error("Job cancelled by user"));
    }

    if (job.sessionName && this.sessions.has(job.sessionName)) {
      await this.stopSession(job.sessionName).catch(() => undefined);
    }

    const active = this.jobPromises.get(jobId);
    if (active) {
      return active;
    }

    const now = new Date().toISOString();
    const cancelled: JobRecord = {
      ...job,
      state: "cancelled",
      updatedAt: now,
      finishedAt: now,
      error: "Job cancelled by user",
    };
    await this.stateStore.saveJob(cancelled);
    this.emitJobEvent(jobId, "done", { job: structuredClone(cancelled) });
    return cancelled;
  }

  beginServiceRequest(sessionName: string): void {
    const managed = this.sessions.get(sessionName);
    if (!managed) return;
    const nowMs = Date.now();
    managed.record.inFlightRequests = (managed.record.inFlightRequests ?? 0) + 1;
    managed.bootReservedUntil = undefined;
    this.bumpSessionActivity(managed.record, nowMs);
  }

  endServiceRequest(sessionName: string): void {
    const managed = this.sessions.get(sessionName);
    if (!managed) return;
    const nowMs = Date.now();
    managed.record.inFlightRequests = Math.max(0, (managed.record.inFlightRequests ?? 1) - 1);
    managed.bootReservedUntil = undefined;
    this.bumpSessionActivity(managed.record, nowMs);
  }

  touchSession(sessionName: string): SessionRecord | undefined {
    const managed = this.sessions.get(sessionName);
    if (!managed) return undefined;
    this.bumpSessionActivity(managed.record, Date.now());
    return this.snapshotSession(managed);
  }

  extendSession(nameOrRecipeId: string, extraSeconds = 600): SessionRecord | undefined {
    if (
      typeof extraSeconds !== "number" ||
      !Number.isFinite(extraSeconds) ||
      extraSeconds < 0 ||
      extraSeconds > MAX_EXTEND_SECONDS
    ) {
      throw new InvalidRequestError(
        `extraSeconds must be between 0 and ${MAX_EXTEND_SECONDS} seconds.`,
        "INVALID_EXTEND_SECONDS",
      );
    }

    const managed = this.findManagedSession(nameOrRecipeId);
    if (!managed) return undefined;
    const increment = Math.max(0, Math.trunc(extraSeconds));
    const nowMs = Date.now();
    const lastActivityMs = Date.parse(managed.record.lastActivityAt);
    const currentDeadlineMs = managed.record.idleDeadlineAt
      ? Date.parse(managed.record.idleDeadlineAt)
      : Number.isFinite(lastActivityMs)
        ? lastActivityMs + managed.record.idleTimeoutSec * 1000
        : nowMs;
    const baseDeadlineMs = Number.isFinite(currentDeadlineMs)
      ? Math.max(nowMs, currentDeadlineMs)
      : nowMs;

    const maxDeadlineMs = nowMs + MAX_EXTEND_HORIZON_SEC * 1000;
    const nextDeadlineMs = Math.min(maxDeadlineMs, baseDeadlineMs + increment * 1000);
    const extendUntilEpochSec = Math.ceil(nextDeadlineMs / 1000);
    managed.record.idleDeadlineAt = new Date(nextDeadlineMs).toISOString();
    managed.record.lastActivityAt = new Date(nowMs).toISOString();
    void this.stateStore.saveSession(this.snapshotSession(managed)).catch(() => undefined);

    if (managed.record.localPort > 0) {
      const touchUrl = `http://127.0.0.1:${managed.record.localPort}/_watchdog/touch`;
      const targetSessionName = managed.record.name;
      void fetch(touchUrl, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          extraSeconds: increment,
          extendUntilEpochSec,
        }),
        signal: AbortSignal.timeout(2_000),
      })
        .then(async (res) => {
          if (res.status === 404) {
            // vLLM OpenAI server lacks FastAPI watchdog routes: write deadline file directly over SSH.
            await this.provider
              .runRemoteScript(
                targetSessionName,
                `printf '%s\\n' '${extendUntilEpochSec}' > /tmp/colab_forge_watchdog_deadline && touch /tmp/colab_forge_last_hit`,
                { timeoutMs: 8_000 },
              )
              .catch(() => undefined);
          }
        })
        .catch(() => undefined);
    }

    return this.snapshotSession(managed);
  }

  private async teardownSession(nameOrRecipeId: string): Promise<boolean> {
    const managed = this.findManagedSession(nameOrRecipeId);
    if (!managed) return false;

    const sessionName = managed.record.name;
    managed.record.status = "stopping";
    managed.record.stage = "stopping";

    if (managed.tunnel) {
      await managed.tunnel.close().catch((err) => {
        this.logger.warn({ sessionName, err: errorMessage(err) }, "failed to close tunnel");
      });
      managed.tunnel = undefined;
    }

    let stopFailed = false;
    try {
      await this.provider.stop(sessionName);
    } catch (err) {
      stopFailed = true;
      this.sessions.delete(sessionName);
      await this.stateStore.deleteSession(sessionName).catch(() => undefined);
      this.costGuard.invalidateUsageCache();
      await this.refreshOrphans(true).catch(() => undefined);
      throw err;
    } finally {
      if (!stopFailed) {
        this.sessions.delete(sessionName);
        await this.stateStore.deleteSession(sessionName).catch(() => undefined);
        this.costGuard.invalidateUsageCache();
      }
    }

    this.emitStatusEvent("session_stopped", { sessionName });
    return true;
  }

  async stopSession(nameOrRecipeId: string): Promise<boolean> {
    let cancelledInFlight = false;
    const matchingInFlight: InFlightService[] = [];
    for (const entry of this.inFlightServices.values()) {
      if (entry.sessionName === nameOrRecipeId || entry.recipeId === nameOrRecipeId) {
        matchingInFlight.push(entry);
      }
    }

    for (const entry of matchingInFlight) {
      cancelledInFlight = true;
      entry.abortController.abort(new Error("Session stopped by user"));
      await Promise.race([entry.promise.catch(() => undefined), sleep(IN_FLIGHT_ABORT_WAIT_MS)]);
      if (!this.sessions.has(entry.sessionName)) {
        await this.provider.stop(entry.sessionName).catch(async (err) => {
          this.logger.warn(
            { sessionName: entry.sessionName, err: errorMessage(err) },
            "failed to stop aborted in-flight session",
          );
          await this.refreshOrphans(true).catch(() => undefined);
        });
        this.costGuard.invalidateUsageCache();
      }
    }

    const tornDown = await this.teardownSession(nameOrRecipeId);
    return tornDown || cancelledInFlight;
  }

  async stopAllSessions(opts: { includeOrphans?: boolean } = {}): Promise<string[]> {
    const includeOrphans = opts.includeOrphans ?? true;

    for (const controller of this.jobAborts.values()) {
      controller.abort(new Error("All sessions stopped"));
    }

    const inFlightEntries = [...this.inFlightServices.values()];
    for (const entry of inFlightEntries) {
      entry.abortController.abort(new Error("All sessions stopped"));
    }
    if (inFlightEntries.length > 0) {
      await Promise.race([
        Promise.allSettled(inFlightEntries.map((e) => e.promise)),
        sleep(IN_FLIGHT_ABORT_WAIT_MS),
      ]);
    }

    const stopped: string[] = [];
    const stoppedSet = new Set<string>();

    const names = [...this.sessions.keys()];
    for (const name of names) {
      const didStop = await this.stopSession(name).catch((err) => {
        this.logger.warn({ sessionName: name, err: errorMessage(err) }, "failed to stop session");
        return false;
      });
      if (didStop) {
        stopped.push(name);
        stoppedSet.add(name);
      }
    }

    // Guarantee provider.stop() ran for any aborted in-flight sessions not already stopped.
    for (const entry of inFlightEntries) {
      if (!stoppedSet.has(entry.sessionName)) {
        await this.provider.stop(entry.sessionName).catch((err) => {
          this.logger.warn(
            { sessionName: entry.sessionName, err: this.formatError(err) },
            "failed to stop aborted in-flight session during stopAllSessions",
          );
        });
        this.costGuard.invalidateUsageCache();
        stopped.push(entry.sessionName);
        stoppedSet.add(entry.sessionName);
      }
    }

    if (includeOrphans) {
      await this.refreshOrphans(true).catch(() => undefined);
      const orphans = this.getOrphans();
      for (const orphan of orphans) {
        const target = orphan.endpoint ?? orphan.name;
        if (stoppedSet.has(target)) continue;
        try {
          await this.stopOrphan(target);
          stopped.push(target);
          stoppedSet.add(target);
        } catch (err) {
          this.logger.warn(
            { orphan: target, err: errorMessage(err) },
            "failed to stop orphan session",
          );
        }
      }
    }

    return stopped;
  }

  async checkIdleAndCaps(nowMs = Date.now()): Promise<string[]> {
    return this.runIdleCheck(nowMs);
  }

  async runIdleCheck(nowMs = Date.now()): Promise<string[]> {
    if (this.idleCheckInFlight) {
      return [];
    }
    this.idleCheckInFlight = true;
    try {
      const stopped: string[] = [];
      const entries = [...this.sessions.values()];

      for (const managed of entries) {
        const { record } = managed;
        if (record.status === "stopping" || record.status === "stopped") {
          continue;
        }

        record.estimatedCuSpent = this.costGuard.estimateSessionCu(
          record.gpu,
          record.startedAt,
          nowMs,
        );

        const lastActivityMs = Date.parse(record.lastActivityAt);
        const deadlineMs = record.idleDeadlineAt
          ? Date.parse(record.idleDeadlineAt)
          : Number.isFinite(lastActivityMs)
            ? lastActivityMs + record.idleTimeoutSec * 1000
            : Number.NaN;
        const hasInFlightRequests = (record.inFlightRequests ?? 0) > 0;

        const isIdleExpired =
          !hasInFlightRequests &&
          record.status === "ready" &&
          record.idleTimeoutSec > 0 &&
          Number.isFinite(deadlineMs) &&
          nowMs >= deadlineMs;

        const isOverCap = this.costGuard.isSessionOverCap(record, nowMs);

        if (isIdleExpired || isOverCap) {
          const reason = isOverCap ? "maxSessionCu cap reached" : "idle timeout exceeded";
          this.logger.info(
            {
              sessionName: record.name,
              recipeId: record.recipeId,
              estimatedCuSpent: record.estimatedCuSpent,
              reason,
            },
            "auto-stopping session",
          );

          if (record.kind === "job") {
            for (const [jobId, controller] of this.jobAborts.entries()) {
              const job = this.stateStore.getJob(jobId);
              if (job?.sessionName === record.name) {
                controller.abort(new Error(`Session stopped: ${reason}`));
              }
            }
          }

          const didStop = await this.stopSession(record.name).catch((err) => {
            this.logger.warn(
              { sessionName: record.name, err: errorMessage(err) },
              "watchdog failed to stop session",
            );
            return false;
          });
          if (didStop) {
            stopped.push(record.name);
          }
        }
      }

      await this.refreshOrphans(false).catch(() => undefined);

      return stopped;
    } finally {
      this.idleCheckInFlight = false;
    }
  }

  startWatchdog(): void {
    if (this.watchdogTimer !== null) return;
    this.watchdogTimer = setInterval(() => {
      void this.runIdleCheck().catch((err) => {
        this.logger.warn({ err: errorMessage(err) }, "watchdog tick error");
      });
    }, this.watchdogIntervalMs);
    this.watchdogTimer.unref();
  }

  stopWatchdog(): void {
    if (this.watchdogTimer !== null) {
      clearInterval(this.watchdogTimer);
      this.watchdogTimer = null;
    }
  }

  async shutdown(): Promise<void> {
    this.stopWatchdog();
    try {
      if (this.costGuard.getPolicy().stopOnDaemonExit) {
        await this.stopAllSessions({ includeOrphans: false });
        await Promise.allSettled([...this.jobPromises.values()]);
      } else {
        for (const entry of this.inFlightServices.values()) {
          entry.abortController.abort(new Error("Daemon shutting down"));
        }
        for (const managed of this.sessions.values()) {
          if (managed.tunnel) {
            await managed.tunnel.close().catch(() => undefined);
            managed.tunnel = undefined;
          }
        }
      }
    } finally {
      await this.stateStore.flush().catch(() => undefined);
      await this.provider.dispose?.();
    }
  }

  async getStatus(meta?: { port?: number; version?: string }): Promise<DaemonStatus> {
    const sessions = this.listSessions();
    const jobs = this.stateStore.listJobSummaries(50);
    await this.refreshOrphans(false).catch(() => undefined);
    const orphans = this.getOrphans();

    let usage: AccountUsage;
    let usageError: string | undefined;
    try {
      usage = await this.costGuard.getUsage(false);
      usageError = this.costGuard.getLastUsageError();
    } catch (err) {
      usageError = redactSensitiveText(this.costGuard.getLastUsageError() ?? errorMessage(err));
      usage = {
        balanceCu: 0,
        burnRateCuHr: 0,
        activeAssignments: sessions.length,
        checkedAt: new Date().toISOString(),
      };
    }

    return {
      usage,
      ...(usageError ? { usageError } : {}),
      sessions,
      orphans,
      jobs,
      policy: this.costGuard.getPolicy(),
      version: meta?.version ?? getAppVersion(),
      port: meta?.port ?? DEFAULT_DAEMON_PORT,
      uptimeSec: Math.max(0, Math.floor((Date.now() - this.startedAtMs) / 1000)),
    };
  }

  async getTraySummary(): Promise<TraySummary> {
    const sessions = this.listSessions();
    const activeSessionsCount = sessions.filter(
      (s) => s.status === "ready" || s.status === "provisioning" || s.status === "bootstrapping",
    ).length;
    const activeJobsCount = this.stateStore.countActiveJobs();
    const orphansCount = this.cachedOrphans.length;

    try {
      const usage = await this.costGuard.getUsage(false);
      return {
        status: activeSessionsCount > 0 || activeJobsCount > 0 ? "active" : "idle",
        balanceCu: usage.balanceCu,
        burnRateCuHr: usage.burnRateCuHr,
        activeSessionsCount,
        activeJobsCount,
        orphansCount,
        sessions,
        checkedAt: usage.checkedAt,
      };
    } catch (err) {
      const usageError = redactSensitiveText(
        this.costGuard.getLastUsageError() ?? errorMessage(err),
      );
      return {
        status: "error",
        balanceCu: 0,
        burnRateCuHr: 0,
        activeSessionsCount,
        activeJobsCount,
        orphansCount,
        usageError,
        sessions,
        checkedAt: new Date().toISOString(),
      };
    }
  }

  private async bootService(
    recipe: RecipePlugin,
    opts: EnsureServiceOptions,
    sessionName: string,
    abortController: AbortController,
  ): Promise<SessionRecord> {
    const signal = abortController.signal;
    if (signal.aborted) {
      throw new ProviderError("Service startup cancelled", { code: "CANCELLED", retryable: false });
    }

    const validatedParams = recipe.spec.paramsSchema.parse(opts.params ?? {}) as Record<
      string,
      unknown
    >;
    await recipe.preflight?.(validatedParams);

    const rawGpuPreferences =
      opts.gpuPreferences && opts.gpuPreferences.length > 0
        ? opts.gpuPreferences
        : recipe.spec.gpuPreferences;

    // For image-flux with no explicit model ("auto"), keep T4 as a valid SDXL-Turbo fallback.
    // For any explicit or fixed model with minVramGb >= 16, filter out undersized tiers (e.g. T4)
    // BEFORE provisioning so we never waste a T4 boot only to OOM on 12.7 GB host RAM.
    const rawRequestedModel =
      typeof opts.params?.model === "string" ? opts.params.model.trim() : undefined;
    const modelForGpuFilter =
      recipe.spec.id === "image-flux" && (!rawRequestedModel || rawRequestedModel === "auto")
        ? undefined
        : typeof validatedParams.model === "string" && validatedParams.model.trim().length > 0
          ? validatedParams.model.trim()
          : undefined;
    const gpuFilterResult = filterCompatibleGpuPreferences(rawGpuPreferences, modelForGpuFilter);
    if (gpuFilterResult.gpus.length === 0 && modelForGpuFilter) {
      throw new ProviderError(
        `No compatible GPU (L4, A100, G4) is selected for ${modelForGpuFilter} (requires >=${gpuFilterResult.minVramGb ?? 16} GB VRAM). Retry with L4/A100/G4 or switch to a T4-compatible model.`,
        { code: "GPU_UNAVAILABLE", retryable: false },
      );
    }
    const gpuPreferences = gpuFilterResult.gpus;

    const policy = this.costGuard.getPolicy();
    const idleTimeoutSec =
      opts.idleTimeoutSec ??
      (this.policyIdleOverridden ||
      policy.defaultServiceIdleSec !== DEFAULT_COST_POLICY.defaultServiceIdleSec
        ? policy.defaultServiceIdleSec
        : recipe.spec.defaultIdleTimeoutSec > 0
          ? recipe.spec.defaultIdleTimeoutSec
          : policy.defaultServiceIdleSec);
    assertSafeIdleTimeoutSec(idleTimeoutSec, "idleTimeoutSec");
    const remotePort = recipe.spec.remotePort ?? DEFAULT_REMOTE_PORT;
    const healthPath = recipe.spec.healthPath ?? "/health";

    const reservation = await this.costGuard.reserveProvision(gpuPreferences);

    if (signal.aborted) {
      reservation.release();
      throw new ProviderError("Service startup cancelled", { code: "CANCELLED", retryable: false });
    }

    const initialConfig = computeServiceConfig(recipe, validatedParams);
    const nowMs = Date.now();
    const now = new Date(nowMs).toISOString();
    const record: SessionRecord = {
      name: sessionName,
      recipeId: recipe.spec.id,
      kind: "service",
      gpu: gpuPreferences[0] ?? "T4",
      status: "provisioning",
      localPort: 0,
      remotePort,
      startedAt: now,
      lastActivityAt: now,
      idleTimeoutSec,
      idleDeadlineAt:
        idleTimeoutSec > 0 ? new Date(nowMs + idleTimeoutSec * 1000).toISOString() : undefined,
      inFlightRequests: 0,
      ...(initialConfig.activeModel ? { activeModel: initialConfig.activeModel } : {}),
      configKey: initialConfig.configKey,
      estimatedCuSpent: 0,
      endpoint: null,
      urls: {},
      stage: "provisioning",
    };

    const managed: ManagedSession = {
      record,
      activeConfigParams: initialConfig.activeConfigParams,
    };
    this.sessions.set(sessionName, managed);

    let provisionAttempted = false;
    let provisioned = false;
    let envSecrets: string[] = [];

    try {
      provisionAttempted = true;
      let prov: ProvisionResult;
      try {
        prov = await this.provider.provision(sessionName, gpuPreferences, {
          waitOnBusy: opts.waitOnBusy,
          signal,
        });
      } catch (provErr) {
        if (
          provErr instanceof ProviderError &&
          provErr.code === "GPU_UNAVAILABLE" &&
          gpuFilterResult.filteredOut.length > 0 &&
          modelForGpuFilter
        ) {
          throw new ProviderError(
            `No compatible GPU (${gpuPreferences.join(", ")}) is currently available on Colab for ${modelForGpuFilter}. Retry shortly or switch to a T4-compatible model.`,
            {
              code: "GPU_UNAVAILABLE",
              httpStatus: provErr.httpStatus,
              retryable: true,
              cause: provErr,
            },
          );
        }
        throw provErr;
      } finally {
        reservation.release();
      }
      provisioned = true;
      record.gpu = prov.gpu;
      record.startedAt = prov.provisionedAt;
      const resolvedConfig = computeServiceConfig(recipe, validatedParams, prov.vramGb);
      if (resolvedConfig.activeModel) {
        record.activeModel = resolvedConfig.activeModel;
      }
      record.configKey = resolvedConfig.configKey;
      managed.activeConfigParams = resolvedConfig.activeConfigParams;
      this.bumpSessionActivity(record, Date.now());
      record.status = "bootstrapping";
      record.stage = "bootstrapping";

      const env = await this.buildRecipeEnv(recipe, validatedParams);
      envSecrets = Object.values(env);
      const ctx: RecipeBuildContext = {
        sessionName,
        gpu: prov.gpu,
        vramGb: prov.vramGb,
        remotePort,
        idleTimeoutSec,
        remoteWorkDir: `/content/colab-forge/${sessionName}`,
        remoteOutputDir: recipe.remoteOutputDir ?? "/content/output",
        env,
      };

      const uploads = recipe.getUploadSpecs?.(validatedParams, ctx) ?? [];
      for (const upload of uploads) {
        if (signal.aborted) {
          throw new ProviderError("Service startup cancelled", {
            code: "CANCELLED",
            retryable: false,
          });
        }
        await this.provider.uploadPath(sessionName, upload.localPath, upload.remotePath);
      }

      const bootstrapScript = recipe.buildBootstrapScript(validatedParams, ctx);
      const runScript = recipe.buildRunScript(validatedParams, ctx);
      const combinedBootScript = [bootstrapScript, runScript]
        .filter((s) => s.trim().length > 0)
        .join("\n\n");

      if (combinedBootScript.length > 0) {
        record.stage = "starting-worker";
        const bootRes = await this.runWorkerStartupScript(
          sessionName,
          combinedBootScript,
          signal,
          env,
        );
        if (bootRes.exitCode !== 0) {
          throw new Error(
            this.redactText(
              `Worker startup failed for ${recipe.spec.id} (exit ${bootRes.exitCode}): ${bootRes.stderr || bootRes.stdout}`,
              envSecrets,
            ),
          );
        }
      }

      if (signal.aborted) {
        throw new ProviderError("Service startup cancelled", {
          code: "CANCELLED",
          retryable: false,
        });
      }

      // Brief pause so google-colab-cli releases the previous single-slot SSH proxy before opening the tunnel
      if (this.provider.name !== "mock") {
        await sleep(1500);
      }

      record.stage = "opening-tunnel";
      const tunnel = await this.openTunnelWithRetry(sessionName, remotePort, signal);
      managed.tunnel = tunnel;
      record.localPort = tunnel.localPort;
      record.endpoint = tunnel.url;
      record.stage = "waiting-health";

      const normalizedHealthPath = healthPath.startsWith("/") ? healthPath : `/${healthPath}`;
      const healthUrl = `${tunnel.url.replace(/\/$/, "")}${normalizedHealthPath}`;
      await this.waitForHealth(healthUrl, managed, signal);

      const readyNowMs = Date.now();
      record.status = "ready";
      record.stage = "ready";
      record.inFlightRequests = 0;
      managed.bootReservedUntil = readyNowMs + BOOT_RESERVATION_MS;
      record.lastActivityAt = new Date(readyNowMs).toISOString();
      if (record.idleTimeoutSec > 0) {
        record.idleDeadlineAt = new Date(readyNowMs + record.idleTimeoutSec * 1000).toISOString();
      }
      record.urls = {
        base: tunnel.url,
        health: healthUrl,
      };
      const readySnapshot = this.snapshotSession(managed);
      await this.stateStore.saveSession(readySnapshot).catch(() => undefined);
      this.costGuard.invalidateUsageCache();

      return readySnapshot;
    } catch (err) {
      reservation.release();
      let finalErr: unknown = err;
      record.status = "error";
      const hadOpenTunnel = Boolean(managed.tunnel);
      if (managed.tunnel) {
        await managed.tunnel.close().catch(() => undefined);
        managed.tunnel = undefined;
      }
      const alreadyHasLog =
        finalErr instanceof Error &&
        (finalErr.message.includes(TECHNICAL_LOG_DELIMITER) ||
          finalErr.message.includes("Remote worker log:"));
      if (provisioned && !isAbortError(err, signal) && !alreadyHasLog) {
        try {
          if (hadOpenTunnel && this.provider.name !== "mock") {
            await sleep(1500);
          }
          const logRes = await this.provider.runRemoteScript(
            sessionName,
            "tail -n 35 /tmp/colab_forge_worker.log 2>/dev/null || true",
            { timeoutMs: 12_000 },
          );
          const remoteLog = logRes.stdout.trim();
          if (remoteLog) {
            const baseMsg = err instanceof Error ? err.message : String(err);
            finalErr = new Error(extractCleanWorkerError(remoteLog, baseMsg));
          }
        } catch {
          // Best-effort diagnostics only.
        }
      }
      const redactedErr = this.redactError(finalErr, envSecrets);
      record.error = redactedErr.message;
      if (provisioned || (provisionAttempted && isAbortError(err, signal))) {
        await this.provider.stop(sessionName).catch(async () => {
          await this.refreshOrphans(true).catch(() => undefined);
        });
      }
      this.sessions.delete(sessionName);
      await this.stateStore.deleteSession(sessionName).catch(() => undefined);
      this.costGuard.invalidateUsageCache();
      throw redactedErr;
    }
  }

  /**
   * Hot-swaps the remote worker process on an already-warm Colab VM when the user
   * switches models on the same service recipe (e.g. LFM2.5 -> Qwen3-Abliterated or
   * Wan2.1 -> LTX-Video). Avoids burning a new Colab GPU assignment, preserves the
   * remote Hugging Face disk cache, and eliminates rapid-spinup 503 cooldowns.
   */
  private async hotSwapService(
    managed: ManagedSession,
    recipe: RecipePlugin,
    opts: EnsureServiceOptions,
    abortController: AbortController,
  ): Promise<SessionRecord> {
    const signal = abortController.signal;
    const record = managed.record;
    const sessionName = record.name;

    if (signal.aborted) {
      throw new ProviderError("Model switch cancelled", { code: "CANCELLED", retryable: false });
    }

    const validatedParams = recipe.spec.paramsSchema.parse(opts.params ?? {}) as Record<
      string,
      unknown
    >;
    await recipe.preflight?.(validatedParams);

    const idleTimeoutSec = opts.idleTimeoutSec ?? record.idleTimeoutSec;
    assertSafeIdleTimeoutSec(idleTimeoutSec, "idleTimeoutSec");
    await this.costGuard.assertCanProvision([record.gpu]);

    const gpuSpec = GPU_SPECS[record.gpu];
    const resolvedConfig = computeServiceConfig(recipe, validatedParams, gpuSpec?.vramGb);
    const remotePort = record.remotePort || recipe.spec.remotePort || DEFAULT_REMOTE_PORT;
    const healthPath = recipe.spec.healthPath ?? "/health";

    record.status = "bootstrapping";
    record.stage = "switching-model";
    record.activeModel = resolvedConfig.activeModel;
    record.configKey = resolvedConfig.configKey;
    managed.activeConfigParams = resolvedConfig.activeConfigParams;
    record.idleTimeoutSec = idleTimeoutSec;
    this.bumpSessionActivity(record, Date.now());

    let envSecrets: string[] = [];

    try {
      // google-colab-cli permits only ONE active `colab ssh --proxy-mode` connection
      // per runtime at a time (HTTP 429 otherwise). Close the existing SSH tunnel first,
      // wait briefly for Colab to release the SSH slot, run stop+bootstrap+start in ONE
      // SSH invocation, and then re-open the tunnel.
      if (managed.tunnel) {
        await managed.tunnel.close().catch(() => undefined);
        managed.tunnel = undefined;
        if (this.provider.name !== "mock") {
          await sleep(1500);
        }
      }

      const env = await this.buildRecipeEnv(recipe, validatedParams);
      envSecrets = Object.values(env);

      // Cleanly terminate previous remote worker PID (never kill the SSH session's process group!)
      const stopPrevScript = [
        "set +e",
        "if [ -f /tmp/colab_forge_worker.pid ]; then",
        "  OLD_PID=$(cat /tmp/colab_forge_worker.pid 2>/dev/null || true)",
        '  if [ -n "$OLD_PID" ] && [ "$OLD_PID" -gt 1 ] 2>/dev/null; then',
        '    kill -TERM "$OLD_PID" 2>/dev/null || true',
        "    for _i in 1 2 3 4 5; do",
        '      kill -0 "$OLD_PID" 2>/dev/null || break',
        "      sleep 1",
        "    done",
        '    kill -KILL "$OLD_PID" 2>/dev/null || true',
        "  fi",
        "  rm -f /tmp/colab_forge_worker.pid",
        "fi",
        "sleep 1",
        "set -e",
      ].join("\n");

      const ctx: RecipeBuildContext = {
        sessionName,
        gpu: record.gpu,
        vramGb: gpuSpec?.vramGb ?? 15.4,
        remotePort,
        idleTimeoutSec,
        remoteWorkDir: `/content/colab-forge/${sessionName}`,
        remoteOutputDir: recipe.remoteOutputDir ?? "/content/output",
        env,
      };

      const swapUploads = recipe.getUploadSpecs?.(validatedParams, ctx) ?? [];
      for (const upload of swapUploads) {
        if (signal.aborted) {
          throw new ProviderError("Model switch cancelled", {
            code: "CANCELLED",
            retryable: false,
          });
        }
        await this.provider.uploadPath(sessionName, upload.localPath, upload.remotePath);
      }

      const bootstrapScript = recipe.buildBootstrapScript(validatedParams, ctx);
      const runScript = recipe.buildRunScript(validatedParams, ctx);
      const combinedSwapScript = [stopPrevScript, bootstrapScript, runScript]
        .filter((s) => s.trim().length > 0)
        .join("\n\n");

      record.stage = "starting-worker";
      const swapRes = await this.runWorkerStartupScript(
        sessionName,
        combinedSwapScript,
        signal,
        env,
      );
      if (swapRes.exitCode !== 0) {
        throw new Error(
          this.redactText(
            `Model switch failed for ${recipe.spec.id} (exit ${swapRes.exitCode}): ${swapRes.stderr || swapRes.stdout}`,
            envSecrets,
          ),
        );
      }

      if (signal.aborted) {
        throw new ProviderError("Model switch cancelled", { code: "CANCELLED", retryable: false });
      }

      if (this.provider.name !== "mock") {
        await sleep(1500);
      }

      record.stage = "opening-tunnel";
      const tunnel = await this.openTunnelWithRetry(sessionName, remotePort, signal);
      managed.tunnel = tunnel;
      record.localPort = tunnel.localPort;
      record.endpoint = tunnel.url;

      record.stage = "waiting-health";
      const normalizedHealthPath = healthPath.startsWith("/") ? healthPath : `/${healthPath}`;
      const baseUrl = managed.tunnel.url.replace(/\/$/, "");
      const healthUrl = `${baseUrl}${normalizedHealthPath}`;
      await this.waitForHealth(healthUrl, managed, signal);

      const readyNowMs = Date.now();
      record.status = "ready";
      record.stage = "ready";
      record.inFlightRequests = 0;
      managed.bootReservedUntil = readyNowMs + BOOT_RESERVATION_MS;
      record.lastActivityAt = new Date(readyNowMs).toISOString();
      if (record.idleTimeoutSec > 0) {
        record.idleDeadlineAt = new Date(readyNowMs + record.idleTimeoutSec * 1000).toISOString();
      }
      record.urls = {
        base: managed.tunnel.url,
        health: healthUrl,
      };
      const swappedSnapshot = this.snapshotSession(managed);
      await this.stateStore.saveSession(swappedSnapshot).catch(() => undefined);
      this.logger.info(
        {
          sessionName,
          recipeId: recipe.spec.id,
          activeModel: record.activeModel ?? resolvedConfig.activeModel,
          gpu: record.gpu,
        },
        "Hot-swapped model on existing warm Colab VM without re-provisioning",
      );
      return swappedSnapshot;
    } catch (err) {
      let finalErr: unknown = err;
      record.status = "error";
      const hadOpenTunnel = Boolean(managed.tunnel);
      if (managed.tunnel) {
        await managed.tunnel.close().catch(() => undefined);
        managed.tunnel = undefined;
      }
      const alreadyHasLog =
        finalErr instanceof Error &&
        (finalErr.message.includes(TECHNICAL_LOG_DELIMITER) ||
          finalErr.message.includes("Remote worker log:"));
      if (!isAbortError(err, signal) && !alreadyHasLog) {
        try {
          if (hadOpenTunnel && this.provider.name !== "mock") {
            await sleep(1500);
          }
          const logRes = await this.provider.runRemoteScript(
            sessionName,
            "tail -n 35 /tmp/colab_forge_worker.log 2>/dev/null || true",
            { timeoutMs: 12_000 },
          );
          const remoteLog = logRes.stdout.trim();
          if (remoteLog) {
            const baseMsg = err instanceof Error ? err.message : String(err);
            finalErr = new Error(extractCleanWorkerError(remoteLog, baseMsg));
          }
        } catch {
          // Best-effort diagnostics only.
        }
      }
      const redactedErr = this.redactError(finalErr, envSecrets);
      record.error = redactedErr.message;
      // Use internal teardownSession() to avoid 5s self-deadlock on own inFlightServices entry.
      await this.teardownSession(sessionName).catch(() => undefined);
      throw redactedErr;
    }
  }

  private async runWorkerStartupScript(
    sessionName: string,
    script: string,
    signal: AbortSignal,
    env: Record<string, string>,
  ): Promise<RunScriptResult> {
    const retryDelaysMs = this.provider.name === "mock" ? [0, 0, 0] : [2_000, 4_000, 6_000];
    let res = await this.provider.runRemoteScript(sessionName, script, {
      background: true,
      signal,
      env,
    });

    for (let attempt = 0; attempt < retryDelaysMs.length; attempt += 1) {
      if (res.exitCode === 0 || signal.aborted) {
        return res;
      }
      const combined = `${res.stdout}\n${res.stderr}`;
      const isTransientSshRace =
        /\b429\b|already-active ssh|banner exchange|connection closed|timed out/i.test(combined);
      if (!isTransientSshRace) {
        return res;
      }
      const delayMs = retryDelaysMs[attempt] ?? 2_000;
      this.logger.warn(
        { sessionName, attempt: attempt + 1, maxRetries: retryDelaysMs.length, delayMs },
        "Transient Colab SSH proxy error during worker startup; retrying",
      );
      await sleepWithSignal(delayMs, signal);
      if (signal.aborted) {
        return res;
      }
      res = await this.provider.runRemoteScript(sessionName, script, {
        background: true,
        signal,
        env,
      });
    }

    return res;
  }

  private async openTunnelWithRetry(
    sessionName: string,
    remotePort: number,
    signal: AbortSignal,
  ): Promise<TunnelHandle> {
    const openOnce = () =>
      this.provider.openTunnel(sessionName, remotePort, undefined, {
        onDead: (reason) => {
          this.handleTunnelDead(sessionName, reason);
        },
      });

    try {
      return await openOnce();
    } catch (err) {
      const retryableTunnelFailure =
        err instanceof ProviderError &&
        err.code === "TUNNEL_FAILED" &&
        err.retryable !== false &&
        !signal.aborted;
      if (!retryableTunnelFailure) {
        throw err;
      }
      const delayMs = this.provider.name === "mock" ? 0 : 2_000;
      this.logger.warn(
        { sessionName, remotePort, err: errorMessage(err), delayMs },
        "SSH tunnel handshake failed; retrying once before teardown",
      );
      await sleepWithSignal(delayMs, signal);
      if (signal.aborted) {
        throw new ProviderError("Service startup cancelled", {
          code: "CANCELLED",
          retryable: false,
        });
      }
      return openOnce();
    }
  }

  private async waitForHealth(
    healthUrl: string,
    managed?: ManagedSession,
    signal?: AbortSignal,
  ): Promise<void> {
    const deadline = Date.now() + this.healthTimeoutMs;
    let lastError = "service did not respond";
    let lastLivenessCheckMs = Date.now();

    while (Date.now() < deadline) {
      if (signal?.aborted) {
        throw new ProviderError("Service startup cancelled", {
          code: "CANCELLED",
          retryable: false,
        });
      }

      if (managed?.tunnel && !managed.tunnel.isOpen()) {
        throw new ProviderError("SSH tunnel closed while waiting for service health", {
          code: "TUNNEL_FAILED",
          retryable: false,
        });
      }

      try {
        const timeoutSignal = AbortSignal.timeout(
          Math.min(3000, Math.max(500, deadline - Date.now())),
        );
        const fetchSignal = signal ? AbortSignal.any([signal, timeoutSignal]) : timeoutSignal;
        const res = await fetch(healthUrl, {
          method: "GET",
          signal: fetchSignal,
        });
        if (res.ok) {
          if (managed) {
            try {
              const body = (await res.json()) as Record<string, unknown> | null;
              const reportedModel =
                body && typeof body === "object" && typeof body.model === "string"
                  ? body.model.trim()
                  : "";
              if (reportedModel) {
                managed.record.activeModel = reportedModel;
              }
            } catch {
              // Empty or non-JSON /health responses (e.g. vLLM) are valid.
            }
          }
          return;
        }
        lastError = `HTTP ${res.status}`;
      } catch (err) {
        if (signal?.aborted) {
          throw new ProviderError("Service startup cancelled", {
            code: "CANCELLED",
            retryable: false,
          });
        }
        lastError = errorMessage(err);
      }

      // Periodically check remote worker PID liveness over multiplexed ControlMaster
      // so OOM kills (SIGKILL) or startup crashes fail fast instead of waiting 7 minutes.
      const sessionNameForCheck = managed?.record.name;
      if (
        this.provider.name === "colab-cli" &&
        sessionNameForCheck &&
        Date.now() - lastLivenessCheckMs >= this.workerLivenessCheckIntervalMs
      ) {
        lastLivenessCheckMs = Date.now();
        try {
          const checkRes = await this.provider.runRemoteScript(
            sessionNameForCheck,
            'if [ -f /tmp/colab_forge_worker.pid ]; then if kill -0 "$(cat /tmp/colab_forge_worker.pid)" 2>/dev/null; then echo ALIVE; else echo DEAD; fi; else echo PENDING; fi',
            { timeoutMs: 8_000, signal },
          );
          if (checkRes.exitCode === 0 && checkRes.stdout.trim() === "DEAD") {
            let rawCrashLog = "";
            try {
              const logRes = await this.provider.runRemoteScript(
                sessionNameForCheck,
                "tail -n 35 /tmp/colab_forge_worker.log 2>/dev/null || true",
                { timeoutMs: 8_000, signal },
              );
              if (logRes.stdout.trim()) {
                rawCrashLog = this.redactText(logRes.stdout.trim());
              }
            } catch {
              // Best-effort diagnostics.
            }
            const fallbackHeadline = `Remote worker process exited unexpectedly before ${healthUrl} became ready (possible OOM or startup crash).`;
            throw new ProviderError(extractCleanWorkerError(rawCrashLog, fallbackHeadline), {
              code: "SCRIPT_FAILED",
              retryable: false,
            });
          }
        } catch (livenessErr) {
          if (livenessErr instanceof ProviderError && livenessErr.code === "SCRIPT_FAILED") {
            throw livenessErr;
          }
          // Ignore transient SSH probe failures and keep polling /health.
        }
      }

      await sleepWithSignal(this.healthPollIntervalMs, signal);
    }

    // Close the persistent SSH tunnel BEFORE running a diagnostic SSH command so we
    // never collide with google-colab-cli's single-slot SSH proxy (HTTP 429).
    let rawTimeoutLog = "";
    const sessionName = managed?.record.name;
    if (managed?.tunnel) {
      await managed.tunnel.close().catch(() => undefined);
      managed.tunnel = undefined;
      if (this.provider.name !== "mock") {
        await sleep(1500);
      }
    }
    if (sessionName) {
      try {
        const logRes = await this.provider.runRemoteScript(
          sessionName,
          "tail -n 30 /tmp/colab_forge_worker.log 2>/dev/null || true",
          { timeoutMs: 10_000, signal },
        );
        if (logRes.stdout.trim()) {
          rawTimeoutLog = this.redactText(logRes.stdout.trim());
        }
      } catch {
        // Ignore diagnostics failure on timeout.
      }
    }

    const timeoutHeadline = `Service health check timed out at ${healthUrl}: ${lastError}`;
    throw new ProviderError(extractCleanWorkerError(rawTimeoutLog, timeoutHeadline), {
      code: "TIMEOUT",
      retryable: true,
    });
  }

  private async executeJob(
    job: JobRecord,
    recipe: RecipePlugin,
    validatedParams: Record<string, unknown>,
    gpuPreferences: GpuTier[],
    opts: SubmitJobOptions,
    abortController: AbortController,
    reservation: ProvisionReservation,
  ): Promise<JobRecord> {
    const signal = abortController.signal;
    let sessionName: string | undefined;
    let provisionAttempted = false;
    let provisioned = false;
    let provisionResult: ProvisionResult | undefined;
    let lastMetricPersistMs = 0;
    let pendingMetricTimer: NodeJS.Timeout | null = null;

    const clearPendingMetricTimer = () => {
      if (pendingMetricTimer !== null) {
        clearTimeout(pendingMetricTimer);
        pendingMetricTimer = null;
      }
    };

    const scheduleMetricPersist = () => {
      const nowMs = Date.now();
      const elapsed = nowMs - lastMetricPersistMs;
      if (elapsed >= METRIC_PERSIST_INTERVAL_MS) {
        clearPendingMetricTimer();
        lastMetricPersistMs = nowMs;
        void this.stateStore.saveJob(job, { immediate: false }).catch(() => undefined);
      } else if (pendingMetricTimer === null) {
        pendingMetricTimer = setTimeout(() => {
          pendingMetricTimer = null;
          lastMetricPersistMs = Date.now();
          void this.stateStore.saveJob(job, { immediate: false }).catch(() => undefined);
        }, METRIC_PERSIST_INTERVAL_MS - elapsed);
        pendingMetricTimer.unref();
      }
    };

    const extraSecrets = new Set<string>(
      Object.values(await this.secretsStore.getAll().catch(() => ({}) as Record<string, string>)),
    );

    const appendLog = (stream: JobLogStream, line: string) => {
      // Skip blank/whitespace-only tqdm carriage-return lines on stdout/stderr.
      if (stream !== "system" && line.trim().length === 0) {
        return;
      }
      const entry: JobLogEntry = {
        timestamp: new Date().toISOString(),
        stream,
        line: this.redactText(line, extraSecrets),
      };
      job.logs ??= [];
      job.logs.push(entry);
      if (job.logs.length > MAX_IN_MEMORY_LOGS) {
        job.logs.splice(0, job.logs.length - MAX_IN_MEMORY_LOGS);
      }
      job.updatedAt = entry.timestamp;
      this.emitJobEvent(job.jobId, "log", entry);
    };

    const transition = async (state: JobState, patch: Partial<JobRecord> = {}) => {
      clearPendingMetricTimer();
      const now = new Date().toISOString();
      job.state = state;
      job.updatedAt = now;
      Object.assign(job, patch);
      if (job.error) {
        job.error = this.redactText(job.error, extraSecrets);
      }
      lastMetricPersistMs = Date.now();
      await this.stateStore.saveJob(job, { immediate: true });
      this.emitJobEvent(job.jobId, "state", {
        state: job.state,
        sessionName: job.sessionName,
        gpu: job.gpu,
        progress: job.progress,
        error: job.error,
      });
    };

    try {
      if (signal.aborted) {
        throw new ProviderError("Job cancelled before provisioning", { code: "CANCELLED" });
      }

      sessionName = `cf-job-${job.jobId.slice(-8).toLowerCase()}`;
      this.inFlightJobSessions.add(sessionName);
      await transition("provisioning", {
        sessionName,
        startedAt: new Date().toISOString(),
      });

      provisionAttempted = true;
      try {
        provisionResult = await this.provider.provision(sessionName, gpuPreferences, {
          waitOnBusy: opts.waitOnBusy,
          signal,
        });
      } finally {
        reservation.release();
      }
      provisioned = true;
      job.gpu = provisionResult.gpu;

      const sessionRecord: SessionRecord = {
        name: sessionName,
        recipeId: recipe.spec.id,
        kind: "job",
        gpu: provisionResult.gpu,
        status: "ready",
        localPort: 0,
        remotePort: recipe.spec.remotePort ?? DEFAULT_REMOTE_PORT,
        startedAt: provisionResult.provisionedAt,
        lastActivityAt: provisionResult.provisionedAt,
        idleTimeoutSec: 0,
        estimatedCuSpent: 0,
        endpoint: null,
        urls: {},
        stage: "running",
      };
      this.sessions.set(sessionName, { record: sessionRecord });
      this.inFlightJobSessions.delete(sessionName);
      await this.stateStore.saveSession(sessionRecord).catch(() => undefined);
      this.costGuard.invalidateUsageCache();

      const env = await this.buildRecipeEnv(recipe, validatedParams);
      for (const val of Object.values(env)) {
        if (val.trim().length >= 6) {
          extraSecrets.add(val.trim());
        }
      }
      const remoteWorkDir = `/content/colab-forge/jobs/${job.jobId}`;
      const remoteOutputDir = recipe.remoteOutputDir ?? "/content/output";
      const ctx: RecipeBuildContext = {
        sessionName,
        jobId: job.jobId,
        gpu: provisionResult.gpu,
        vramGb: provisionResult.vramGb,
        remotePort: recipe.spec.remotePort ?? DEFAULT_REMOTE_PORT,
        idleTimeoutSec: 0,
        remoteWorkDir,
        remoteOutputDir,
        env,
      };

      const uploads = recipe.getUploadSpecs?.(validatedParams, ctx) ?? [];
      if (uploads.length > 0) {
        await transition("uploading");
        for (const upload of uploads) {
          if (signal.aborted) {
            throw new ProviderError("Job cancelled during upload", { code: "CANCELLED" });
          }
          appendLog("system", `Uploading ${upload.localPath} -> ${upload.remotePath}`);
          await this.provider.uploadPath(sessionName, upload.localPath, upload.remotePath);
        }
      }

      await transition("running");

      const bootstrapScript = recipe.buildBootstrapScript(validatedParams, ctx);
      if (bootstrapScript.trim().length > 0) {
        appendLog("system", "Running bootstrap script");
        const bootRes = await this.provider.runRemoteScript(sessionName, bootstrapScript, {
          signal,
          env,
          onStdout: (line) => appendLog("stdout", line),
          onStderr: (line) => appendLog("stderr", line),
        });
        if (bootRes.exitCode !== 0) {
          throw new Error(
            this.redactText(
              `Bootstrap script exited with code ${bootRes.exitCode}: ${bootRes.stderr || bootRes.stdout}`,
              extraSecrets,
            ),
          );
        }
      }

      const runScript = recipe.buildRunScript(validatedParams, ctx);
      appendLog("system", `Running recipe "${recipe.spec.id}" on ${provisionResult.gpu}`);

      const handleStdoutLine = (line: string) => {
        appendLog("stdout", line);
        const parsed = recipe.parseProgressLine
          ? recipe.parseProgressLine(line)
          : fallbackParseProgressLine(line);
        if (parsed && typeof parsed.step === "number" && Number.isFinite(parsed.step)) {
          const timestamp =
            typeof parsed.timestamp === "string" ? parsed.timestamp : new Date().toISOString();
          const point: JobMetricPoint = {
            ...parsed,
            step: Math.max(0, Math.trunc(parsed.step)),
            timestamp,
          };
          appendCappedMetric(job.metrics, point, MAX_IN_MEMORY_METRICS);
          job.latestMetrics = point;
          if (point.maxSteps && point.maxSteps > 0) {
            job.progress = Math.min(1, Math.max(0, point.step / point.maxSteps));
          }
          if (provisionResult) {
            job.estimatedCuSpent = this.costGuard.estimateSessionCu(
              provisionResult.gpu,
              provisionResult.provisionedAt,
            );
            sessionRecord.estimatedCuSpent = job.estimatedCuSpent;
            if (this.costGuard.isSessionOverCap(sessionRecord)) {
              abortController.abort(
                new Error(
                  `Session exceeded maxSessionCu cap (${this.costGuard.getPolicy().maxSessionCu} CU)`,
                ),
              );
            }
          }
          job.updatedAt = timestamp;
          this.emitJobEvent(job.jobId, "metric", point);
          scheduleMetricPersist();
        }
      };

      const runRes = await this.provider.runRemoteScript(sessionName, runScript, {
        signal,
        env,
        onStdout: handleStdoutLine,
        onStderr: (line) => appendLog("stderr", line),
      });

      if (signal.aborted) {
        throw new ProviderError("Job cancelled during execution", { code: "CANCELLED" });
      }
      if (runRes.exitCode !== 0) {
        throw new Error(
          this.redactText(
            `Training script exited with code ${runRes.exitCode}${runRes.stderr ? `: ${runRes.stderr.trim()}` : ""}`,
            extraSecrets,
          ),
        );
      }

      await transition("downloading");
      const localOutputDir = path.join(job.artifactsDir, "output");
      await mkdir(localOutputDir, { recursive: true });
      appendLog("system", `Downloading ${remoteOutputDir} -> ${localOutputDir}`);
      await this.provider.downloadPath(sessionName, remoteOutputDir, localOutputDir);

      const finishedAt = new Date().toISOString();
      const estimatedCuSpent = this.costGuard.estimateSessionCu(
        provisionResult.gpu,
        provisionResult.provisionedAt,
      );
      await transition("completed", {
        progress: 1,
        finishedAt,
        estimatedCuSpent,
      });
      this.emitJobEvent(job.jobId, "done", { job: structuredClone(job) });
    } catch (err) {
      const msg = this.formatError(err, extraSecrets);
      const finishedAt = new Date().toISOString();
      const estimatedCuSpent = provisionResult
        ? this.costGuard.estimateSessionCu(provisionResult.gpu, provisionResult.provisionedAt)
        : 0;

      if (isAbortError(err, signal)) {
        appendLog("system", `Job cancelled: ${msg}`);
        await transition("cancelled", {
          finishedAt,
          estimatedCuSpent,
          error: msg,
        });
        this.emitJobEvent(job.jobId, "done", { job: structuredClone(job) });
      } else {
        appendLog("stderr", `Job failed: ${msg}`);
        await transition("failed", {
          finishedAt,
          estimatedCuSpent,
          error: msg,
        });
        this.emitJobEvent(job.jobId, "error", { message: msg, job: structuredClone(job) });
      }
    } finally {
      clearPendingMetricTimer();
      reservation.release();
      if (sessionName) {
        this.inFlightJobSessions.delete(sessionName);
      }
      const shouldStop =
        sessionName && !opts.keepAlive && (provisioned || (provisionAttempted && signal.aborted));
      if (shouldStop && sessionName) {
        try {
          await this.provider.stop(sessionName);
        } catch (stopErr) {
          this.logger.warn(
            { sessionName, jobId: job.jobId, err: errorMessage(stopErr) },
            "failed to stop job session during teardown",
          );
          await this.refreshOrphans(true).catch(() => undefined);
        } finally {
          this.sessions.delete(sessionName);
          await this.stateStore.deleteSession(sessionName).catch(() => undefined);
          this.costGuard.invalidateUsageCache();
        }
      } else if (sessionName && opts.keepAlive && provisioned) {
        const managed = this.sessions.get(sessionName);
        if (managed) {
          const finishedNowMs = Date.now();
          const idleSec = this.costGuard.getPolicy().defaultServiceIdleSec;
          managed.record.idleTimeoutSec = idleSec;
          managed.record.stage = "idle";
          managed.record.lastActivityAt = new Date(finishedNowMs).toISOString();
          managed.record.idleDeadlineAt =
            idleSec > 0 ? new Date(finishedNowMs + idleSec * 1000).toISOString() : undefined;
          await this.stateStore.saveSession(this.snapshotSession(managed)).catch(() => undefined);
        }
      }
    }

    return structuredClone(job);
  }

  private async buildRecipeEnv(
    recipe: RecipePlugin,
    validatedParams: Record<string, unknown>,
  ): Promise<Record<string, string>> {
    const vaultSecrets = await this.secretsStore
      .getAll()
      .catch(() => ({}) as Record<string, string>);
    const allowedSecrets =
      recipe.spec.allowedSecrets ?? BUILTIN_RECIPE_ALLOWED_SECRETS[recipe.spec.id] ?? [];

    const env: Record<string, string> = {};
    for (const key of allowedSecrets) {
      const val = vaultSecrets[key];
      if (typeof val === "string" && val.length > 0) {
        env[key] = val;
      }
    }

    const paramEnv = validatedParams.env;
    if (paramEnv && typeof paramEnv === "object" && !Array.isArray(paramEnv)) {
      const sanitizedParamEnv: Record<string, string> = {};
      for (const [key, value] of Object.entries(paramEnv as Record<string, unknown>)) {
        if (typeof value === "string") {
          sanitizedParamEnv[key] = value;
        }
      }
      // Enforce reserved/proxy/endpoint env var blocklist globally for ALL recipes.
      assertSafeEnvVars(sanitizedParamEnv);
      Object.assign(env, sanitizedParamEnv);
    }

    if (typeof validatedParams.hfToken === "string" && validatedParams.hfToken.trim().length > 0) {
      env.HF_TOKEN = validatedParams.hfToken.trim();
    }

    if (env.HF_TOKEN && env.HF_TOKEN.trim().length > 0) {
      env.HUGGING_FACE_HUB_TOKEN = env.HF_TOKEN;
    }

    return env;
  }

  private redactText(text: string, extraSecrets?: Iterable<string>): string {
    const loaded = this.secretsStore.getLoadedValues();
    if (!extraSecrets) {
      return redactSensitiveText(text, loaded);
    }
    return redactSensitiveText(text, [...loaded, ...extraSecrets]);
  }

  private formatError(err: unknown, extraSecrets?: Iterable<string>): string {
    return this.redactText(err instanceof Error ? err.message : String(err), extraSecrets);
  }

  private redactError(err: unknown, extraSecrets?: Iterable<string>): Error {
    const redactedMessage = this.formatError(err, extraSecrets);
    if (err instanceof ProviderError) {
      return new ProviderError(redactedMessage, {
        code: err.code,
        httpStatus: err.httpStatus,
        retryable: err.retryable,
      });
    }
    if (err instanceof PreflightValidationError) {
      return new PreflightValidationError(redactedMessage);
    }
    if (err instanceof CostGuardError) {
      return new CostGuardError(redactedMessage, {
        code: err.code,
        balanceCu: err.balanceCu,
        balanceFloorCu: err.balanceFloorCu,
        estimatedCu: err.estimatedCu,
        maxSessionCu: err.maxSessionCu,
      });
    }
    if (err instanceof InvalidRequestError) {
      return new InvalidRequestError(redactedMessage, err.code);
    }
    if (err instanceof NotFoundError) {
      return new NotFoundError(redactedMessage);
    }
    if (err instanceof ServiceConflictError) {
      return new ServiceConflictError(redactedMessage);
    }
    const wrapped = new Error(redactedMessage);
    if (err instanceof Error) {
      wrapped.name = err.name;
      if ("statusCode" in err && typeof (err as { statusCode?: unknown }).statusCode === "number") {
        (wrapped as unknown as { statusCode: number }).statusCode = (
          err as { statusCode: number }
        ).statusCode;
      }
      if ("code" in err && typeof (err as { code?: unknown }).code === "string") {
        (wrapped as unknown as { code: string }).code = (err as { code: string }).code;
      }
    }
    return wrapped;
  }

  private handleTunnelDead(sessionName: string, reason: string): void {
    const managed = this.sessions.get(sessionName);
    if (!managed) return;
    if (managed.record.status === "stopping" || managed.record.status === "stopped") {
      return;
    }

    const safeReason = this.redactText(reason);
    managed.record.status = "error";
    managed.record.stage = "error";
    managed.record.error = safeReason;
    const snapshot = this.snapshotSession(managed);
    this.sessions.delete(sessionName);
    void this.stateStore.deleteSession(sessionName).catch(() => undefined);
    this.costGuard.invalidateUsageCache();

    this.logger.warn(
      { sessionName, recipeId: managed.record.recipeId, reason: safeReason },
      "service tunnel died; removed from active sessions",
    );
    this.emitStatusEvent("session_dead", { session: snapshot, reason: safeReason });
  }

  private bumpSessionActivity(record: SessionRecord, nowMs = Date.now()): void {
    record.lastActivityAt = new Date(nowMs).toISOString();
    if (record.idleTimeoutSec > 0) {
      const standardDeadlineMs = nowMs + record.idleTimeoutSec * 1000;
      const existingDeadlineMs = record.idleDeadlineAt ? Date.parse(record.idleDeadlineAt) : 0;
      const nextDeadlineMs = Number.isFinite(existingDeadlineMs)
        ? Math.max(existingDeadlineMs, standardDeadlineMs)
        : standardDeadlineMs;
      record.idleDeadlineAt = new Date(nextDeadlineMs).toISOString();
    }
  }

  private checkServiceConfigMismatch(
    recipe: RecipePlugin,
    session: SessionRecord,
    opts: EnsureServiceOptions,
    managed?: ManagedSession,
  ): { mismatch: boolean; gpuMismatch: boolean } {
    if (opts.gpuPreferences && opts.gpuPreferences.length > 0) {
      if (!opts.gpuPreferences.includes(session.gpu)) {
        return { mismatch: true, gpuMismatch: true };
      }
    }

    const params = opts.params;
    const activeHasLora =
      typeof managed?.activeConfigParams?.loraPath === "string" &&
      managed.activeConfigParams.loraPath.trim().length > 0;
    const requestedHasLora =
      typeof params?.loraPath === "string" && params.loraPath.trim().length > 0;
    if (activeHasLora && !requestedHasLora) {
      // User cleared LoRA adapter (or issued an un-adapted request) -> swap cleanly back to base model.
      return { mismatch: true, gpuMismatch: false };
    }

    if (!params) {
      return { mismatch: false, gpuMismatch: false };
    }

    const explicitOverrides: Record<string, unknown> = {};
    let hasExplicitConfigKey = false;
    for (const key of SERVICE_CONFIG_PARAM_KEYS) {
      const val = params[key];
      if (val === undefined) continue;
      if (key === "model") {
        const trimmed = typeof val === "string" ? val.trim() : "";
        if (!trimmed || (recipe.spec.id === "image-flux" && trimmed === "auto")) {
          continue;
        }
        explicitOverrides.model = trimmed;
        hasExplicitConfigKey = true;
      } else {
        explicitOverrides[key] = val;
        hasExplicitConfigKey = true;
      }
    }

    if (!hasExplicitConfigKey) {
      return { mismatch: false, gpuMismatch: false };
    }

    if (managed?.activeConfigParams && session.configKey) {
      const candidateEntries: Record<string, unknown> = {
        ...managed.activeConfigParams,
        ...explicitOverrides,
      };
      const candidateKey = hashConfigEntries(candidateEntries);
      return { mismatch: candidateKey !== session.configKey, gpuMismatch: false };
    }

    const requestedModel =
      typeof explicitOverrides.model === "string" ? explicitOverrides.model : undefined;
    if (requestedModel && session.activeModel && requestedModel !== session.activeModel) {
      return { mismatch: true, gpuMismatch: false };
    }
    return { mismatch: false, gpuMismatch: false };
  }

  private emitJobEvent(jobId: string, type: JobEvent["type"], data: unknown): void {
    const event: JobEvent = {
      type,
      jobId,
      timestamp: new Date().toISOString(),
      data,
    };
    this.jobEvents.emit(jobId, event);
  }

  private emitStatusEvent(type: StatusEvent["type"], data: unknown): void {
    const event: StatusEvent = {
      type,
      timestamp: new Date().toISOString(),
      data,
    };
    this.statusEvents.emit("status", event);
  }

  private findReadyService(recipeId: string): ManagedSession | undefined {
    for (const managed of this.sessions.values()) {
      if (
        managed.record.recipeId === recipeId &&
        managed.record.kind === "service" &&
        managed.record.status === "ready" &&
        managed.record.endpoint !== null &&
        managed.tunnel?.isOpen() !== false
      ) {
        return managed;
      }
    }
    return undefined;
  }

  private findManagedSession(nameOrRecipeId: string): ManagedSession | undefined {
    const direct = this.sessions.get(nameOrRecipeId);
    if (direct) return direct;
    for (const managed of this.sessions.values()) {
      if (managed.record.recipeId === nameOrRecipeId) {
        return managed;
      }
    }
    return undefined;
  }

  private snapshotSession(managed: ManagedSession, nowMs = Date.now()): SessionRecord {
    const estimatedCuSpent = this.costGuard.estimateSessionCu(
      managed.record.gpu,
      managed.record.startedAt,
      nowMs,
    );
    return {
      ...managed.record,
      estimatedCuSpent,
      urls: { ...managed.record.urls },
    };
  }
}
