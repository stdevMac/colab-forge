import { createHash } from "node:crypto";
import { EventEmitter } from "node:events";
import { mkdir } from "node:fs/promises";
import path from "node:path";
import pino, { type Logger } from "pino";
import { ulid } from "ulid";
import {
  type ComputeProvider,
  ProviderError,
  type ProvisionResult,
  type TunnelHandle,
} from "../providers/base.js";
import type { CostGuard } from "./cost-guard.js";
import type { RecipeBuildContext, RecipePlugin, SerializedRecipeSpec } from "./recipe-api.js";
import type { RecipeRegistry } from "./recipes/registry.js";
import { SecretsStore, redactSensitiveParams, redactSensitiveText } from "./secrets-store.js";
import type { StateStore } from "./state-store.js";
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
}

interface InFlightService {
  promise: Promise<SessionRecord>;
  abortController: AbortController;
  sessionName: string;
  recipeId: string;
}

const DEFAULT_WATCHDOG_INTERVAL_MS = 15_000;
const DEFAULT_HEALTH_POLL_INTERVAL_MS = 500;
const DEFAULT_HEALTH_TIMEOUT_MS = 300_000;
const MAX_IN_MEMORY_LOGS = 2000;
const METRIC_PERSIST_INTERVAL_MS = 2_000;
const ORPHAN_CACHE_TTL_MS = 15_000;
const IN_FLIGHT_ABORT_WAIT_MS = 5_000;
const BOOT_RESERVATION_MS = 2_000;
const TERMINAL_JOB_STATES = new Set<JobState>(["completed", "failed", "cancelled"]);
const SERVICE_CONFIG_PARAM_KEYS = [
  "model",
  "quantization",
  "voice",
  "modelSize",
  "dtype",
  "maxModelLen",
] as const;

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

function errorMessage(err: unknown): string {
  return redactSensitiveText(err instanceof Error ? err.message : String(err));
}

function computeServiceConfig(params: Record<string, unknown>): {
  activeModel?: string;
  configKey: string;
} {
  const activeModel =
    typeof params.model === "string" && params.model.trim().length > 0
      ? params.model.trim()
      : undefined;
  const keyEntries: Record<string, unknown> = {};
  for (const key of SERVICE_CONFIG_PARAM_KEYS) {
    if (params[key] !== undefined) {
      keyEntries[key] = params[key];
    }
  }
  const configKey = createHash("sha256")
    .update(JSON.stringify(keyEntries))
    .digest("hex")
    .slice(0, 16);
  return { activeModel, configKey };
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
  private readonly watchdogIntervalMs: number;
  private readonly healthPollIntervalMs: number;
  private readonly healthTimeoutMs: number;
  private readonly logger: Logger;
  private readonly startedAtMs = Date.now();

  private readonly sessions = new Map<string, ManagedSession>();
  private readonly inFlightServices = new Map<string, InFlightService>();
  private readonly jobPromises = new Map<string, Promise<JobRecord>>();
  private readonly jobAborts = new Map<string, AbortController>();
  private readonly jobEvents = new EventEmitter();
  private readonly statusEvents = new EventEmitter();
  private watchdogTimer: NodeJS.Timeout | null = null;
  private idleCheckInFlight = false;
  private cachedOrphans: OrphanSession[] = [];
  private lastOrphansCheckedAtMs = 0;

  constructor(opts: OrchestratorOptions) {
    this.provider = opts.provider;
    this.registry = opts.registry;
    this.costGuard = opts.costGuard;
    this.stateStore = opts.stateStore;
    this.secretsStore = opts.secretsStore ?? new SecretsStore(opts.configDir);
    this.runsDir = opts.runsDir ?? path.resolve(process.cwd(), "runs");
    this.outputsDir = opts.outputsDir ?? path.resolve(process.cwd(), "outputs");
    const policyIdleSec = opts.costGuard.getPolicy().defaultServiceIdleSec;
    const adaptiveWatchdogMs =
      policyIdleSec > 0 && policyIdleSec < 60
        ? Math.min(DEFAULT_WATCHDOG_INTERVAL_MS, Math.max(2_000, policyIdleSec * 200))
        : DEFAULT_WATCHDOG_INTERVAL_MS;
    this.watchdogIntervalMs = opts.watchdogIntervalMs ?? adaptiveWatchdogMs;
    this.healthPollIntervalMs = opts.healthPollIntervalMs ?? DEFAULT_HEALTH_POLL_INTERVAL_MS;
    this.healthTimeoutMs = opts.healthTimeoutMs ?? DEFAULT_HEALTH_TIMEOUT_MS;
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

    await this.refreshOrphans(true).catch(() => undefined);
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
    await this.stateStore.savePolicy(updated);
    return updated;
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

    const providerSessions = await this.provider.listSessions();
    const orphans: OrphanSession[] = providerSessions
      .filter((s) => s.orphaned === true)
      .map((s) => ({
        name: s.name,
        ...(s.gpu ? { gpu: s.gpu } : {}),
        status: s.status,
        ...(s.endpoint ? { endpoint: s.endpoint } : {}),
        ...(s.startedAt ? { startedAt: s.startedAt } : {}),
      }));

    this.cachedOrphans = orphans;
    this.lastOrphansCheckedAtMs = Date.now();
    return this.getOrphans();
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
      throw new Error(`Recipe "${recipeId}" is a ${recipe.spec.kind}, not a service.`);
    }

    const existingInFlight = this.inFlightServices.get(recipeId);
    if (existingInFlight) {
      const session = await existingInFlight.promise;
      if (!this.hasModelMismatch(session, opts.params)) {
        this.touchSession(session.name);
        return this.getSession(session.name) ?? session;
      }
      // Re-evaluate once the in-flight boot completes if caller explicitly requested a different model.
      return this.ensureService(recipeId, opts);
    }

    const existing = this.findReadyService(recipeId);
    let sessionToStop: string | null = null;
    let sessionToHotSwap: ManagedSession | null = null;
    if (existing) {
      const overCap = this.costGuard.isSessionOverCap(existing.record);
      const modelMismatch = this.hasModelMismatch(existing.record, opts.params);

      if (!overCap && !modelMismatch) {
        this.touchSession(existing.record.name);
        return this.snapshotSession(existing);
      }

      const inFlightCount = existing.record.inFlightRequests ?? 0;
      const isBootReserved =
        existing.bootReservedUntil !== undefined && Date.now() < existing.bootReservedUntil;
      if (modelMismatch && (inFlightCount > 0 || isBootReserved)) {
        const requestedModel = String(opts.params?.model ?? "").trim();
        const busyReason =
          inFlightCount > 0
            ? `handling ${inFlightCount} in-flight request(s)`
            : "completing startup for an active request";
        throw new ServiceConflictError(
          `Service "${recipeId}" is currently busy ${busyReason} with model "${existing.record.activeModel}" and cannot switch to "${requestedModel}". Wait for active requests to finish or stop the session first.`,
        );
      }

      const requestedGpus = opts.gpuPreferences;
      const gpuCompatible =
        !requestedGpus || requestedGpus.length === 0 || requestedGpus.includes(existing.record.gpu);

      if (!overCap && modelMismatch && gpuCompatible && existing.tunnel?.isOpen()) {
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
        await this.stopSession(sessionToStop);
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
    const validatedParams = recipe.spec.paramsSchema.parse(params) as Record<string, unknown>;
    await recipe.preflight?.(validatedParams);

    const gpuPreferences =
      opts.gpuPreferences && opts.gpuPreferences.length > 0
        ? opts.gpuPreferences
        : recipe.spec.gpuPreferences;

    await this.costGuard.assertCanProvision(gpuPreferences);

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

    await this.stateStore.saveJob(job);
    const initialSnapshot = structuredClone(job);

    const abortController = new AbortController();
    this.jobAborts.set(jobId, abortController);

    const runPromise = Promise.resolve()
      .then(() =>
        this.executeJob(job, recipe, validatedParams, gpuPreferences, opts, abortController),
      )
      .finally(() => {
        this.jobAborts.delete(jobId);
        this.jobPromises.delete(jobId);
      });

    this.jobPromises.set(jobId, runPromise);
    void runPromise.catch(() => undefined);

    return initialSnapshot;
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

    managed.record.idleDeadlineAt = new Date(baseDeadlineMs + increment * 1000).toISOString();
    managed.record.lastActivityAt = new Date(nowMs).toISOString();

    if (managed.record.localPort > 0) {
      const touchUrl = `http://127.0.0.1:${managed.record.localPort}/_watchdog/touch`;
      void fetch(touchUrl, {
        method: "POST",
        signal: AbortSignal.timeout(2_000),
      }).catch(() => undefined);
    }

    return this.snapshotSession(managed);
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
        await this.provider.stop(entry.sessionName).catch((err) => {
          this.logger.warn(
            { sessionName: entry.sessionName, err: errorMessage(err) },
            "failed to stop aborted in-flight session",
          );
        });
        this.costGuard.invalidateUsageCache();
      }
    }

    const managed = this.findManagedSession(nameOrRecipeId);
    if (!managed) return cancelledInFlight;

    const sessionName = managed.record.name;
    managed.record.status = "stopping";
    managed.record.stage = "stopping";

    if (managed.tunnel) {
      await managed.tunnel.close().catch((err) => {
        this.logger.warn({ sessionName, err: errorMessage(err) }, "failed to close tunnel");
      });
      managed.tunnel = undefined;
    }

    try {
      await this.provider.stop(sessionName);
    } finally {
      this.sessions.delete(sessionName);
      this.costGuard.invalidateUsageCache();
    }

    this.emitStatusEvent("session_stopped", { sessionName });
    return true;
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
          record.kind === "service" &&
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
      await this.provider.dispose?.();
    }
  }

  async getStatus(meta?: { port?: number; version?: string }): Promise<DaemonStatus> {
    const sessions = this.listSessions();
    const jobs = this.listJobs(50);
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
      version: meta?.version ?? "0.1.0",
      port: meta?.port ?? DEFAULT_DAEMON_PORT,
      uptimeSec: Math.max(0, Math.floor((Date.now() - this.startedAtMs) / 1000)),
    };
  }

  async getTraySummary(): Promise<TraySummary> {
    const sessions = this.listSessions();
    const activeSessionsCount = sessions.filter(
      (s) => s.status === "ready" || s.status === "provisioning" || s.status === "bootstrapping",
    ).length;
    const activeJobsCount = this.listJobs().filter((j) => !TERMINAL_JOB_STATES.has(j.state)).length;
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

    const gpuPreferences =
      opts.gpuPreferences && opts.gpuPreferences.length > 0
        ? opts.gpuPreferences
        : recipe.spec.gpuPreferences;

    const policy = this.costGuard.getPolicy();
    const idleTimeoutSec =
      opts.idleTimeoutSec ??
      (policy.defaultServiceIdleSec !== DEFAULT_COST_POLICY.defaultServiceIdleSec
        ? policy.defaultServiceIdleSec
        : recipe.spec.defaultIdleTimeoutSec > 0
          ? recipe.spec.defaultIdleTimeoutSec
          : policy.defaultServiceIdleSec);
    const remotePort = recipe.spec.remotePort ?? DEFAULT_REMOTE_PORT;
    const healthPath = recipe.spec.healthPath ?? "/health";

    await this.costGuard.assertCanProvision(gpuPreferences);

    if (signal.aborted) {
      throw new ProviderError("Service startup cancelled", { code: "CANCELLED", retryable: false });
    }

    const { activeModel, configKey } = computeServiceConfig(validatedParams);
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
      ...(activeModel ? { activeModel } : {}),
      configKey,
      estimatedCuSpent: 0,
      endpoint: null,
      urls: {},
      stage: "provisioning",
    };

    const managed: ManagedSession = { record };
    this.sessions.set(sessionName, managed);

    let provisionAttempted = false;
    let provisioned = false;

    try {
      provisionAttempted = true;
      const prov = await this.provider.provision(sessionName, gpuPreferences, {
        waitOnBusy: opts.waitOnBusy,
        signal,
      });
      provisioned = true;
      record.gpu = prov.gpu;
      record.startedAt = prov.provisionedAt;
      this.bumpSessionActivity(record, Date.now());
      record.status = "bootstrapping";
      record.stage = "bootstrapping";

      const env = await this.buildRecipeEnv(validatedParams);
      const envSecrets = Object.values(env);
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

      const bootstrapScript = recipe.buildBootstrapScript(validatedParams, ctx);
      const runScript = recipe.buildRunScript(validatedParams, ctx);
      const combinedBootScript = [bootstrapScript, runScript]
        .filter((s) => s.trim().length > 0)
        .join("\n\n");

      if (combinedBootScript.length > 0) {
        record.stage = "starting-worker";
        let bootRes = await this.provider.runRemoteScript(sessionName, combinedBootScript, {
          background: true,
          signal,
          env,
        });
        // Retry once on transient Colab SSH proxy handoff (exit 255 / 429)
        if (
          bootRes.exitCode === 255 &&
          !signal.aborted &&
          /banner exchange|already-active ssh|connection closed|timed out/i.test(
            `${bootRes.stdout}\n${bootRes.stderr}`,
          )
        ) {
          await new Promise((resolve) => setTimeout(resolve, 2500));
          bootRes = await this.provider.runRemoteScript(sessionName, combinedBootScript, {
            background: true,
            signal,
            env,
          });
        }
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
      await new Promise((resolve) => setTimeout(resolve, 1500));

      record.stage = "opening-tunnel";
      const tunnel = await this.provider.openTunnel(sessionName, remotePort, undefined, {
        onDead: (reason) => {
          this.handleTunnelDead(sessionName, reason);
        },
      });
      managed.tunnel = tunnel;
      record.localPort = tunnel.localPort;
      record.endpoint = tunnel.url;
      record.stage = "waiting-health";

      const normalizedHealthPath = healthPath.startsWith("/") ? healthPath : `/${healthPath}`;
      const healthUrl = `${tunnel.url.replace(/\/$/, "")}${normalizedHealthPath}`;
      await this.waitForHealth(healthUrl, sessionName, signal);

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
      this.costGuard.invalidateUsageCache();

      return this.snapshotSession(managed);
    } catch (err) {
      let finalErr: unknown = err;
      record.status = "error";
      if (managed.tunnel) {
        await managed.tunnel.close().catch(() => undefined);
        managed.tunnel = undefined;
      }
      if (provisioned && !isAbortError(err, signal)) {
        try {
          await new Promise((resolve) => setTimeout(resolve, 1500));
          const logRes = await this.provider.runRemoteScript(
            sessionName,
            "tail -n 35 /tmp/colab_forge_worker.log 2>/dev/null || true",
            { timeoutMs: 12_000 },
          );
          const remoteLog = logRes.stdout.trim();
          if (remoteLog) {
            const baseMsg = err instanceof Error ? err.message : String(err);
            finalErr = new Error(`${baseMsg}\nRemote worker log:\n${remoteLog}`);
          }
        } catch {
          // Best-effort diagnostics only.
        }
      }
      record.error = this.formatError(finalErr);
      if (provisioned || (provisionAttempted && isAbortError(err, signal))) {
        await this.provider.stop(sessionName).catch(() => undefined);
      }
      this.sessions.delete(sessionName);
      this.costGuard.invalidateUsageCache();
      throw finalErr;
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

    const { activeModel, configKey } = computeServiceConfig(validatedParams);
    const remotePort = record.remotePort || recipe.spec.remotePort || DEFAULT_REMOTE_PORT;
    const healthPath = recipe.spec.healthPath ?? "/health";
    const idleTimeoutSec = opts.idleTimeoutSec ?? record.idleTimeoutSec;

    record.status = "bootstrapping";
    record.stage = "switching-model";
    record.activeModel = activeModel;
    record.configKey = configKey;
    record.idleTimeoutSec = idleTimeoutSec;
    this.bumpSessionActivity(record, Date.now());

    try {
      // google-colab-cli permits only ONE active `colab ssh --proxy-mode` connection
      // per runtime at a time (HTTP 429 otherwise). Close the existing SSH tunnel first,
      // wait briefly for Colab to release the SSH slot, run stop+bootstrap+start in ONE
      // SSH invocation, and then re-open the tunnel.
      if (managed.tunnel) {
        await managed.tunnel.close().catch(() => undefined);
        managed.tunnel = undefined;
        await new Promise((resolve) => setTimeout(resolve, 1500));
      }

      const env = await this.buildRecipeEnv(validatedParams);
      const envSecrets = Object.values(env);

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

      const gpuSpec = GPU_SPECS[record.gpu];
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

      const bootstrapScript = recipe.buildBootstrapScript(validatedParams, ctx);
      const runScript = recipe.buildRunScript(validatedParams, ctx);
      const combinedSwapScript = [stopPrevScript, bootstrapScript, runScript]
        .filter((s) => s.trim().length > 0)
        .join("\n\n");

      record.stage = "starting-worker";
      let swapRes = await this.provider.runRemoteScript(sessionName, combinedSwapScript, {
        background: true,
        signal,
        env,
      });
      if (
        swapRes.exitCode === 255 &&
        !signal.aborted &&
        /banner exchange|already-active ssh|connection closed|timed out/i.test(
          `${swapRes.stdout}\n${swapRes.stderr}`,
        )
      ) {
        await new Promise((resolve) => setTimeout(resolve, 3000));
        swapRes = await this.provider.runRemoteScript(sessionName, combinedSwapScript, {
          background: true,
          signal,
          env,
        });
      }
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

      await new Promise((resolve) => setTimeout(resolve, 1500));

      record.stage = "opening-tunnel";
      const tunnel = await this.provider.openTunnel(sessionName, remotePort, undefined, {
        onDead: (reason) => {
          this.handleTunnelDead(sessionName, reason);
        },
      });
      managed.tunnel = tunnel;
      record.localPort = tunnel.localPort;
      record.endpoint = tunnel.url;

      record.stage = "waiting-health";
      const normalizedHealthPath = healthPath.startsWith("/") ? healthPath : `/${healthPath}`;
      const baseUrl = managed.tunnel.url.replace(/\/$/, "");
      const healthUrl = `${baseUrl}${normalizedHealthPath}`;
      await this.waitForHealth(healthUrl, sessionName, signal);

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
      this.logger.info(
        { sessionName, recipeId: recipe.spec.id, activeModel, gpu: record.gpu },
        "Hot-swapped model on existing warm Colab VM without re-provisioning",
      );
      return this.snapshotSession(managed);
    } catch (err) {
      record.status = "error";
      record.error = this.formatError(err);
      await this.stopSession(sessionName).catch(() => undefined);
      throw err;
    }
  }

  private async waitForHealth(
    healthUrl: string,
    sessionName?: string,
    signal?: AbortSignal,
  ): Promise<void> {
    const deadline = Date.now() + this.healthTimeoutMs;
    let lastError = "service did not respond";
    let nextLivenessCheckMs = Date.now() + 10_000;

    while (Date.now() < deadline) {
      if (signal?.aborted) {
        throw new ProviderError("Service startup cancelled", {
          code: "CANCELLED",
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

      if (sessionName && Date.now() >= nextLivenessCheckMs) {
        nextLivenessCheckMs = Date.now() + 10_000;
        try {
          const check = await this.provider.runRemoteScript(
            sessionName,
            [
              'if [ -f /tmp/colab_forge_worker.pid ] && ! kill -0 "$(cat /tmp/colab_forge_worker.pid)" 2>/dev/null; then',
              '  echo "COLAB_FORGE_WORKER_DEAD"',
              "  tail -n 40 /tmp/colab_forge_worker.log 2>/dev/null || true",
              "fi",
            ].join("\n"),
            { timeoutMs: 10_000, signal },
          );
          if (check.stdout.includes("COLAB_FORGE_WORKER_DEAD")) {
            const logTail = this.redactText(
              check.stdout.replace("COLAB_FORGE_WORKER_DEAD", "").trim(),
            );
            throw new ProviderError(
              `Remote worker exited before becoming healthy${logTail ? `:\n${logTail}` : ""}`,
              { code: "UNKNOWN", retryable: false },
            );
          }
        } catch (checkErr) {
          if (
            checkErr instanceof ProviderError &&
            (checkErr.code === "CANCELLED" || checkErr.message.includes("Remote worker exited"))
          ) {
            throw checkErr;
          }
        }
      }

      await sleepWithSignal(this.healthPollIntervalMs, signal);
    }

    let remoteTail = "";
    if (sessionName) {
      try {
        const logRes = await this.provider.runRemoteScript(
          sessionName,
          "tail -n 30 /tmp/colab_forge_worker.log 2>/dev/null || true",
          { timeoutMs: 10_000, signal },
        );
        if (logRes.stdout.trim()) {
          remoteTail = `\nRemote worker log:\n${this.redactText(logRes.stdout.trim())}`;
        }
      } catch {
        // Ignore diagnostics failure on timeout.
      }
    }

    throw new ProviderError(
      `Service health check timed out at ${healthUrl}: ${lastError}${remoteTail}`,
      {
        code: "TIMEOUT",
        retryable: true,
      },
    );
  }

  private async executeJob(
    job: JobRecord,
    recipe: RecipePlugin,
    validatedParams: Record<string, unknown>,
    gpuPreferences: GpuTier[],
    opts: SubmitJobOptions,
    abortController: AbortController,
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
        void this.stateStore.saveJob(job).catch(() => undefined);
      } else if (pendingMetricTimer === null) {
        pendingMetricTimer = setTimeout(() => {
          pendingMetricTimer = null;
          lastMetricPersistMs = Date.now();
          void this.stateStore.saveJob(job).catch(() => undefined);
        }, METRIC_PERSIST_INTERVAL_MS - elapsed);
        pendingMetricTimer.unref();
      }
    };

    const extraSecrets = new Set<string>(
      Object.values(await this.secretsStore.getAll().catch(() => ({}) as Record<string, string>)),
    );

    const appendLog = (stream: JobLogStream, line: string) => {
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
      await this.stateStore.saveJob(job);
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
      await transition("provisioning", {
        sessionName,
        startedAt: new Date().toISOString(),
      });

      provisionAttempted = true;
      provisionResult = await this.provider.provision(sessionName, gpuPreferences, {
        waitOnBusy: opts.waitOnBusy,
        signal,
      });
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
      this.costGuard.invalidateUsageCache();

      const env = await this.buildRecipeEnv(validatedParams);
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
          job.metrics.push(point);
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
        } finally {
          this.sessions.delete(sessionName);
          this.costGuard.invalidateUsageCache();
        }
      }
    }

    return structuredClone(job);
  }

  private async buildRecipeEnv(
    validatedParams: Record<string, unknown>,
  ): Promise<Record<string, string>> {
    const vaultSecrets = await this.secretsStore
      .getAll()
      .catch(() => ({}) as Record<string, string>);
    const env: Record<string, string> = { ...vaultSecrets };

    const paramEnv = validatedParams.env;
    if (paramEnv && typeof paramEnv === "object" && !Array.isArray(paramEnv)) {
      for (const [key, value] of Object.entries(paramEnv as Record<string, unknown>)) {
        if (typeof value === "string") {
          env[key] = value;
        }
      }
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

  private hasModelMismatch(session: SessionRecord, params?: Record<string, unknown>): boolean {
    if (!params) return false;
    const requestedModel =
      typeof params.model === "string" && params.model.trim().length > 0
        ? params.model.trim()
        : undefined;
    if (!requestedModel || !session.activeModel) {
      return false;
    }
    return requestedModel !== session.activeModel;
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
