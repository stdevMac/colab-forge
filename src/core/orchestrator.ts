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
import type { StateStore } from "./state-store.js";
import {
  type AccountUsage,
  type AuthStatus,
  DEFAULT_COST_POLICY,
  DEFAULT_DAEMON_PORT,
  DEFAULT_REMOTE_PORT,
  type DaemonStatus,
  type GpuTier,
  type JobLogEntry,
  type JobLogStream,
  type JobMetricPoint,
  type JobRecord,
  type JobState,
  type SessionRecord,
  type TraySummary,
} from "./types.js";

export interface OrchestratorOptions {
  provider: ComputeProvider;
  registry: RecipeRegistry;
  costGuard: CostGuard;
  stateStore: StateStore;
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

interface ManagedSession {
  record: SessionRecord;
  tunnel?: TunnelHandle;
}

const DEFAULT_WATCHDOG_INTERVAL_MS = 15_000;
const DEFAULT_HEALTH_POLL_INTERVAL_MS = 500;
const DEFAULT_HEALTH_TIMEOUT_MS = 300_000;
const MAX_IN_MEMORY_LOGS = 2000;
const TERMINAL_JOB_STATES = new Set<JobState>(["completed", "failed", "cancelled"]);

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => {
    const timer = setTimeout(resolve, ms);
    timer.unref();
  });
}

function errorMessage(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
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
  private readonly inFlightServices = new Map<string, Promise<SessionRecord>>();
  private readonly jobPromises = new Map<string, Promise<JobRecord>>();
  private readonly jobAborts = new Map<string, AbortController>();
  private readonly jobEvents = new EventEmitter();
  private watchdogTimer: NodeJS.Timeout | null = null;

  constructor(opts: OrchestratorOptions) {
    this.provider = opts.provider;
    this.registry = opts.registry;
    this.costGuard = opts.costGuard;
    this.stateStore = opts.stateStore;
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

  async ensureService(recipeId: string, opts: EnsureServiceOptions = {}): Promise<SessionRecord> {
    const recipe = this.registry.require(recipeId);
    if (recipe.spec.kind !== "service") {
      throw new Error(`Recipe "${recipeId}" is a ${recipe.spec.kind}, not a service.`);
    }

    const existing = this.findReadyService(recipeId);
    if (existing) {
      if (!this.costGuard.isSessionOverCap(existing.record)) {
        this.touchSession(existing.record.name);
        return this.snapshotSession(existing);
      }
      await this.stopSession(existing.record.name);
    }

    const existingInFlight = this.inFlightServices.get(recipeId);
    if (existingInFlight) {
      return existingInFlight.then((session) => {
        this.touchSession(session.name);
        return this.getSession(session.name) ?? session;
      });
    }

    const bootPromise = this.bootService(recipe, opts).finally(() => {
      if (this.inFlightServices.get(recipeId) === bootPromise) {
        this.inFlightServices.delete(recipeId);
      }
    });

    this.inFlightServices.set(recipeId, bootPromise);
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

    const job: JobRecord = {
      jobId,
      recipeId: recipe.spec.id,
      state: "queued",
      params: validatedParams,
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

  touchSession(sessionName: string): SessionRecord | undefined {
    const managed = this.sessions.get(sessionName);
    if (!managed) return undefined;
    managed.record.lastActivityAt = new Date().toISOString();
    return this.snapshotSession(managed);
  }

  extendSession(nameOrRecipeId: string, extraSeconds = 600): SessionRecord | undefined {
    const managed = this.findManagedSession(nameOrRecipeId);
    if (!managed) return undefined;
    const increment = Math.max(0, Math.trunc(extraSeconds));
    managed.record.idleTimeoutSec += increment;
    managed.record.lastActivityAt = new Date().toISOString();
    return this.snapshotSession(managed);
  }

  async stopSession(nameOrRecipeId: string): Promise<boolean> {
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

    try {
      await this.provider.stop(sessionName);
    } finally {
      this.sessions.delete(sessionName);
      this.costGuard.invalidateUsageCache();
    }

    return true;
  }

  async stopAllSessions(): Promise<string[]> {
    for (const controller of this.jobAborts.values()) {
      controller.abort(new Error("All sessions stopped"));
    }

    const names = [...this.sessions.keys()];
    const stopped: string[] = [];
    for (const name of names) {
      const didStop = await this.stopSession(name).catch((err) => {
        this.logger.warn({ sessionName: name, err: errorMessage(err) }, "failed to stop session");
        return false;
      });
      if (didStop) {
        stopped.push(name);
      }
    }
    return stopped;
  }

  async runIdleCheck(nowMs = Date.now()): Promise<string[]> {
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
      const isIdleExpired =
        record.kind === "service" &&
        record.status === "ready" &&
        record.idleTimeoutSec > 0 &&
        Number.isFinite(lastActivityMs) &&
        nowMs - lastActivityMs >= record.idleTimeoutSec * 1000;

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
    if (this.costGuard.getPolicy().stopOnDaemonExit) {
      await this.stopAllSessions();
      await Promise.allSettled([...this.jobPromises.values()]);
      return;
    }
    for (const managed of this.sessions.values()) {
      if (managed.tunnel) {
        await managed.tunnel.close().catch(() => undefined);
        managed.tunnel = undefined;
      }
    }
  }

  async getStatus(meta?: { port?: number; version?: string }): Promise<DaemonStatus> {
    const sessions = this.listSessions();
    const jobs = this.listJobs(50);
    let usage: AccountUsage;
    try {
      usage = await this.costGuard.getUsage(false);
    } catch {
      usage = {
        balanceCu: 0,
        burnRateCuHr: 0,
        activeAssignments: sessions.length,
        checkedAt: new Date().toISOString(),
      };
    }

    return {
      usage,
      sessions,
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

    try {
      const usage = await this.costGuard.getUsage(false);
      return {
        status: activeSessionsCount > 0 || activeJobsCount > 0 ? "active" : "idle",
        balanceCu: usage.balanceCu,
        burnRateCuHr: usage.burnRateCuHr,
        activeSessionsCount,
        activeJobsCount,
        sessions,
        checkedAt: usage.checkedAt,
      };
    } catch {
      return {
        status: "error",
        balanceCu: 0,
        burnRateCuHr: 0,
        activeSessionsCount,
        activeJobsCount,
        sessions,
        checkedAt: new Date().toISOString(),
      };
    }
  }

  private async bootService(
    recipe: RecipePlugin,
    opts: EnsureServiceOptions,
  ): Promise<SessionRecord> {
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

    const sessionName = `cf-${recipe.spec.id}-${ulid().slice(-8).toLowerCase()}`;
    const now = new Date().toISOString();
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
      estimatedCuSpent: 0,
      endpoint: null,
      urls: {},
      stage: "provisioning",
    };

    const managed: ManagedSession = { record };
    this.sessions.set(sessionName, managed);

    let provisioned = false;

    try {
      const prov = await this.provider.provision(sessionName, gpuPreferences, {
        waitOnBusy: opts.waitOnBusy,
      });
      provisioned = true;
      record.gpu = prov.gpu;
      record.startedAt = prov.provisionedAt;
      record.lastActivityAt = new Date().toISOString();
      record.status = "bootstrapping";
      record.stage = "bootstrapping";

      const ctx: RecipeBuildContext = {
        sessionName,
        gpu: prov.gpu,
        vramGb: prov.vramGb,
        remotePort,
        idleTimeoutSec,
        remoteWorkDir: `/content/colab-forge/${sessionName}`,
        remoteOutputDir: recipe.remoteOutputDir ?? "/content/output",
      };

      const bootstrapScript = recipe.buildBootstrapScript(validatedParams, ctx);
      if (bootstrapScript.trim().length > 0) {
        const bootRes = await this.provider.runRemoteScript(sessionName, bootstrapScript);
        if (bootRes.exitCode !== 0) {
          throw new Error(
            `Bootstrap failed for ${recipe.spec.id} (exit ${bootRes.exitCode}): ${bootRes.stderr || bootRes.stdout}`,
          );
        }
      }

      record.stage = "starting-worker";
      const runScript = recipe.buildRunScript(validatedParams, ctx);
      if (runScript.trim().length > 0) {
        const runRes = await this.provider.runRemoteScript(sessionName, runScript, {
          background: true,
        });
        if (runRes.exitCode !== 0) {
          throw new Error(
            `Worker startup failed for ${recipe.spec.id} (exit ${runRes.exitCode}): ${runRes.stderr || runRes.stdout}`,
          );
        }
      }

      record.stage = "opening-tunnel";
      const tunnel = await this.provider.openTunnel(sessionName, remotePort);
      managed.tunnel = tunnel;
      record.localPort = tunnel.localPort;
      record.endpoint = tunnel.url;
      record.stage = "waiting-health";

      const normalizedHealthPath = healthPath.startsWith("/") ? healthPath : `/${healthPath}`;
      const healthUrl = `${tunnel.url.replace(/\/$/, "")}${normalizedHealthPath}`;
      await this.waitForHealth(healthUrl, sessionName);

      record.status = "ready";
      record.stage = "ready";
      record.lastActivityAt = new Date().toISOString();
      record.urls = {
        base: tunnel.url,
        health: healthUrl,
      };
      this.costGuard.invalidateUsageCache();

      return this.snapshotSession(managed);
    } catch (err) {
      record.status = "error";
      record.error = errorMessage(err);
      if (managed.tunnel) {
        await managed.tunnel.close().catch(() => undefined);
        managed.tunnel = undefined;
      }
      if (provisioned) {
        await this.provider.stop(sessionName).catch(() => undefined);
      }
      this.sessions.delete(sessionName);
      this.costGuard.invalidateUsageCache();
      throw err;
    }
  }

  private async waitForHealth(healthUrl: string, sessionName?: string): Promise<void> {
    const deadline = Date.now() + this.healthTimeoutMs;
    let lastError = "service did not respond";
    let nextLivenessCheckMs = Date.now() + 10_000;

    while (Date.now() < deadline) {
      try {
        const res = await fetch(healthUrl, {
          method: "GET",
          signal: AbortSignal.timeout(Math.min(3000, Math.max(500, deadline - Date.now()))),
        });
        if (res.ok) {
          return;
        }
        lastError = `HTTP ${res.status}`;
      } catch (err) {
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
            { timeoutMs: 10_000 },
          );
          if (check.stdout.includes("COLAB_FORGE_WORKER_DEAD")) {
            const logTail = check.stdout.replace("COLAB_FORGE_WORKER_DEAD", "").trim();
            throw new ProviderError(
              `Remote worker exited before becoming healthy${logTail ? `:\n${logTail}` : ""}`,
              { code: "UNKNOWN", retryable: false },
            );
          }
        } catch (checkErr) {
          if (
            checkErr instanceof ProviderError &&
            checkErr.message.includes("Remote worker exited")
          ) {
            throw checkErr;
          }
        }
      }

      await sleep(this.healthPollIntervalMs);
    }

    let remoteTail = "";
    if (sessionName) {
      try {
        const logRes = await this.provider.runRemoteScript(
          sessionName,
          "tail -n 30 /tmp/colab_forge_worker.log 2>/dev/null || true",
          { timeoutMs: 10_000 },
        );
        if (logRes.stdout.trim()) {
          remoteTail = `\nRemote worker log:\n${logRes.stdout.trim()}`;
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
    let provisioned = false;
    let provisionResult: ProvisionResult | undefined;

    const appendLog = (stream: JobLogStream, line: string) => {
      const entry: JobLogEntry = {
        timestamp: new Date().toISOString(),
        stream,
        line,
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
      const now = new Date().toISOString();
      job.state = state;
      job.updatedAt = now;
      Object.assign(job, patch);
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
          onStdout: (line) => appendLog("stdout", line),
          onStderr: (line) => appendLog("stderr", line),
        });
        if (bootRes.exitCode !== 0) {
          throw new Error(
            `Bootstrap script exited with code ${bootRes.exitCode}: ${bootRes.stderr || bootRes.stdout}`,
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
          void this.stateStore.saveJob(job).catch(() => undefined);
        }
      };

      const runRes = await this.provider.runRemoteScript(sessionName, runScript, {
        signal,
        onStdout: handleStdoutLine,
        onStderr: (line) => appendLog("stderr", line),
      });

      if (signal.aborted) {
        throw new ProviderError("Job cancelled during execution", { code: "CANCELLED" });
      }
      if (runRes.exitCode !== 0) {
        throw new Error(
          `Training script exited with code ${runRes.exitCode}${runRes.stderr ? `: ${runRes.stderr.trim()}` : ""}`,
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
      const msg = errorMessage(err);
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
      if (provisioned && sessionName && !opts.keepAlive) {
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

  private emitJobEvent(jobId: string, type: JobEvent["type"], data: unknown): void {
    const event: JobEvent = {
      type,
      jobId,
      timestamp: new Date().toISOString(),
      data,
    };
    this.jobEvents.emit(jobId, event);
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
