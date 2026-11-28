import { randomBytes } from "node:crypto";
import { chmod, lstat, mkdir, readFile, rename, unlink, writeFile } from "node:fs/promises";
import { homedir } from "node:os";
import path from "node:path";
import {
  type CostPolicy,
  CostPolicySchema,
  DEFAULT_COST_POLICY,
  type JobMetricPoint,
  type JobRecord,
  JobRecordSchema,
  type JobState,
  type SessionRecord,
  SessionRecordSchema,
} from "./types.js";

export interface StateStoreOptions {
  stateDir?: string;
  debounceMs?: number;
  maxTerminalJobs?: number;
}

export interface SaveJobOptions {
  /** When false, debounces disk writes for rapid log/metric updates. Default: true. */
  immediate?: boolean;
}

export const MAX_PERSISTED_LOG_LINES = 2000;
export const MAX_PERSISTED_METRICS = 2000;
export const MAX_PERSISTED_TERMINAL_JOBS = 200;
const DEFAULT_DEBOUNCE_MS = 500;
const TERMINAL_JOB_STATES = new Set<JobState>(["completed", "failed", "cancelled"]);

/**
 * Compacts a metrics array to at most `maxPoints` entries while preserving
 * both the first and latest points and maintaining uniform coverage of the run.
 */
export function compactMetricPoints(
  points: readonly JobMetricPoint[],
  maxPoints = MAX_PERSISTED_METRICS,
): JobMetricPoint[] {
  if (points.length <= maxPoints) {
    return [...points];
  }
  if (maxPoints <= 0) {
    return [];
  }
  if (maxPoints === 1) {
    return [points[points.length - 1]!];
  }
  if (maxPoints === 2) {
    return [points[0]!, points[points.length - 1]!];
  }

  const first = points[0]!;
  const last = points[points.length - 1]!;
  const interior = points.slice(1, -1);
  const keepInterior = maxPoints - 2;
  const result: JobMetricPoint[] = [first];
  const step = interior.length / keepInterior;
  for (let i = 0; i < keepInterior; i += 1) {
    const idx = Math.min(interior.length - 1, Math.floor(i * step));
    result.push(interior[idx]!);
  }
  result.push(last);
  return result;
}

export function defaultStateDir(): string {
  return path.join(homedir(), ".config", "colab-forge", "state");
}

export class StateStore {
  private readonly stateDir: string;
  private readonly jobsPath: string;
  private readonly policyPath: string;
  private readonly sessionsPath: string;
  private readonly debounceMs: number;
  private readonly maxTerminalJobs: number;
  private readonly jobs = new Map<string, JobRecord>();
  private readonly persistedSessions = new Map<string, SessionRecord>();
  private policy: CostPolicy = { ...DEFAULT_COST_POLICY };
  private writeQueue: Promise<void> = Promise.resolve();
  private pendingFlushTimer: NodeJS.Timeout | null = null;
  private jobsDirty = false;

  constructor(opts: StateStoreOptions = {}) {
    this.stateDir = opts.stateDir ?? defaultStateDir();
    this.jobsPath = path.join(this.stateDir, "jobs.json");
    this.policyPath = path.join(this.stateDir, "policy.json");
    this.sessionsPath = path.join(this.stateDir, "sessions.json");
    this.debounceMs = opts.debounceMs ?? DEFAULT_DEBOUNCE_MS;
    this.maxTerminalJobs = opts.maxTerminalJobs ?? MAX_PERSISTED_TERMINAL_JOBS;
  }

  getStateDir(): string {
    return this.stateDir;
  }

  async init(): Promise<void> {
    await mkdir(this.stateDir, { recursive: true, mode: 0o700 });
    await chmod(this.stateDir, 0o700).catch(() => undefined);
    await this.loadJobsFromDisk();
    await this.loadPolicyFromDisk();
    await this.loadSessionsFromDisk();
  }

  async saveJob(job: JobRecord, opts?: SaveJobOptions): Promise<void> {
    const clone = structuredClone(job);
    if (clone.logs && clone.logs.length > MAX_PERSISTED_LOG_LINES) {
      clone.logs = clone.logs.slice(-MAX_PERSISTED_LOG_LINES);
    }
    if (clone.metrics.length > MAX_PERSISTED_METRICS) {
      clone.metrics = compactMetricPoints(clone.metrics, MAX_PERSISTED_METRICS);
    }
    this.jobs.set(clone.jobId, clone);
    this.evictOldTerminalJobs();
    this.jobsDirty = true;

    const immediate = opts?.immediate ?? true;
    if (!immediate && this.debounceMs > 0) {
      if (this.pendingFlushTimer === null) {
        this.pendingFlushTimer = setTimeout(() => {
          this.pendingFlushTimer = null;
          if (!this.jobsDirty) return;
          this.jobsDirty = false;
          void this.enqueueWrite(() =>
            this.writeAtomicJson(this.jobsPath, this.sortedJobs()),
          ).catch(() => undefined);
        }, this.debounceMs);
        this.pendingFlushTimer.unref();
      }
      return;
    }

    this.clearPendingFlushTimer();
    this.jobsDirty = false;
    await this.enqueueWrite(() => this.writeAtomicJson(this.jobsPath, this.sortedJobs()));
  }

  async flush(): Promise<void> {
    this.clearPendingFlushTimer();
    if (this.jobsDirty) {
      this.jobsDirty = false;
      await this.enqueueWrite(() => this.writeAtomicJson(this.jobsPath, this.sortedJobs()));
      return;
    }
    await this.writeQueue;
  }

  getJob(jobId: string): JobRecord | undefined {
    const found = this.jobs.get(jobId);
    return found ? structuredClone(found) : undefined;
  }

  listJobs(limit?: number): JobRecord[] {
    const sorted = this.sortedJobs();
    const sliced = limit !== undefined && limit >= 0 ? sorted.slice(0, limit) : sorted;
    return sliced.map((job) => structuredClone(job));
  }

  /**
   * Returns lightweight JobRecord summaries omitting bulky `logs` and full
   * `metrics` arrays while keeping `latestMetrics`, `progress`, and counts.
   */
  listJobSummaries(limit?: number): JobRecord[] {
    const sorted = this.sortedJobs();
    const sliced = limit !== undefined && limit >= 0 ? sorted.slice(0, limit) : sorted;
    return sliced.map((job) => ({
      jobId: job.jobId,
      recipeId: job.recipeId,
      ...(job.sessionName !== undefined ? { sessionName: job.sessionName } : {}),
      ...(job.gpu !== undefined ? { gpu: job.gpu } : {}),
      state: job.state,
      params: structuredClone(job.params),
      metrics: [],
      ...(job.latestMetrics ? { latestMetrics: { ...job.latestMetrics } } : {}),
      ...(job.progress !== undefined ? { progress: job.progress } : {}),
      artifactsDir: job.artifactsDir,
      createdAt: job.createdAt,
      updatedAt: job.updatedAt,
      ...(job.startedAt !== undefined ? { startedAt: job.startedAt } : {}),
      ...(job.finishedAt !== undefined ? { finishedAt: job.finishedAt } : {}),
      ...(job.estimatedCuSpent !== undefined ? { estimatedCuSpent: job.estimatedCuSpent } : {}),
      ...(job.error !== undefined ? { error: job.error } : {}),
      logs: [],
      logCount: job.logs?.length ?? 0,
      metricsCount: job.metrics.length,
    }));
  }

  /**
   * O(N) zero-clone count of active (non-terminal) jobs.
   */
  countActiveJobs(): number {
    let count = 0;
    for (const job of this.jobs.values()) {
      if (!TERMINAL_JOB_STATES.has(job.state)) {
        count += 1;
      }
    }
    return count;
  }

  getPolicy(): CostPolicy {
    return { ...this.policy };
  }

  async savePolicy(policy: CostPolicy): Promise<void> {
    this.policy = CostPolicySchema.parse(policy);
    await this.enqueueWrite(() => this.writeAtomicJson(this.policyPath, this.policy));
  }

  listPersistedSessions(): SessionRecord[] {
    return [...this.persistedSessions.values()].map((s) => structuredClone(s));
  }

  async saveSession(session: SessionRecord): Promise<void> {
    const validated = SessionRecordSchema.parse(session);
    this.persistedSessions.set(validated.name, structuredClone(validated));
    await this.enqueueWrite(() =>
      this.writeAtomicJson(this.sessionsPath, [...this.persistedSessions.values()]),
    );
  }

  async deleteSession(sessionName: string): Promise<void> {
    if (!this.persistedSessions.delete(sessionName)) {
      return;
    }
    await this.enqueueWrite(() =>
      this.writeAtomicJson(this.sessionsPath, [...this.persistedSessions.values()]),
    );
  }

  async replacePersistedSessions(sessions: readonly SessionRecord[]): Promise<void> {
    this.persistedSessions.clear();
    for (const session of sessions) {
      const validated = SessionRecordSchema.parse(session);
      this.persistedSessions.set(validated.name, structuredClone(validated));
    }
    await this.enqueueWrite(() =>
      this.writeAtomicJson(this.sessionsPath, [...this.persistedSessions.values()]),
    );
  }

  private clearPendingFlushTimer(): void {
    if (this.pendingFlushTimer !== null) {
      clearTimeout(this.pendingFlushTimer);
      this.pendingFlushTimer = null;
    }
  }

  private evictOldTerminalJobs(): void {
    if (this.maxTerminalJobs < 0) return;
    const terminal: JobRecord[] = [];
    for (const job of this.jobs.values()) {
      if (TERMINAL_JOB_STATES.has(job.state)) {
        terminal.push(job);
      }
    }
    if (terminal.length <= this.maxTerminalJobs) {
      return;
    }
    terminal.sort((a, b) => {
      const aTime = a.finishedAt ?? a.updatedAt ?? a.createdAt;
      const bTime = b.finishedAt ?? b.updatedAt ?? b.createdAt;
      if (aTime === bTime) {
        return a.jobId.localeCompare(b.jobId);
      }
      return aTime.localeCompare(bTime);
    });
    const toRemove = terminal.length - this.maxTerminalJobs;
    for (let i = 0; i < toRemove; i += 1) {
      this.jobs.delete(terminal[i]!.jobId);
    }
  }

  private sortedJobs(): JobRecord[] {
    return [...this.jobs.values()].sort((a, b) => {
      if (a.createdAt === b.createdAt) {
        return b.jobId.localeCompare(a.jobId);
      }
      return b.createdAt.localeCompare(a.createdAt);
    });
  }

  private enqueueWrite(op: () => Promise<void>): Promise<void> {
    const next = this.writeQueue.then(op, op);
    this.writeQueue = next.catch(() => undefined);
    return next;
  }

  private async writeAtomicJson(targetPath: string, data: unknown): Promise<void> {
    await mkdir(this.stateDir, { recursive: true, mode: 0o700 });
    await chmod(this.stateDir, 0o700).catch(() => undefined);

    try {
      const st = await lstat(targetPath);
      if (st.isSymbolicLink()) {
        throw new Error(`Refusing to overwrite symlink state file: ${targetPath}`);
      }
    } catch (err) {
      if ((err as NodeJS.ErrnoException | undefined)?.code !== "ENOENT") {
        throw err;
      }
    }

    const tmpPath = `${targetPath}.${process.pid}.${randomBytes(8).toString("hex")}.tmp`;
    const serialized = `${JSON.stringify(data)}\n`;
    try {
      await writeFile(tmpPath, serialized, {
        encoding: "utf8",
        mode: 0o600,
        flag: "wx",
      });
      await chmod(tmpPath, 0o600).catch(() => undefined);
      await rename(tmpPath, targetPath);
      await chmod(targetPath, 0o600).catch(() => undefined);
    } catch (err) {
      await unlink(tmpPath).catch(() => undefined);
      throw err;
    }
  }

  private async backupCorruptFile(filePath: string): Promise<void> {
    const backupPath = `${filePath}.corrupt.${Date.now()}`;
    await rename(filePath, backupPath).catch(() => undefined);
  }

  private async loadJobsFromDisk(): Promise<void> {
    let raw: string;
    try {
      const st = await lstat(this.jobsPath);
      if (st.isSymbolicLink() || !st.isFile()) {
        return;
      }
      raw = await readFile(this.jobsPath, "utf8");
    } catch (err) {
      const code = (err as NodeJS.ErrnoException | undefined)?.code;
      if (code === "ENOENT") return;
      return;
    }

    let parsed: unknown;
    try {
      parsed = JSON.parse(raw);
    } catch {
      await this.backupCorruptFile(this.jobsPath);
      return;
    }

    if (!Array.isArray(parsed)) {
      await this.backupCorruptFile(this.jobsPath);
      return;
    }

    this.jobs.clear();
    for (const item of parsed) {
      const res = JobRecordSchema.safeParse(item);
      if (res.success) {
        this.jobs.set(res.data.jobId, res.data);
      }
    }
    this.evictOldTerminalJobs();
  }

  private async loadPolicyFromDisk(): Promise<void> {
    let raw: string;
    try {
      const st = await lstat(this.policyPath);
      if (st.isSymbolicLink() || !st.isFile()) {
        return;
      }
      raw = await readFile(this.policyPath, "utf8");
    } catch (err) {
      const code = (err as NodeJS.ErrnoException | undefined)?.code;
      if (code === "ENOENT") return;
      return;
    }

    let parsed: unknown;
    try {
      parsed = JSON.parse(raw);
    } catch {
      await this.backupCorruptFile(this.policyPath);
      return;
    }

    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      const res = CostPolicySchema.safeParse({
        ...DEFAULT_COST_POLICY,
        ...(parsed as Record<string, unknown>),
      });
      if (res.success) {
        this.policy = res.data;
        return;
      }
    }

    await this.backupCorruptFile(this.policyPath);
  }

  private async loadSessionsFromDisk(): Promise<void> {
    let raw: string;
    try {
      const st = await lstat(this.sessionsPath);
      if (st.isSymbolicLink() || !st.isFile()) {
        return;
      }
      raw = await readFile(this.sessionsPath, "utf8");
    } catch (err) {
      const code = (err as NodeJS.ErrnoException | undefined)?.code;
      if (code === "ENOENT") return;
      return;
    }

    let parsed: unknown;
    try {
      parsed = JSON.parse(raw);
    } catch {
      await this.backupCorruptFile(this.sessionsPath);
      return;
    }

    if (!Array.isArray(parsed)) {
      await this.backupCorruptFile(this.sessionsPath);
      return;
    }

    this.persistedSessions.clear();
    for (const item of parsed) {
      const res = SessionRecordSchema.safeParse(item);
      if (res.success) {
        this.persistedSessions.set(res.data.name, res.data);
      }
    }
  }
}
