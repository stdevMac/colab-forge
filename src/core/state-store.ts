import { mkdir, readFile, rename, unlink, writeFile } from "node:fs/promises";
import { homedir } from "node:os";
import path from "node:path";
import { ulid } from "ulid";
import {
  type CostPolicy,
  CostPolicySchema,
  DEFAULT_COST_POLICY,
  type JobRecord,
  JobRecordSchema,
} from "./types.js";

export interface StateStoreOptions {
  stateDir?: string;
}

const MAX_PERSISTED_LOG_LINES = 2000;

export function defaultStateDir(): string {
  return path.join(homedir(), ".config", "colab-forge", "state");
}

export class StateStore {
  private readonly stateDir: string;
  private readonly jobsPath: string;
  private readonly policyPath: string;
  private readonly jobs = new Map<string, JobRecord>();
  private policy: CostPolicy = { ...DEFAULT_COST_POLICY };
  private writeQueue: Promise<void> = Promise.resolve();

  constructor(opts: StateStoreOptions = {}) {
    this.stateDir = opts.stateDir ?? defaultStateDir();
    this.jobsPath = path.join(this.stateDir, "jobs.json");
    this.policyPath = path.join(this.stateDir, "policy.json");
  }

  getStateDir(): string {
    return this.stateDir;
  }

  async init(): Promise<void> {
    await mkdir(this.stateDir, { recursive: true });
    await this.loadJobsFromDisk();
    await this.loadPolicyFromDisk();
  }

  async saveJob(job: JobRecord): Promise<void> {
    const clone = structuredClone(job);
    if (clone.logs && clone.logs.length > MAX_PERSISTED_LOG_LINES) {
      clone.logs = clone.logs.slice(-MAX_PERSISTED_LOG_LINES);
    }
    this.jobs.set(clone.jobId, clone);
    await this.enqueueWrite(() => this.writeAtomicJson(this.jobsPath, this.sortedJobs()));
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

  getPolicy(): CostPolicy {
    return { ...this.policy };
  }

  async savePolicy(policy: CostPolicy): Promise<void> {
    this.policy = CostPolicySchema.parse(policy);
    await this.enqueueWrite(() => this.writeAtomicJson(this.policyPath, this.policy));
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
    await mkdir(this.stateDir, { recursive: true });
    const tmpPath = `${targetPath}.${process.pid}.${ulid()}.tmp`;
    const serialized = `${JSON.stringify(data, null, 2)}\n`;
    try {
      await writeFile(tmpPath, serialized, "utf8");
      await rename(tmpPath, targetPath);
    } catch (err) {
      await unlink(tmpPath).catch(() => undefined);
      throw err;
    }
  }

  private async loadJobsFromDisk(): Promise<void> {
    try {
      const raw = await readFile(this.jobsPath, "utf8");
      const parsed: unknown = JSON.parse(raw);
      if (!Array.isArray(parsed)) return;
      this.jobs.clear();
      for (const item of parsed) {
        const res = JobRecordSchema.safeParse(item);
        if (res.success) {
          this.jobs.set(res.data.jobId, res.data);
        }
      }
    } catch (err) {
      const code = (err as NodeJS.ErrnoException | undefined)?.code;
      if (code === "ENOENT") return;
      // Ignore corrupted state file rather than blocking daemon boot.
    }
  }

  private async loadPolicyFromDisk(): Promise<void> {
    try {
      const raw = await readFile(this.policyPath, "utf8");
      const parsed: unknown = JSON.parse(raw);
      if (parsed && typeof parsed === "object") {
        const res = CostPolicySchema.safeParse({
          ...DEFAULT_COST_POLICY,
          ...(parsed as Record<string, unknown>),
        });
        if (res.success) {
          this.policy = res.data;
        }
      }
    } catch (err) {
      const code = (err as NodeJS.ErrnoException | undefined)?.code;
      if (code === "ENOENT") return;
    }
  }
}
