import { randomBytes } from "node:crypto";
import { chmod, lstat, mkdir, readFile, rename, unlink, writeFile } from "node:fs/promises";
import { homedir } from "node:os";
import path from "node:path";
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
    await mkdir(this.stateDir, { recursive: true, mode: 0o700 });
    await chmod(this.stateDir, 0o700).catch(() => undefined);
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
    const serialized = `${JSON.stringify(data, null, 2)}\n`;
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
  }

  private async loadPolicyFromDisk(): Promise<void> {
    let raw: string;
    try {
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
}
