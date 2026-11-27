import type { ComputeProvider } from "../providers/base.js";
import {
  type AccountUsage,
  type CostPolicy,
  CostPolicySchema,
  DEFAULT_COST_POLICY,
  GPU_SPECS,
  type GpuTier,
  type SessionRecord,
} from "./types.js";

export type CostGuardErrorCode = "BALANCE_FLOOR_EXCEEDED" | "SESSION_CAP_EXCEEDED";

export interface CostGuardErrorOptions {
  code?: CostGuardErrorCode;
  balanceCu?: number;
  balanceFloorCu?: number;
  estimatedCu?: number;
  maxSessionCu?: number;
}

export class CostGuardError extends Error {
  readonly code: CostGuardErrorCode;
  readonly balanceCu?: number;
  readonly balanceFloorCu?: number;
  readonly estimatedCu?: number;
  readonly maxSessionCu?: number;

  constructor(message: string, opts: CostGuardErrorOptions = {}) {
    super(message);
    this.name = "CostGuardError";
    this.code = opts.code ?? "BALANCE_FLOOR_EXCEEDED";
    this.balanceCu = opts.balanceCu;
    this.balanceFloorCu = opts.balanceFloorCu;
    this.estimatedCu = opts.estimatedCu;
    this.maxSessionCu = opts.maxSessionCu;
  }
}

export interface CostGuardOptions {
  usageCacheTtlMs?: number;
}

const DEFAULT_USAGE_CACHE_TTL_MS = 15_000;

export class CostGuard {
  private readonly provider: ComputeProvider;
  private readonly usageCacheTtlMs: number;
  private policy: CostPolicy;
  private cachedUsage: AccountUsage | null = null;
  private cachedAtMs = 0;
  private inFlightUsage: Promise<AccountUsage> | null = null;
  private lastUsageError?: string;
  private preflightLock: Promise<void> = Promise.resolve();

  constructor(
    provider: ComputeProvider,
    policy?: Partial<CostPolicy>,
    opts: CostGuardOptions = {},
  ) {
    this.provider = provider;
    this.usageCacheTtlMs = opts.usageCacheTtlMs ?? DEFAULT_USAGE_CACHE_TTL_MS;
    this.policy = CostPolicySchema.parse({
      ...DEFAULT_COST_POLICY,
      ...policy,
    });
  }

  getPolicy(): CostPolicy {
    return { ...this.policy };
  }

  updatePolicy(patch: Partial<CostPolicy>): CostPolicy {
    this.policy = CostPolicySchema.parse({
      ...this.policy,
      ...patch,
    });
    return this.getPolicy();
  }

  invalidateUsageCache(): void {
    this.cachedUsage = null;
    this.cachedAtMs = 0;
  }

  getLastUsageError(): string | undefined {
    return this.lastUsageError;
  }

  async getUsage(forceRefresh = false): Promise<AccountUsage> {
    const now = Date.now();
    if (
      !forceRefresh &&
      this.cachedUsage !== null &&
      this.usageCacheTtlMs > 0 &&
      now - this.cachedAtMs < this.usageCacheTtlMs
    ) {
      return { ...this.cachedUsage };
    }

    if (!forceRefresh && this.inFlightUsage !== null) {
      return this.inFlightUsage.then((usage) => ({ ...usage }));
    }

    const request = this.provider
      .getUsage()
      .then((usage) => {
        this.cachedUsage = { ...usage };
        this.cachedAtMs = Date.now();
        this.lastUsageError = undefined;
        return { ...usage };
      })
      .catch((err) => {
        this.lastUsageError = err instanceof Error ? err.message : String(err);
        throw err;
      })
      .finally(() => {
        if (this.inFlightUsage === request) {
          this.inFlightUsage = null;
        }
      });

    this.inFlightUsage = request;
    return request;
  }

  async assertCanProvision(gpuPreferences: GpuTier[]): Promise<AccountUsage> {
    return this.preflightCheck(gpuPreferences);
  }

  async preflightCheck(gpuPreferences: GpuTier[]): Promise<AccountUsage> {
    let release!: () => void;
    const prev = this.preflightLock;
    this.preflightLock = new Promise<void>((resolve) => {
      release = resolve;
    });
    await prev;

    try {
      // Always fetch live balance before committing to a billable GPU allocation.
      const usage = await this.getUsage(true);
      if (usage.balanceCu <= this.policy.balanceFloorCu) {
        const requested = gpuPreferences.length > 0 ? gpuPreferences.join(", ") : "GPU";
        const minRate =
          gpuPreferences.length > 0
            ? Math.min(...gpuPreferences.map((tier) => GPU_SPECS[tier].estCuPerHr))
            : 0;
        throw new CostGuardError(
          `Refusing to provision (${requested}, from ${minRate.toFixed(2)} CU/hr): Compute Unit balance ${usage.balanceCu.toFixed(2)} CU is at or below balance floor ${this.policy.balanceFloorCu.toFixed(2)} CU.`,
          {
            code: "BALANCE_FLOOR_EXCEEDED",
            balanceCu: usage.balanceCu,
            balanceFloorCu: this.policy.balanceFloorCu,
          },
        );
      }
      return usage;
    } finally {
      release();
    }
  }

  estimateSessionCu(gpu: GpuTier, startedAtIso: string, nowMs = Date.now()): number {
    const startMs = Date.parse(startedAtIso);
    if (!Number.isFinite(startMs) || nowMs <= startMs) {
      return 0;
    }
    const elapsedHours = (nowMs - startMs) / 3_600_000;
    const rate = GPU_SPECS[gpu]?.estCuPerHr ?? 0;
    return Number((elapsedHours * rate).toFixed(4));
  }

  isSessionOverCap(session: SessionRecord, nowMs = Date.now()): boolean {
    const estimated = Math.max(
      session.estimatedCuSpent,
      this.estimateSessionCu(session.gpu, session.startedAt, nowMs),
    );
    return estimated >= this.policy.maxSessionCu;
  }
}
