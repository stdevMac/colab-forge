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

export class PolicyValidationError extends Error {
  readonly statusCode = 400;
  readonly code = "INVALID_COST_POLICY";

  constructor(message: string) {
    super(message);
    this.name = "PolicyValidationError";
  }
}

export interface CostGuardOptions {
  usageCacheTtlMs?: number;
}

export interface ProvisionReservation {
  usage: AccountUsage;
  reservedCu: number;
  release: () => void;
}

const DEFAULT_USAGE_CACHE_TTL_MS = 15_000;

export function isUnsafePolicyAllowed(): boolean {
  return process.env.COLAB_FORGE_ALLOW_UNSAFE_POLICY === "1";
}

export function assertSafeIdleTimeoutSec(
  idleTimeoutSec: number,
  fieldName = "idleTimeoutSec",
): void {
  if (!Number.isInteger(idleTimeoutSec) || idleTimeoutSec < 0 || idleTimeoutSec > 86_400) {
    throw new PolicyValidationError(`${fieldName} must be an integer between 1 and 86400 seconds.`);
  }
  if (idleTimeoutSec === 0 && !isUnsafePolicyAllowed()) {
    throw new PolicyValidationError(
      `Disabling idle auto-stop (${fieldName}=0) is blocked by CostGuard safety policy. Set COLAB_FORGE_ALLOW_UNSAFE_POLICY=1 to explicitly opt in.`,
    );
  }
}

function validateAndParsePolicy(candidate: unknown): CostPolicy {
  const parsed = CostPolicySchema.parse(candidate);
  assertSafeIdleTimeoutSec(parsed.defaultServiceIdleSec, "defaultServiceIdleSec");
  return parsed;
}

function estimateReservationCu(gpuPreferences: GpuTier[]): number {
  if (gpuPreferences.length === 0) {
    return 1;
  }
  const rates = gpuPreferences.map((tier) => GPU_SPECS[tier]?.estCuPerHr ?? 1);
  return Math.max(0.1, Math.min(...rates));
}

export class CostGuard {
  private readonly provider: ComputeProvider;
  private readonly usageCacheTtlMs: number;
  private policy: CostPolicy;
  private cachedUsage: AccountUsage | null = null;
  private cachedAtMs = 0;
  private inFlightUsage: Promise<AccountUsage> | null = null;
  private lastUsageError?: string;
  private preflightLock: Promise<void> = Promise.resolve();
  private reservedCu = 0;
  private readonly reservations = new Map<symbol, number>();

  constructor(
    provider: ComputeProvider,
    policy?: Partial<CostPolicy>,
    opts: CostGuardOptions = {},
  ) {
    this.provider = provider;
    this.usageCacheTtlMs = opts.usageCacheTtlMs ?? DEFAULT_USAGE_CACHE_TTL_MS;
    this.policy = validateAndParsePolicy({
      ...DEFAULT_COST_POLICY,
      ...policy,
    });
  }

  getPolicy(): CostPolicy {
    return { ...this.policy };
  }

  updatePolicy(patch: Partial<CostPolicy>): CostPolicy {
    this.policy = validateAndParsePolicy({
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

  getReservedCu(): number {
    return Number(this.reservedCu.toFixed(4));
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
    return this.withPreflightLock(() => this.checkBalanceUnlocked(gpuPreferences));
  }

  /**
   * Atomically checks available balance (accounting for concurrent in-flight
   * provisioning reservations) and reserves CU capacity until `release()` is called.
   */
  async reserveProvision(gpuPreferences: GpuTier[]): Promise<ProvisionReservation> {
    return this.withPreflightLock(async () => {
      const usage = await this.checkBalanceUnlocked(gpuPreferences);
      const reserveAmount = estimateReservationCu(gpuPreferences);
      const token = Symbol("provision-reservation");
      this.reservations.set(token, reserveAmount);
      this.reservedCu += reserveAmount;

      let released = false;
      const release = () => {
        if (released) return;
        released = true;
        const amount = this.reservations.get(token);
        if (amount !== undefined) {
          this.reservations.delete(token);
          this.reservedCu = Math.max(0, Number((this.reservedCu - amount).toFixed(6)));
        }
      };

      return { usage, reservedCu: reserveAmount, release };
    });
  }

  private async withPreflightLock<T>(fn: () => Promise<T>): Promise<T> {
    let releaseLock!: () => void;
    const prev = this.preflightLock;
    this.preflightLock = new Promise<void>((resolve) => {
      releaseLock = resolve;
    });
    await prev;

    try {
      return await fn();
    } finally {
      releaseLock();
    }
  }

  private async checkBalanceUnlocked(gpuPreferences: GpuTier[]): Promise<AccountUsage> {
    // Always fetch live balance before committing to a billable GPU allocation.
    const usage = await this.getUsage(true);
    const effectiveBalance = usage.balanceCu - this.reservedCu;
    if (effectiveBalance <= this.policy.balanceFloorCu) {
      const requested = gpuPreferences.length > 0 ? gpuPreferences.join(", ") : "GPU";
      const minRate =
        gpuPreferences.length > 0
          ? Math.min(...gpuPreferences.map((tier) => GPU_SPECS[tier].estCuPerHr))
          : 0;
      const reservedNote =
        this.reservedCu > 0
          ? ` (${this.reservedCu.toFixed(2)} CU reserved by in-flight provisions)`
          : "";
      throw new CostGuardError(
        `Refusing to provision (${requested}, from ${minRate.toFixed(2)} CU/hr): Compute Unit balance ${usage.balanceCu.toFixed(2)} CU${reservedNote} is at or below balance floor ${this.policy.balanceFloorCu.toFixed(2)} CU.`,
        {
          code: "BALANCE_FLOOR_EXCEEDED",
          balanceCu: effectiveBalance,
          balanceFloorCu: this.policy.balanceFloorCu,
        },
      );
    }
    return usage;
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
