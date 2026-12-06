import { z } from "zod";

// ---------------------------------------------------------------------------
// Hardware & Runtime Constants (Phase 0 Verified Benchmarks)
// ---------------------------------------------------------------------------

export const GPU_TIERS = ["CPU", "T4", "L4", "A100", "G4", "H100"] as const;
export const GpuTierSchema = z.enum(GPU_TIERS);
export type GpuTier = z.infer<typeof GpuTierSchema>;

export interface GpuSpec {
  tier: GpuTier;
  label: string;
  vramGb: number;
  ramGb: number;
  estCuPerHr: number;
  supportsHighMem: boolean;
}

export const GPU_SPECS: Readonly<Record<GpuTier, GpuSpec>> = {
  CPU: {
    tier: "CPU",
    label: "Standard CPU",
    vramGb: 0,
    ramGb: 12,
    estCuPerHr: 0.08,
    supportsHighMem: true,
  },
  T4: {
    tier: "T4",
    label: "NVIDIA Tesla T4",
    vramGb: 15.4,
    ramGb: 12,
    estCuPerHr: 1.24,
    supportsHighMem: true,
  },
  L4: {
    tier: "L4",
    label: "NVIDIA L4",
    vramGb: 23.0,
    ramGb: 52,
    estCuPerHr: 2.33,
    supportsHighMem: false,
  },
  A100: {
    tier: "A100",
    label: "NVIDIA A100-SXM4",
    vramGb: 40.9,
    ramGb: 83,
    estCuPerHr: 8.16,
    supportsHighMem: true,
  },
  G4: {
    tier: "G4",
    label: "NVIDIA RTX PRO 6000 Blackwell (G4)",
    vramGb: 96,
    ramGb: 176,
    estCuPerHr: 10.05,
    supportsHighMem: false,
  },
  H100: {
    tier: "H100",
    label: "NVIDIA H100",
    vramGb: 80,
    ramGb: 176,
    estCuPerHr: 18.05,
    supportsHighMem: false,
  },
};

/** Colab backend rejects `--high-mem` (`shape=hm`) with HTTP 400 on these single-shape GPU tiers. */
export const HIGH_MEM_UNSUPPORTED_GPUS: readonly GpuTier[] = ["G4", "L4", "H100"] as const;

/** Default remote loopback port for Colab worker processes (never 8080). */
export const DEFAULT_REMOTE_PORT = 8090;
/** Reserved by Google Colab's internal proxy; remote workers must never bind here. */
export const RESERVED_COLAB_PORT = 8080;

export const DEFAULT_DAEMON_HOST = "127.0.0.1";
export const DEFAULT_DAEMON_PORT = 7860;

// ---------------------------------------------------------------------------
// Workloads & Capabilities
// ---------------------------------------------------------------------------

export const WORKLOAD_KINDS = ["service", "job"] as const;
export const WorkloadKindSchema = z.enum(WORKLOAD_KINDS);
export type WorkloadKind = z.infer<typeof WorkloadKindSchema>;

export const CAPABILITIES = [
  "training",
  "image",
  "tts",
  "stt",
  "llm",
  "music",
  "video",
  "vision",
  "embeddings",
  "custom",
] as const;
export const CapabilitySchema = z.enum(CAPABILITIES);
export type Capability = z.infer<typeof CapabilitySchema>;

// ---------------------------------------------------------------------------
// Account Usage & Auth Status
// ---------------------------------------------------------------------------

export const AccountUsageSchema = z.object({
  balanceCu: z.number(),
  burnRateCuHr: z.number(),
  activeAssignments: z.number().int().nonnegative(),
  checkedAt: z.string(),
});
export type AccountUsage = z.infer<typeof AccountUsageSchema>;

export const AuthStatusSchema = z.object({
  colabInstalled: z.boolean(),
  colabVersion: z.string().nullable(),
  authenticated: z.boolean(),
  email: z.string().nullable(),
  sshKeyReady: z.boolean(),
  sshKeyPath: z.string(),
  issues: z.array(z.string()),
});
export type AuthStatus = z.infer<typeof AuthStatusSchema>;

// ---------------------------------------------------------------------------
// Sessions
// ---------------------------------------------------------------------------

export const SESSION_STATUSES = [
  "provisioning",
  "bootstrapping",
  "ready",
  "stopping",
  "stopped",
  "error",
] as const;
export const SessionStatusSchema = z.enum(SESSION_STATUSES);
export type SessionStatus = z.infer<typeof SessionStatusSchema>;

export const SessionRecordSchema = z.object({
  name: z.string(),
  recipeId: z.string(),
  kind: WorkloadKindSchema,
  gpu: GpuTierSchema,
  status: SessionStatusSchema,
  localPort: z.number().int().nonnegative(),
  remotePort: z.number().int().nonnegative(),
  startedAt: z.string(),
  lastActivityAt: z.string(),
  idleTimeoutSec: z.number().nonnegative(),
  idleDeadlineAt: z.string().optional(),
  inFlightRequests: z.number().int().nonnegative().optional(),
  activeModel: z.string().optional(),
  configKey: z.string().optional(),
  estimatedCuSpent: z.number().nonnegative(),
  endpoint: z.string().nullable(),
  providerEndpoint: z.string().optional(),
  managedBy: z.enum(["daemon", "imported"]).optional(),
  urls: z.record(z.string(), z.string()),
  stage: z.string().optional(),
  error: z.string().optional(),
});
export type SessionRecord = z.infer<typeof SessionRecordSchema>;

export const OrphanSessionSchema = z.object({
  name: z.string(),
  gpu: GpuTierSchema.optional(),
  status: z.string(),
  endpoint: z.string().optional(),
  startedAt: z.string().optional(),
});
export type OrphanSession = z.infer<typeof OrphanSessionSchema>;

export const SecretMetadataSchema = z.object({
  name: z.string(),
  isSet: z.boolean(),
  preview: z.string().optional(),
  updatedAt: z.string().optional(),
  description: z.string().optional(),
});
export type SecretMetadata = z.infer<typeof SecretMetadataSchema>;

// ---------------------------------------------------------------------------
// Jobs, Metrics & Logs
// ---------------------------------------------------------------------------

export const JOB_STATES = [
  "queued",
  "provisioning",
  "uploading",
  "running",
  "downloading",
  "completed",
  "failed",
  "cancelled",
] as const;
export const JobStateSchema = z.enum(JOB_STATES);
export type JobState = z.infer<typeof JobStateSchema>;

export const JobMetricPointSchema = z.looseObject({
  step: z.number().int().nonnegative(),
  maxSteps: z.number().int().positive().optional(),
  epoch: z.number().nonnegative().optional(),
  loss: z.number().optional(),
  lr: z.number().optional(),
  gpuMemGb: z.number().nonnegative().optional(),
  timestamp: z.string(),
});
export type JobMetricPoint = z.infer<typeof JobMetricPointSchema>;

export const JobLogStreamSchema = z.enum(["stdout", "stderr", "system"]);
export type JobLogStream = z.infer<typeof JobLogStreamSchema>;

export const JobLogEntrySchema = z.object({
  timestamp: z.string(),
  stream: JobLogStreamSchema,
  line: z.string(),
});
export type JobLogEntry = z.infer<typeof JobLogEntrySchema>;

export const JobRecordSchema = z.object({
  jobId: z.string(),
  recipeId: z.string(),
  sessionName: z.string().optional(),
  gpu: GpuTierSchema.optional(),
  state: JobStateSchema,
  params: z.record(z.string(), z.unknown()),
  metrics: z.array(JobMetricPointSchema),
  latestMetrics: JobMetricPointSchema.optional(),
  progress: z.number().min(0).max(1).optional(),
  artifactsDir: z.string(),
  createdAt: z.string(),
  updatedAt: z.string(),
  startedAt: z.string().optional(),
  finishedAt: z.string().optional(),
  estimatedCuSpent: z.number().nonnegative().optional(),
  error: z.string().optional(),
  logs: z.array(JobLogEntrySchema).optional(),
  logCount: z.number().int().nonnegative().optional(),
  metricsCount: z.number().int().nonnegative().optional(),
});
export type JobRecord = z.infer<typeof JobRecordSchema>;

// ---------------------------------------------------------------------------
// Cost Policy
// ---------------------------------------------------------------------------

export const MAX_BALANCE_FLOOR_CU = 100_000;
export const MIN_SESSION_CU = 0.1;
export const MAX_SESSION_CU = 1_000;
export const MAX_SERVICE_IDLE_SEC = 86_400;

export const CostPolicySchema = z.object({
  balanceFloorCu: z.number().min(0).max(MAX_BALANCE_FLOOR_CU),
  maxSessionCu: z.number().min(MIN_SESSION_CU).max(MAX_SESSION_CU),
  defaultServiceIdleSec: z.number().int().min(0).max(MAX_SERVICE_IDLE_SEC),
  stopOnDaemonExit: z.boolean(),
});
export type CostPolicy = z.infer<typeof CostPolicySchema>;

export const DEFAULT_COST_POLICY: Readonly<CostPolicy> = {
  balanceFloorCu: 5,
  maxSessionCu: 25,
  defaultServiceIdleSec: 600,
  stopOnDaemonExit: true,
};

// ---------------------------------------------------------------------------
// Daemon & Tray Summaries
// ---------------------------------------------------------------------------

export const TrayStatusSchema = z.enum(["idle", "active", "error"]);
export type TrayStatus = z.infer<typeof TrayStatusSchema>;

export const TraySummarySchema = z.object({
  status: TrayStatusSchema,
  balanceCu: z.number(),
  burnRateCuHr: z.number(),
  activeSessionsCount: z.number().int().nonnegative(),
  activeJobsCount: z.number().int().nonnegative(),
  orphansCount: z.number().int().nonnegative().optional(),
  usageError: z.string().optional(),
  sessions: z.array(SessionRecordSchema),
  checkedAt: z.string(),
});
export type TraySummary = z.infer<typeof TraySummarySchema>;

export const DaemonStatusSchema = z.object({
  usage: AccountUsageSchema,
  usageError: z.string().optional(),
  sessions: z.array(SessionRecordSchema),
  orphans: z.array(OrphanSessionSchema).optional(),
  jobs: z.array(JobRecordSchema),
  policy: CostPolicySchema,
  version: z.string(),
  port: z.number().int().positive(),
  uptimeSec: z.number().nonnegative(),
});
export type DaemonStatus = z.infer<typeof DaemonStatusSchema>;
