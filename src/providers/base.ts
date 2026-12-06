import type { AccountUsage, AuthStatus, GpuTier } from "../core/types.js";

export type ProviderErrorCode =
  | "CLI_NOT_INSTALLED"
  | "NOT_AUTHENTICATED"
  | "GPU_UNAVAILABLE"
  | "RATE_LIMITED"
  | "QUOTA_EXCEEDED"
  | "BAD_REQUEST"
  | "SESSION_NOT_FOUND"
  | "SSH_FAILED"
  | "TUNNEL_FAILED"
  | "SCRIPT_FAILED"
  | "TRANSFER_FAILED"
  | "TIMEOUT"
  | "CANCELLED"
  | "UNKNOWN";

export class ProviderError extends Error {
  readonly code: ProviderErrorCode;
  readonly httpStatus?: number;
  readonly retryable: boolean;
  override readonly cause?: unknown;

  constructor(
    message: string,
    options: {
      code: ProviderErrorCode;
      httpStatus?: number;
      retryable?: boolean;
      cause?: unknown;
    },
  ) {
    super(message);
    this.name = "ProviderError";
    this.code = options.code;
    this.httpStatus = options.httpStatus;
    this.retryable = options.retryable ?? false;
    this.cause = options.cause;
  }
}

export interface ProvisionProgressEvent {
  type: "attempting" | "busy" | "rejected" | "waiting";
  gpu: GpuTier;
  round: number;
  httpStatus?: number;
  delayMs?: number;
  maxRounds?: number;
  reason?: string;
}

export interface ProvisionOptions {
  highMem?: boolean;
  waitOnBusy?: boolean;
  maxWaitMs?: number;
  maxRounds?: number;
  signal?: AbortSignal;
  onAttempt?: (attempt: { gpu: GpuTier; attempt: number; reason?: string }) => void;
  onProgress?: (event: ProvisionProgressEvent) => void;
}

export interface TransferOptions {
  signal?: AbortSignal;
  timeoutMs?: number;
}

export interface ProvisionResult {
  sessionName: string;
  gpu: GpuTier;
  vramGb: number;
  ramGb: number;
  estCuPerHr: number;
  provisionedAt: string;
}

export interface RunScriptOptions {
  env?: Record<string, string>;
  cwd?: string;
  timeoutMs?: number;
  signal?: AbortSignal;
  background?: boolean;
  onStdout?: (line: string) => void;
  onStderr?: (line: string) => void;
}

export interface RunScriptResult {
  exitCode: number;
  stdout: string;
  stderr: string;
  durationMs: number;
}

export interface TunnelOptions {
  onDead?: (reason: string) => void;
}

export interface TunnelHandle {
  readonly sessionName: string;
  readonly localHost: string;
  readonly localPort: number;
  readonly remotePort: number;
  readonly url: string;
  isOpen(): boolean;
  close(): Promise<void>;
}

export interface ProviderSessionInfo {
  name: string;
  gpu?: GpuTier;
  status: string;
  endpoint?: string;
  startedAt?: string;
  orphaned?: boolean;
}

export interface ComputeProvider {
  readonly name: string;
  checkAuth(): Promise<AuthStatus>;
  getUsage(): Promise<AccountUsage>;
  listSessions(): Promise<ProviderSessionInfo[]>;
  provision(
    sessionName: string,
    gpuPreferences: GpuTier[],
    opts?: ProvisionOptions,
  ): Promise<ProvisionResult>;
  stop(sessionName: string): Promise<void>;
  stopOrphan?(endpointOrName: string): Promise<void>;
  runRemoteScript(
    sessionName: string,
    script: string,
    opts?: RunScriptOptions,
  ): Promise<RunScriptResult>;
  uploadPath(
    sessionName: string,
    localPath: string,
    remotePath: string,
    opts?: TransferOptions,
  ): Promise<void>;
  downloadPath(
    sessionName: string,
    remotePath: string,
    localPath: string,
    opts?: TransferOptions,
  ): Promise<void>;
  openTunnel(
    sessionName: string,
    remotePort: number,
    localPort?: number,
    opts?: TunnelOptions,
  ): Promise<TunnelHandle>;
  /** Registers a pre-existing live remote session (e.g. restored across daemon restart). */
  adoptSession?(sessionName: string, gpu: GpuTier): void;
  dispose?(): Promise<void> | void;
}
