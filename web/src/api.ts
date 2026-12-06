export type GpuTier = "CPU" | "T4" | "L4" | "A100" | "G4" | "H100";
export type SessionStatus =
  | "provisioning"
  | "bootstrapping"
  | "ready"
  | "stopping"
  | "stopped"
  | "error";
export type SessionStage =
  | "provisioning"
  | "bootstrapping"
  | "starting-worker"
  | "opening-tunnel"
  | "waiting-health"
  | "switching-model"
  | "tunneling"
  | "loading"
  | "healthcheck"
  | "ready"
  | "stopping";
export type JobState =
  | "queued"
  | "provisioning"
  | "bootstrapping"
  | "uploading"
  | "running"
  | "downloading"
  | "completed"
  | "failed"
  | "cancelled";

export interface AccountUsage {
  balanceCu: number;
  burnRateCuHr: number;
  activeAssignments: number;
  checkedAt: string;
}

export interface AuthStatus {
  colabInstalled: boolean;
  colabVersion?: string | null;
  authenticated: boolean;
  email?: string | null;
  sshKeyReady: boolean;
  sshKeyPath?: string;
  issues: string[];
}

export interface SessionRecord {
  name: string;
  recipeId: string;
  kind: "service" | "job";
  gpu: GpuTier;
  status: SessionStatus;
  localPort: number;
  remotePort: number;
  startedAt: string;
  lastActivityAt: string;
  idleTimeoutSec: number;
  idleDeadlineAt?: string;
  inFlightRequests?: number;
  activeModel?: string;
  estimatedCuSpent: number;
  endpoint: string | null;
  providerEndpoint?: string;
  managedBy?: "daemon" | "imported";
  urls: Record<string, string>;
  stage?: SessionStage | string;
  error?: string;
}

export interface OrphanSession {
  name: string;
  gpu?: GpuTier;
  status: string;
  endpoint?: string;
  startedAt?: string;
}

export interface SecretMetadata {
  name: string;
  isSet: boolean;
  preview?: string;
  updatedAt?: string;
  description?: string;
}

export interface JobMetricPoint {
  step: number;
  maxSteps?: number;
  epoch?: number;
  loss?: number;
  lr?: number;
  gpuMemGb?: number;
  timestamp: string;
}

export interface JobLogEntry {
  timestamp: string;
  stream: "stdout" | "stderr" | "system";
  line: string;
}

export interface JobRecord {
  jobId: string;
  recipeId: string;
  sessionName?: string;
  gpu?: GpuTier;
  state: JobState;
  params: Record<string, unknown>;
  metrics: JobMetricPoint[];
  latestMetrics?: JobMetricPoint;
  progress?: number;
  artifactsDir: string;
  createdAt: string;
  updatedAt: string;
  startedAt?: string;
  finishedAt?: string;
  estimatedCuSpent?: number;
  error?: string;
  logs?: JobLogEntry[];
}

export interface CostPolicy {
  balanceFloorCu: number;
  maxSessionCu: number;
  defaultServiceIdleSec: number;
  stopOnDaemonExit: boolean;
}

export interface DaemonStatus {
  usage?: AccountUsage;
  usageError?: string;
  sessions: SessionRecord[];
  orphans?: OrphanSession[];
  jobs?: JobRecord[];
  activeJobs?: number;
  totalJobs?: number;
  policy: CostPolicy;
  version: string;
  port: number;
  uptimeSec: number;
}

export interface DoctorResponse {
  auth: AuthStatus;
  usage?: AccountUsage;
  nodeVersion: string;
  platform: string;
}

export interface SerializedRecipeSpec {
  id: string;
  name: string;
  description: string;
  kind: "service" | "job";
  capability: string;
  gpuPreferences: GpuTier[];
  minVramGb: number;
  packages: string[];
  remotePort: number;
  defaultIdleTimeoutSec: number;
  estColdStartSec?: number;
  endpoints?: string[];
  estCuPerHrRange: { min: number; max: number };
  source?: string;
  paramsJsonSchema?: Record<string, unknown>;
}

export interface AuthGateStatus {
  authRequired: boolean;
  authenticated: boolean;
}

export interface SessionLogsResponse {
  sessionName: string;
  lines: string[];
  truncated: boolean;
}

export interface JobArtifactFile {
  path: string;
  sizeBytes: number;
  mtimeIso: string;
}

export interface JobArtifactsResponse {
  jobId: string;
  artifactsDir: string;
  isLoraAdapter: boolean;
  files: JobArtifactFile[];
}

export interface ActiveLoraAdapter {
  loraPath: string;
  loraName: string;
  baseModel?: string;
}

export interface JobSseEvent {
  type: "state" | "log" | "metric" | "done" | "error";
  jobId: string;
  timestamp: string;
  data: unknown;
}

export interface ImageGenerationResult {
  created: number;
  data: Array<{
    b64_json?: string;
    local_path?: string;
    url?: string;
  }>;
}

export interface MusicGenerationResult {
  local_path: string;
  url: string;
  filename: string;
  duration_sec: number;
  sample_rate: number;
  gpu: GpuTier;
  session: string;
}

export interface VideoGenerationResult {
  local_path: string;
  url: string;
  filename: string;
  frames: number;
  fps: number;
  width: number;
  height: number;
  gpu: GpuTier;
  session: string;
}

export interface VisionAnalysisResult {
  text: string;
  model: string;
  width: number;
  height: number;
  elapsed_sec: number;
  gpu: GpuTier;
  session: string;
}

export interface EmbeddingItem {
  object: "embedding";
  index: number;
  embedding: number[];
}

export interface EmbeddingsResult {
  object: "list";
  data: EmbeddingItem[];
  model: string;
  usage?: {
    prompt_tokens: number;
    total_tokens: number;
  };
}

export interface SpeechResult {
  blobUrl: string;
  localPath: string | null;
  url: string | null;
}

export interface ChatMessage {
  role: "system" | "user" | "assistant";
  content: string;
}

/** Validate that a URL is a safe local `/outputs/` path (or optional blob/data image URL). */
export function isSafeOutputUrl(
  url: string | null | undefined,
  opts: { allowBlob?: boolean; allowDataImage?: boolean } = {},
): boolean {
  if (!url || typeof url !== "string") return false;
  const trimmed = url.trim();
  if (!trimmed) return false;
  if (trimmed.startsWith("/outputs/")) {
    return !trimmed.includes("..") && !trimmed.startsWith("//");
  }
  if (opts.allowBlob && trimmed.startsWith("blob:")) {
    return true;
  }
  if (opts.allowDataImage && /^data:image\/(png|jpeg|jpg|webp|gif);base64,/i.test(trimmed)) {
    return true;
  }
  return false;
}

export interface PreflightDatasetResult {
  ok: boolean;
  isLocal: boolean;
  lineCount?: number;
  format?: string;
  error?: string;
  unsupported?: boolean;
}

export interface TranscriptionResult {
  text: string;
  language?: string;
  duration?: number;
  local_path?: string;
}

export interface ArchivedOutputItem {
  kind: "image" | "audio" | "music" | "video" | "transcript" | "other";
  filename: string;
  relativePath: string;
  url: string;
  localPath: string;
  sizeBytes: number;
  createdAt: string;
}

export interface ClientStatusItem {
  id: "claude-code" | "cursor" | "codex" | "claude-desktop";
  label: string;
  path: string;
  exists: boolean;
  connected: boolean;
  parseError?: string;
}

export interface ClientsResponse {
  mcpUrl: string;
  clients: ClientStatusItem[];
}

export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

type UnauthorizedListener = () => void;
const unauthorizedListeners = new Set<UnauthorizedListener>();

export function subscribeUnauthorized(listener: UnauthorizedListener): () => void {
  unauthorizedListeners.add(listener);
  return () => {
    unauthorizedListeners.delete(listener);
  };
}

function notifyUnauthorized(): void {
  for (const listener of unauthorizedListeners) {
    try {
      listener();
    } catch {
      // ignore listener errors
    }
  }
}

async function readError(
  res: Response,
  opts: { suppressAuthEvent?: boolean } = {},
): Promise<string> {
  if (res.status === 401 && !opts.suppressAuthEvent) {
    notifyUnauthorized();
  }
  const text = await res.text().catch(() => "");
  if (!text) return `HTTP ${res.status} ${res.statusText}`;
  try {
    const parsed = JSON.parse(text) as { error?: string | { message?: string }; message?: string };
    if (typeof parsed.error === "string") return parsed.error;
    if (
      parsed.error &&
      typeof parsed.error === "object" &&
      typeof parsed.error.message === "string"
    ) {
      return parsed.error.message;
    }
    if (typeof parsed.message === "string") return parsed.message;
  } catch {
    // plain text fallback
  }
  return text.slice(0, 300);
}

const KEEPALIVE_HEADER = { "X-Colab-Forge-Keepalive": "ndjson" } as const;

interface KeepaliveFrame<T> {
  type?: string;
  data?: T;
  error?: string | { message?: string };
  status?: number;
}

function base64ToBlob(base64: string, contentType: string): Blob {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return new Blob([bytes], { type: contentType });
}

function parseNdjsonFrame<T>(
  rawLine: string,
):
  | { kind: "ignore" }
  | { kind: "result"; data: T }
  | { kind: "error"; message: string; status?: number } {
  const line = rawLine.trim();
  if (!line) return { kind: "ignore" };
  let parsed: KeepaliveFrame<T>;
  try {
    parsed = JSON.parse(line) as KeepaliveFrame<T>;
  } catch {
    return { kind: "ignore" };
  }
  if (parsed.type === "keepalive") {
    return { kind: "ignore" };
  }
  if (parsed.type === "error") {
    const message =
      typeof parsed.error === "string"
        ? parsed.error
        : parsed.error &&
            typeof parsed.error === "object" &&
            typeof parsed.error.message === "string"
          ? parsed.error.message
          : "Request failed";
    return { kind: "error", message, status: parsed.status };
  }
  if (parsed.type === "result") {
    return { kind: "result", data: parsed.data as T };
  }
  return { kind: "ignore" };
}

export async function readKeepaliveOrJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    throw new ApiError(await readError(res), res.status);
  }
  const contentType = (res.headers.get("content-type") ?? "").toLowerCase();
  if (!contentType.includes("application/x-ndjson")) {
    return (await res.json()) as T;
  }

  let result: { hasValue: true; value: T } | { hasValue: false } = { hasValue: false };

  const handleLine = (line: string): boolean => {
    const frame = parseNdjsonFrame<T>(line);
    if (frame.kind === "error") {
      if (frame.status === 401) {
        notifyUnauthorized();
      }
      throw new ApiError(frame.message, frame.status ?? 500);
    }
    if (frame.kind === "result") {
      result = { hasValue: true, value: frame.data };
      return true;
    }
    return false;
  };

  if (res.body && typeof res.body.getReader === "function") {
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    try {
      let doneReading = false;
      while (!doneReading) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split(/\r?\n/);
        buffer = lines.pop() ?? "";
        for (const line of lines) {
          if (handleLine(line)) {
            doneReading = true;
            break;
          }
        }
      }
      if (!doneReading) {
        buffer += decoder.decode();
        if (buffer.trim()) {
          for (const line of buffer.split(/\r?\n/)) {
            if (handleLine(line)) break;
          }
        }
      }
    } finally {
      reader.releaseLock();
    }
  } else {
    const text = await res.text();
    for (const line of text.split(/\r?\n/)) {
      if (handleLine(line)) break;
    }
  }

  if (!result.hasValue) {
    throw new Error("Stream ended before a result was received.");
  }
  return result.value;
}

export async function fetchAuthStatus(): Promise<AuthGateStatus> {
  const res = await fetch("/api/auth/status");
  if (res.status === 404) {
    return { authRequired: false, authenticated: true };
  }
  if (!res.ok) throw new ApiError(await readError(res, { suppressAuthEvent: true }), res.status);
  return (await res.json()) as AuthGateStatus;
}

export async function loginWithToken(token: string): Promise<{ ok: boolean }> {
  const res = await fetch("/api/auth/session", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ token }),
  });
  if (!res.ok) {
    throw new ApiError(await readError(res, { suppressAuthEvent: true }), res.status);
  }
  return (await res.json()) as { ok: boolean };
}

export async function logoutAuthSession(): Promise<{ ok: boolean }> {
  const res = await fetch("/api/auth/logout", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({}),
  });
  if (!res.ok && res.status !== 404) {
    throw new ApiError(await readError(res, { suppressAuthEvent: true }), res.status);
  }
  return { ok: true };
}

export async function fetchSessionLogs(
  sessionName: string,
  lines = 200,
): Promise<SessionLogsResponse> {
  const clamped = Math.max(1, Math.min(500, Math.round(lines)));
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionName)}/logs?lines=${clamped}`);
  if (!res.ok) throw new ApiError(await readError(res), res.status);
  return (await res.json()) as SessionLogsResponse;
}

export async function fetchJobArtifacts(jobId: string): Promise<JobArtifactsResponse> {
  const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/artifacts`);
  if (!res.ok) throw new ApiError(await readError(res), res.status);
  return (await res.json()) as JobArtifactsResponse;
}

export function jobArtifactDownloadUrl(jobId: string, relPath: string): string {
  const encodedRel = relPath
    .split("/")
    .filter((seg) => seg.length > 0 && seg !== "." && seg !== "..")
    .map((seg) => encodeURIComponent(seg))
    .join("/");
  return `/api/jobs/${encodeURIComponent(jobId)}/artifacts/${encodedRel}`;
}

export async function fetchStatus(): Promise<DaemonStatus> {
  const res = await fetch("/api/status");
  if (!res.ok) throw new Error(await readError(res));
  return (await res.json()) as DaemonStatus;
}

export async function fetchDoctor(): Promise<DoctorResponse> {
  const res = await fetch("/api/doctor");
  if (!res.ok) throw new Error(await readError(res));
  return (await res.json()) as DoctorResponse;
}

export async function fetchRecipes(): Promise<SerializedRecipeSpec[]> {
  const res = await fetch("/api/recipes");
  if (!res.ok) throw new Error(await readError(res));
  const data = (await res.json()) as { recipes: SerializedRecipeSpec[] };
  return data.recipes;
}

export async function fetchJob(jobId: string): Promise<JobRecord> {
  const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
  if (!res.ok) throw new Error(await readError(res));
  const data = (await res.json()) as { job: JobRecord };
  return data.job;
}

export async function submitJob(body: {
  recipeId: string;
  params: Record<string, unknown>;
  gpuPreferences?: GpuTier[];
  keepAlive?: boolean;
}): Promise<JobRecord> {
  const res = await fetch("/api/jobs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(await readError(res));
  const data = (await res.json()) as { job: JobRecord };
  return data.job;
}

export async function cancelJob(jobId: string): Promise<JobRecord> {
  const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({}),
  });
  if (!res.ok) throw new Error(await readError(res));
  const data = (await res.json()) as { job: JobRecord };
  return data.job;
}

export async function extendSession(name: string, extraSeconds = 600): Promise<SessionRecord> {
  const res = await fetch(`/api/sessions/${encodeURIComponent(name)}/extend`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ extraSeconds }),
  });
  if (!res.ok) throw new Error(await readError(res));
  const data = (await res.json()) as { session: SessionRecord };
  return data.session;
}

export async function stopSession(name: string): Promise<{ stopped: boolean; name: string }> {
  const res = await fetch(`/api/sessions/${encodeURIComponent(name)}/stop`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({}),
  });
  if (!res.ok) throw new Error(await readError(res));
  return (await res.json()) as { stopped: boolean; name: string };
}

export async function syncColabSessions(): Promise<{ sessions: SessionRecord[] }> {
  const res = await fetch("/api/sessions/sync", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({}),
  });
  if (!res.ok) throw new Error(await readError(res));
  return (await res.json()) as { sessions: SessionRecord[] };
}

export async function stopAllSessions(): Promise<{ stopped: string[] }> {
  const res = await fetch("/api/sessions/stop-all", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({}),
  });
  if (!res.ok) throw new Error(await readError(res));
  return (await res.json()) as { stopped: string[] };
}

export async function stopOrphanSession(target: string): Promise<{ stopped: string }> {
  const res = await fetch(`/api/orphans/${encodeURIComponent(target)}/stop`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({}),
  });
  if (!res.ok) throw new Error(await readError(res));
  return (await res.json()) as { stopped: string };
}

export async function fetchSecrets(): Promise<SecretMetadata[]> {
  const res = await fetch("/api/secrets");
  if (!res.ok) throw new Error(await readError(res));
  const data = (await res.json()) as { secrets: SecretMetadata[] };
  return data.secrets;
}

export async function saveSecret(name: string, value: string): Promise<SecretMetadata> {
  const res = await fetch(`/api/secrets/${encodeURIComponent(name)}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ value }),
  });
  if (!res.ok) throw new Error(await readError(res));
  const data = (await res.json()) as { secret: SecretMetadata };
  return data.secret;
}

export async function deleteSecret(name: string): Promise<{ deleted: boolean }> {
  const res = await fetch(`/api/secrets/${encodeURIComponent(name)}`, {
    method: "DELETE",
  });
  if (!res.ok) throw new Error(await readError(res));
  return (await res.json()) as { deleted: boolean };
}

export async function generateImage(params: {
  prompt: string;
  size?: string;
  model?: string;
}): Promise<ImageGenerationResult> {
  const res = await fetch("/v1/images/generations", {
    method: "POST",
    headers: { "Content-Type": "application/json", ...KEEPALIVE_HEADER },
    body: JSON.stringify({
      prompt: params.prompt,
      size: params.size ?? "1024x1024",
      model: params.model ?? "image-flux",
      response_format: "b64_json",
    }),
  });
  return await readKeepaliveOrJson<ImageGenerationResult>(res);
}

export async function generateMusic(params: {
  prompt: string;
  durationSec?: number;
  model?: string;
  guidanceScale?: number;
  seed?: number;
}): Promise<MusicGenerationResult> {
  const payload: Record<string, unknown> = {
    prompt: params.prompt,
    ...(params.durationSec !== undefined ? { durationSec: params.durationSec } : {}),
    ...(params.model?.trim() ? { model: params.model.trim() } : {}),
    ...(params.guidanceScale !== undefined ? { guidanceScale: params.guidanceScale } : {}),
    ...(params.seed !== undefined ? { seed: params.seed } : {}),
  };
  const res = await fetch("/api/generate/music", {
    method: "POST",
    headers: { "Content-Type": "application/json", ...KEEPALIVE_HEADER },
    body: JSON.stringify(payload),
  });
  return await readKeepaliveOrJson<MusicGenerationResult>(res);
}

export async function generateVideo(params: {
  prompt: string;
  negativePrompt?: string;
  width?: number;
  height?: number;
  numFrames?: number;
  steps?: number;
  fps?: number;
  model?: string;
}): Promise<VideoGenerationResult> {
  const payload: Record<string, unknown> = {
    prompt: params.prompt,
    ...(params.negativePrompt?.trim() ? { negativePrompt: params.negativePrompt.trim() } : {}),
    ...(params.width !== undefined ? { width: params.width } : {}),
    ...(params.height !== undefined ? { height: params.height } : {}),
    ...(params.numFrames !== undefined ? { numFrames: params.numFrames } : {}),
    ...(params.steps !== undefined ? { steps: params.steps } : {}),
    ...(params.fps !== undefined ? { fps: params.fps } : {}),
    ...(params.model?.trim() ? { model: params.model.trim() } : {}),
  };
  const res = await fetch("/api/generate/video", {
    method: "POST",
    headers: { "Content-Type": "application/json", ...KEEPALIVE_HEADER },
    body: JSON.stringify(payload),
  });
  return await readKeepaliveOrJson<VideoGenerationResult>(res);
}

export async function analyzeImage(params: {
  file?: File;
  imageBase64?: string;
  imagePath?: string;
  prompt: string;
  model?: string;
  maxTokens?: number;
  gpu?: GpuTier;
  gpuPreferences?: GpuTier[];
}): Promise<VisionAnalysisResult> {
  let res: Response;
  if (params.file) {
    const formData = new FormData();
    formData.append("file", params.file, params.file.name || "image.png");
    formData.append("prompt", params.prompt);
    if (params.model?.trim()) {
      formData.append("model", params.model.trim());
    }
    if (params.maxTokens !== undefined) {
      formData.append("maxTokens", String(params.maxTokens));
    }
    if (params.gpu) {
      formData.append("gpu", params.gpu);
    }
    if (params.gpuPreferences && params.gpuPreferences.length > 0) {
      formData.append("gpuPreferences", params.gpuPreferences.join(","));
    }
    res = await fetch("/api/generate/vision", {
      method: "POST",
      headers: { ...KEEPALIVE_HEADER },
      body: formData,
    });
  } else {
    const payload: Record<string, unknown> = {
      prompt: params.prompt,
      ...(params.imageBase64 ? { imageBase64: params.imageBase64 } : {}),
      ...(params.imagePath?.trim() ? { imagePath: params.imagePath.trim() } : {}),
      ...(params.model?.trim() ? { model: params.model.trim() } : {}),
      ...(params.maxTokens !== undefined ? { maxTokens: params.maxTokens } : {}),
      ...(params.gpu ? { gpu: params.gpu } : {}),
      ...(params.gpuPreferences && params.gpuPreferences.length > 0
        ? { gpuPreferences: params.gpuPreferences }
        : {}),
    };
    res = await fetch("/api/generate/vision", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...KEEPALIVE_HEADER },
      body: JSON.stringify(payload),
    });
  }
  return await readKeepaliveOrJson<VisionAnalysisResult>(res);
}

export type ChatReasoningEffort = "none" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max";
export type ChatBackendEngine = "auto" | "vllm" | "tensorfold" | "transformers";

export async function generateSpeech(params: {
  input: string;
  voice: string;
  speed: number;
  model?: string;
}): Promise<SpeechResult> {
  const res = await fetch("/v1/audio/speech", {
    method: "POST",
    headers: { "Content-Type": "application/json", ...KEEPALIVE_HEADER },
    body: JSON.stringify({
      model: params.model?.trim() || "kokoro",
      input: params.input,
      voice: params.voice,
      speed: params.speed,
      response_format: "wav",
    }),
  });
  if (!res.ok) throw new Error(await readError(res));
  const contentType = (res.headers.get("content-type") ?? "").toLowerCase();
  if (contentType.includes("application/x-ndjson")) {
    const data = await readKeepaliveOrJson<{
      url?: string | null;
      localPath?: string | null;
      contentType?: string;
      sizeBytes?: number;
      audioBase64: string;
    }>(res);
    const blob = base64ToBlob(data.audioBase64, data.contentType || "audio/wav");
    const blobUrl = URL.createObjectURL(blob);
    return {
      blobUrl,
      localPath: data.localPath ?? null,
      url: data.url ?? null,
    };
  }
  const blob = await res.blob();
  const blobUrl = URL.createObjectURL(blob);
  return {
    blobUrl,
    localPath: res.headers.get("X-Colab-Forge-Local-Path"),
    url: res.headers.get("X-Colab-Forge-Url"),
  };
}

export async function createEmbeddings(params: {
  input: string | string[];
  model?: string;
  dimensions?: number;
}): Promise<EmbeddingsResult> {
  const res = await fetch("/v1/embeddings", {
    method: "POST",
    headers: { "Content-Type": "application/json", ...KEEPALIVE_HEADER },
    body: JSON.stringify({
      input: params.input,
      ...(params.model?.trim() ? { model: params.model.trim() } : {}),
      ...(typeof params.dimensions === "number" && params.dimensions > 0
        ? { dimensions: params.dimensions }
        : {}),
    }),
  });
  return await readKeepaliveOrJson<EmbeddingsResult>(res);
}

export async function streamChatCompletion(params: {
  model: string;
  messages: ChatMessage[];
  loraPath?: string;
  loraName?: string;
  reasoningEffort?: ChatReasoningEffort;
  backend?: ChatBackendEngine;
  signal?: AbortSignal;
  onToken: (delta: string) => void;
  onReasoningToken?: (delta: string) => void;
}): Promise<string> {
  const bodyPayload: Record<string, unknown> = {
    model: params.model,
    messages: params.messages,
    stream: true,
    ...(params.loraPath?.trim() ? { loraPath: params.loraPath.trim() } : {}),
    ...(params.loraName?.trim() ? { loraName: params.loraName.trim() } : {}),
    ...(params.reasoningEffort ? { reasoning_effort: params.reasoningEffort } : {}),
    ...(params.backend && params.backend !== "auto" ? { backend: params.backend } : {}),
  };
  const res = await fetch("/v1/chat/completions", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream, application/json",
    },
    body: JSON.stringify(bodyPayload),
    signal: params.signal,
  });
  if (!res.ok) throw new Error(await readError(res));

  const contentType = (res.headers.get("content-type") ?? "").toLowerCase();
  if (!contentType.includes("text/event-stream") || !res.body) {
    const data = (await res.json()) as {
      choices?: Array<{
        message?: { content?: string; reasoning_content?: string; reasoning?: string };
        delta?: { content?: string; reasoning_content?: string; reasoning?: string };
      }>;
    };
    const reasoning =
      data.choices?.[0]?.message?.reasoning_content ??
      data.choices?.[0]?.message?.reasoning ??
      data.choices?.[0]?.delta?.reasoning_content ??
      data.choices?.[0]?.delta?.reasoning ??
      "";
    if (reasoning) {
      params.onReasoningToken?.(reasoning);
    }
    const content = data.choices?.[0]?.message?.content ?? data.choices?.[0]?.delta?.content ?? "";
    if (content) {
      params.onToken(content);
    }
    return content || "(empty response)";
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let fullText = "";

  const processLine = (rawLine: string): boolean => {
    const line = rawLine.trim();
    if (!line || line.startsWith(":") || !line.startsWith("data:")) {
      return false;
    }
    const dataStr = line.slice(5).trim();
    if (!dataStr) return false;
    if (dataStr === "[DONE]") return true;

    let parsed: {
      error?: string | { message?: string };
      choices?: Array<{
        delta?: { content?: string; reasoning_content?: string; reasoning?: string };
        message?: { content?: string; reasoning_content?: string; reasoning?: string };
      }>;
    };
    try {
      parsed = JSON.parse(dataStr) as typeof parsed;
    } catch {
      // Ignore partial or non-JSON SSE chunks
      return false;
    }
    if (parsed.error) {
      const errMsg =
        typeof parsed.error === "string"
          ? parsed.error
          : parsed.error.message || "Chat streaming failed";
      throw new Error(errMsg);
    }
    const reasoningDelta =
      parsed.choices?.[0]?.delta?.reasoning_content ??
      parsed.choices?.[0]?.delta?.reasoning ??
      parsed.choices?.[0]?.message?.reasoning_content ??
      parsed.choices?.[0]?.message?.reasoning ??
      "";
    if (reasoningDelta) {
      params.onReasoningToken?.(reasoningDelta);
    }
    const delta =
      parsed.choices?.[0]?.delta?.content ?? parsed.choices?.[0]?.message?.content ?? "";
    if (delta) {
      fullText += delta;
      params.onToken(delta);
    }
    return false;
  };

  try {
    let doneStreaming = false;
    while (!doneStreaming) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split(/\r?\n/);
      buffer = lines.pop() ?? "";
      for (const line of lines) {
        if (processLine(line)) {
          doneStreaming = true;
          break;
        }
      }
    }
    buffer += decoder.decode();
    if (buffer.trim()) {
      for (const line of buffer.split(/\r?\n/)) {
        if (processLine(line)) break;
      }
    }
  } finally {
    reader.releaseLock();
  }

  return fullText || "(empty response)";
}

export async function preflightDataset(
  dataset: string,
  textField?: string,
): Promise<PreflightDatasetResult> {
  const payload: Record<string, string> = { dataset };
  if (textField?.trim()) {
    payload.textField = textField.trim();
  }
  const res = await fetch("/api/preflight/dataset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  if (res.status === 401) {
    return { ok: false, isLocal: true, error: await readError(res) };
  }

  if (res.status === 404) {
    return { ok: true, isLocal: false, unsupported: true };
  }

  const text = await res.text().catch(() => "");
  if (text) {
    try {
      const parsed = JSON.parse(text) as Omit<Partial<PreflightDatasetResult>, "error"> & {
        error?: string | { message?: string };
      };
      if (typeof parsed.ok === "boolean") {
        return {
          ok: parsed.ok,
          isLocal: parsed.isLocal ?? true,
          lineCount: parsed.lineCount,
          format: parsed.format,
          error:
            typeof parsed.error === "string"
              ? parsed.error
              : parsed.error && typeof parsed.error === "object"
                ? parsed.error.message
                : undefined,
        };
      }
      if (!res.ok) {
        const msg =
          typeof parsed.error === "string"
            ? parsed.error
            : parsed.error && typeof parsed.error === "object" && parsed.error.message
              ? parsed.error.message
              : `HTTP ${res.status} ${res.statusText}`;
        return { ok: false, isLocal: true, error: msg };
      }
    } catch {
      // fall through
    }
  }

  if (!res.ok) {
    return { ok: false, isLocal: true, error: text.slice(0, 300) || `HTTP ${res.status}` };
  }

  return { ok: true, isLocal: false };
}

export async function fileToBase64(file: File): Promise<string> {
  if (typeof FileReader !== "undefined") {
    return await new Promise<string>((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => {
        const result = typeof reader.result === "string" ? reader.result : "";
        const commaIdx = result.indexOf(",");
        resolve(commaIdx >= 0 ? result.slice(commaIdx + 1) : result);
      };
      reader.onerror = () => reject(reader.error ?? new Error("Failed to read file"));
      reader.readAsDataURL(file);
    });
  }
  const buffer = await file.arrayBuffer();
  const bytes = new Uint8Array(buffer);
  let binary = "";
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
  }
  return btoa(binary);
}

export async function transcribeAudio(params: {
  file?: File;
  audioBase64?: string;
  filename?: string;
  filePath?: string;
  model?: string;
  language?: string;
  prompt?: string;
}): Promise<TranscriptionResult> {
  let res: Response;
  if (params.file) {
    const formData = new FormData();
    formData.append(
      "file",
      params.file,
      params.filename?.trim() || params.file.name || "audio.wav",
    );
    if (params.model?.trim()) {
      formData.append("model", params.model.trim());
    }
    if (params.language?.trim()) {
      formData.append("language", params.language.trim());
    }
    if (params.prompt?.trim()) {
      formData.append("prompt", params.prompt.trim());
    }
    res = await fetch("/v1/audio/transcriptions", {
      method: "POST",
      headers: { ...KEEPALIVE_HEADER },
      body: formData,
    });
  } else {
    const payload: Record<string, string> = {};
    if (params.audioBase64) {
      payload.audio_base64 = params.audioBase64;
      payload.filename = params.filename?.trim() || "audio.wav";
    } else if (params.filePath?.trim()) {
      payload.filePath = params.filePath.trim();
    } else {
      throw new Error("Please select an audio file or provide a local file path.");
    }

    if (params.model?.trim()) {
      payload.model = params.model.trim();
    }
    if (params.language?.trim()) {
      payload.language = params.language.trim();
    }
    if (params.prompt?.trim()) {
      payload.prompt = params.prompt.trim();
    }

    res = await fetch("/v1/audio/transcriptions", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...KEEPALIVE_HEADER },
      body: JSON.stringify(payload),
    });
  }
  if (!res.ok) throw new Error(await readError(res));

  const contentType = (res.headers.get("content-type") ?? "").toLowerCase();
  if (contentType.includes("application/x-ndjson")) {
    return await readKeepaliveOrJson<TranscriptionResult>(res);
  }
  if (contentType.includes("application/json")) {
    return (await res.json()) as TranscriptionResult;
  }

  const rawText = await res.text();
  try {
    return JSON.parse(rawText) as TranscriptionResult;
  } catch {
    return { text: rawText };
  }
}

export async function startServiceSession(
  recipeId: string,
  opts: {
    gpuPreferences?: GpuTier[];
    idleTimeoutSec?: number;
    params?: Record<string, unknown>;
  } = {},
): Promise<SessionRecord> {
  const res = await fetch(`/api/sessions/${encodeURIComponent(recipeId)}/start`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...KEEPALIVE_HEADER },
    body: JSON.stringify(opts),
  });
  const data = await readKeepaliveOrJson<{ session: SessionRecord }>(res);
  return data.session;
}

export async function updateCostPolicy(patch: Partial<CostPolicy>): Promise<CostPolicy> {
  const res = await fetch("/api/policy", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
  if (!res.ok) throw new Error(await readError(res));
  const data = (await res.json()) as { policy: CostPolicy };
  return data.policy;
}

export async function fetchOutputs(limit = 30): Promise<ArchivedOutputItem[]> {
  const res = await fetch(`/api/outputs?limit=${limit}`);
  if (res.status === 401) {
    notifyUnauthorized();
    return [];
  }
  if (!res.ok) return [];
  const data = (await res.json()) as { outputs?: ArchivedOutputItem[] };
  return data.outputs ?? [];
}

export async function fetchClients(): Promise<ClientsResponse> {
  const res = await fetch("/api/clients");
  if (!res.ok) throw new Error(await readError(res));
  return (await res.json()) as ClientsResponse;
}

export async function connectClientApi(
  clientId: ClientStatusItem["id"],
  url?: string,
): Promise<{
  ok: boolean;
  path: string;
  changed: boolean;
  backupPath?: string;
  clients: ClientStatusItem[];
}> {
  const res = await fetch(`/api/clients/${encodeURIComponent(clientId)}/connect`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(url ? { url } : {}),
  });
  if (!res.ok) throw new Error(await readError(res));
  return (await res.json()) as {
    ok: boolean;
    path: string;
    changed: boolean;
    backupPath?: string;
    clients: ClientStatusItem[];
  };
}

export async function disconnectClientApi(clientId: ClientStatusItem["id"]): Promise<{
  ok: boolean;
  path: string;
  changed: boolean;
  backupPath?: string;
  clients: ClientStatusItem[];
}> {
  const res = await fetch(`/api/clients/${encodeURIComponent(clientId)}/disconnect`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({}),
  });
  if (!res.ok) throw new Error(await readError(res));
  return (await res.json()) as {
    ok: boolean;
    path: string;
    changed: boolean;
    backupPath?: string;
    clients: ClientStatusItem[];
  };
}
