export type GpuTier = "CPU" | "T4" | "L4" | "A100" | "G4" | "H100";
export type SessionStatus =
  | "provisioning"
  | "bootstrapping"
  | "ready"
  | "stopping"
  | "stopped"
  | "error";
export type SessionStage = "provisioning" | "bootstrapping" | "tunneling" | "ready" | "stopping";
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

export interface SpeechResult {
  blobUrl: string;
  localPath: string | null;
  url: string | null;
}

export interface ChatMessage {
  role: "system" | "user" | "assistant";
  content: string;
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

async function readError(res: Response): Promise<string> {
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

export async function fetchJobs(): Promise<JobRecord[]> {
  const res = await fetch("/api/jobs");
  if (!res.ok) throw new Error(await readError(res));
  const data = (await res.json()) as { jobs: JobRecord[] };
  return data.jobs;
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
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      prompt: params.prompt,
      size: params.size ?? "1024x1024",
      model: params.model ?? "image-flux",
      response_format: "b64_json",
    }),
  });
  if (!res.ok) throw new Error(await readError(res));
  return (await res.json()) as ImageGenerationResult;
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
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await readError(res));
  return (await res.json()) as MusicGenerationResult;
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
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await readError(res));
  return (await res.json()) as VideoGenerationResult;
}

export async function analyzeImage(params: {
  imageBase64?: string;
  imagePath?: string;
  prompt: string;
  model?: string;
  maxTokens?: number;
}): Promise<VisionAnalysisResult> {
  const payload: Record<string, unknown> = {
    prompt: params.prompt,
    ...(params.imageBase64 ? { imageBase64: params.imageBase64 } : {}),
    ...(params.imagePath?.trim() ? { imagePath: params.imagePath.trim() } : {}),
    ...(params.model?.trim() ? { model: params.model.trim() } : {}),
    ...(params.maxTokens !== undefined ? { maxTokens: params.maxTokens } : {}),
  };
  const res = await fetch("/api/generate/vision", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await readError(res));
  return (await res.json()) as VisionAnalysisResult;
}

export async function generateSpeech(params: {
  input: string;
  voice: string;
  speed: number;
}): Promise<SpeechResult> {
  const res = await fetch("/v1/audio/speech", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: "kokoro",
      input: params.input,
      voice: params.voice,
      speed: params.speed,
      response_format: "wav",
    }),
  });
  if (!res.ok) throw new Error(await readError(res));
  const blob = await res.blob();
  const blobUrl = URL.createObjectURL(blob);
  return {
    blobUrl,
    localPath: res.headers.get("X-Colab-Forge-Local-Path"),
    url: res.headers.get("X-Colab-Forge-Url"),
  };
}

export async function sendChatCompletion(params: {
  model: string;
  messages: ChatMessage[];
}): Promise<string> {
  const res = await fetch("/v1/chat/completions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: params.model,
      messages: params.messages,
      stream: false,
    }),
  });
  if (!res.ok) throw new Error(await readError(res));
  const data = (await res.json()) as {
    choices?: Array<{ message?: { content?: string } }>;
  };
  return data.choices?.[0]?.message?.content ?? "(empty response)";
}

export async function streamChatCompletion(params: {
  model: string;
  messages: ChatMessage[];
  signal?: AbortSignal;
  onToken: (delta: string) => void;
}): Promise<string> {
  const res = await fetch("/v1/chat/completions", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream, application/json",
    },
    body: JSON.stringify({
      model: params.model,
      messages: params.messages,
      stream: true,
    }),
    signal: params.signal,
  });
  if (!res.ok) throw new Error(await readError(res));

  const contentType = (res.headers.get("content-type") ?? "").toLowerCase();
  if (!contentType.includes("text/event-stream") || !res.body) {
    const data = (await res.json()) as {
      choices?: Array<{ message?: { content?: string }; delta?: { content?: string } }>;
    };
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

    try {
      const parsed = JSON.parse(dataStr) as {
        choices?: Array<{
          delta?: { content?: string };
          message?: { content?: string };
        }>;
      };
      const delta =
        parsed.choices?.[0]?.delta?.content ?? parsed.choices?.[0]?.message?.content ?? "";
      if (delta) {
        fullText += delta;
        params.onToken(delta);
      }
    } catch {
      // Ignore partial or non-JSON SSE chunks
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

export async function preflightDataset(dataset: string): Promise<PreflightDatasetResult> {
  const res = await fetch("/api/preflight/dataset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ dataset }),
  });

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
  if (typeof file.arrayBuffer === "function") {
    const buffer = await file.arrayBuffer();
    const bytes = new Uint8Array(buffer);
    let binary = "";
    const chunkSize = 0x8000;
    for (let i = 0; i < bytes.length; i += chunkSize) {
      binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
    }
    return btoa(binary);
  }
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

export async function transcribeAudio(params: {
  audioBase64?: string;
  filename?: string;
  filePath?: string;
  language?: string;
  prompt?: string;
}): Promise<TranscriptionResult> {
  const payload: Record<string, string> = {};
  if (params.audioBase64) {
    payload.audio_base64 = params.audioBase64;
    payload.filename = params.filename?.trim() || "audio.wav";
  } else if (params.filePath?.trim()) {
    payload.filePath = params.filePath.trim();
  } else {
    throw new Error("Please select an audio file or provide a local file path.");
  }

  if (params.language?.trim()) {
    payload.language = params.language.trim();
  }
  if (params.prompt?.trim()) {
    payload.prompt = params.prompt.trim();
  }

  const res = await fetch("/v1/audio/transcriptions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await readError(res));

  const contentType = res.headers.get("content-type") ?? "";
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
  opts: { gpuPreferences?: GpuTier[]; idleTimeoutSec?: number } = {},
): Promise<SessionRecord> {
  const res = await fetch(`/api/sessions/${encodeURIComponent(recipeId)}/start`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(opts),
  });
  if (!res.ok) throw new Error(await readError(res));
  const data = (await res.json()) as { session: SessionRecord };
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
