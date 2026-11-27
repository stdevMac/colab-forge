export type GpuTier = "CPU" | "T4" | "L4" | "A100" | "G4" | "H100";
export type SessionStatus =
  | "provisioning"
  | "bootstrapping"
  | "ready"
  | "stopping"
  | "stopped"
  | "error";
export type JobState =
  | "queued"
  | "provisioning"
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
  colabVersion: string | null;
  authenticated: boolean;
  email: string | null;
  sshKeyReady: boolean;
  sshKeyPath: string;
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
  estimatedCuSpent: number;
  endpoint: string | null;
  urls: Record<string, string>;
  stage?: string;
  error?: string;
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
  usage: AccountUsage;
  sessions: SessionRecord[];
  jobs: JobRecord[];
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

export interface SpeechResult {
  blobUrl: string;
  localPath: string | null;
  url: string | null;
}

export interface ChatMessage {
  role: "system" | "user" | "assistant";
  content: string;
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
  });
  if (!res.ok) throw new Error(await readError(res));
  return (await res.json()) as { stopped: boolean; name: string };
}

export async function stopAllSessions(): Promise<{ stopped: string[] }> {
  const res = await fetch("/api/sessions/stop-all", { method: "POST" });
  if (!res.ok) throw new Error(await readError(res));
  return (await res.json()) as { stopped: string[] };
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
