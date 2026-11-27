import { mkdir, readFile, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import express, { type NextFunction, type Request, type Response, type Router } from "express";
import { ulid } from "ulid";
import { CostGuardError } from "../core/cost-guard.js";
import type { Orchestrator } from "../core/orchestrator.js";
import { assertSafeLocalPath, sanitizeFilename } from "../core/path-safety.js";
import { redactSensitiveText } from "../core/secrets-store.js";
import type { GpuTier, SessionRecord } from "../core/types.js";
import { ProviderError } from "../providers/base.js";

const GENERIC_MODEL_ALIASES = new Set([
  "llm-serve",
  "default",
  "image-flux",
  "flux",
  "voice-tts",
  "kokoro",
  "tts-1",
  "tts-1-hd",
  "whisper-1",
  "whisper-stt",
  "music-gen",
  "video-gen",
  "vision-vlm",
  "embed-serve",
  "text-embedding-3-small",
]);

const MUSIC_REQUEST_TIMEOUT_MS = 5 * 60 * 1000;
const VIDEO_REQUEST_TIMEOUT_MS = 10 * 60 * 1000;
const VISION_REQUEST_TIMEOUT_MS = 5 * 60 * 1000;
const EMBEDDINGS_REQUEST_TIMEOUT_MS = 2 * 60 * 1000;

function extractServiceModelParams(model?: string): Record<string, unknown> | undefined {
  const trimmed = typeof model === "string" ? model.trim() : "";
  if (!trimmed || GENERIC_MODEL_ALIASES.has(trimmed.toLowerCase())) {
    return undefined;
  }
  return { model: trimmed };
}

function resolveGpuPreferences(gpu?: GpuTier, gpuPreferences?: GpuTier[]): GpuTier[] | undefined {
  if (gpuPreferences && gpuPreferences.length > 0) {
    return gpuPreferences;
  }
  if (gpu) {
    return [gpu];
  }
  return undefined;
}

function parsePositiveNumberHeader(raw: string | null, fallback: number): number {
  if (!raw) return fallback;
  const parsed = Number(raw);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : fallback;
}

function clampSteps(value: unknown): number | undefined {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return undefined;
  }
  return Math.min(100, Math.max(1, Math.round(value)));
}

export interface ImageGenerationItem {
  b64_json?: string;
  url?: string;
  local_path?: string;
  revised_prompt?: string;
  [key: string]: unknown;
}

export interface ImageGenerationResponse {
  created: number;
  data: ImageGenerationItem[];
  [key: string]: unknown;
}

export interface GenerateImageParams {
  prompt: string;
  model?: string;
  size?: string;
  steps?: number;
  num_inference_steps?: number;
  seed?: number;
  n?: number;
  response_format?: string;
  gpuPreferences?: GpuTier[];
  recipeId?: string;
  [key: string]: unknown;
}

export interface GenerateSpeechParams {
  input: string;
  model?: string;
  voice?: string;
  speed?: number;
  response_format?: string;
  gpuPreferences?: GpuTier[];
  recipeId?: string;
  [key: string]: unknown;
}

export interface ChatCompletionParams {
  messages: Array<{ role: string; content: string; [key: string]: unknown }>;
  model?: string;
  temperature?: number;
  max_tokens?: number;
  stream?: boolean;
  gpuPreferences?: GpuTier[];
  recipeId?: string;
  [key: string]: unknown;
}

export interface TranscribeAudioParams {
  audio_base64?: string;
  audioBase64?: string;
  filePath?: string;
  audioPath?: string;
  filename?: string;
  model?: string;
  language?: string;
  prompt?: string;
  response_format?: string;
  gpuPreferences?: GpuTier[];
  recipeId?: string;
  [key: string]: unknown;
}

export interface TranscriptionResponse {
  text: string;
  language?: string;
  duration?: number;
  local_path?: string;
  url?: string;
  [key: string]: unknown;
}

export interface GenerateMusicParams {
  prompt: string;
  duration_sec?: number;
  durationSec?: number;
  guidance_scale?: number;
  guidanceScale?: number;
  seed?: number;
  model?: string;
  gpu?: GpuTier;
  gpuPreferences?: GpuTier[];
  recipeId?: string;
}

export interface GenerateMusicResult {
  wavBuffer: Buffer;
  localPath: string;
  url: string;
  filename: string;
  sampleRate: number;
  durationSec: number;
  session: SessionRecord;
}

export interface GenerateVideoParams {
  prompt: string;
  negative_prompt?: string;
  negativePrompt?: string;
  width?: number;
  height?: number;
  num_frames?: number;
  numFrames?: number;
  steps?: number;
  num_inference_steps?: number;
  guidance_scale?: number;
  guidanceScale?: number;
  fps?: number;
  seed?: number;
  model?: string;
  gpu?: GpuTier;
  gpuPreferences?: GpuTier[];
  recipeId?: string;
}

export interface GenerateVideoResult {
  mp4Buffer: Buffer;
  localPath: string;
  url: string;
  filename: string;
  frames: number;
  fps: number;
  width: number;
  height: number;
  session: SessionRecord;
}

export interface VisionAnalysisParams {
  imageBase64?: string;
  image_base64?: string;
  imagePath?: string;
  image_path?: string;
  prompt?: string;
  max_tokens?: number;
  maxTokens?: number;
  temperature?: number;
  model?: string;
  gpu?: GpuTier;
  gpuPreferences?: GpuTier[];
  recipeId?: string;
}

export interface VisionAnalysisResult {
  text: string;
  model: string;
  width: number;
  height: number;
  elapsedSec: number;
  session: SessionRecord;
}

export interface EmbeddingsParams {
  input: string | string[];
  model?: string;
  encoding_format?: string;
  gpu?: GpuTier;
  gpuPreferences?: GpuTier[];
  recipeId?: string;
}

export interface EmbeddingDataItem {
  object: string;
  embedding: number[];
  index: number;
}

export interface EmbeddingsUsage {
  prompt_tokens: number;
  total_tokens: number;
}

export interface EmbeddingsResponse {
  object: string;
  data: EmbeddingDataItem[];
  model: string;
  usage: EmbeddingsUsage;
  [key: string]: unknown;
}

export type RunEmbeddingsResult = EmbeddingsResponse & {
  session: SessionRecord;
};

function sendOpenAiError(res: Response, err: unknown): void {
  if (err instanceof CostGuardError) {
    res.status(402).json({
      error: {
        message: redactSensitiveText(err.message),
        type: "cost_guard_error",
        code: err.code,
      },
    });
    return;
  }
  if (err instanceof ProviderError) {
    const status = err.httpStatus ?? (err.retryable ? 503 : 502);
    res.status(status).json({
      error: {
        message: redactSensitiveText(err.message),
        type: status === 409 ? "conflict_error" : "provider_error",
        code: err.code,
      },
    });
    return;
  }
  if (
    err &&
    typeof err === "object" &&
    "statusCode" in err &&
    typeof (err as { statusCode?: unknown }).statusCode === "number"
  ) {
    const statusCode = (err as { statusCode: number }).statusCode;
    const code =
      "code" in err && typeof (err as { code?: unknown }).code === "string"
        ? (err as { code: string }).code
        : statusCode === 409
          ? "session_busy"
          : "invalid_request_error";
    const message = redactSensitiveText(err instanceof Error ? err.message : String(err));
    res.status(statusCode).json({
      error: {
        message,
        type:
          statusCode === 409
            ? "conflict_error"
            : statusCode >= 400 && statusCode < 500
              ? "invalid_request_error"
              : "server_error",
        code,
      },
    });
    return;
  }
  const errCode =
    err &&
    typeof err === "object" &&
    "code" in err &&
    typeof (err as { code?: unknown }).code === "string"
      ? (err as { code: string }).code
      : undefined;
  const message = redactSensitiveText(err instanceof Error ? err.message : String(err));
  if (
    errCode === "SESSION_BUSY" ||
    errCode === "SERVICE_BUSY" ||
    errCode === "MODEL_SWITCH_CONFLICT" ||
    /busy.*(?:another|different)\s+model|in-flight.*model|cannot switch model while/i.test(message)
  ) {
    res.status(409).json({
      error: {
        message,
        type: "conflict_error",
        code: errCode ?? "session_busy",
      },
    });
    return;
  }
  res.status(500).json({
    error: {
      message,
      type: "server_error",
      code: "internal_error",
    },
  });
}

function expandHomePath(rawPath: string): string {
  if (rawPath === "~") return os.homedir();
  if (rawPath.startsWith("~/") || rawPath.startsWith("~\\")) {
    return path.join(os.homedir(), rawPath.slice(2));
  }
  return rawPath;
}

function audioExtension(responseFormat?: string, contentType?: string | null): string {
  const fmt = responseFormat?.toLowerCase();
  if (fmt === "mp3" || fmt === "wav" || fmt === "flac" || fmt === "opus" || fmt === "pcm") {
    return fmt;
  }
  if (contentType?.includes("mpeg") || contentType?.includes("mp3")) return "mp3";
  if (contentType?.includes("flac")) return "flac";
  if (contentType?.includes("ogg") || contentType?.includes("opus")) return "opus";
  return "wav";
}

export async function generateImageViaOrchestrator(
  orchestrator: Orchestrator,
  body: GenerateImageParams,
): Promise<{
  session: SessionRecord;
  payload: ImageGenerationResponse;
  archivedFiles: Array<{ localPath: string; url: string }>;
}> {
  const { gpuPreferences, recipeId, ...restBody } = body;
  const clampedSteps = clampSteps(restBody.num_inference_steps ?? restBody.steps);
  const upstreamBody: Record<string, unknown> = {
    ...restBody,
    ...(clampedSteps !== undefined
      ? { steps: clampedSteps, num_inference_steps: clampedSteps }
      : {}),
  };
  const serviceParams = extractServiceModelParams(body.model);
  const session = await orchestrator.ensureService(recipeId ?? "image-flux", {
    gpuPreferences,
    ...(serviceParams ? { params: serviceParams } : {}),
  });

  if (!session.endpoint) {
    throw new Error(`Service session "${session.name}" has no active tunnel endpoint.`);
  }

  orchestrator.beginServiceRequest(session.name);
  try {
    const upstream = await fetch(`${session.endpoint.replace(/\/$/, "")}/v1/images/generations`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(upstreamBody),
    });

    if (!upstream.ok) {
      const errText = await upstream.text().catch(() => "");
      throw new Error(
        `Upstream image worker failed (${upstream.status}): ${errText || upstream.statusText}`,
      );
    }

    const payload = (await upstream.json()) as ImageGenerationResponse;
    const imagesDir = path.join(orchestrator.getOutputsDir(), "images");
    await mkdir(imagesDir, { recursive: true });

    const archivedFiles: Array<{ localPath: string; url: string }> = [];
    if (Array.isArray(payload.data)) {
      for (const item of payload.data) {
        if (typeof item.b64_json === "string" && item.b64_json.length > 0) {
          const filename = `${ulid()}.png`;
          const localPath = path.join(imagesDir, filename);
          const bytes = Buffer.from(item.b64_json, "base64");
          await writeFile(localPath, bytes);
          const publicUrl = `/outputs/images/${filename}`;
          item.local_path = localPath;
          item.url = publicUrl;
          archivedFiles.push({ localPath, url: publicUrl });
        }
      }
    }

    return { session, payload, archivedFiles };
  } finally {
    orchestrator.endServiceRequest(session.name);
  }
}

export async function generateSpeechViaOrchestrator(
  orchestrator: Orchestrator,
  body: GenerateSpeechParams,
): Promise<{
  session: SessionRecord;
  audioBuffer: Buffer;
  contentType: string;
  localPath: string;
  url: string;
}> {
  const { gpuPreferences, recipeId, ...upstreamBody } = body;
  const serviceParams = extractServiceModelParams(body.model);
  const session = await orchestrator.ensureService(recipeId ?? "voice-tts", {
    gpuPreferences,
    ...(serviceParams ? { params: serviceParams } : {}),
  });

  if (!session.endpoint) {
    throw new Error(`Service session "${session.name}" has no active tunnel endpoint.`);
  }

  orchestrator.beginServiceRequest(session.name);
  try {
    const upstream = await fetch(`${session.endpoint.replace(/\/$/, "")}/v1/audio/speech`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(upstreamBody),
    });

    if (!upstream.ok) {
      const errText = await upstream.text().catch(() => "");
      throw new Error(
        `Upstream TTS worker failed (${upstream.status}): ${errText || upstream.statusText}`,
      );
    }

    const contentType = upstream.headers.get("content-type") ?? "audio/wav";
    const audioBuffer = Buffer.from(await upstream.arrayBuffer());
    const ext = audioExtension(upstreamBody.response_format, contentType);
    const audioDir = path.join(orchestrator.getOutputsDir(), "audio");
    await mkdir(audioDir, { recursive: true });

    const filename = `${ulid()}.${ext}`;
    const localPath = path.join(audioDir, filename);
    await writeFile(localPath, audioBuffer);
    const url = `/outputs/audio/${filename}`;

    return { session, audioBuffer, contentType, localPath, url };
  } finally {
    orchestrator.endServiceRequest(session.name);
  }
}

export async function chatCompletionViaOrchestrator(
  orchestrator: Orchestrator,
  body: ChatCompletionParams,
): Promise<{
  session: SessionRecord;
  payload: Record<string, unknown>;
}> {
  const { gpuPreferences, recipeId, ...upstreamBody } = body;
  const serviceParams = extractServiceModelParams(body.model);
  const session = await orchestrator.ensureService(recipeId ?? "llm-serve", {
    gpuPreferences,
    ...(serviceParams ? { params: serviceParams } : {}),
  });

  if (!session.endpoint) {
    throw new Error(`Service session "${session.name}" has no active tunnel endpoint.`);
  }

  orchestrator.beginServiceRequest(session.name);
  try {
    const upstream = await fetch(`${session.endpoint.replace(/\/$/, "")}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ ...upstreamBody, stream: false }),
    });

    if (!upstream.ok) {
      const errText = await upstream.text().catch(() => "");
      throw new Error(
        `Upstream LLM worker failed (${upstream.status}): ${errText || upstream.statusText}`,
      );
    }

    const payload = (await upstream.json()) as Record<string, unknown>;
    return { session, payload };
  } finally {
    orchestrator.endServiceRequest(session.name);
  }
}

export async function transcribeAudioViaOrchestrator(
  orchestrator: Orchestrator,
  body: TranscribeAudioParams,
): Promise<{
  session: SessionRecord;
  payload: TranscriptionResponse;
  localPath: string;
  url: string;
  isPlainText: boolean;
}> {
  let audioBase64 = body.audio_base64 ?? body.audioBase64;
  let filename = body.filename;

  const localSourcePath = body.filePath ?? body.audioPath;
  if ((!audioBase64 || audioBase64.trim().length === 0) && localSourcePath) {
    const safePath = await assertSafeLocalPath(expandHomePath(localSourcePath), {
      kind: "file",
      maxBytes: 100 * 1024 * 1024,
      label: "Audio file",
    });
    try {
      const bytes = await readFile(safePath.realPath);
      audioBase64 = bytes.toString("base64");
      if (!filename) {
        filename = path.basename(safePath.resolvedPath);
      }
    } catch (err) {
      const e = new Error(
        `Unable to read audio file "${localSourcePath}": ${err instanceof Error ? err.message : String(err)}`,
      ) as Error & { statusCode?: number; code?: string };
      e.statusCode = 400;
      e.code = "INVALID_AUDIO_FILE";
      throw e;
    }
  }

  if (!audioBase64 || audioBase64.trim().length === 0) {
    const e = new Error(
      "Missing required audio input: provide multipart 'file', JSON 'audio_base64', or JSON 'filePath'.",
    ) as Error & { statusCode?: number; code?: string };
    e.statusCode = 400;
    e.code = "MISSING_AUDIO";
    throw e;
  }

  const resolvedFilename =
    filename && filename.trim().length > 0 ? sanitizeFilename(filename.trim()) : "audio.wav";
  const serviceParams = extractServiceModelParams(body.model);
  const session = await orchestrator.ensureService(body.recipeId ?? "whisper-stt", {
    gpuPreferences: body.gpuPreferences,
    ...(serviceParams ? { params: serviceParams } : {}),
  });

  if (!session.endpoint) {
    throw new Error(`Service session "${session.name}" has no active tunnel endpoint.`);
  }

  const upstreamPayload: Record<string, unknown> = {
    audio_base64: audioBase64,
    filename: resolvedFilename,
    ...(body.model ? { model: body.model } : {}),
    ...(body.language ? { language: body.language } : {}),
    ...(body.prompt ? { prompt: body.prompt } : {}),
    ...(body.response_format ? { response_format: body.response_format } : {}),
  };

  orchestrator.beginServiceRequest(session.name);
  try {
    const upstream = await fetch(`${session.endpoint.replace(/\/$/, "")}/v1/audio/transcriptions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(upstreamPayload),
    });

    if (!upstream.ok) {
      const errText = await upstream.text().catch(() => "");
      throw new Error(
        `Upstream STT worker failed (${upstream.status}): ${errText || upstream.statusText}`,
      );
    }

    const upstreamContentType = (upstream.headers.get("content-type") ?? "").toLowerCase();
    const wantsPlainText =
      body.response_format?.toLowerCase() === "text" ||
      (upstreamContentType.includes("text/plain") && !upstreamContentType.includes("json"));

    let payload: TranscriptionResponse;
    if (wantsPlainText && !upstreamContentType.includes("json")) {
      const text = await upstream.text();
      payload = { text };
    } else {
      const rawJson = (await upstream.json()) as Record<string, unknown>;
      const text = typeof rawJson.text === "string" ? rawJson.text : "";
      payload = { ...rawJson, text };
    }

    const transcriptsDir = path.join(orchestrator.getOutputsDir(), "transcripts");
    await mkdir(transcriptsDir, { recursive: true });

    const stamp = new Date().toISOString().replace(/[:.]/g, "-");
    const archiveFilename = `${stamp}-${ulid()}.json`;
    const localPath = path.join(transcriptsDir, archiveFilename);
    const url = `/outputs/transcripts/${archiveFilename}`;

    const archiveRecord = {
      ...payload,
      filename: resolvedFilename,
      ...(body.model ? { model: body.model } : {}),
      ...(body.language && !payload.language ? { language: body.language } : {}),
      sessionName: session.name,
      gpu: session.gpu,
      createdAt: new Date().toISOString(),
    };
    await writeFile(localPath, `${JSON.stringify(archiveRecord, null, 2)}\n`, "utf8");

    payload.local_path = localPath;
    payload.url = url;

    return {
      session,
      payload,
      localPath,
      url,
      isPlainText: body.response_format?.toLowerCase() === "text",
    };
  } finally {
    orchestrator.endServiceRequest(session.name);
  }
}

export async function runMusicGeneration(
  orchestrator: Orchestrator,
  body: GenerateMusicParams,
): Promise<GenerateMusicResult> {
  if (typeof body.prompt !== "string" || body.prompt.trim().length === 0) {
    const e = new Error("Missing required field: prompt") as Error & {
      statusCode?: number;
      code?: string;
    };
    e.statusCode = 400;
    e.code = "MISSING_PROMPT";
    throw e;
  }

  const serviceParams = extractServiceModelParams(body.model);
  const session = await orchestrator.ensureService(body.recipeId ?? "music-gen", {
    gpuPreferences: resolveGpuPreferences(body.gpu, body.gpuPreferences),
    ...(serviceParams ? { params: serviceParams } : {}),
  });

  if (!session.endpoint) {
    throw new Error(`Service session "${session.name}" has no active tunnel endpoint.`);
  }

  const durationSecInput = body.duration_sec ?? body.durationSec;
  const guidanceScaleInput = body.guidance_scale ?? body.guidanceScale;
  const upstreamBody: Record<string, unknown> = {
    prompt: body.prompt.trim(),
    ...(durationSecInput !== undefined ? { duration_sec: durationSecInput } : {}),
    ...(guidanceScaleInput !== undefined ? { guidance_scale: guidanceScaleInput } : {}),
    ...(body.seed !== undefined ? { seed: body.seed } : {}),
  };

  orchestrator.beginServiceRequest(session.name);
  try {
    const upstream = await fetch(`${session.endpoint.replace(/\/$/, "")}/generate`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(upstreamBody),
      signal: AbortSignal.timeout(MUSIC_REQUEST_TIMEOUT_MS),
    });

    if (!upstream.ok) {
      const errText = await upstream.text().catch(() => "");
      throw new Error(
        `Upstream music worker failed (${upstream.status}): ${errText || upstream.statusText}`,
      );
    }

    const wavBuffer = Buffer.from(await upstream.arrayBuffer());
    const sampleRate = Math.round(
      parsePositiveNumberHeader(upstream.headers.get("x-sample-rate"), 32000),
    );
    const durationSec = parsePositiveNumberHeader(
      upstream.headers.get("x-duration-sec"),
      durationSecInput ?? 8,
    );

    const musicDir = path.join(orchestrator.getOutputsDir(), "music");
    await mkdir(musicDir, { recursive: true });

    const filename = `${ulid()}.wav`;
    const localPath = path.join(musicDir, filename);
    await writeFile(localPath, wavBuffer);
    const url = `/outputs/music/${filename}`;

    return {
      wavBuffer,
      localPath,
      url,
      filename,
      sampleRate,
      durationSec,
      session,
    };
  } finally {
    orchestrator.endServiceRequest(session.name);
  }
}

export async function runVideoGeneration(
  orchestrator: Orchestrator,
  body: GenerateVideoParams,
): Promise<GenerateVideoResult> {
  if (typeof body.prompt !== "string" || body.prompt.trim().length === 0) {
    const e = new Error("Missing required field: prompt") as Error & {
      statusCode?: number;
      code?: string;
    };
    e.statusCode = 400;
    e.code = "MISSING_PROMPT";
    throw e;
  }

  const serviceParams = extractServiceModelParams(body.model);
  const session = await orchestrator.ensureService(body.recipeId ?? "video-gen", {
    gpuPreferences: resolveGpuPreferences(body.gpu, body.gpuPreferences),
    ...(serviceParams ? { params: serviceParams } : {}),
  });

  if (!session.endpoint) {
    throw new Error(`Service session "${session.name}" has no active tunnel endpoint.`);
  }

  const negativePrompt = body.negative_prompt ?? body.negativePrompt;
  const numFrames = body.num_frames ?? body.numFrames;
  const clampedSteps = clampSteps(body.num_inference_steps ?? body.steps);
  const guidanceScale = body.guidance_scale ?? body.guidanceScale;

  const upstreamBody: Record<string, unknown> = {
    prompt: body.prompt.trim(),
    ...(negativePrompt !== undefined ? { negative_prompt: negativePrompt } : {}),
    ...(body.width !== undefined ? { width: body.width } : {}),
    ...(body.height !== undefined ? { height: body.height } : {}),
    ...(numFrames !== undefined ? { num_frames: numFrames } : {}),
    ...(clampedSteps !== undefined
      ? { steps: clampedSteps, num_inference_steps: clampedSteps }
      : {}),
    ...(guidanceScale !== undefined ? { guidance_scale: guidanceScale } : {}),
    ...(body.fps !== undefined ? { fps: body.fps } : {}),
    ...(body.seed !== undefined ? { seed: body.seed } : {}),
  };

  orchestrator.beginServiceRequest(session.name);
  try {
    const upstream = await fetch(`${session.endpoint.replace(/\/$/, "")}/generate`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(upstreamBody),
      signal: AbortSignal.timeout(VIDEO_REQUEST_TIMEOUT_MS),
    });

    if (!upstream.ok) {
      const errText = await upstream.text().catch(() => "");
      throw new Error(
        `Upstream video worker failed (${upstream.status}): ${errText || upstream.statusText}`,
      );
    }

    const mp4Buffer = Buffer.from(await upstream.arrayBuffer());
    const frames = Math.round(
      parsePositiveNumberHeader(upstream.headers.get("x-frames"), numFrames ?? 0),
    );
    const fps = Math.round(
      parsePositiveNumberHeader(upstream.headers.get("x-fps"), body.fps ?? 16),
    );
    const width = Math.round(
      parsePositiveNumberHeader(upstream.headers.get("x-width"), body.width ?? 0),
    );
    const height = Math.round(
      parsePositiveNumberHeader(upstream.headers.get("x-height"), body.height ?? 0),
    );

    const videosDir = path.join(orchestrator.getOutputsDir(), "videos");
    await mkdir(videosDir, { recursive: true });

    const filename = `${ulid()}.mp4`;
    const localPath = path.join(videosDir, filename);
    await writeFile(localPath, mp4Buffer);
    const url = `/outputs/videos/${filename}`;

    return {
      mp4Buffer,
      localPath,
      url,
      filename,
      frames,
      fps,
      width,
      height,
      session,
    };
  } finally {
    orchestrator.endServiceRequest(session.name);
  }
}

export async function runVisionAnalysis(
  orchestrator: Orchestrator,
  body: VisionAnalysisParams,
): Promise<VisionAnalysisResult> {
  let imageBase64 = body.imageBase64 ?? body.image_base64;
  const rawPath = body.imagePath ?? body.image_path;

  if ((!imageBase64 || imageBase64.trim().length === 0) && rawPath) {
    const safePath = await assertSafeLocalPath(expandHomePath(rawPath), {
      kind: "file",
      maxBytes: 25 * 1024 * 1024,
      label: "Image file",
    });
    try {
      const bytes = await readFile(safePath.realPath);
      imageBase64 = bytes.toString("base64");
    } catch (err) {
      const e = new Error(
        `Unable to read image file "${rawPath}": ${err instanceof Error ? err.message : String(err)}`,
      ) as Error & { statusCode?: number; code?: string };
      e.statusCode = 400;
      e.code = "INVALID_IMAGE_FILE";
      throw e;
    }
  }

  if (!imageBase64 || imageBase64.trim().length === 0) {
    const e = new Error(
      "Missing required image input: provide 'imageBase64'/'image_base64' or 'imagePath'/'image_path'.",
    ) as Error & { statusCode?: number; code?: string };
    e.statusCode = 400;
    e.code = "MISSING_IMAGE";
    throw e;
  }

  const serviceParams = extractServiceModelParams(body.model);
  const session = await orchestrator.ensureService(body.recipeId ?? "vision-vlm", {
    gpuPreferences: resolveGpuPreferences(body.gpu, body.gpuPreferences),
    ...(serviceParams ? { params: serviceParams } : {}),
  });

  if (!session.endpoint) {
    throw new Error(`Service session "${session.name}" has no active tunnel endpoint.`);
  }

  const maxTokens = body.max_tokens ?? body.maxTokens;
  const upstreamBody: Record<string, unknown> = {
    image_base64: imageBase64,
    ...(body.prompt !== undefined ? { prompt: body.prompt } : {}),
    ...(maxTokens !== undefined ? { max_tokens: maxTokens } : {}),
    ...(body.temperature !== undefined ? { temperature: body.temperature } : {}),
  };

  orchestrator.beginServiceRequest(session.name);
  try {
    const upstream = await fetch(`${session.endpoint.replace(/\/$/, "")}/analyze`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(upstreamBody),
      signal: AbortSignal.timeout(VISION_REQUEST_TIMEOUT_MS),
    });

    if (!upstream.ok) {
      const errText = await upstream.text().catch(() => "");
      throw new Error(
        `Upstream vision worker failed (${upstream.status}): ${errText || upstream.statusText}`,
      );
    }

    const raw = (await upstream.json()) as {
      text?: unknown;
      model?: unknown;
      width?: unknown;
      height?: unknown;
      elapsed_sec?: unknown;
      elapsedSec?: unknown;
    };

    const text = typeof raw.text === "string" ? raw.text : "";
    const model =
      typeof raw.model === "string" && raw.model.length > 0
        ? raw.model
        : (body.model ?? session.activeModel ?? "vision-vlm");
    const width = typeof raw.width === "number" && Number.isFinite(raw.width) ? raw.width : 0;
    const height = typeof raw.height === "number" && Number.isFinite(raw.height) ? raw.height : 0;
    const elapsedSec =
      typeof raw.elapsed_sec === "number" && Number.isFinite(raw.elapsed_sec)
        ? raw.elapsed_sec
        : typeof raw.elapsedSec === "number" && Number.isFinite(raw.elapsedSec)
          ? raw.elapsedSec
          : 0;

    return {
      text,
      model,
      width,
      height,
      elapsedSec,
      session,
    };
  } finally {
    orchestrator.endServiceRequest(session.name);
  }
}

export async function runEmbeddings(
  orchestrator: Orchestrator,
  body: EmbeddingsParams,
): Promise<RunEmbeddingsResult> {
  const validString = typeof body.input === "string" && body.input.trim().length > 0;
  const validArray =
    Array.isArray(body.input) &&
    body.input.length > 0 &&
    body.input.every((item) => typeof item === "string");
  if (!validString && !validArray) {
    const e = new Error(
      "Missing required field: input (must be a non-empty string or array of strings).",
    ) as Error & { statusCode?: number; code?: string };
    e.statusCode = 400;
    e.code = "INVALID_EMBEDDINGS_INPUT";
    throw e;
  }

  const serviceParams = extractServiceModelParams(body.model);
  const session = await orchestrator.ensureService(body.recipeId ?? "embed-serve", {
    gpuPreferences: resolveGpuPreferences(body.gpu, body.gpuPreferences),
    ...(serviceParams ? { params: serviceParams } : {}),
  });

  if (!session.endpoint) {
    throw new Error(`Service session "${session.name}" has no active tunnel endpoint.`);
  }

  const upstreamBody: Record<string, unknown> = {
    input: body.input,
    ...(body.model ? { model: body.model } : {}),
    ...(body.encoding_format ? { encoding_format: body.encoding_format } : {}),
  };

  orchestrator.beginServiceRequest(session.name);
  try {
    const upstream = await fetch(`${session.endpoint.replace(/\/$/, "")}/v1/embeddings`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(upstreamBody),
      signal: AbortSignal.timeout(EMBEDDINGS_REQUEST_TIMEOUT_MS),
    });

    if (!upstream.ok) {
      const errText = await upstream.text().catch(() => "");
      throw new Error(
        `Upstream embeddings worker failed (${upstream.status}): ${errText || upstream.statusText}`,
      );
    }

    const payload = (await upstream.json()) as EmbeddingsResponse;
    return {
      ...payload,
      session,
    };
  } finally {
    orchestrator.endServiceRequest(session.name);
  }
}

export function createOpenAiProxyRouter(orchestrator: Orchestrator): Router {
  const router = express.Router();

  router.get("/models", (_req: Request, res: Response) => {
    const created = Math.floor(Date.now() / 1000);
    const recipes = orchestrator.listRecipes().filter((recipe) => recipe.kind === "service");
    const data = recipes.map((recipe) => ({
      id: recipe.id,
      object: "model",
      created,
      owned_by: "colab-forge",
      capability: recipe.capability,
      description: recipe.description,
    }));
    res.json({ object: "list", data });
  });

  router.post("/images/generations", async (req: Request, res: Response) => {
    try {
      const body = (req.body ?? {}) as GenerateImageParams;
      if (typeof body.prompt !== "string" || body.prompt.trim().length === 0) {
        res.status(400).json({
          error: {
            message: "Missing required field: prompt",
            type: "invalid_request_error",
          },
        });
        return;
      }
      const { payload } = await generateImageViaOrchestrator(orchestrator, body);
      res.status(200).json(payload);
    } catch (err) {
      sendOpenAiError(res, err);
    }
  });

  router.post("/audio/speech", async (req: Request, res: Response) => {
    try {
      const body = (req.body ?? {}) as GenerateSpeechParams;
      if (typeof body.input !== "string" || body.input.trim().length === 0) {
        res.status(400).json({
          error: {
            message: "Missing required field: input",
            type: "invalid_request_error",
          },
        });
        return;
      }
      const result = await generateSpeechViaOrchestrator(orchestrator, body);
      res.setHeader("Content-Type", result.contentType);
      res.setHeader("X-Colab-Forge-Local-Path", result.localPath);
      res.setHeader("X-Colab-Forge-Url", result.url);
      res.status(200).send(result.audioBuffer);
    } catch (err) {
      sendOpenAiError(res, err);
    }
  });

  const multipartRaw = express.raw({ type: "multipart/form-data", limit: "50mb" });
  router.post(
    "/audio/transcriptions",
    (req: Request, res: Response, next: NextFunction) => {
      multipartRaw(req, res, (err: unknown) => {
        if (err) {
          const status =
            err &&
            typeof err === "object" &&
            "status" in err &&
            typeof (err as { status?: unknown }).status === "number"
              ? (err as { status: number }).status
              : 400;
          res.status(status >= 400 && status < 500 ? status : 400).json({
            error: {
              message: `Malformed multipart/form-data request: ${err instanceof Error ? err.message : String(err)}`,
              type: "invalid_request_error",
              code: "INVALID_MULTIPART",
            },
          });
          return;
        }
        next();
      });
    },
    async (req: Request, res: Response) => {
      try {
        let params: TranscribeAudioParams;
        const contentType = req.headers["content-type"] ?? "";

        if (contentType.toLowerCase().includes("multipart/form-data")) {
          if (!Buffer.isBuffer(req.body) || req.body.byteLength === 0) {
            res.status(400).json({
              error: {
                message: "Empty or unreadable multipart/form-data request body.",
                type: "invalid_request_error",
                code: "INVALID_MULTIPART",
              },
            });
            return;
          }
          const bytes = new Uint8Array(req.body.buffer, req.body.byteOffset, req.body.byteLength);
          let formData: FormData;
          try {
            formData = await new globalThis.Response(bytes, {
              headers: { "content-type": contentType },
            }).formData();
          } catch (parseErr) {
            res.status(400).json({
              error: {
                message: `Malformed multipart/form-data payload: ${parseErr instanceof Error ? parseErr.message : String(parseErr)}`,
                type: "invalid_request_error",
                code: "INVALID_MULTIPART",
              },
            });
            return;
          }

          const fileEntry = formData.get("file");
          if (!fileEntry || typeof fileEntry === "string") {
            res.status(400).json({
              error: {
                message: "Missing required multipart field: file",
                type: "invalid_request_error",
              },
            });
            return;
          }

          const audioBuf = Buffer.from(await fileEntry.arrayBuffer());
          const filename =
            "name" in fileEntry && typeof fileEntry.name === "string" && fileEntry.name.length > 0
              ? sanitizeFilename(fileEntry.name)
              : "audio.wav";

          const getStringField = (key: string): string | undefined => {
            const val = formData.get(key);
            return typeof val === "string" && val.trim().length > 0 ? val.trim() : undefined;
          };

          params = {
            audio_base64: audioBuf.toString("base64"),
            filename,
            model: getStringField("model"),
            language: getStringField("language"),
            prompt: getStringField("prompt"),
            response_format: getStringField("response_format"),
          };
        } else {
          const body = (req.body ?? {}) as TranscribeAudioParams;
          const hasAudio =
            (typeof body.audio_base64 === "string" && body.audio_base64.trim().length > 0) ||
            (typeof body.audioBase64 === "string" && body.audioBase64.trim().length > 0) ||
            (typeof body.filePath === "string" && body.filePath.trim().length > 0) ||
            (typeof body.audioPath === "string" && body.audioPath.trim().length > 0);
          if (!hasAudio) {
            res.status(400).json({
              error: {
                message:
                  "Missing required audio input: provide multipart 'file', JSON 'audio_base64', or JSON 'filePath'.",
                type: "invalid_request_error",
              },
            });
            return;
          }
          params = body;
        }

        const result = await transcribeAudioViaOrchestrator(orchestrator, params);
        res.setHeader("X-Colab-Forge-Local-Path", result.localPath);
        res.setHeader("X-Colab-Forge-Url", result.url);
        if (result.isPlainText) {
          res
            .status(200)
            .setHeader("Content-Type", "text/plain; charset=utf-8")
            .send(result.payload.text);
          return;
        }
        res.status(200).json(result.payload);
      } catch (err) {
        sendOpenAiError(res, err);
      }
    },
  );

  router.post("/chat/completions", async (req: Request, res: Response) => {
    try {
      const body = (req.body ?? {}) as ChatCompletionParams;
      if (!Array.isArray(body.messages) || body.messages.length === 0) {
        res.status(400).json({
          error: {
            message: "Missing required field: messages",
            type: "invalid_request_error",
          },
        });
        return;
      }

      const { gpuPreferences, recipeId, ...upstreamBody } = body;
      const serviceParams = extractServiceModelParams(body.model);
      const session = await orchestrator.ensureService(recipeId ?? "llm-serve", {
        gpuPreferences,
        ...(serviceParams ? { params: serviceParams } : {}),
      });

      if (!session.endpoint) {
        throw new Error(`Service session "${session.name}" has no active tunnel endpoint.`);
      }

      const abort = new AbortController();
      const onResClose = () => {
        if (!res.writableEnded) {
          abort.abort();
        }
      };
      res.on("close", onResClose);

      orchestrator.beginServiceRequest(session.name);
      try {
        const upstream = await fetch(`${session.endpoint.replace(/\/$/, "")}/v1/chat/completions`, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify(upstreamBody),
          signal: abort.signal,
        });

        const contentType = upstream.headers.get("content-type") ?? "application/json";
        const isStream = upstreamBody.stream === true || contentType.includes("text/event-stream");

        if (!upstream.ok) {
          const errText = await upstream.text().catch(() => "");
          res.status(upstream.status).json({
            error: {
              message: errText || `Upstream LLM error (${upstream.status})`,
              type: "upstream_error",
            },
          });
          return;
        }

        if (isStream && upstream.body) {
          res.status(200);
          res.setHeader("Content-Type", "text/event-stream");
          res.setHeader("Cache-Control", "no-cache");
          res.setHeader("Connection", "keep-alive");
          res.flushHeaders?.();

          const reader = upstream.body.getReader();
          try {
            while (true) {
              const { done, value } = await reader.read();
              if (done) break;
              if (res.writableEnded || res.destroyed) break;
              res.write(Buffer.from(value));
            }
          } finally {
            reader.releaseLock();
            if (!res.writableEnded) {
              res.end();
            }
          }
          return;
        }

        const text = await upstream.text();
        res.status(upstream.status).setHeader("Content-Type", contentType).send(text);
      } finally {
        res.off("close", onResClose);
        orchestrator.endServiceRequest(session.name);
      }
    } catch (err) {
      if (res.headersSent) {
        if (!res.writableEnded) res.end();
        return;
      }
      sendOpenAiError(res, err);
    }
  });

  router.post("/embeddings", async (req: Request, res: Response) => {
    try {
      const body = (req.body ?? {}) as EmbeddingsParams;
      const validString = typeof body.input === "string" && body.input.trim().length > 0;
      const validArray =
        Array.isArray(body.input) &&
        body.input.length > 0 &&
        body.input.every((item) => typeof item === "string");
      if (!validString && !validArray) {
        res.status(400).json({
          error: {
            message: "Missing required field: input (non-empty string or array of strings)",
            type: "invalid_request_error",
          },
        });
        return;
      }
      const { session: _session, ...payload } = await runEmbeddings(orchestrator, body);
      res.status(200).json(payload);
    } catch (err) {
      sendOpenAiError(res, err);
    }
  });

  return router;
}
