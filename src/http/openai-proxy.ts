import { createWriteStream } from "node:fs";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";
import type { ReadableStream as NodeReadableStream } from "node:stream/web";
import express, { type NextFunction, type Request, type Response, type Router } from "express";
import { ulid } from "ulid";
import { z } from "zod";
import { CostGuardError } from "../core/cost-guard.js";
import type { Orchestrator } from "../core/orchestrator.js";
import { assertSafeLocalPath, sanitizeFilename } from "../core/path-safety.js";
import { redactSensitiveText } from "../core/secrets-store.js";
import { type Capability, type GpuTier, GpuTierSchema, type SessionRecord } from "../core/types.js";
import { ProviderError } from "../providers/base.js";
import {
  type FormattedKeepaliveError,
  KEEPALIVE_INTERVAL_MS,
  runWithKeepalive,
} from "./keepalive.js";

const GENERIC_MODEL_ALIASES = new Set([
  "llm-serve",
  "default",
  "image-flux",
  "flux",
  "dall-e-2",
  "dall-e-3",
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
  "text-embedding-3-large",
  "text-embedding-ada-002",
  "gpt-4",
  "gpt-4o",
  "gpt-4o-mini",
  "gpt-4-turbo",
  "gpt-3.5-turbo",
]);

const STANDARD_OPENAI_MODEL_ALIASES: ReadonlyArray<{
  id: string;
  capability: Capability;
  description: string;
}> = [
  {
    id: "whisper-1",
    capability: "stt",
    description: "OpenAI Whisper STT alias routed to the whisper-stt recipe.",
  },
  {
    id: "tts-1",
    capability: "tts",
    description: "OpenAI TTS alias routed to the voice-tts recipe.",
  },
  {
    id: "text-embedding-3-small",
    capability: "embeddings",
    description: "OpenAI Embeddings alias routed to the embed-serve recipe.",
  },
];

const SAFE_MODEL_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._:/-]{0,199}$/;

const IMAGE_REQUEST_TIMEOUT_MS = 5 * 60 * 1000;
const TTS_REQUEST_TIMEOUT_MS = 5 * 60 * 1000;
const STT_REQUEST_TIMEOUT_MS = 5 * 60 * 1000;
const CHAT_REQUEST_TIMEOUT_MS = 5 * 60 * 1000;
const MUSIC_REQUEST_TIMEOUT_MS = 5 * 60 * 1000;
const VIDEO_REQUEST_TIMEOUT_MS = 10 * 60 * 1000;
const VISION_REQUEST_TIMEOUT_MS = 5 * 60 * 1000;
const EMBEDDINGS_REQUEST_TIMEOUT_MS = 2 * 60 * 1000;

export function isValidModelId(value: string): boolean {
  const trimmed = value.trim();
  if (trimmed.length === 0 || trimmed.length > 200) return false;
  if (trimmed.startsWith("-")) return false;
  if (trimmed.includes("..")) return false;
  if (/\s/.test(trimmed)) return false;
  for (let i = 0; i < trimmed.length; i++) {
    const code = trimmed.charCodeAt(i);
    if (code < 0x20 || code === 0x7f) return false;
  }
  return SAFE_MODEL_ID_RE.test(trimmed);
}

const SafeModelIdSchema = z
  .string()
  .trim()
  .min(1, "model cannot be empty")
  .max(200, "model exceeds maximum length")
  .refine(isValidModelId, {
    message:
      'Invalid model identifier: must start with an alphanumeric character and contain only letters, digits, ".", "_", "-", "/", or ":" (no leading "-", whitespace, control chars, or shell metacharacters).',
  });

const SafeRecipeIdSchema = z
  .string()
  .trim()
  .min(1)
  .max(100)
  .regex(/^[a-zA-Z0-9][a-zA-Z0-9._-]*$/, "Invalid recipeId format");

const ImagesGenerationsBodySchema = z.object({
  prompt: z.string().trim().min(1, "Missing required field: prompt"),
  model: SafeModelIdSchema.optional(),
  size: z.string().trim().min(1).max(32).optional(),
  steps: z.number().int().positive().max(100).optional(),
  num_inference_steps: z.number().int().positive().max(100).optional(),
  seed: z.number().int().optional(),
  n: z.number().int().min(1).max(4).optional(),
  response_format: z.enum(["b64_json", "url"]).optional(),
  gpu: GpuTierSchema.optional(),
  gpuPreferences: z.array(GpuTierSchema).optional(),
  recipeId: SafeRecipeIdSchema.optional(),
});

const AudioSpeechBodySchema = z.object({
  input: z.string().trim().min(1, "Missing required field: input"),
  model: SafeModelIdSchema.optional(),
  voice: z.string().trim().min(1).max(128).optional(),
  speed: z.number().positive().max(4).optional(),
  response_format: z.enum(["wav", "mp3", "flac", "opus", "pcm"]).optional(),
  gpu: GpuTierSchema.optional(),
  gpuPreferences: z.array(GpuTierSchema).optional(),
  recipeId: SafeRecipeIdSchema.optional(),
});

const AudioTranscriptionsBodySchema = z.object({
  audio_base64: z.string().trim().min(1).optional(),
  audioBase64: z.string().trim().min(1).optional(),
  filePath: z.string().trim().min(1).optional(),
  audioPath: z.string().trim().min(1).optional(),
  filename: z.string().trim().min(1).max(255).optional(),
  model: SafeModelIdSchema.optional(),
  language: z.string().trim().min(1).max(32).optional(),
  prompt: z.string().max(4000).optional(),
  response_format: z.enum(["json", "text", "verbose_json", "srt", "vtt"]).optional(),
  gpu: GpuTierSchema.optional(),
  gpuPreferences: z.array(GpuTierSchema).optional(),
  recipeId: SafeRecipeIdSchema.optional(),
});

const ChatMessageSchema = z.looseObject({
  role: z.string().trim().min(1),
  content: z.union([z.string(), z.array(z.unknown()), z.null()]).optional(),
});

const SafeLoraNameSchema = z
  .string()
  .trim()
  .regex(
    /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$/,
    "Invalid loraName format (must start with alphanumeric and contain 1..64 alphanumeric/._- chars)",
  )
  .refine((v) => !v.includes(".."), 'Invalid loraName: cannot contain ".."');

const ReasoningEffortSchema = z.enum(["none", "minimal", "low", "medium", "high", "xhigh", "max"]);

const LlmBackendSchema = z.enum(["auto", "vllm", "tensorfold", "transformers"]);

const ChatCompletionsBodySchema = z.looseObject({
  messages: z.array(ChatMessageSchema).min(1, "Missing required field: messages"),
  model: SafeModelIdSchema.optional(),
  temperature: z.number().min(0).max(2).optional(),
  top_p: z.number().min(0).max(1).optional(),
  max_tokens: z.number().int().positive().max(131072).optional(),
  max_completion_tokens: z.number().int().positive().max(131072).optional(),
  stream: z.boolean().optional(),
  reasoning_effort: ReasoningEffortSchema.optional(),
  backend: LlmBackendSchema.optional(),
  gpu: GpuTierSchema.optional(),
  gpuPreferences: z.array(GpuTierSchema).optional(),
  recipeId: SafeRecipeIdSchema.optional(),
  loraPath: z.string().trim().min(1).optional(),
  loraName: SafeLoraNameSchema.optional(),
});

const EmbeddingDimensionsSchema = z.number().int().min(16).max(8192);

const EmbeddingsBodySchema = z.object({
  input: z.union([
    z.string().trim().min(1, "Missing required field: input"),
    z.array(z.string()).min(1, "Missing required field: input"),
  ]),
  model: SafeModelIdSchema.optional(),
  encoding_format: z.enum(["float", "base64"]).optional(),
  dimensions: EmbeddingDimensionsSchema.optional(),
  gpu: GpuTierSchema.optional(),
  gpuPreferences: z.array(GpuTierSchema).optional(),
  recipeId: SafeRecipeIdSchema.optional(),
});

function createStatusError(message: string, statusCode: number, code: string): Error {
  const err = new Error(message) as Error & { statusCode?: number; code?: string };
  err.statusCode = statusCode;
  err.code = code;
  return err;
}

function validateModelOption(model?: string): string | undefined {
  if (model === undefined) return undefined;
  const trimmed = model.trim();
  if (!isValidModelId(trimmed)) {
    throw createStatusError(
      `Invalid model identifier "${trimmed}": must start with an alphanumeric character and contain no whitespace, control characters, or shell metacharacters.`,
      400,
      "invalid_request_error",
    );
  }
  return trimmed;
}

function validateGpuOptions(gpu?: GpuTier, gpuPreferences?: GpuTier[]): GpuTier[] | undefined {
  if (gpuPreferences !== undefined) {
    const parsed = z.array(GpuTierSchema).safeParse(gpuPreferences);
    if (!parsed.success) {
      throw createStatusError(
        `Invalid gpuPreferences: ${parsed.error.issues.map((i) => i.message).join("; ")}`,
        400,
        "invalid_request_error",
      );
    }
    if (parsed.data.length > 0) {
      return parsed.data;
    }
  }
  if (gpu !== undefined) {
    const parsed = GpuTierSchema.safeParse(gpu);
    if (!parsed.success) {
      throw createStatusError(`Invalid gpu tier: "${String(gpu)}"`, 400, "invalid_request_error");
    }
    return [parsed.data];
  }
  return undefined;
}

function resolveAllowedRecipeId(
  orchestrator: Orchestrator,
  requestedRecipeId: string | undefined,
  defaultRecipeId: string,
  expectedCapability: Capability,
): string {
  if (!requestedRecipeId) {
    return defaultRecipeId;
  }
  const trimmed = requestedRecipeId.trim();
  if (trimmed === defaultRecipeId) {
    return defaultRecipeId;
  }
  const matched = orchestrator.listRecipes().find((r) => r.id === trimmed);
  if (!matched || matched.kind !== "service" || matched.capability !== expectedCapability) {
    throw createStatusError(
      `Recipe "${trimmed}" is not permitted for capability "${expectedCapability}".`,
      400,
      "INVALID_RECIPE_ID",
    );
  }
  return trimmed;
}

function createUpstreamError(
  workerLabel: string,
  upstream: globalThis.Response,
  errText: string,
  extraSecrets: string[],
): Error {
  const safeErr = redactSensitiveText(
    errText || upstream.statusText || "Upstream error",
    extraSecrets,
  );
  const status = upstream.status;
  let statusCode = 502;
  if (status === 400 || status === 422 || status === 503 || status === 504) {
    statusCode = status;
  } else if (status >= 400 && status < 500) {
    statusCode = status;
  }
  const code = status === 503 ? "GPU_OOM" : status === 504 ? "UPSTREAM_TIMEOUT" : "UPSTREAM_ERROR";
  return createStatusError(
    `Upstream ${workerLabel} worker failed (${status}): ${safeErr}`,
    statusCode,
    code,
  );
}

function isTimeoutOrAbortError(err: unknown): boolean {
  if (!err || typeof err !== "object") return false;
  const name = "name" in err ? String((err as { name?: unknown }).name) : "";
  return name === "TimeoutError" || name === "AbortError";
}

async function waitForDrain(res: Response): Promise<boolean> {
  if (res.writableEnded || res.destroyed) return false;
  return new Promise<boolean>((resolve) => {
    const onDrain = () => {
      cleanup();
      resolve(true);
    };
    const onClose = () => {
      cleanup();
      resolve(false);
    };
    const cleanup = () => {
      res.off("drain", onDrain);
      res.off("close", onClose);
      res.off("error", onClose);
    };
    res.once("drain", onDrain);
    res.once("close", onClose);
    res.once("error", onClose);
  });
}

async function writeUpstreamBodyToFile(
  upstream: globalThis.Response,
  localPath: string,
): Promise<void> {
  if (upstream.body) {
    await pipeline(
      Readable.fromWeb(upstream.body as unknown as NodeReadableStream),
      createWriteStream(localPath),
    );
    return;
  }
  const bytes = Buffer.from(await upstream.arrayBuffer());
  await writeFile(localPath, bytes);
}

function extractServiceModelParams(model?: string): Record<string, unknown> | undefined {
  const trimmed = typeof model === "string" ? model.trim() : "";
  if (!trimmed || GENERIC_MODEL_ALIASES.has(trimmed.toLowerCase())) {
    return undefined;
  }
  return { model: trimmed };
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
  gpu?: GpuTier;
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
  gpu?: GpuTier;
  gpuPreferences?: GpuTier[];
  recipeId?: string;
  [key: string]: unknown;
}

export type ReasoningEffort = z.infer<typeof ReasoningEffortSchema>;
export type LlmBackend = z.infer<typeof LlmBackendSchema>;

export interface ChatCompletionParams {
  messages: Array<{ role: string; content?: string | unknown[] | null; [key: string]: unknown }>;
  model?: string;
  temperature?: number;
  max_tokens?: number;
  stream?: boolean;
  reasoning_effort?: ReasoningEffort;
  backend?: LlmBackend;
  gpu?: GpuTier;
  gpuPreferences?: GpuTier[];
  recipeId?: string;
  loraPath?: string;
  loraName?: string;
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
  gpu?: GpuTier;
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
  wavBuffer?: Buffer;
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
  mp4Buffer?: Buffer;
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
  mimeType?: string;
  mime_type?: string;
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
  dimensions?: number;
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

function formatOpenAiErrorDetails(
  err: unknown,
  orchestrator: Orchestrator,
): FormattedKeepaliveError & { type: string } {
  const extraSecrets = orchestrator.secretsStore.getLoadedValues();

  if (err instanceof z.ZodError) {
    const summary = err.issues
      .map((issue) =>
        issue.path.length > 0 ? `${issue.path.join(".")}: ${issue.message}` : issue.message,
      )
      .join("; ");
    return {
      status: 400,
      type: "invalid_request_error",
      code: "invalid_request_error",
      error: redactSensitiveText(summary || "Invalid request parameters", extraSecrets),
    };
  }
  if (err instanceof CostGuardError) {
    return {
      status: 402,
      type: "cost_guard_error",
      code: err.code,
      error: redactSensitiveText(err.message, extraSecrets),
    };
  }
  if (err instanceof ProviderError) {
    const status = err.httpStatus ?? (err.retryable ? 503 : 502);
    return {
      status,
      type: status === 409 ? "conflict_error" : "provider_error",
      code: err.code,
      error: redactSensitiveText(err.message, extraSecrets),
    };
  }
  if (isTimeoutOrAbortError(err)) {
    return {
      status: 504,
      type: "server_error",
      code: "UPSTREAM_TIMEOUT",
      error: redactSensitiveText(
        err instanceof Error ? err.message : "Upstream worker timed out",
        extraSecrets,
      ),
    };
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
          : statusCode === 503
            ? "GPU_OOM"
            : "invalid_request_error";
    const message = redactSensitiveText(
      err instanceof Error ? err.message : String(err),
      extraSecrets,
    );
    return {
      status: statusCode,
      type:
        statusCode === 409
          ? "conflict_error"
          : statusCode >= 400 && statusCode < 500
            ? "invalid_request_error"
            : "server_error",
      code,
      error: message,
    };
  }
  const errCode =
    err &&
    typeof err === "object" &&
    "code" in err &&
    typeof (err as { code?: unknown }).code === "string"
      ? (err as { code: string }).code
      : undefined;
  const message = redactSensitiveText(
    err instanceof Error ? err.message : String(err),
    extraSecrets,
  );
  if (
    errCode === "SESSION_BUSY" ||
    errCode === "SERVICE_BUSY" ||
    errCode === "MODEL_SWITCH_CONFLICT" ||
    /busy.*(?:another|different)\s+model|in-flight.*model|cannot switch model while/i.test(message)
  ) {
    return {
      status: 409,
      type: "conflict_error",
      code: errCode ?? "session_busy",
      error: message,
    };
  }
  return {
    status: 500,
    type: "server_error",
    code: "internal_error",
    error: message,
  };
}

function sendOpenAiError(res: Response, err: unknown, orchestrator: Orchestrator): void {
  const details = formatOpenAiErrorDetails(err, orchestrator);
  res.status(details.status).json({
    error: {
      message: details.error,
      type: details.type,
      code: details.code,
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
  const validatedModel = validateModelOption(body.model);
  const resolvedGpuPreferences = validateGpuOptions(body.gpu, body.gpuPreferences);
  const targetRecipeId = resolveAllowedRecipeId(orchestrator, body.recipeId, "image-flux", "image");

  const { gpu: _gpu, gpuPreferences: _gpuPrefs, recipeId: _recipeId, ...restBody } = body;
  const clampedSteps = clampSteps(restBody.num_inference_steps ?? restBody.steps);
  const upstreamBody: Record<string, unknown> = {
    ...restBody,
    ...(validatedModel !== undefined ? { model: validatedModel } : {}),
    ...(clampedSteps !== undefined
      ? { steps: clampedSteps, num_inference_steps: clampedSteps }
      : {}),
  };
  const serviceParams = extractServiceModelParams(validatedModel);
  const session = await orchestrator.ensureService(targetRecipeId, {
    gpuPreferences: resolvedGpuPreferences,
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
      signal: AbortSignal.timeout(IMAGE_REQUEST_TIMEOUT_MS),
    });

    if (!upstream.ok) {
      const errText = await upstream.text().catch(() => "");
      throw createUpstreamError(
        "image",
        upstream,
        errText,
        orchestrator.secretsStore.getLoadedValues(),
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
        } else {
          // Never trust unvalidated external URLs or arbitrary local paths from upstream workers.
          item.local_path = undefined;
          if (typeof item.url !== "string" || !item.url.startsWith("/outputs/")) {
            item.url = undefined;
          }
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
  const validatedModel = validateModelOption(body.model);
  const resolvedGpuPreferences = validateGpuOptions(body.gpu, body.gpuPreferences);
  const targetRecipeId = resolveAllowedRecipeId(orchestrator, body.recipeId, "voice-tts", "tts");

  const { gpu: _gpu, gpuPreferences: _gpuPrefs, recipeId: _recipeId, ...upstreamBody } = body;
  const serviceParams = extractServiceModelParams(validatedModel);
  const session = await orchestrator.ensureService(targetRecipeId, {
    gpuPreferences: resolvedGpuPreferences,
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
      body: JSON.stringify({
        ...upstreamBody,
        ...(validatedModel !== undefined ? { model: validatedModel } : {}),
      }),
      signal: AbortSignal.timeout(TTS_REQUEST_TIMEOUT_MS),
    });

    if (!upstream.ok) {
      const errText = await upstream.text().catch(() => "");
      throw createUpstreamError(
        "TTS",
        upstream,
        errText,
        orchestrator.secretsStore.getLoadedValues(),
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
  const validatedModel = validateModelOption(body.model);
  const resolvedGpuPreferences = validateGpuOptions(body.gpu, body.gpuPreferences);
  const targetRecipeId = resolveAllowedRecipeId(orchestrator, body.recipeId, "llm-serve", "llm");

  const {
    gpu: _gpu,
    gpuPreferences: _gpuPrefs,
    recipeId: _recipeId,
    backend,
    loraPath,
    loraName,
    ...upstreamBody
  } = body;
  const validatedBackend = backend !== undefined ? LlmBackendSchema.parse(backend) : undefined;
  if (upstreamBody.reasoning_effort !== undefined) {
    ReasoningEffortSchema.parse(upstreamBody.reasoning_effort);
  }
  const validatedLoraName = loraName ? SafeLoraNameSchema.parse(loraName) : undefined;
  const effectiveLoraName = loraPath ? (validatedLoraName ?? "lora-adapter") : undefined;
  const baseServiceParams = extractServiceModelParams(validatedModel);
  const serviceParams: Record<string, unknown> = {
    ...(baseServiceParams ?? {}),
    ...(validatedBackend ? { backend: validatedBackend } : {}),
    ...(loraPath ? { loraPath: loraPath.trim(), loraName: effectiveLoraName } : {}),
  };
  const session = await orchestrator.ensureService(targetRecipeId, {
    gpuPreferences: resolvedGpuPreferences,
    ...(Object.keys(serviceParams).length > 0 ? { params: serviceParams } : {}),
  });

  if (!session.endpoint) {
    throw new Error(`Service session "${session.name}" has no active tunnel endpoint.`);
  }

  orchestrator.beginServiceRequest(session.name);
  try {
    const upstreamModel = effectiveLoraName ?? validatedModel;
    const upstream = await fetch(`${session.endpoint.replace(/\/$/, "")}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        ...upstreamBody,
        ...(upstreamModel !== undefined ? { model: upstreamModel } : {}),
        stream: false,
      }),
      signal: AbortSignal.timeout(CHAT_REQUEST_TIMEOUT_MS),
    });

    if (!upstream.ok) {
      const errText = await upstream.text().catch(() => "");
      throw createUpstreamError(
        "LLM",
        upstream,
        errText,
        orchestrator.secretsStore.getLoadedValues(),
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
  const validatedModel = validateModelOption(body.model);
  const resolvedGpuPreferences = validateGpuOptions(body.gpu, body.gpuPreferences);
  const targetRecipeId = resolveAllowedRecipeId(orchestrator, body.recipeId, "whisper-stt", "stt");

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
      throw createStatusError(
        `Unable to read audio file "${localSourcePath}": ${err instanceof Error ? err.message : String(err)}`,
        400,
        "INVALID_AUDIO_FILE",
      );
    }
  }

  if (!audioBase64 || audioBase64.trim().length === 0) {
    throw createStatusError(
      "Missing required audio input: provide multipart 'file', JSON 'audio_base64', or JSON 'filePath'.",
      400,
      "MISSING_AUDIO",
    );
  }

  const resolvedFilename =
    filename && filename.trim().length > 0 ? sanitizeFilename(filename.trim()) : "audio.wav";
  const serviceParams = extractServiceModelParams(validatedModel);
  const session = await orchestrator.ensureService(targetRecipeId, {
    gpuPreferences: resolvedGpuPreferences,
    ...(serviceParams ? { params: serviceParams } : {}),
  });

  if (!session.endpoint) {
    throw new Error(`Service session "${session.name}" has no active tunnel endpoint.`);
  }

  const upstreamPayload: Record<string, unknown> = {
    audio_base64: audioBase64,
    filename: resolvedFilename,
    ...(validatedModel ? { model: validatedModel } : {}),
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
      signal: AbortSignal.timeout(STT_REQUEST_TIMEOUT_MS),
    });

    if (!upstream.ok) {
      const errText = await upstream.text().catch(() => "");
      throw createUpstreamError(
        "STT",
        upstream,
        errText,
        orchestrator.secretsStore.getLoadedValues(),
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
      ...(validatedModel ? { model: validatedModel } : {}),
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
    throw createStatusError("Missing required field: prompt", 400, "MISSING_PROMPT");
  }

  const validatedModel = validateModelOption(body.model);
  const resolvedGpuPreferences = validateGpuOptions(body.gpu, body.gpuPreferences);
  const targetRecipeId = resolveAllowedRecipeId(orchestrator, body.recipeId, "music-gen", "music");

  const serviceParams = extractServiceModelParams(validatedModel);
  const session = await orchestrator.ensureService(targetRecipeId, {
    gpuPreferences: resolvedGpuPreferences,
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
      throw createUpstreamError(
        "music",
        upstream,
        errText,
        orchestrator.secretsStore.getLoadedValues(),
      );
    }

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
    await writeUpstreamBodyToFile(upstream, localPath);
    const url = `/outputs/music/${filename}`;

    return {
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
    throw createStatusError("Missing required field: prompt", 400, "MISSING_PROMPT");
  }

  const validatedModel = validateModelOption(body.model);
  const resolvedGpuPreferences = validateGpuOptions(body.gpu, body.gpuPreferences);
  const targetRecipeId = resolveAllowedRecipeId(orchestrator, body.recipeId, "video-gen", "video");

  const serviceParams = extractServiceModelParams(validatedModel);
  const session = await orchestrator.ensureService(targetRecipeId, {
    gpuPreferences: resolvedGpuPreferences,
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
      throw createUpstreamError(
        "video",
        upstream,
        errText,
        orchestrator.secretsStore.getLoadedValues(),
      );
    }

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
    await writeUpstreamBodyToFile(upstream, localPath);
    const url = `/outputs/videos/${filename}`;

    return {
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
  const validatedModel = validateModelOption(body.model);
  const resolvedGpuPreferences = validateGpuOptions(body.gpu, body.gpuPreferences);
  const targetRecipeId = resolveAllowedRecipeId(
    orchestrator,
    body.recipeId,
    "vision-vlm",
    "vision",
  );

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
      throw createStatusError(
        `Unable to read image file "${rawPath}": ${err instanceof Error ? err.message : String(err)}`,
        400,
        "INVALID_IMAGE_FILE",
      );
    }
  }

  if (!imageBase64 || imageBase64.trim().length === 0) {
    throw createStatusError(
      "Missing required image input: provide 'imageBase64'/'image_base64' or 'imagePath'/'image_path'.",
      400,
      "MISSING_IMAGE",
    );
  }

  const serviceParams = extractServiceModelParams(validatedModel);
  const session = await orchestrator.ensureService(targetRecipeId, {
    gpuPreferences: resolvedGpuPreferences,
    ...(serviceParams ? { params: serviceParams } : {}),
  });

  if (!session.endpoint) {
    throw new Error(`Service session "${session.name}" has no active tunnel endpoint.`);
  }

  const maxTokens = body.max_tokens ?? body.maxTokens;
  const mimeType = body.mimeType ?? body.mime_type;
  const upstreamBody: Record<string, unknown> = {
    image_base64: imageBase64,
    ...(mimeType ? { mime_type: mimeType } : {}),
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
      throw createUpstreamError(
        "vision",
        upstream,
        errText,
        orchestrator.secretsStore.getLoadedValues(),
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
        : (validatedModel ?? session.activeModel ?? "vision-vlm");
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
    throw createStatusError(
      "Missing required field: input (must be a non-empty string or array of strings).",
      400,
      "INVALID_EMBEDDINGS_INPUT",
    );
  }

  const validatedModel = validateModelOption(body.model);
  const resolvedGpuPreferences = validateGpuOptions(body.gpu, body.gpuPreferences);
  const targetRecipeId = resolveAllowedRecipeId(
    orchestrator,
    body.recipeId,
    "embed-serve",
    "embeddings",
  );

  const serviceParams = extractServiceModelParams(validatedModel);
  const session = await orchestrator.ensureService(targetRecipeId, {
    gpuPreferences: resolvedGpuPreferences,
    ...(serviceParams ? { params: serviceParams } : {}),
  });

  if (!session.endpoint) {
    throw new Error(`Service session "${session.name}" has no active tunnel endpoint.`);
  }

  const validatedDimensions =
    body.dimensions !== undefined ? EmbeddingDimensionsSchema.parse(body.dimensions) : undefined;
  const upstreamBody: Record<string, unknown> = {
    input: body.input,
    ...(validatedModel ? { model: validatedModel } : {}),
    ...(body.encoding_format ? { encoding_format: body.encoding_format } : {}),
    ...(validatedDimensions !== undefined ? { dimensions: validatedDimensions } : {}),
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
      throw createUpstreamError(
        "embeddings",
        upstream,
        errText,
        orchestrator.secretsStore.getLoadedValues(),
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
    const seen = new Set<string>();
    const data: Array<{
      id: string;
      object: "model";
      created: number;
      owned_by: string;
      capability: Capability;
      description: string;
      active?: boolean;
      recipe?: string;
    }> = [];

    for (const recipe of recipes) {
      if (seen.has(recipe.id)) continue;
      seen.add(recipe.id);
      data.push({
        id: recipe.id,
        object: "model",
        created,
        owned_by: "colab-forge",
        capability: recipe.capability,
        description: recipe.description,
      });
    }

    const recipeById = new Map(recipes.map((r) => [r.id, r]));
    for (const session of orchestrator.listSessions()) {
      const activeModel = session.activeModel?.trim();
      if (!activeModel || seen.has(activeModel)) continue;
      seen.add(activeModel);
      const recipe = recipeById.get(session.recipeId);
      data.push({
        id: activeModel,
        object: "model",
        created,
        owned_by: "colab-forge",
        capability: recipe?.capability ?? "custom",
        description: `Loaded on warm ${session.recipeId} session (${session.gpu})`,
        active: true,
        recipe: session.recipeId,
      });
    }

    for (const alias of STANDARD_OPENAI_MODEL_ALIASES) {
      if (seen.has(alias.id)) continue;
      seen.add(alias.id);
      data.push({
        id: alias.id,
        object: "model",
        created,
        owned_by: "colab-forge",
        capability: alias.capability,
        description: alias.description,
      });
    }

    res.json({ object: "list", data });
  });

  const formatKeepaliveErr = (err: unknown): FormattedKeepaliveError => {
    const details = formatOpenAiErrorDetails(err, orchestrator);
    return { status: details.status, code: details.code, error: details.error };
  };

  router.post("/images/generations", async (req: Request, res: Response) => {
    try {
      const parsed = ImagesGenerationsBodySchema.parse(req.body ?? {});
      resolveAllowedRecipeId(orchestrator, parsed.recipeId, "image-flux", "image");
      const handled = await runWithKeepalive(
        req,
        res,
        async () => {
          const { payload } = await generateImageViaOrchestrator(orchestrator, parsed);
          return payload;
        },
        formatKeepaliveErr,
      );
      if (handled) return;
      const { payload } = await generateImageViaOrchestrator(orchestrator, parsed);
      res.status(200).json(payload);
    } catch (err) {
      sendOpenAiError(res, err, orchestrator);
    }
  });

  router.post("/audio/speech", async (req: Request, res: Response) => {
    try {
      const parsed = AudioSpeechBodySchema.parse(req.body ?? {});
      resolveAllowedRecipeId(orchestrator, parsed.recipeId, "voice-tts", "tts");
      const handled = await runWithKeepalive(
        req,
        res,
        async () => {
          const result = await generateSpeechViaOrchestrator(orchestrator, parsed);
          return {
            url: result.url,
            localPath: result.localPath,
            contentType: result.contentType,
            sizeBytes: result.audioBuffer.length,
            audioBase64: result.audioBuffer.toString("base64"),
          };
        },
        formatKeepaliveErr,
      );
      if (handled) return;
      const result = await generateSpeechViaOrchestrator(orchestrator, parsed);
      res.setHeader("Content-Type", result.contentType);
      res.setHeader("X-Colab-Forge-Local-Path", result.localPath);
      res.setHeader("X-Colab-Forge-Url", result.url);
      res.status(200).send(result.audioBuffer);
    } catch (err) {
      sendOpenAiError(res, err, orchestrator);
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

          const rawMultipartParams = {
            audio_base64: audioBuf.toString("base64"),
            filename,
            model: getStringField("model"),
            language: getStringField("language"),
            prompt: getStringField("prompt"),
            response_format: getStringField("response_format"),
            gpu: getStringField("gpu"),
          };
          params = AudioTranscriptionsBodySchema.parse(rawMultipartParams);
        } else {
          const parsed = AudioTranscriptionsBodySchema.parse(req.body ?? {});
          const hasAudio = Boolean(
            parsed.audio_base64 || parsed.audioBase64 || parsed.filePath || parsed.audioPath,
          );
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
          params = parsed;
        }

        resolveAllowedRecipeId(orchestrator, params.recipeId, "whisper-stt", "stt");
        const handled = await runWithKeepalive(
          req,
          res,
          async () => {
            const result = await transcribeAudioViaOrchestrator(orchestrator, params);
            return result.payload;
          },
          formatKeepaliveErr,
        );
        if (handled) return;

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
        sendOpenAiError(res, err, orchestrator);
      }
    },
  );

  router.post("/chat/completions", async (req: Request, res: Response) => {
    let preBootKeepAlive: NodeJS.Timeout | null = null;
    const clearPreBootKeepAlive = () => {
      if (preBootKeepAlive) {
        clearInterval(preBootKeepAlive);
        preBootKeepAlive = null;
      }
    };

    try {
      const parsed = ChatCompletionsBodySchema.parse(req.body ?? {});
      const { gpu, gpuPreferences, recipeId, backend, loraPath, loraName, ...upstreamBody } =
        parsed;
      const targetRecipeId = resolveAllowedRecipeId(orchestrator, recipeId, "llm-serve", "llm");
      const resolvedGpuPreferences = validateGpuOptions(gpu, gpuPreferences);
      const effectiveLoraName = loraPath ? loraName?.trim() || "lora-adapter" : undefined;
      const baseServiceParams = extractServiceModelParams(parsed.model);
      const serviceParams: Record<string, unknown> = {
        ...(baseServiceParams ?? {}),
        ...(backend ? { backend } : {}),
        ...(loraPath ? { loraPath, loraName: effectiveLoraName } : {}),
      };

      const abort = new AbortController();
      const onResClose = () => {
        clearPreBootKeepAlive();
        if (!res.writableEnded) {
          abort.abort();
        }
      };
      res.on("close", onResClose);

      const wantsSse = upstreamBody.stream === true;
      if (wantsSse) {
        res.status(200);
        res.setHeader("Content-Type", "text/event-stream; charset=utf-8");
        res.setHeader("Cache-Control", "no-cache, no-transform");
        res.setHeader("Connection", "keep-alive");
        res.setHeader("X-Accel-Buffering", "no");
        res.flushHeaders?.();
        if (!res.writableEnded && !res.destroyed) {
          res.write(": keepalive\n\n");
        }
        preBootKeepAlive = setInterval(() => {
          if (!res.writableEnded && !res.destroyed) {
            res.write(": keepalive\n\n");
          }
        }, KEEPALIVE_INTERVAL_MS);
        preBootKeepAlive.unref();
      }

      try {
        const session = await orchestrator.ensureService(targetRecipeId, {
          gpuPreferences: resolvedGpuPreferences,
          ...(Object.keys(serviceParams).length > 0 ? { params: serviceParams } : {}),
        });

        if (!session.endpoint) {
          throw new Error(`Service session "${session.name}" has no active tunnel endpoint.`);
        }

        const upstreamSignal = AbortSignal.any([
          abort.signal,
          AbortSignal.timeout(CHAT_REQUEST_TIMEOUT_MS),
        ]);

        const forwardedBody: Record<string, unknown> = {
          ...upstreamBody,
          ...(effectiveLoraName ? { model: effectiveLoraName } : {}),
        };

        orchestrator.beginServiceRequest(session.name);
        try {
          const upstream = await fetch(
            `${session.endpoint.replace(/\/$/, "")}/v1/chat/completions`,
            {
              method: "POST",
              headers: { "content-type": "application/json" },
              body: JSON.stringify(forwardedBody),
              signal: upstreamSignal,
            },
          );

          clearPreBootKeepAlive();

          const contentType = upstream.headers.get("content-type") ?? "application/json";
          const isStream = wantsSse || contentType.includes("text/event-stream");

          if (!upstream.ok) {
            const errText = await upstream.text().catch(() => "");
            const safeErr = redactSensitiveText(
              errText || `Upstream LLM error (${upstream.status})`,
              orchestrator.secretsStore.getLoadedValues(),
            );
            const status =
              upstream.status === 400 ||
              upstream.status === 422 ||
              upstream.status === 503 ||
              upstream.status === 504 ||
              (upstream.status >= 400 && upstream.status < 500)
                ? upstream.status
                : 502;
            const code =
              upstream.status === 503
                ? "GPU_OOM"
                : upstream.status === 504
                  ? "UPSTREAM_TIMEOUT"
                  : "UPSTREAM_ERROR";

            if (res.headersSent) {
              if (!res.writableEnded && !res.destroyed) {
                res.write(
                  `data: ${JSON.stringify({
                    error: { message: safeErr, type: "api_error", code, status },
                  })}\n\n`,
                );
                res.end();
              }
              return;
            }

            res.status(status).json({
              error: {
                message: safeErr,
                type: status >= 400 && status < 500 ? "invalid_request_error" : "upstream_error",
                code,
              },
            });
            return;
          }

          if (isStream && upstream.body) {
            if (!res.headersSent) {
              res.status(200);
              res.setHeader("Content-Type", "text/event-stream; charset=utf-8");
              res.setHeader("Cache-Control", "no-cache, no-transform");
              res.setHeader("Connection", "keep-alive");
              res.setHeader("X-Accel-Buffering", "no");
              res.flushHeaders?.();
            }

            const reader = upstream.body.getReader();
            try {
              while (true) {
                const { done, value } = await reader.read();
                if (done) break;
                if (res.writableEnded || res.destroyed) break;
                const chunk = Buffer.from(value.buffer, value.byteOffset, value.byteLength);
                if (!res.write(chunk)) {
                  const drained = await waitForDrain(res);
                  if (!drained) break;
                }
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
          if (res.headersSent) {
            if (!res.writableEnded && !res.destroyed) {
              res.write(`data: ${text}\n\ndata: [DONE]\n\n`);
              res.end();
            }
            return;
          }
          res.status(upstream.status).setHeader("Content-Type", contentType).send(text);
        } finally {
          orchestrator.endServiceRequest(session.name);
        }
      } finally {
        clearPreBootKeepAlive();
        res.off("close", onResClose);
      }
    } catch (err) {
      clearPreBootKeepAlive();
      if (res.headersSent) {
        if (!res.writableEnded && !res.destroyed) {
          const details = formatOpenAiErrorDetails(err, orchestrator);
          res.write(
            `data: ${JSON.stringify({
              error: { message: details.error, type: "api_error", code: details.code },
            })}\n\n`,
          );
          res.end();
        }
        return;
      }
      sendOpenAiError(res, err, orchestrator);
    }
  });

  router.post("/embeddings", async (req: Request, res: Response) => {
    try {
      const parsed = EmbeddingsBodySchema.parse(req.body ?? {});
      resolveAllowedRecipeId(orchestrator, parsed.recipeId, "embed-serve", "embeddings");
      const handled = await runWithKeepalive(
        req,
        res,
        async () => {
          const { session: _session, ...payload } = await runEmbeddings(orchestrator, parsed);
          return payload;
        },
        formatKeepaliveErr,
      );
      if (handled) return;
      const { session: _session, ...payload } = await runEmbeddings(orchestrator, parsed);
      res.status(200).json(payload);
    } catch (err) {
      sendOpenAiError(res, err, orchestrator);
    }
  });

  return router;
}
