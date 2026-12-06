import { type Dirent, createReadStream, existsSync } from "node:fs";
import { readFile, readdir, stat } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import express, { type NextFunction, type Request, type Response, type Router } from "express";
import { z } from "zod";
import {
  CONNECT_CLIENTS,
  type ConnectClientId,
  applyClientConnect,
  inspectClientStatusAsync,
  invalidateClientStatusCache,
  isConnectClientId,
} from "../cli/connect.js";
import { CostGuardError } from "../core/cost-guard.js";
import type { JobEvent, Orchestrator } from "../core/orchestrator.js";
import {
  type SafePathResult,
  assertSafeLocalPath,
  isSafeOutputExtension,
} from "../core/path-safety.js";
import { SECRET_NAME_RE, redactSensitiveText } from "../core/secrets-store.js";
import {
  CostPolicySchema,
  DEFAULT_DAEMON_HOST,
  DEFAULT_DAEMON_PORT,
  GpuTierSchema,
  type JobState,
} from "../core/types.js";
import { ProviderError } from "../providers/base.js";
import { type FormattedKeepaliveError, runWithKeepalive } from "./keepalive.js";
import { runMusicGeneration, runVideoGeneration, runVisionAnalysis } from "./openai-proxy.js";
import { getAppVersion } from "./version.js";

export interface ApiAuthOptions {
  authRequired: boolean;
  cookieName: string;
  sessionCookieValue: string;
  verifyToken: (token: string) => boolean;
  isAuthenticated: (req: Request) => boolean;
}

export interface ApiRouterOptions {
  version?: string;
  port?: number;
  auth?: ApiAuthOptions;
}

type SessionLogsResult = { sessionName: string; lines: string[]; truncated: boolean };
type JobArtifactsListResult = {
  jobId: string;
  artifactsDir: string;
  isLoraAdapter: boolean;
  files: Array<{ path: string; sizeBytes: number; mtimeIso: string }>;
};
type ResolvedJobArtifactFile = { realPath: string; sizeBytes: number; fileName: string };
type OrchestratorWithWave2 = Orchestrator & {
  getSessionLogs?: (sessionName: string, lines?: number) => Promise<SessionLogsResult>;
  listJobArtifacts?: (jobId: string) => Promise<JobArtifactsListResult>;
  resolveJobArtifactFile?: (jobId: string, relPath: string) => Promise<ResolvedJobArtifactFile>;
};

const AuthSessionBodySchema = z.object({
  token: z.string().min(1),
});

const MAX_TOTAL_SSE_CLIENTS = 100;
const MAX_JOB_SSE_CLIENTS = 20;
const MAX_EXTEND_SECONDS = 3600;
const MAX_SAFE_IDLE_SEC = 7200;
const MIN_SAFE_IDLE_SEC = 30;
const MIN_SAFE_BALANCE_FLOOR_CU = 1;
const MAX_SAFE_BALANCE_FLOOR_CU = 10_000;
const MIN_SAFE_MAX_SESSION_CU = 0.5;
const MAX_SAFE_MAX_SESSION_CU = 200;
const STAT_CONCURRENCY = 16;
const MAX_LOCAL_DATASET_BYTES = 500 * 1024 * 1024;
const MAX_WHOLE_JSON_BYTES = 50 * 1024 * 1024;

function isUnsafePolicyAllowed(): boolean {
  return process.env.COLAB_FORGE_ALLOW_UNSAFE_POLICY === "1";
}

function isTrustRemoteCodeAllowed(): boolean {
  return process.env.COLAB_FORGE_ALLOW_TRUST_REMOTE_CODE === "1";
}

function createHttpError(message: string, statusCode: number, code?: string): Error {
  const err = new Error(message) as Error & { statusCode?: number; code?: string };
  err.statusCode = statusCode;
  if (code) err.code = code;
  return err;
}

export function sanitizeUsageError(raw: string | undefined): string | undefined {
  if (!raw) return undefined;
  if (
    /enter the authorization code|to authorize colab-cli,\s*visit this url|accounts\.google\.com\/o\/oauth2/i.test(
      raw,
    )
  ) {
    return "Colab not signed in — run `colab login`";
  }
  return raw;
}

const MAX_PROVISION_WAIT_MS = 30 * 60 * 1000;

const StartSessionBodySchema = z.object({
  gpuPreferences: z.array(GpuTierSchema).optional(),
  highMem: z.boolean().optional(),
  params: z.record(z.string(), z.unknown()).optional(),
  idleTimeoutSec: z.number().int().nonnegative().optional(),
  waitOnBusy: z.boolean().optional(),
  maxWaitMs: z.number().int().min(1_000).max(MAX_PROVISION_WAIT_MS).optional(),
});

const ExtendSessionBodySchema = z.object({
  extraSeconds: z.number().int().positive().max(MAX_EXTEND_SECONDS).optional(),
});

const SubmitJobBodySchema = z.object({
  recipeId: z.string().min(1),
  params: z.record(z.string(), z.unknown()).default({}),
  gpuPreferences: z.array(GpuTierSchema).optional(),
  highMem: z.boolean().optional(),
  keepAlive: z.boolean().optional(),
  waitOnBusy: z.boolean().optional(),
  maxWaitMs: z.number().int().min(1_000).max(MAX_PROVISION_WAIT_MS).optional(),
});

const PreflightDatasetBodySchema = z.object({
  dataset: z.string().trim().min(1),
  textField: z.string().trim().min(1).optional(),
});

const SetSecretBodySchema = z.object({
  value: z.string().trim().min(1),
});

const GenerateMusicBodySchema = z.object({
  prompt: z.string().trim().min(1, "prompt is required"),
  duration_sec: z.number().min(1).max(30).optional(),
  durationSec: z.number().min(1).max(30).optional(),
  guidance_scale: z.number().positive().optional(),
  guidanceScale: z.number().positive().optional(),
  seed: z.number().int().optional(),
  model: z.string().trim().min(1).optional(),
  gpu: GpuTierSchema.optional(),
  gpuPreferences: z.array(GpuTierSchema).optional(),
});

const GenerateVideoBodySchema = z.object({
  prompt: z.string().trim().min(1, "prompt is required"),
  negative_prompt: z.string().optional(),
  negativePrompt: z.string().optional(),
  width: z.number().int().positive().optional(),
  height: z.number().int().positive().optional(),
  num_frames: z.number().int().positive().optional(),
  numFrames: z.number().int().positive().optional(),
  steps: z.number().int().positive().optional(),
  num_inference_steps: z.number().int().positive().optional(),
  guidance_scale: z.number().positive().optional(),
  guidanceScale: z.number().positive().optional(),
  fps: z.number().int().positive().optional(),
  seed: z.number().int().optional(),
  model: z.string().trim().min(1).optional(),
  gpu: GpuTierSchema.optional(),
  gpuPreferences: z.array(GpuTierSchema).optional(),
});

const ALLOWED_VISION_MIME_TYPES = new Set([
  "image/png",
  "image/jpeg",
  "image/webp",
  "image/gif",
  "image/bmp",
  "image/tiff",
]);

function hasValidImageMagicBytes(buf: Buffer): boolean {
  if (buf.byteLength < 4) return false;
  // PNG: 89 50 4E 47 0D 0A 1A 0A
  if (
    buf.byteLength >= 8 &&
    buf[0] === 0x89 &&
    buf[1] === 0x50 &&
    buf[2] === 0x4e &&
    buf[3] === 0x47 &&
    buf[4] === 0x0d &&
    buf[5] === 0x0a &&
    buf[6] === 0x1a &&
    buf[7] === 0x0a
  ) {
    return true;
  }
  // JPEG: FF D8 FF
  if (buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff) {
    return true;
  }
  // WEBP: RIFF....WEBP
  if (
    buf.byteLength >= 12 &&
    buf.subarray(0, 4).toString("ascii") === "RIFF" &&
    buf.subarray(8, 12).toString("ascii") === "WEBP"
  ) {
    return true;
  }
  // GIF: GIF87a or GIF89a
  if (buf.byteLength >= 6) {
    const header6 = buf.subarray(0, 6).toString("ascii");
    if (header6 === "GIF87a" || header6 === "GIF89a") {
      return true;
    }
  }
  // BMP: BM
  if (buf[0] === 0x42 && buf[1] === 0x4d) {
    return true;
  }
  // TIFF: II*\0 or MM\0*
  if (
    (buf[0] === 0x49 && buf[1] === 0x49 && buf[2] === 0x2a && buf[3] === 0x00) ||
    (buf[0] === 0x4d && buf[1] === 0x4d && buf[2] === 0x00 && buf[3] === 0x2a)
  ) {
    return true;
  }
  return false;
}

const GenerateVisionBodySchema = z
  .object({
    imageBase64: z.string().trim().min(1).optional(),
    image_base64: z.string().trim().min(1).optional(),
    imagePath: z.string().trim().min(1).optional(),
    image_path: z.string().trim().min(1).optional(),
    mimeType: z.string().trim().min(1).max(100).optional(),
    mime_type: z.string().trim().min(1).max(100).optional(),
    prompt: z.string().optional(),
    max_tokens: z.number().int().positive().optional(),
    maxTokens: z.number().int().positive().optional(),
    temperature: z.number().min(0).max(2).optional(),
    model: z.string().trim().min(1).optional(),
    gpu: GpuTierSchema.optional(),
    gpuPreferences: z.array(GpuTierSchema).optional(),
  })
  .refine(
    (data) => Boolean(data.imageBase64 || data.image_base64 || data.imagePath || data.image_path),
    { message: "Either imageBase64/image_base64 or imagePath/image_path is required." },
  );

export interface DatasetPreflightResult {
  ok: boolean;
  isLocal: boolean;
  lineCount?: number;
  format?: string;
  error?: string;
}

const TERMINAL_STATES = new Set<JobState>(["completed", "failed", "cancelled"]);
const LOCAL_DATASET_EXT_RE = /\.(jsonl|json|csv)$/i;
type DatasetRecordFormat = "text" | "messages" | "instruction" | "prompt_completion";

function expandHomePath(rawPath: string): string {
  if (rawPath === "~") return os.homedir();
  if (rawPath.startsWith("~/") || rawPath.startsWith("~\\")) {
    return path.join(os.homedir(), rawPath.slice(2));
  }
  return rawPath;
}

function looksLikeLocalPath(dataset: string): boolean {
  const expanded = expandHomePath(dataset);
  if (
    dataset.startsWith(".") ||
    dataset.startsWith("/") ||
    dataset.startsWith("~") ||
    LOCAL_DATASET_EXT_RE.test(dataset)
  ) {
    return true;
  }
  return existsSync(path.resolve(expanded));
}

function detectDatasetRecordFormat(
  record: Record<string, unknown>,
  textField?: string,
): DatasetRecordFormat | null {
  if (textField) {
    const customVal = record[textField];
    if (typeof customVal === "string" && customVal.trim().length > 0) {
      return "text";
    }
    return null;
  }
  if (typeof record.text === "string" && record.text.trim().length > 0) {
    return "text";
  }
  if (
    Array.isArray(record.messages) &&
    record.messages.length > 0 &&
    record.messages.every(
      (msg) =>
        msg !== null &&
        typeof msg === "object" &&
        !Array.isArray(msg) &&
        typeof (msg as Record<string, unknown>).role === "string" &&
        ((msg as Record<string, unknown>).role as string).trim().length > 0 &&
        typeof (msg as Record<string, unknown>).content === "string",
    )
  ) {
    return "messages";
  }
  if (
    typeof record.instruction === "string" &&
    record.instruction.trim().length > 0 &&
    typeof record.output === "string"
  ) {
    return "instruction";
  }
  if (
    typeof record.prompt === "string" &&
    record.prompt.trim().length > 0 &&
    typeof record.completion === "string"
  ) {
    return "prompt_completion";
  }
  return null;
}

function expectedDatasetFieldsHint(textField?: string): string {
  if (textField) {
    return `a non-empty "${textField}" string`;
  }
  return 'a non-empty "text" string, a non-empty "messages" array of {role, content}, "instruction" and "output" strings, or "prompt" and "completion" strings';
}

function parseCsvHeaderColumns(headerLine: string): string[] {
  const cols: string[] = [];
  let current = "";
  let inQuotes = false;
  const cleaned = headerLine.replace(/^\uFEFF/, "");

  for (let i = 0; i < cleaned.length; i++) {
    const ch = cleaned[i]!;
    if (ch === '"') {
      if (inQuotes && cleaned[i + 1] === '"') {
        current += '"';
        i += 1;
      } else {
        inQuotes = !inQuotes;
      }
      continue;
    }
    if (ch === "," && !inQuotes) {
      cols.push(current.trim());
      current = "";
      continue;
    }
    current += ch;
  }
  cols.push(current.trim());
  return cols.filter((c) => c.length > 0);
}

async function scanStreamLines(
  realPath: string,
  onLine: (line: string, lineNum: number) => boolean | undefined,
): Promise<void> {
  const stream = createReadStream(realPath, { highWaterMark: 64 * 1024 });
  const decoder = new TextDecoder("utf-8");
  let remainder = "";
  let lineNum = 0;
  let chunkCount = 0;

  try {
    for await (const rawChunk of stream) {
      chunkCount += 1;
      const chunkStr = decoder.decode(
        typeof rawChunk === "string" ? Buffer.from(rawChunk) : (rawChunk as Buffer),
        { stream: true },
      );
      const data = remainder.length > 0 ? remainder + chunkStr : chunkStr;
      let start = 0;
      let nlIdx = data.indexOf("\n", start);
      while (nlIdx !== -1) {
        lineNum += 1;
        let end = nlIdx;
        if (end > start && data.charCodeAt(end - 1) === 13) {
          end -= 1;
        }
        const shouldStop = onLine(data.slice(start, end), lineNum);
        if (shouldStop) {
          stream.destroy();
          return;
        }
        start = nlIdx + 1;
        nlIdx = data.indexOf("\n", start);
      }
      remainder = start < data.length ? data.slice(start) : "";
      if (chunkCount % 4 === 0) {
        await new Promise<void>((resolve) => setImmediate(resolve));
      }
    }

    const tail = remainder + decoder.decode();
    if (tail.length > 0) {
      lineNum += 1;
      const cleanTail = tail.endsWith("\r") ? tail.slice(0, -1) : tail;
      onLine(cleanTail, lineNum);
    }
  } finally {
    if (!stream.destroyed) {
      stream.destroy();
    }
  }
}

async function validateCsvStream(
  realPath: string,
  displayPath: string,
  textField?: string,
): Promise<DatasetPreflightResult> {
  let headerColumns: string[] | null = null;
  let dataRows = 0;
  let failure: DatasetPreflightResult | null = null;

  try {
    await scanStreamLines(realPath, (rawLine) => {
      const trimmed = rawLine.trim();
      if (trimmed.length === 0) return false;

      if (headerColumns === null) {
        headerColumns = parseCsvHeaderColumns(trimmed);
        const colSet = new Set(headerColumns);
        const hasValidHeader = textField
          ? colSet.has(textField)
          : colSet.has("text") ||
            colSet.has("messages") ||
            (colSet.has("instruction") && colSet.has("output")) ||
            (colSet.has("prompt") && colSet.has("completion"));

        if (!hasValidHeader) {
          failure = {
            ok: false,
            isLocal: true,
            error: textField
              ? `CSV dataset "${displayPath}" header must include column "${textField}" (found: ${headerColumns.join(", ") || "none"}).`
              : `CSV dataset "${displayPath}" header must include "text", "messages", "instruction"+"output", or "prompt"+"completion" (found: ${headerColumns.join(", ") || "none"}).`,
          };
          return true;
        }
        return false;
      }

      dataRows += 1;
      return false;
    });
  } catch (err) {
    return {
      ok: false,
      isLocal: true,
      error: `Dataset file is not readable: ${err instanceof Error ? err.message : String(err)}`,
    };
  }

  if (failure) {
    return failure;
  }

  if (headerColumns === null || dataRows === 0) {
    return {
      ok: false,
      isLocal: true,
      error: `CSV dataset file "${displayPath}" must contain a header row and at least one data row.`,
    };
  }

  return {
    ok: true,
    isLocal: true,
    lineCount: dataRows,
    format: "csv",
  };
}

async function validateJsonlStream(
  realPath: string,
  displayPath: string,
  textField?: string,
): Promise<DatasetPreflightResult> {
  let lineCount = 0;
  const formats = new Set<DatasetRecordFormat>();
  let failure: DatasetPreflightResult | null = null;

  try {
    await scanStreamLines(realPath, (rawLine, lineNum) => {
      const line = rawLine.trim();
      if (line.length === 0) return false;
      lineCount += 1;

      let parsed: unknown;
      try {
        parsed = JSON.parse(line);
      } catch (err) {
        failure = {
          ok: false,
          isLocal: true,
          error: `Line ${lineNum}: Invalid JSON (${err instanceof Error ? err.message : String(err)})`,
        };
        return true;
      }

      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        failure = {
          ok: false,
          isLocal: true,
          error: `Line ${lineNum}: Expected a JSON object.`,
        };
        return true;
      }

      const fmt = detectDatasetRecordFormat(parsed as Record<string, unknown>, textField);
      if (!fmt) {
        failure = {
          ok: false,
          isLocal: true,
          error: `Line ${lineNum}: Record must include ${expectedDatasetFieldsHint(textField)}.`,
        };
        return true;
      }
      formats.add(fmt);
      return false;
    });
  } catch (err) {
    return {
      ok: false,
      isLocal: true,
      error: `Dataset file is not readable: ${err instanceof Error ? err.message : String(err)}`,
    };
  }

  if (failure) {
    return failure;
  }

  if (lineCount === 0) {
    return {
      ok: false,
      isLocal: true,
      error: `Dataset file "${displayPath}" is empty (no JSONL records found).`,
    };
  }

  const format = formats.size === 1 ? [...formats][0]! : "mixed";
  return {
    ok: true,
    isLocal: true,
    lineCount,
    format,
  };
}

function validateJsonRecordsArray(
  records: unknown[],
  displayPath: string,
  textField?: string,
): DatasetPreflightResult {
  if (records.length === 0) {
    return {
      ok: false,
      isLocal: true,
      error: `Dataset file "${displayPath}" is empty (no JSON records found).`,
    };
  }
  const formats = new Set<DatasetRecordFormat>();
  for (let i = 0; i < records.length; i++) {
    const entry = records[i];
    if (!entry || typeof entry !== "object" || Array.isArray(entry)) {
      return {
        ok: false,
        isLocal: true,
        error: `Record ${i + 1}: Expected a JSON object.`,
      };
    }
    const fmt = detectDatasetRecordFormat(entry as Record<string, unknown>, textField);
    if (!fmt) {
      return {
        ok: false,
        isLocal: true,
        error: `Record ${i + 1}: Record must include ${expectedDatasetFieldsHint(textField)}.`,
      };
    }
    formats.add(fmt);
  }
  const format = formats.size === 1 ? [...formats][0]! : "mixed";
  return {
    ok: true,
    isLocal: true,
    lineCount: records.length,
    format,
  };
}

export async function preflightDatasetInput(
  dataset: string,
  textField?: string,
): Promise<DatasetPreflightResult> {
  const trimmed = dataset.trim();
  if (!trimmed) {
    return { ok: false, isLocal: false, error: "Dataset path or Hugging Face ID is required." };
  }

  if (!looksLikeLocalPath(trimmed)) {
    // Hugging Face Hub dataset IDs look like "org/name" (or canonical single-name IDs).
    if (/^[a-zA-Z0-9._-]+(\/[a-zA-Z0-9._-]+)?$/.test(trimmed)) {
      return { ok: true, isLocal: false, format: "huggingface" };
    }
    return {
      ok: false,
      isLocal: false,
      error: `Invalid dataset identifier "${trimmed}". Provide a local .jsonl/.json/.csv file path or a Hugging Face dataset ID (e.g. "org/dataset-name").`,
    };
  }

  let safePath: SafePathResult;
  try {
    safePath = await assertSafeLocalPath(expandHomePath(trimmed), {
      kind: "file",
      maxBytes: MAX_LOCAL_DATASET_BYTES,
      label: "Dataset file",
    });
  } catch (err) {
    return {
      ok: false,
      isLocal: true,
      error: err instanceof Error ? err.message : String(err),
    };
  }

  const lowerExt = path.extname(safePath.realPath).toLowerCase();
  if (lowerExt === ".csv") {
    return validateCsvStream(safePath.realPath, trimmed, textField);
  }

  if (lowerExt === ".json" && (safePath.sizeBytes ?? 0) <= MAX_WHOLE_JSON_BYTES) {
    try {
      const rawContent = await readFile(safePath.realPath, "utf8");
      const parsedWhole = JSON.parse(rawContent) as unknown;
      if (Array.isArray(parsedWhole)) {
        return validateJsonRecordsArray(parsedWhole, trimmed, textField);
      }
      if (parsedWhole !== null && typeof parsedWhole === "object") {
        return validateJsonRecordsArray([parsedWhole], trimmed, textField);
      }
      return {
        ok: false,
        isLocal: true,
        error: `JSON dataset file "${trimmed}" must be a JSON object, a JSON array of objects, or JSONL.`,
      };
    } catch {
      // Fall back to streaming JSONL parsing for newline-delimited .json files
    }
  }

  return validateJsonlStream(safePath.realPath, trimmed, textField);
}

function formatApiErrorDetails(err: unknown, orchestrator: Orchestrator): FormattedKeepaliveError {
  const extraSecrets = orchestrator.secretsStore.getLoadedValues();

  if (err instanceof z.ZodError) {
    return {
      status: 400,
      code: "INVALID_REQUEST",
      error: "Invalid request parameters",
    };
  }
  if (err instanceof CostGuardError) {
    return {
      status: 402,
      code: err.code,
      error: redactSensitiveText(err.message, extraSecrets),
    };
  }
  if (err instanceof ProviderError) {
    const status = err.httpStatus ?? (err.retryable ? 503 : 500);
    return {
      status,
      code: err.code,
      error: redactSensitiveText(err.message, extraSecrets),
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
        : "API_ERROR";
    const message = redactSensitiveText(
      err instanceof Error ? err.message : String(err),
      extraSecrets,
    );
    return { status: statusCode, code, error: message };
  }
  const message = redactSensitiveText(
    err instanceof Error ? err.message : String(err),
    extraSecrets,
  );
  const status = /unknown recipe|not found/i.test(message) ? 404 : 500;
  return { status, code: status === 404 ? "NOT_FOUND" : "INTERNAL_ERROR", error: message };
}

function sendApiError(res: Response, err: unknown, orchestrator: Orchestrator): void {
  if (err instanceof z.ZodError) {
    res.status(400).json({
      error: "Invalid request parameters",
      issues: err.issues,
    });
    return;
  }
  const details = formatApiErrorDetails(err, orchestrator);
  if (
    err instanceof CostGuardError ||
    err instanceof ProviderError ||
    (err &&
      typeof err === "object" &&
      "statusCode" in err &&
      typeof (err as { statusCode?: unknown }).statusCode === "number" &&
      "code" in err &&
      typeof (err as { code?: unknown }).code === "string")
  ) {
    res.status(details.status).json({
      error: details.error,
      code: details.code,
    });
    return;
  }
  res.status(details.status).json({ error: details.error });
}

async function waitForSseDrain(res: Response): Promise<boolean> {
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

async function writeSsePayload(res: Response, payload: unknown): Promise<boolean> {
  if (res.writableEnded || res.destroyed) return false;
  const ok = res.write(`data: ${JSON.stringify(payload)}\n\n`);
  if (!ok) {
    return waitForSseDrain(res);
  }
  return true;
}

const CLIENT_LABELS: Record<ConnectClientId, string> = {
  "claude-code": "Claude Code",
  cursor: "Cursor",
  codex: "Codex CLI",
  "claude-desktop": "Claude Desktop",
};

interface ListedOutputFile {
  kind: "image" | "audio" | "music" | "video" | "transcript" | "other";
  filename: string;
  relativePath: string;
  url: string;
  localPath: string;
  sizeBytes: number;
  createdAt: string;
}

function classifyOutputKind(filename: string, relativePath?: string): ListedOutputFile["kind"] {
  const ext = path.extname(filename).toLowerCase();
  const relLower = (relativePath ?? "").toLowerCase();
  if ([".png", ".jpg", ".jpeg", ".webp"].includes(ext)) return "image";
  if ([".mp4", ".webm"].includes(ext) || relLower.startsWith("videos/")) return "video";
  if ([".wav", ".mp3", ".ogg", ".flac", ".m4a"].includes(ext)) {
    return relLower.startsWith("music/") ? "music" : "audio";
  }
  if ([".txt", ".json", ".srt", ".vtt"].includes(ext)) return "transcript";
  return "other";
}

async function mapWithConcurrency<T, R>(
  items: readonly T[],
  concurrency: number,
  worker: (item: T) => Promise<R>,
): Promise<R[]> {
  const results = new Array<R>(items.length);
  let nextIndex = 0;

  async function runWorker(): Promise<void> {
    while (nextIndex < items.length) {
      const idx = nextIndex++;
      results[idx] = await worker(items[idx]!);
    }
  }

  const workers = Array.from({ length: Math.min(concurrency, items.length) }, () => runWorker());
  await Promise.all(workers);
  return results;
}

async function listArchivedOutputs(outputsDir: string, limit = 40): Promise<ListedOutputFile[]> {
  if (!existsSync(outputsDir)) return [];
  const candidates: Array<{ full: string; rel: string; name: string }> = [];

  async function walk(dir: string, relPrefix: string, depth: number): Promise<void> {
    if (depth > 2) return;
    let entries: Dirent[];
    try {
      entries = await readdir(dir, { withFileTypes: true });
    } catch {
      return;
    }
    for (const entry of entries) {
      if (entry.name.startsWith(".")) continue;
      const full = path.join(dir, entry.name);
      const rel = relPrefix ? `${relPrefix}/${entry.name}` : entry.name;
      if (entry.isDirectory()) {
        await walk(full, rel, depth + 1);
      } else if (entry.isFile()) {
        if (!isSafeOutputExtension(entry.name)) continue;
        candidates.push({ full, rel, name: entry.name });
      }
    }
  }

  await walk(outputsDir, "", 0);

  const stated = await mapWithConcurrency(candidates, STAT_CONCURRENCY, async (c) => {
    try {
      const st = await stat(c.full);
      const encodedRel = c.rel
        .split("/")
        .map((seg) => encodeURIComponent(seg))
        .join("/");
      const item: ListedOutputFile = {
        kind: classifyOutputKind(c.name, c.rel),
        filename: c.name,
        relativePath: c.rel,
        url: `/outputs/${encodedRel}`,
        localPath: c.full,
        sizeBytes: st.size,
        createdAt: st.mtime.toISOString(),
      };
      return item;
    } catch {
      return null;
    }
  });

  const results = stated.filter((item): item is ListedOutputFile => item !== null);
  results.sort((a, b) => Date.parse(b.createdAt) - Date.parse(a.createdAt));
  return results.slice(0, limit);
}

async function inspectClientStatusesAsync() {
  const statuses = await Promise.all(
    CONNECT_CLIENTS.map(async (client) => {
      const inspected = await inspectClientStatusAsync(client);
      return {
        id: inspected.id,
        label: CLIENT_LABELS[inspected.id],
        path: inspected.path,
        exists: inspected.exists,
        connected: inspected.connected,
        ...(inspected.parseError ? { parseError: inspected.parseError } : {}),
      };
    }),
  );
  return statuses;
}

export function createApiRouter(orchestrator: Orchestrator, opts: ApiRouterOptions = {}): Router {
  const router = express.Router();
  const startedAtMs = Date.now();
  const version = opts.version ?? getAppVersion();

  let totalSseClients = 0;
  const jobSseCounts = new Map<string, number>();
  const formatKeepaliveErr = (err: unknown): FormattedKeepaliveError =>
    formatApiErrorDetails(err, orchestrator);

  const resolveMcpUrl = (req?: Request): string => {
    const port =
      opts.port && opts.port > 0
        ? opts.port
        : req?.socket?.localPort && req.socket.localPort > 0
          ? req.socket.localPort
          : DEFAULT_DAEMON_PORT;
    return `http://${DEFAULT_DAEMON_HOST}:${port}/mcp`;
  };

  router.get("/health", (_req: Request, res: Response) => {
    res.json({
      ok: true,
      service: "colab-forge",
      version,
      uptimeSec: Math.max(0, Math.floor((Date.now() - startedAtMs) / 1000)),
    });
  });

  router.get("/auth/status", (req: Request, res: Response) => {
    const auth = opts.auth;
    if (!auth || !auth.authRequired) {
      res.json({ authRequired: false, authenticated: true });
      return;
    }
    res.json({
      authRequired: true,
      authenticated: auth.isAuthenticated(req),
    });
  });

  router.post("/auth/session", (req: Request, res: Response) => {
    const auth = opts.auth;
    if (!auth || !auth.authRequired) {
      res.json({ ok: true });
      return;
    }
    const parsed = AuthSessionBodySchema.safeParse(req.body ?? {});
    if (!parsed.success || !auth.verifyToken(parsed.data.token)) {
      res.status(401).json({ error: "Invalid token" });
      return;
    }
    res.setHeader(
      "Set-Cookie",
      `${auth.cookieName}=${auth.sessionCookieValue}; HttpOnly; SameSite=Strict; Path=/`,
    );
    res.json({ ok: true });
  });

  router.post("/auth/logout", (_req: Request, res: Response) => {
    const cookieName = opts.auth?.cookieName ?? "cf_session";
    res.setHeader("Set-Cookie", `${cookieName}=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0`);
    res.json({ ok: true });
  });

  router.get("/tray-summary", async (_req: Request, res: Response) => {
    try {
      const summary = await orchestrator.getTraySummary();
      const usageError = sanitizeUsageError(summary.usageError);
      res.json({
        ...summary,
        ...(usageError ? { usageError } : {}),
      });
    } catch (err) {
      sendApiError(res, err, orchestrator);
    }
  });

  router.get("/status", async (_req: Request, res: Response) => {
    try {
      const status = await orchestrator.getStatus({
        version,
        port: opts.port,
      });
      const usageError = sanitizeUsageError(status.usageError);
      res.json({
        ...status,
        ...(usageError ? { usageError } : {}),
      });
    } catch (err) {
      sendApiError(res, err, orchestrator);
    }
  });

  // Live SSE stream for orchestrator status events (session death/stop, orphan updates)
  router.get("/events", (req: Request, res: Response) => {
    if (totalSseClients >= MAX_TOTAL_SSE_CLIENTS) {
      res.status(429).json({ error: "Too many concurrent SSE connections." });
      return;
    }

    totalSseClients += 1;
    res.status(200);
    res.setHeader("Content-Type", "text/event-stream");
    res.setHeader("Cache-Control", "no-cache");
    res.setHeader("Connection", "keep-alive");
    res.flushHeaders?.();

    let writeQueue: Promise<void> = Promise.resolve();
    const enqueueWrite = (payload: unknown) => {
      writeQueue = writeQueue
        .then(async () => {
          await writeSsePayload(res, payload);
        })
        .catch(() => undefined);
    };

    enqueueWrite({
      type: "connected",
      timestamp: new Date().toISOString(),
      data: {
        sessionsCount: orchestrator.listSessions().length,
        orphansCount: orchestrator.getOrphans().length,
      },
    });

    const keepAlive = setInterval(() => {
      if (!res.writableEnded && !res.destroyed) {
        res.write(": ping\n\n");
      }
    }, 15_000);
    keepAlive.unref();

    let cleaned = false;
    const cleanup = () => {
      if (cleaned) return;
      cleaned = true;
      totalSseClients = Math.max(0, totalSseClients - 1);
      clearInterval(keepAlive);
      unsubscribe();
    };

    const unsubscribe = orchestrator.subscribeStatusEvents((event) => {
      enqueueWrite(event);
    });

    res.on("close", cleanup);
    req.on("close", cleanup);
  });

  router.get("/doctor", async (_req: Request, res: Response) => {
    try {
      const auth = await orchestrator.checkAuth();
      let usage: Awaited<ReturnType<Orchestrator["getUsage"]>> | undefined;
      if (auth.authenticated) {
        try {
          usage = await orchestrator.getUsage(false);
        } catch {
          usage = undefined;
        }
      }
      res.json({
        auth,
        ...(usage ? { usage } : {}),
        nodeVersion: process.version,
        platform: process.platform,
      });
    } catch (err) {
      sendApiError(res, err, orchestrator);
    }
  });

  router.get("/recipes", (_req: Request, res: Response) => {
    res.json({ recipes: orchestrator.listRecipes() });
  });

  router.post("/preflight/dataset", async (req: Request, res: Response) => {
    try {
      const parsed = PreflightDatasetBodySchema.parse(req.body ?? {});
      const result = await preflightDatasetInput(parsed.dataset, parsed.textField);
      res.status(200).json(result);
    } catch (err) {
      sendApiError(res, err, orchestrator);
    }
  });

  router.get("/secrets", async (_req: Request, res: Response) => {
    try {
      const secrets = await orchestrator.secretsStore.listMetadata();
      res.json({ secrets });
    } catch (err) {
      sendApiError(res, err, orchestrator);
    }
  });

  router.put("/secrets/:name", async (req: Request, res: Response) => {
    try {
      const name = String(req.params.name ?? "").trim();
      if (!SECRET_NAME_RE.test(name)) {
        res.status(400).json({
          error: `Invalid secret name "${name}". Must match ${SECRET_NAME_RE.source}.`,
        });
        return;
      }
      const parsed = SetSecretBodySchema.parse(req.body ?? {});
      const secret = await orchestrator.secretsStore.set(name, parsed.value);
      res.json({ secret });
    } catch (err) {
      sendApiError(res, err, orchestrator);
    }
  });

  router.delete("/secrets/:name", async (req: Request, res: Response) => {
    try {
      const name = String(req.params.name ?? "").trim();
      if (!SECRET_NAME_RE.test(name)) {
        res.status(400).json({
          error: `Invalid secret name "${name}". Must match ${SECRET_NAME_RE.source}.`,
        });
        return;
      }
      const deleted = await orchestrator.secretsStore.delete(name);
      res.json({ deleted });
    } catch (err) {
      sendApiError(res, err, orchestrator);
    }
  });

  router.post("/orphans/:target/stop", async (req: Request, res: Response) => {
    try {
      const target = String(req.params.target ?? "").trim();
      if (!target) {
        res.status(400).json({ error: "Missing orphan GPU target." });
        return;
      }
      await orchestrator.stopOrphan(target);
      res.json({ stopped: target });
    } catch (err) {
      sendApiError(res, err, orchestrator);
    }
  });

  router.get("/policy", (_req: Request, res: Response) => {
    res.json({ policy: orchestrator.getCostGuard().getPolicy() });
  });

  router.put("/policy", async (req: Request, res: Response) => {
    try {
      const patch = CostPolicySchema.partial().parse(req.body ?? {});
      if (!isUnsafePolicyAllowed()) {
        if (
          patch.balanceFloorCu !== undefined &&
          (patch.balanceFloorCu < MIN_SAFE_BALANCE_FLOOR_CU ||
            patch.balanceFloorCu > MAX_SAFE_BALANCE_FLOOR_CU)
        ) {
          throw createHttpError(
            `balanceFloorCu must be between ${MIN_SAFE_BALANCE_FLOOR_CU} and ${MAX_SAFE_BALANCE_FLOOR_CU} CU (set COLAB_FORGE_ALLOW_UNSAFE_POLICY=1 to override).`,
            400,
            "UNSAFE_POLICY",
          );
        }
        if (
          patch.maxSessionCu !== undefined &&
          (patch.maxSessionCu < MIN_SAFE_MAX_SESSION_CU ||
            patch.maxSessionCu > MAX_SAFE_MAX_SESSION_CU)
        ) {
          throw createHttpError(
            `maxSessionCu must be between ${MIN_SAFE_MAX_SESSION_CU} and ${MAX_SAFE_MAX_SESSION_CU} CU (set COLAB_FORGE_ALLOW_UNSAFE_POLICY=1 to override).`,
            400,
            "UNSAFE_POLICY",
          );
        }
        if (
          patch.defaultServiceIdleSec !== undefined &&
          (patch.defaultServiceIdleSec < MIN_SAFE_IDLE_SEC ||
            patch.defaultServiceIdleSec > MAX_SAFE_IDLE_SEC)
        ) {
          throw createHttpError(
            `defaultServiceIdleSec must be between ${MIN_SAFE_IDLE_SEC} and ${MAX_SAFE_IDLE_SEC} seconds (set COLAB_FORGE_ALLOW_UNSAFE_POLICY=1 to disable or override).`,
            400,
            "UNSAFE_POLICY",
          );
        }
      }
      const policy = await orchestrator.updatePolicy(patch);
      res.json({ policy });
    } catch (err) {
      sendApiError(res, err, orchestrator);
    }
  });

  // Register static path `/sessions/stop-all` before parameterized `/sessions/:name/*` routes.
  router.post("/sessions/sync", async (_req: Request, res: Response) => {
    try {
      const sessions = await orchestrator.syncProviderSessions(true);
      res.json({ sessions });
    } catch (err) {
      sendApiError(res, err, orchestrator);
    }
  });

  router.post("/sessions/stop-all", async (_req: Request, res: Response) => {
    try {
      const stopped = await orchestrator.stopAllSessions();
      res.json({ stopped });
    } catch (err) {
      sendApiError(res, err, orchestrator);
    }
  });

  router.post("/sessions/:recipeId/start", async (req: Request, res: Response) => {
    try {
      const recipeId = String(req.params.recipeId ?? "");
      const parsed = StartSessionBodySchema.parse(req.body ?? {});
      if (parsed.params?.trustRemoteCode === true && !isTrustRemoteCodeAllowed()) {
        throw createHttpError(
          "trustRemoteCode=true is disabled by default. Set COLAB_FORGE_ALLOW_TRUST_REMOTE_CODE=1 on the daemon to allow executing remote Hugging Face model code.",
          400,
          "TRUST_REMOTE_CODE_DISABLED",
        );
      }
      if (parsed.idleTimeoutSec !== undefined && !isUnsafePolicyAllowed()) {
        if (parsed.idleTimeoutSec === 0) {
          throw createHttpError(
            "idleTimeoutSec=0 disables idle auto-stop and is forbidden by default (set COLAB_FORGE_ALLOW_UNSAFE_POLICY=1 to override).",
            400,
            "UNSAFE_POLICY",
          );
        }
        if (parsed.idleTimeoutSec > MAX_SAFE_IDLE_SEC) {
          throw createHttpError(
            `idleTimeoutSec cannot exceed ${MAX_SAFE_IDLE_SEC} seconds (set COLAB_FORGE_ALLOW_UNSAFE_POLICY=1 to override).`,
            400,
            "UNSAFE_POLICY",
          );
        }
      }
      const work = async () => {
        const session = await orchestrator.ensureService(recipeId, parsed);
        return { session };
      };
      if (await runWithKeepalive(req, res, work, formatKeepaliveErr)) {
        return;
      }
      res.status(200).json(await work());
    } catch (err) {
      sendApiError(res, err, orchestrator);
    }
  });

  router.post("/sessions/:name/extend", (req: Request, res: Response) => {
    try {
      const name = String(req.params.name ?? "");
      const parsed = ExtendSessionBodySchema.parse(req.body ?? {});
      const session = orchestrator.extendSession(name, parsed.extraSeconds ?? 600);
      if (!session) {
        res.status(404).json({ error: `Session "${name}" not found` });
        return;
      }
      res.status(200).json({ session });
    } catch (err) {
      sendApiError(res, err, orchestrator);
    }
  });

  router.get("/sessions/:name/logs", async (req: Request, res: Response) => {
    try {
      const name = String(req.params.name ?? "").trim();
      if (!name) {
        res.status(400).json({ error: "Missing session name." });
        return;
      }
      const rawLines = req.query.lines;
      const lines =
        typeof rawLines === "string" && /^\d+$/.test(rawLines)
          ? Math.min(500, Math.max(1, Number.parseInt(rawLines, 10)))
          : 200;
      const ext = orchestrator as OrchestratorWithWave2;
      if (typeof ext.getSessionLogs !== "function") {
        res
          .status(501)
          .json({ error: "Live session logs are not supported by this orchestrator." });
        return;
      }
      const result = await ext.getSessionLogs(name, lines);
      res.json(result);
    } catch (err) {
      sendApiError(res, err, orchestrator);
    }
  });

  router.post("/sessions/:name/stop", async (req: Request, res: Response) => {
    try {
      const name = String(req.params.name ?? "");
      const stopped = await orchestrator.stopSession(name);
      res.status(200).json({ stopped, name });
    } catch (err) {
      sendApiError(res, err, orchestrator);
    }
  });

  router.post("/jobs", async (req: Request, res: Response) => {
    try {
      const parsed = SubmitJobBodySchema.parse(req.body ?? {});
      if (parsed.params.trustRemoteCode === true && !isTrustRemoteCodeAllowed()) {
        throw createHttpError(
          "trustRemoteCode=true is disabled by default. Set COLAB_FORGE_ALLOW_TRUST_REMOTE_CODE=1 on the daemon to allow executing remote Hugging Face model code.",
          400,
          "TRUST_REMOTE_CODE_DISABLED",
        );
      }
      const job = await orchestrator.submitJob(parsed.recipeId, parsed.params, {
        gpuPreferences: parsed.gpuPreferences,
        highMem: parsed.highMem,
        keepAlive: parsed.keepAlive,
        waitOnBusy: parsed.waitOnBusy,
        maxWaitMs: parsed.maxWaitMs,
      });
      res.status(202).json({ job });
    } catch (err) {
      sendApiError(res, err, orchestrator);
    }
  });

  router.get("/jobs", (req: Request, res: Response) => {
    const rawLimit = req.query.limit;
    const limit =
      typeof rawLimit === "string" && /^\d+$/.test(rawLimit)
        ? Math.min(200, Math.max(1, Number.parseInt(rawLimit, 10)))
        : 50;
    res.json({ jobs: orchestrator.listJobs(limit) });
  });

  router.get("/jobs/:id/artifacts", async (req: Request, res: Response) => {
    try {
      const id = String(req.params.id ?? "").trim();
      const ext = orchestrator as OrchestratorWithWave2;
      if (typeof ext.listJobArtifacts !== "function") {
        res
          .status(501)
          .json({ error: "Job artifact listing is not supported by this orchestrator." });
        return;
      }
      const listing = await ext.listJobArtifacts(id);
      res.json(listing);
    } catch (err) {
      sendApiError(res, err, orchestrator);
    }
  });

  router.get("/jobs/:id/artifacts/*", async (req: Request, res: Response) => {
    try {
      const id = String(req.params.id ?? "").trim();
      const rawWildcard = String((req.params as Record<string, unknown>)[0] ?? "");
      let relPath: string;
      try {
        relPath = decodeURIComponent(rawWildcard).replace(/^\/+/, "");
      } catch {
        res.status(400).json({ error: "Invalid artifact path encoding." });
        return;
      }
      if (
        !relPath ||
        relPath.includes("\0") ||
        relPath.includes("\\") ||
        relPath.split("/").some((seg) => seg === "" || seg === "." || seg === "..")
      ) {
        res.status(400).json({ error: "Invalid artifact relative path." });
        return;
      }
      const ext = orchestrator as OrchestratorWithWave2;
      if (typeof ext.resolveJobArtifactFile !== "function") {
        res
          .status(501)
          .json({ error: "Job artifact download is not supported by this orchestrator." });
        return;
      }
      const resolved = await ext.resolveJobArtifactFile(id, relPath);
      const safeFileName =
        resolved.fileName.replace(/[^A-Za-z0-9._-]/g, "_").slice(0, 180) || "artifact";

      res.status(200);
      res.setHeader("Content-Disposition", `attachment; filename="${safeFileName}"`);
      res.setHeader("Content-Type", "application/octet-stream");
      res.setHeader("Content-Length", String(resolved.sizeBytes));
      res.setHeader("X-Content-Type-Options", "nosniff");
      res.setHeader("Cache-Control", "no-store");

      const fileStream = createReadStream(resolved.realPath);
      fileStream.on("error", (streamErr) => {
        if (!res.headersSent) {
          sendApiError(res, streamErr, orchestrator);
        } else if (!res.writableEnded) {
          res.destroy(streamErr);
        }
      });
      res.on("close", () => {
        if (!fileStream.destroyed) {
          fileStream.destroy();
        }
      });
      fileStream.pipe(res);
    } catch (err) {
      sendApiError(res, err, orchestrator);
    }
  });

  router.get("/jobs/:id", (req: Request, res: Response) => {
    const id = String(req.params.id ?? "");
    const job = orchestrator.getJob(id);
    if (!job) {
      res.status(404).json({ error: `Job "${id}" not found` });
      return;
    }
    res.json({ job });
  });

  const streamJobEventsHandler = async (req: Request, res: Response) => {
    const id = String(req.params.id ?? "");
    const job = orchestrator.getJob(id);
    if (!job) {
      res.status(404).json({ error: `Job "${id}" not found` });
      return;
    }

    const currentJobClients = jobSseCounts.get(id) ?? 0;
    if (totalSseClients >= MAX_TOTAL_SSE_CLIENTS || currentJobClients >= MAX_JOB_SSE_CLIENTS) {
      res.status(429).json({ error: "Too many concurrent SSE connections." });
      return;
    }

    totalSseClients += 1;
    jobSseCounts.set(id, currentJobClients + 1);

    let released = false;
    const releaseCounts = () => {
      if (released) return;
      released = true;
      totalSseClients = Math.max(0, totalSseClients - 1);
      const nextCount = (jobSseCounts.get(id) ?? 1) - 1;
      if (nextCount <= 0) {
        jobSseCounts.delete(id);
      } else {
        jobSseCounts.set(id, nextCount);
      }
    };

    res.status(200);
    res.setHeader("Content-Type", "text/event-stream");
    res.setHeader("Cache-Control", "no-cache");
    res.setHeader("Connection", "keep-alive");
    res.flushHeaders?.();

    let closed = false;
    const pendingLiveEvents: JobEvent[] = [];
    let replaying = true;
    let unsubscribe: (() => void) | null = null;
    let keepAlive: NodeJS.Timeout | null = null;

    const cleanup = () => {
      if (closed) return;
      closed = true;
      if (keepAlive) {
        clearInterval(keepAlive);
        keepAlive = null;
      }
      unsubscribe?.();
      unsubscribe = null;
      releaseCounts();
    };

    res.on("close", cleanup);
    req.on("close", cleanup);

    let writeQueue: Promise<void> = Promise.resolve();
    const enqueueLiveEvent = (event: JobEvent) => {
      writeQueue = writeQueue
        .then(async () => {
          if (closed) return;
          await writeSsePayload(res, event);
          if (event.type === "done" || event.type === "error") {
            cleanup();
            if (!res.writableEnded) {
              res.end();
            }
          }
        })
        .catch(() => undefined);
    };

    // Subscribe BEFORE async replay so live events emitted during replay aren't dropped
    if (!TERMINAL_STATES.has(job.state)) {
      unsubscribe = orchestrator.subscribeJobEvents(id, (event) => {
        if (closed) return;
        if (replaying) {
          pendingLiveEvents.push(event);
          return;
        }
        enqueueLiveEvent(event);
      });
    }

    const now = new Date().toISOString();
    const initialEvents: JobEvent[] = [
      {
        type: "state",
        jobId: job.jobId,
        timestamp: now,
        data: {
          state: job.state,
          sessionName: job.sessionName,
          gpu: job.gpu,
          progress: job.progress,
          error: job.error,
        },
      },
    ];

    for (const log of job.logs ?? []) {
      initialEvents.push({
        type: "log",
        jobId: job.jobId,
        timestamp: log.timestamp,
        data: log,
      });
    }

    for (const metric of job.metrics) {
      initialEvents.push({
        type: "metric",
        jobId: job.jobId,
        timestamp: metric.timestamp,
        data: metric,
      });
    }

    for (const ev of initialEvents) {
      if (closed) break;
      const ok = await writeSsePayload(res, ev);
      if (!ok) {
        cleanup();
        return;
      }
    }

    if (closed) return;

    if (TERMINAL_STATES.has(job.state)) {
      const terminalEvent: JobEvent =
        job.state === "failed"
          ? {
              type: "error",
              jobId: job.jobId,
              timestamp: job.finishedAt ?? now,
              data: { message: job.error ?? "Job failed", job },
            }
          : {
              type: "done",
              jobId: job.jobId,
              timestamp: job.finishedAt ?? now,
              data: { job },
            };
      await writeSsePayload(res, terminalEvent);
      cleanup();
      if (!res.writableEnded) {
        res.end();
      }
      return;
    }

    replaying = false;
    for (const queuedEvent of pendingLiveEvents.splice(0)) {
      enqueueLiveEvent(queuedEvent);
    }

    if (closed) return;

    keepAlive = setInterval(() => {
      if (!res.writableEnded && !res.destroyed) {
        res.write(": ping\n\n");
      }
    }, 15_000);
    keepAlive.unref();
  };

  router.get("/jobs/:id/events", (req: Request, res: Response) => {
    void streamJobEventsHandler(req, res);
  });
  router.get("/jobs/:id/logs", (req: Request, res: Response) => {
    void streamJobEventsHandler(req, res);
  });

  router.post("/jobs/:id/cancel", async (req: Request, res: Response) => {
    try {
      const id = String(req.params.id ?? "");
      const job = await orchestrator.cancelJob(id);
      if (!job) {
        res.status(404).json({ error: `Job "${id}" not found` });
        return;
      }
      res.json({ job });
    } catch (err) {
      sendApiError(res, err, orchestrator);
    }
  });

  router.post("/generate/music", async (req: Request, res: Response) => {
    try {
      const parsed = GenerateMusicBodySchema.parse(req.body ?? {});
      const work = async () => {
        const result = await runMusicGeneration(orchestrator, parsed);
        return {
          local_path: result.localPath,
          url: result.url,
          filename: result.filename,
          duration_sec: result.durationSec,
          sample_rate: result.sampleRate,
          gpu: result.session.gpu,
          session: result.session.name,
        };
      };
      if (await runWithKeepalive(req, res, work, formatKeepaliveErr)) {
        return;
      }
      res.status(200).json(await work());
    } catch (err) {
      sendApiError(res, err, orchestrator);
    }
  });

  router.post("/generate/video", async (req: Request, res: Response) => {
    try {
      const parsed = GenerateVideoBodySchema.parse(req.body ?? {});
      const work = async () => {
        const result = await runVideoGeneration(orchestrator, parsed);
        return {
          local_path: result.localPath,
          url: result.url,
          filename: result.filename,
          frames: result.frames,
          fps: result.fps,
          width: result.width,
          height: result.height,
          gpu: result.session.gpu,
          session: result.session.name,
        };
      };
      if (await runWithKeepalive(req, res, work, formatKeepaliveErr)) {
        return;
      }
      res.status(200).json(await work());
    } catch (err) {
      sendApiError(res, err, orchestrator);
    }
  });

  const visionMultipartRaw = express.raw({ type: "multipart/form-data", limit: "25mb" });
  router.post(
    "/generate/vision",
    (req: Request, res: Response, next: NextFunction) => {
      visionMultipartRaw(req, res, (err: unknown) => {
        if (err) {
          const status =
            err &&
            typeof err === "object" &&
            "status" in err &&
            typeof (err as { status?: unknown }).status === "number"
              ? (err as { status: number }).status
              : 400;
          res.status(status >= 400 && status < 500 ? status : 400).json({
            error: `Malformed multipart/form-data request: ${err instanceof Error ? err.message : String(err)}`,
            code: "INVALID_MULTIPART",
          });
          return;
        }
        next();
      });
    },
    async (req: Request, res: Response) => {
      try {
        const contentType = (req.headers["content-type"] ?? "").toLowerCase();
        let rawPayload: Record<string, unknown>;

        if (contentType.includes("multipart/form-data")) {
          if (!Buffer.isBuffer(req.body) || req.body.byteLength === 0) {
            res.status(400).json({
              error: "Empty or unreadable multipart/form-data request body.",
              code: "INVALID_MULTIPART",
            });
            return;
          }
          const bytes = new Uint8Array(req.body.buffer, req.body.byteOffset, req.body.byteLength);
          let formData: FormData;
          try {
            formData = await new globalThis.Response(bytes, {
              headers: { "content-type": req.headers["content-type"] ?? "multipart/form-data" },
            }).formData();
          } catch (parseErr) {
            res.status(400).json({
              error: `Malformed multipart/form-data payload: ${parseErr instanceof Error ? parseErr.message : String(parseErr)}`,
              code: "INVALID_MULTIPART",
            });
            return;
          }

          const fileEntry = formData.get("file");
          if (!fileEntry || typeof fileEntry === "string") {
            res.status(400).json({ error: "Missing required multipart field: file" });
            return;
          }
          const imageBuf = Buffer.from(await fileEntry.arrayBuffer());
          if (imageBuf.byteLength === 0) {
            res.status(400).json({ error: "Invalid image file: uploaded file is empty." });
            return;
          }
          if (imageBuf.byteLength > 25 * 1024 * 1024) {
            res.status(413).json({ error: "Uploaded image exceeds 25 MiB limit." });
            return;
          }
          const normalizedMime = (fileEntry.type ?? "").split(";", 1)[0]?.trim().toLowerCase();
          if (normalizedMime && !ALLOWED_VISION_MIME_TYPES.has(normalizedMime)) {
            res.status(400).json({
              error: `Invalid image file: unsupported MIME type "${normalizedMime}". Allowed: PNG, JPEG, WEBP, GIF, BMP, TIFF.`,
            });
            return;
          }
          if (!hasValidImageMagicBytes(imageBuf)) {
            res.status(400).json({
              error:
                "Invalid image file: unrecognized image signature (expected PNG, JPEG, WEBP, GIF, BMP, or TIFF).",
            });
            return;
          }

          const getStringField = (key: string): string | undefined => {
            const val = formData.get(key);
            return typeof val === "string" && val.trim().length > 0 ? val.trim() : undefined;
          };

          const rawMaxTokens = getStringField("maxTokens") ?? getStringField("max_tokens");
          const rawTemp = getStringField("temperature");
          const rawGpuPrefs = getStringField("gpuPreferences");
          let gpuPreferences: string[] | undefined;
          if (rawGpuPrefs) {
            if (rawGpuPrefs.startsWith("[")) {
              try {
                const arr = JSON.parse(rawGpuPrefs) as unknown;
                if (Array.isArray(arr)) {
                  gpuPreferences = arr.map((v) => String(v));
                }
              } catch {
                res.status(400).json({ error: "Invalid gpuPreferences JSON array." });
                return;
              }
            } else {
              gpuPreferences = rawGpuPrefs
                .split(",")
                .map((s) => s.trim())
                .filter(Boolean);
            }
          }

          rawPayload = {
            imageBase64: imageBuf.toString("base64"),
            ...(fileEntry.type ? { mimeType: fileEntry.type } : {}),
            ...(getStringField("prompt") !== undefined ? { prompt: getStringField("prompt") } : {}),
            ...(getStringField("model") !== undefined ? { model: getStringField("model") } : {}),
            ...(rawMaxTokens !== undefined ? { maxTokens: Number(rawMaxTokens) } : {}),
            ...(rawTemp !== undefined ? { temperature: Number(rawTemp) } : {}),
            ...(getStringField("gpu") !== undefined ? { gpu: getStringField("gpu") } : {}),
            ...(gpuPreferences !== undefined ? { gpuPreferences } : {}),
          };
        } else {
          rawPayload = (req.body ?? {}) as Record<string, unknown>;
        }

        const parsed = GenerateVisionBodySchema.parse(rawPayload);
        const work = async () => {
          const result = await runVisionAnalysis(orchestrator, parsed);
          return {
            text: result.text,
            model: result.model,
            width: result.width,
            height: result.height,
            elapsed_sec: result.elapsedSec,
            gpu: result.session.gpu,
            session: result.session.name,
          };
        };
        if (await runWithKeepalive(req, res, work, formatKeepaliveErr)) {
          return;
        }
        res.status(200).json(await work());
      } catch (err) {
        sendApiError(res, err, orchestrator);
      }
    },
  );

  router.get("/outputs", async (req: Request, res: Response) => {
    try {
      const rawLimit = req.query.limit;
      const limit =
        typeof rawLimit === "string" && /^\d+$/.test(rawLimit)
          ? Math.min(100, Math.max(1, Number.parseInt(rawLimit, 10)))
          : 40;
      const outputs = await listArchivedOutputs(orchestrator.getOutputsDir(), limit);
      res.json({ outputs });
    } catch (err) {
      sendApiError(res, err, orchestrator);
    }
  });

  router.get("/clients", async (req: Request, res: Response) => {
    try {
      const defaultMcpUrl = resolveMcpUrl(req);
      res.json({
        mcpUrl: defaultMcpUrl,
        clients: await inspectClientStatusesAsync(),
      });
    } catch (err) {
      sendApiError(res, err, orchestrator);
    }
  });

  router.post("/clients/:client/connect", async (req: Request, res: Response) => {
    try {
      const rawClient = String(req.params.client ?? "");
      if (!isConnectClientId(rawClient)) {
        res.status(400).json({
          error: `Unsupported client "${rawClient}". Expected one of: ${CONNECT_CLIENTS.join(", ")}`,
        });
        return;
      }
      const defaultMcpUrl = resolveMcpUrl(req);
      if (req.body?.url !== undefined) {
        if (typeof req.body.url !== "string" || req.body.url.trim() !== defaultMcpUrl) {
          res.status(400).json({
            error: `Custom MCP URLs are not permitted via HTTP API. Expected "${defaultMcpUrl}".`,
          });
          return;
        }
      }
      const result = applyClientConnect({
        client: rawClient,
        url: defaultMcpUrl,
        remove: false,
      });
      invalidateClientStatusCache(result.path);
      res.json({
        ok: true,
        client: rawClient,
        path: result.path,
        changed: result.changed,
        backupPath: result.backupPath,
        clients: await inspectClientStatusesAsync(),
      });
    } catch (err) {
      sendApiError(res, err, orchestrator);
    }
  });

  router.post("/clients/:client/disconnect", async (req: Request, res: Response) => {
    try {
      const rawClient = String(req.params.client ?? "");
      if (!isConnectClientId(rawClient)) {
        res.status(400).json({
          error: `Unsupported client "${rawClient}". Expected one of: ${CONNECT_CLIENTS.join(", ")}`,
        });
        return;
      }
      const defaultMcpUrl = resolveMcpUrl(req);
      const result = applyClientConnect({
        client: rawClient,
        url: defaultMcpUrl,
        remove: true,
      });
      invalidateClientStatusCache(result.path);
      res.json({
        ok: true,
        client: rawClient,
        path: result.path,
        changed: result.changed,
        backupPath: result.backupPath,
        clients: await inspectClientStatusesAsync(),
      });
    } catch (err) {
      sendApiError(res, err, orchestrator);
    }
  });

  return router;
}
