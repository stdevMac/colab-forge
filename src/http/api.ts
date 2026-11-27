import { type Dirent, existsSync } from "node:fs";
import { readFile, readdir, stat } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import express, { type Request, type Response, type Router } from "express";
import { z } from "zod";
import {
  CONNECT_CLIENTS,
  type ConnectClientId,
  applyClientConnect,
  defaultConfigPath,
  isConnectClientId,
  planClientConnect,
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
import { runMusicGeneration, runVideoGeneration, runVisionAnalysis } from "./openai-proxy.js";

export interface ApiRouterOptions {
  version?: string;
  port?: number;
}

const StartSessionBodySchema = z.object({
  gpuPreferences: z.array(GpuTierSchema).optional(),
  params: z.record(z.string(), z.unknown()).optional(),
  idleTimeoutSec: z.number().int().nonnegative().optional(),
  waitOnBusy: z.boolean().optional(),
});

const ExtendSessionBodySchema = z.object({
  extraSeconds: z.number().int().positive().optional(),
});

const SubmitJobBodySchema = z.object({
  recipeId: z.string().min(1),
  params: z.record(z.string(), z.unknown()).default({}),
  gpuPreferences: z.array(GpuTierSchema).optional(),
  keepAlive: z.boolean().optional(),
  waitOnBusy: z.boolean().optional(),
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

const GenerateVisionBodySchema = z
  .object({
    imageBase64: z.string().trim().min(1).optional(),
    image_base64: z.string().trim().min(1).optional(),
    imagePath: z.string().trim().min(1).optional(),
    image_path: z.string().trim().min(1).optional(),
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
type DatasetRecordFormat = "text" | "messages" | "instruction" | "prompt";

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
  if (textField && typeof record[textField] === "string" && record[textField].trim().length > 0) {
    return "text";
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
    return "prompt";
  }
  return null;
}

function validateJsonlContent(
  rawContent: string,
  trimmed: string,
  textField?: string,
): DatasetPreflightResult {
  const lines = rawContent.split(/\r?\n/);
  let lineCount = 0;
  const formats = new Set<DatasetRecordFormat>();

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]?.trim() ?? "";
    if (line.length === 0) continue;
    lineCount++;

    let parsed: unknown;
    try {
      parsed = JSON.parse(line);
    } catch (err) {
      return {
        ok: false,
        isLocal: true,
        error: `Line ${i + 1}: Invalid JSON (${err instanceof Error ? err.message : String(err)})`,
      };
    }

    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      return {
        ok: false,
        isLocal: true,
        error: `Line ${i + 1}: Expected a JSON object.`,
      };
    }

    const fmt = detectDatasetRecordFormat(parsed as Record<string, unknown>, textField);
    if (!fmt) {
      const customHint = textField ? `a non-empty "${textField}" string, ` : "";
      return {
        ok: false,
        isLocal: true,
        error: `Line ${i + 1}: Record must include ${customHint}a non-empty "text" string, a non-empty "messages" array of {role, content}, "instruction" and "output" strings, or "prompt" and "completion" strings.`,
      };
    }
    formats.add(fmt);
  }

  if (lineCount === 0) {
    return {
      ok: false,
      isLocal: true,
      error: `Dataset file "${trimmed}" is empty (no JSONL records found).`,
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
      maxBytes: 50 * 1024 * 1024,
      label: "Dataset file",
    });
  } catch (err) {
    return {
      ok: false,
      isLocal: true,
      error: err instanceof Error ? err.message : String(err),
    };
  }

  let rawContent: string;
  try {
    rawContent = await readFile(safePath.realPath, "utf8");
  } catch (err) {
    return {
      ok: false,
      isLocal: true,
      error: `Dataset file is not readable: ${err instanceof Error ? err.message : String(err)}`,
    };
  }

  const lowerExt = path.extname(safePath.realPath).toLowerCase();
  if (lowerExt === ".csv") {
    const nonEmptyLines = rawContent
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter((l) => l.length > 0);
    if (nonEmptyLines.length < 2) {
      return {
        ok: false,
        isLocal: true,
        error: `CSV dataset file "${trimmed}" must contain a header row and at least one data row.`,
      };
    }
    return {
      ok: true,
      isLocal: true,
      lineCount: nonEmptyLines.length - 1,
      format: "csv",
    };
  }

  if (lowerExt === ".json") {
    try {
      const parsedWhole = JSON.parse(rawContent) as unknown;
      if (Array.isArray(parsedWhole)) {
        if (parsedWhole.length === 0) {
          return {
            ok: false,
            isLocal: true,
            error: `Dataset file "${trimmed}" is empty (no JSON records found).`,
          };
        }
        const formats = new Set<DatasetRecordFormat>();
        for (let i = 0; i < parsedWhole.length; i++) {
          const entry = parsedWhole[i];
          if (!entry || typeof entry !== "object" || Array.isArray(entry)) {
            return {
              ok: false,
              isLocal: true,
              error: `Record ${i + 1}: Expected a JSON object.`,
            };
          }
          const fmt = detectDatasetRecordFormat(entry as Record<string, unknown>, textField);
          if (!fmt) {
            const customHint = textField ? `a non-empty "${textField}" string, ` : "";
            return {
              ok: false,
              isLocal: true,
              error: `Record ${i + 1}: Record must include ${customHint}a non-empty "text" string, a non-empty "messages" array of {role, content}, "instruction" and "output" strings, or "prompt" and "completion" strings.`,
            };
          }
          formats.add(fmt);
        }
        const format = formats.size === 1 ? [...formats][0]! : "mixed";
        return {
          ok: true,
          isLocal: true,
          lineCount: parsedWhole.length,
          format,
        };
      }
      return {
        ok: false,
        isLocal: true,
        error: `JSON dataset file "${trimmed}" must be a JSON array of objects (or use .jsonl).`,
      };
    } catch {
      // Fall back to JSONL parsing for newline-delimited .json files
    }
  }

  return validateJsonlContent(rawContent, trimmed, textField);
}

function sendApiError(res: Response, err: unknown): void {
  if (err instanceof z.ZodError) {
    res.status(400).json({
      error: "Invalid request parameters",
      issues: err.issues,
    });
    return;
  }
  if (err instanceof CostGuardError) {
    res.status(402).json({
      error: redactSensitiveText(err.message),
      code: err.code,
    });
    return;
  }
  if (err instanceof ProviderError) {
    const status = err.httpStatus ?? (err.retryable ? 503 : 500);
    res.status(status).json({
      error: redactSensitiveText(err.message),
      code: err.code,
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
        : undefined;
    const message = redactSensitiveText(err instanceof Error ? err.message : String(err));
    res.status(statusCode).json({
      error: message,
      ...(code ? { code } : {}),
    });
    return;
  }
  const message = redactSensitiveText(err instanceof Error ? err.message : String(err));
  const status = /unknown recipe|not found/i.test(message) ? 404 : 500;
  res.status(status).json({ error: message });
}

function writeSseEvent(res: Response, event: JobEvent): void {
  if (res.writableEnded || res.destroyed) return;
  res.write(`data: ${JSON.stringify(event)}\n\n`);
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

async function listArchivedOutputs(outputsDir: string, limit = 40): Promise<ListedOutputFile[]> {
  if (!existsSync(outputsDir)) return [];
  const results: ListedOutputFile[] = [];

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
        try {
          const st = await stat(full);
          const encodedRel = rel
            .split("/")
            .map((seg) => encodeURIComponent(seg))
            .join("/");
          results.push({
            kind: classifyOutputKind(entry.name, rel),
            filename: entry.name,
            relativePath: rel,
            url: `/outputs/${encodedRel}`,
            localPath: full,
            sizeBytes: st.size,
            createdAt: st.mtime.toISOString(),
          });
        } catch {
          // skip unreadable file
        }
      }
    }
  }

  await walk(outputsDir, "", 0);
  results.sort((a, b) => Date.parse(b.createdAt) - Date.parse(a.createdAt));
  return results.slice(0, limit);
}

function inspectClientStatuses(mcpUrl: string) {
  return CONNECT_CLIENTS.map((client) => {
    const configPath = defaultConfigPath(client);
    const exists = existsSync(configPath);
    let connected = false;
    let parseError: string | undefined;
    if (exists) {
      try {
        const removePlan = planClientConnect({ client, url: mcpUrl, remove: true });
        connected = removePlan.changed;
      } catch (err: unknown) {
        parseError = err instanceof Error ? err.message : String(err);
      }
    }
    return {
      id: client,
      label: CLIENT_LABELS[client],
      path: configPath,
      exists,
      connected,
      ...(parseError ? { parseError } : {}),
    };
  });
}

export function createApiRouter(orchestrator: Orchestrator, opts: ApiRouterOptions = {}): Router {
  const router = express.Router();
  const startedAtMs = Date.now();
  const version = opts.version ?? "0.1.0";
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

  router.get("/tray-summary", async (_req: Request, res: Response) => {
    try {
      const summary = await orchestrator.getTraySummary();
      res.json(summary);
    } catch (err) {
      sendApiError(res, err);
    }
  });

  router.get("/status", async (_req: Request, res: Response) => {
    try {
      const status = await orchestrator.getStatus({
        version,
        port: opts.port,
      });
      res.json(status);
    } catch (err) {
      sendApiError(res, err);
    }
  });

  router.get("/doctor", async (_req: Request, res: Response) => {
    try {
      const auth = await orchestrator.checkAuth();
      let usage: Awaited<ReturnType<Orchestrator["getUsage"]>> | undefined;
      if (auth.authenticated) {
        try {
          usage = await orchestrator.getUsage(true);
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
      sendApiError(res, err);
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
      sendApiError(res, err);
    }
  });

  router.get("/secrets", async (_req: Request, res: Response) => {
    try {
      const secrets = await orchestrator.secretsStore.listMetadata();
      res.json({ secrets });
    } catch (err) {
      sendApiError(res, err);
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
      sendApiError(res, err);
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
      sendApiError(res, err);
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
      sendApiError(res, err);
    }
  });

  router.get("/policy", (_req: Request, res: Response) => {
    res.json({ policy: orchestrator.getCostGuard().getPolicy() });
  });

  router.put("/policy", (req: Request, res: Response) => {
    try {
      const patch = CostPolicySchema.partial().parse(req.body ?? {});
      const policy = orchestrator.getCostGuard().updatePolicy(patch);
      res.json({ policy });
    } catch (err) {
      sendApiError(res, err);
    }
  });

  // Register static path `/sessions/stop-all` before parameterized `/sessions/:name/*` routes.
  router.post("/sessions/stop-all", async (_req: Request, res: Response) => {
    try {
      const stopped = await orchestrator.stopAllSessions();
      res.json({ stopped });
    } catch (err) {
      sendApiError(res, err);
    }
  });

  router.post("/sessions/:recipeId/start", async (req: Request, res: Response) => {
    try {
      const recipeId = String(req.params.recipeId ?? "");
      const parsed = StartSessionBodySchema.parse(req.body ?? {});
      const session = await orchestrator.ensureService(recipeId, parsed);
      res.status(200).json({ session });
    } catch (err) {
      sendApiError(res, err);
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
      sendApiError(res, err);
    }
  });

  router.post("/sessions/:name/stop", async (req: Request, res: Response) => {
    try {
      const name = String(req.params.name ?? "");
      const stopped = await orchestrator.stopSession(name);
      res.status(200).json({ stopped, name });
    } catch (err) {
      sendApiError(res, err);
    }
  });

  router.post("/jobs", async (req: Request, res: Response) => {
    try {
      const parsed = SubmitJobBodySchema.parse(req.body ?? {});
      const job = await orchestrator.submitJob(parsed.recipeId, parsed.params, {
        gpuPreferences: parsed.gpuPreferences,
        keepAlive: parsed.keepAlive,
        waitOnBusy: parsed.waitOnBusy,
      });
      res.status(202).json({ job });
    } catch (err) {
      sendApiError(res, err);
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

  router.get("/jobs/:id", (req: Request, res: Response) => {
    const id = String(req.params.id ?? "");
    const job = orchestrator.getJob(id);
    if (!job) {
      res.status(404).json({ error: `Job "${id}" not found` });
      return;
    }
    res.json({ job });
  });

  const streamJobEventsHandler = (req: Request, res: Response) => {
    const id = String(req.params.id ?? "");
    const job = orchestrator.getJob(id);
    if (!job) {
      res.status(404).json({ error: `Job "${id}" not found` });
      return;
    }

    res.status(200);
    res.setHeader("Content-Type", "text/event-stream");
    res.setHeader("Cache-Control", "no-cache");
    res.setHeader("Connection", "keep-alive");
    res.flushHeaders?.();

    const now = new Date().toISOString();
    writeSseEvent(res, {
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
    });

    for (const log of job.logs ?? []) {
      writeSseEvent(res, {
        type: "log",
        jobId: job.jobId,
        timestamp: log.timestamp,
        data: log,
      });
    }

    for (const metric of job.metrics) {
      writeSseEvent(res, {
        type: "metric",
        jobId: job.jobId,
        timestamp: metric.timestamp,
        data: metric,
      });
    }

    if (TERMINAL_STATES.has(job.state)) {
      if (job.state === "failed") {
        writeSseEvent(res, {
          type: "error",
          jobId: job.jobId,
          timestamp: job.finishedAt ?? now,
          data: { message: job.error ?? "Job failed", job },
        });
      } else {
        writeSseEvent(res, {
          type: "done",
          jobId: job.jobId,
          timestamp: job.finishedAt ?? now,
          data: { job },
        });
      }
      res.end();
      return;
    }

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
      clearInterval(keepAlive);
      unsubscribe();
    };

    const unsubscribe = orchestrator.subscribeJobEvents(id, (event) => {
      writeSseEvent(res, event);
      if (event.type === "done" || event.type === "error") {
        cleanup();
        if (!res.writableEnded) {
          res.end();
        }
      }
    });

    res.on("close", cleanup);
  };

  router.get("/jobs/:id/events", streamJobEventsHandler);
  router.get("/jobs/:id/logs", streamJobEventsHandler);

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
      sendApiError(res, err);
    }
  });

  router.post("/generate/music", async (req: Request, res: Response) => {
    try {
      const parsed = GenerateMusicBodySchema.parse(req.body ?? {});
      const result = await runMusicGeneration(orchestrator, parsed);
      res.status(200).json({
        local_path: result.localPath,
        url: result.url,
        filename: result.filename,
        duration_sec: result.durationSec,
        sample_rate: result.sampleRate,
        gpu: result.session.gpu,
        session: result.session.name,
      });
    } catch (err) {
      sendApiError(res, err);
    }
  });

  router.post("/generate/video", async (req: Request, res: Response) => {
    try {
      const parsed = GenerateVideoBodySchema.parse(req.body ?? {});
      const result = await runVideoGeneration(orchestrator, parsed);
      res.status(200).json({
        local_path: result.localPath,
        url: result.url,
        filename: result.filename,
        frames: result.frames,
        fps: result.fps,
        width: result.width,
        height: result.height,
        gpu: result.session.gpu,
        session: result.session.name,
      });
    } catch (err) {
      sendApiError(res, err);
    }
  });

  router.post("/generate/vision", async (req: Request, res: Response) => {
    try {
      const parsed = GenerateVisionBodySchema.parse(req.body ?? {});
      const result = await runVisionAnalysis(orchestrator, parsed);
      res.status(200).json({
        text: result.text,
        model: result.model,
        width: result.width,
        height: result.height,
        elapsed_sec: result.elapsedSec,
        gpu: result.session.gpu,
        session: result.session.name,
      });
    } catch (err) {
      sendApiError(res, err);
    }
  });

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
      sendApiError(res, err);
    }
  });

  router.get("/clients", (req: Request, res: Response) => {
    try {
      const defaultMcpUrl = resolveMcpUrl(req);
      res.json({
        mcpUrl: defaultMcpUrl,
        clients: inspectClientStatuses(defaultMcpUrl),
      });
    } catch (err) {
      sendApiError(res, err);
    }
  });

  router.post("/clients/:client/connect", (req: Request, res: Response) => {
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
      res.json({
        ok: true,
        client: rawClient,
        path: result.path,
        changed: result.changed,
        backupPath: result.backupPath,
        clients: inspectClientStatuses(defaultMcpUrl),
      });
    } catch (err) {
      sendApiError(res, err);
    }
  });

  router.post("/clients/:client/disconnect", (req: Request, res: Response) => {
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
      res.json({
        ok: true,
        client: rawClient,
        path: result.path,
        changed: result.changed,
        backupPath: result.backupPath,
        clients: inspectClientStatuses(defaultMcpUrl),
      });
    } catch (err) {
      sendApiError(res, err);
    }
  });

  return router;
}
