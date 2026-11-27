import { mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import express, { type Request, type Response, type Router } from "express";
import { ulid } from "ulid";
import { CostGuardError } from "../core/cost-guard.js";
import type { Orchestrator } from "../core/orchestrator.js";
import type { GpuTier, SessionRecord } from "../core/types.js";
import { ProviderError } from "../providers/base.js";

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

function sendOpenAiError(res: Response, err: unknown): void {
  if (err instanceof CostGuardError) {
    res.status(402).json({
      error: {
        message: err.message,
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
        message: err.message,
        type: "provider_error",
        code: err.code,
      },
    });
    return;
  }
  const message = err instanceof Error ? err.message : String(err);
  res.status(500).json({
    error: {
      message,
      type: "server_error",
      code: "internal_error",
    },
  });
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
  const { gpuPreferences, recipeId, ...upstreamBody } = body;
  const session = await orchestrator.ensureService(recipeId ?? "image-flux", {
    gpuPreferences,
  });
  orchestrator.touchSession(session.name);

  if (!session.endpoint) {
    throw new Error(`Service session "${session.name}" has no active tunnel endpoint.`);
  }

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

  orchestrator.touchSession(session.name);
  return { session, payload, archivedFiles };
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
  const session = await orchestrator.ensureService(recipeId ?? "voice-tts", {
    gpuPreferences,
  });
  orchestrator.touchSession(session.name);

  if (!session.endpoint) {
    throw new Error(`Service session "${session.name}" has no active tunnel endpoint.`);
  }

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

  orchestrator.touchSession(session.name);
  return { session, audioBuffer, contentType, localPath, url };
}

export async function chatCompletionViaOrchestrator(
  orchestrator: Orchestrator,
  body: ChatCompletionParams,
): Promise<{
  session: SessionRecord;
  payload: Record<string, unknown>;
}> {
  const { gpuPreferences, recipeId, ...upstreamBody } = body;
  const session = await orchestrator.ensureService(recipeId ?? "llm-serve", {
    gpuPreferences,
  });
  orchestrator.touchSession(session.name);

  if (!session.endpoint) {
    throw new Error(`Service session "${session.name}" has no active tunnel endpoint.`);
  }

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
  orchestrator.touchSession(session.name);
  return { session, payload };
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
      const session = await orchestrator.ensureService(recipeId ?? "llm-serve", {
        gpuPreferences,
      });
      orchestrator.touchSession(session.name);

      if (!session.endpoint) {
        throw new Error(`Service session "${session.name}" has no active tunnel endpoint.`);
      }

      const abort = new AbortController();
      req.on("close", () => abort.abort());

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
          orchestrator.touchSession(session.name);
        }
        return;
      }

      const text = await upstream.text();
      orchestrator.touchSession(session.name);
      res.status(upstream.status).setHeader("Content-Type", contentType).send(text);
    } catch (err) {
      if (res.headersSent) {
        if (!res.writableEnded) res.end();
        return;
      }
      sendOpenAiError(res, err);
    }
  });

  return router;
}
