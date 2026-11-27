import os from "node:os";
import path from "node:path";
import { toNodeHandler } from "@modelcontextprotocol/node";
import { type McpHttpHandler, McpServer, createMcpHandler } from "@modelcontextprotocol/server";
import express, { type Express, type Request, type Response } from "express";
import type { Logger } from "pino";
import { z } from "zod";
import { CostGuardError } from "../core/cost-guard.js";
import type { Orchestrator } from "../core/orchestrator.js";
import { assertSafeLocalPath } from "../core/path-safety.js";
import { redactSensitiveParams, redactSensitiveText } from "../core/secrets-store.js";
import { CapabilitySchema, GpuTierSchema, type JobRecord } from "../core/types.js";
import { ProviderError } from "../providers/base.js";
import {
  chatCompletionViaOrchestrator,
  generateImageViaOrchestrator,
  generateSpeechViaOrchestrator,
  transcribeAudioViaOrchestrator,
} from "./openai-proxy.js";

function expandHomePath(rawPath: string): string {
  if (rawPath === "~") return os.homedir();
  if (rawPath.startsWith("~/") || rawPath.startsWith("~\\")) {
    return path.join(os.homedir(), rawPath.slice(2));
  }
  return rawPath;
}

function sanitizeJobForMcp(job: JobRecord, includeLogs = true): JobRecord {
  return {
    ...job,
    params: redactSensitiveParams(job.params),
    ...(job.error ? { error: redactSensitiveText(job.error) } : {}),
    logs: includeLogs
      ? (job.logs ?? []).slice(-50).map((entry) => ({
          ...entry,
          line: redactSensitiveText(entry.line),
        }))
      : undefined,
  };
}

export const MCP_BODY_LIMIT_BYTES = 4 * 1024 * 1024;

export interface MountMcpOptions {
  version?: string;
  port?: number;
  logger?: Logger;
}

const SERVER_INSTRUCTIONS =
  "colab-forge orchestrates on-demand Google Colab GPUs for model training and GenAI inference. " +
  "Check colab_status before starting expensive GPUs to verify Compute Unit balance and active sessions. " +
  "Prefer smaller GPUs (T4/L4) for TTS and small workloads, and L4/A100/G4 for training or large models. " +
  "Training jobs download checkpoints locally and automatically stop their VM upon completion. " +
  "Stop unused sessions with stop_session or stop_all_sessions when finished.";

function okResult(payload: unknown) {
  return {
    content: [
      {
        type: "text" as const,
        text: JSON.stringify(payload, null, 2),
      },
    ],
  };
}

function errResult(err: unknown) {
  const message = redactSensitiveText(err instanceof Error ? err.message : String(err));
  let code = "TOOL_ERROR";
  if (err instanceof CostGuardError) code = err.code;
  else if (err instanceof ProviderError) code = err.code;
  else if (
    err &&
    typeof err === "object" &&
    "code" in err &&
    typeof (err as { code?: unknown }).code === "string"
  ) {
    code = (err as { code: string }).code;
  }
  return {
    isError: true,
    content: [
      {
        type: "text" as const,
        text: JSON.stringify({ ok: false, error: { code, message } }, null, 2),
      },
    ],
  };
}

async function runTool<T>(fn: () => Promise<T> | T) {
  try {
    const result = await fn();
    return okResult(result);
  } catch (err) {
    return errResult(err);
  }
}

export function buildMcpServer(orchestrator: Orchestrator, opts: MountMcpOptions = {}): McpServer {
  const server = new McpServer(
    {
      name: "colab-forge",
      version: opts.version ?? "0.1.0",
    },
    {
      instructions: SERVER_INSTRUCTIONS,
    },
  );

  server.registerTool(
    "colab_status",
    {
      description:
        "Get live Google Colab Compute Unit balance, burn rate, active GPU sessions with idle timeouts, cost policy, and recent jobs.",
      inputSchema: z.object({}),
    },
    async () =>
      runTool(async () => {
        const status = await orchestrator.getStatus({
          version: opts.version,
          port: opts.port,
        });
        return {
          ...status,
          jobs: status.jobs.map((job) => sanitizeJobForMcp(job, false)),
        };
      }),
  );

  server.registerTool(
    "list_recipes",
    {
      description:
        "List all available training and GenAI recipes with GPU preference chains, estimated CU/hr rates, and parameter schemas.",
      inputSchema: z.object({
        capability: CapabilitySchema.optional().describe(
          "Optional capability filter (training, image, tts, stt, llm, custom).",
        ),
      }),
    },
    async ({ capability }) =>
      runTool(() => {
        const all = orchestrator.listRecipes();
        const recipes = capability ? all.filter((r) => r.capability === capability) : all;
        return { recipes };
      }),
  );

  server.registerTool(
    "start_training_lora",
    {
      description:
        "Start an asynchronous QLoRA/LoRA fine-tuning job (train-sft-lora). Downloads the trained adapter locally and automatically stops the GPU VM when done.",
      inputSchema: z
        .object({
          model: z.string().optional().describe("Hugging Face causal LM repo ID."),
          baseModel: z.string().optional().describe("Alias for model."),
          dataset: z
            .string()
            .optional()
            .describe("Local .jsonl/.json/.csv path or Hugging Face dataset ID."),
          datasetPath: z.string().optional().describe("Alias for dataset (local path)."),
          datasetId: z.string().optional().describe("Alias for dataset (HF dataset ID)."),
          maxSteps: z.number().int().positive().optional(),
          epochs: z.number().positive().optional(),
          learningRate: z.number().positive().optional(),
          loraR: z.number().int().positive().optional(),
          loraAlpha: z.number().int().positive().optional(),
          batchSize: z.number().int().positive().optional(),
          gradAccum: z.number().int().positive().optional(),
          use4bit: z.boolean().optional(),
          maxSeqLen: z.number().int().positive().optional(),
          hfToken: z.string().optional(),
          pushToHub: z.string().optional(),
          gpuPreferences: z.array(GpuTierSchema).optional(),
          keepAlive: z.boolean().optional(),
        })
        .passthrough(),
    },
    async (args) =>
      runTool(async () => {
        const {
          gpuPreferences,
          keepAlive,
          baseModel,
          datasetPath,
          datasetId,
          model,
          dataset,
          ...rest
        } = args;
        const params: Record<string, unknown> = {
          ...rest,
          ...((model ?? baseModel) ? { model: model ?? baseModel } : {}),
          ...((dataset ?? datasetPath ?? datasetId)
            ? { dataset: dataset ?? datasetPath ?? datasetId }
            : {}),
        };
        const job = await orchestrator.submitJob("train-sft-lora", params, {
          gpuPreferences,
          keepAlive,
        });
        return { job: sanitizeJobForMcp(job, false) };
      }),
  );

  server.registerTool(
    "start_training_script",
    {
      description:
        "Upload a local Python training script or project folder and run it on a Colab GPU (train-script). Downloads /content/output locally and auto-stops the VM.",
      inputSchema: z
        .object({
          entrypoint: z
            .string()
            .optional()
            .describe("Local path to Python script or relative path inside projectDir."),
          scriptPath: z.string().optional().describe("Alias for entrypoint."),
          projectDir: z.string().optional().describe("Optional local project folder to upload."),
          dataDir: z.string().optional().describe("Optional local dataset file or directory."),
          dataPath: z.string().optional().describe("Alias for dataDir."),
          requirementsFile: z.string().optional().describe("Optional local requirements.txt path."),
          requirementsPath: z.string().optional().describe("Alias for requirementsFile."),
          args: z.array(z.string()).optional().describe("CLI arguments passed to the script."),
          packages: z
            .array(z.string())
            .optional()
            .describe("Extra Python packages to install via uv."),
          env: z.record(z.string(), z.string()).optional(),
          gpuPreferences: z.array(GpuTierSchema).optional(),
          keepAlive: z.boolean().optional(),
        })
        .passthrough(),
    },
    async (args) =>
      runTool(async () => {
        const {
          gpuPreferences,
          keepAlive,
          entrypoint,
          scriptPath,
          dataDir,
          dataPath,
          requirementsFile,
          requirementsPath,
          ...rest
        } = args;
        const resolvedEntrypoint = entrypoint ?? scriptPath;
        if (!resolvedEntrypoint) {
          throw new Error("Missing required parameter: entrypoint (or scriptPath).");
        }
        const params: Record<string, unknown> = {
          ...rest,
          entrypoint: resolvedEntrypoint,
          ...((dataDir ?? dataPath) ? { dataDir: dataDir ?? dataPath } : {}),
          ...((requirementsFile ?? requirementsPath)
            ? { requirementsFile: requirementsFile ?? requirementsPath }
            : {}),
        };
        const job = await orchestrator.submitJob("train-script", params, {
          gpuPreferences,
          keepAlive,
        });
        return { job: sanitizeJobForMcp(job, false) };
      }),
  );

  server.registerTool(
    "get_job_status",
    {
      description:
        "Inspect a training job's current state, live loss/step metrics, artifacts path, and recent log lines.",
      inputSchema: z.object({
        jobId: z.string().min(1),
        includeLogs: z
          .boolean()
          .optional()
          .describe("Include up to the last 50 log entries (default true)."),
      }),
    },
    async ({ jobId, includeLogs }) =>
      runTool(() => {
        const job = orchestrator.getJob(jobId);
        if (!job) {
          throw new Error(`Job "${jobId}" not found.`);
        }
        const showLogs = includeLogs ?? true;
        return {
          job: sanitizeJobForMcp(job, showLogs),
        };
      }),
  );

  server.registerTool(
    "cancel_job",
    {
      description: "Cancel a running or queued training job and immediately stop its Colab GPU VM.",
      inputSchema: z.object({
        jobId: z.string().min(1),
      }),
    },
    async ({ jobId }) =>
      runTool(async () => {
        const job = await orchestrator.cancelJob(jobId);
        if (!job) {
          throw new Error(`Job "${jobId}" not found.`);
        }
        return { job: sanitizeJobForMcp(job, false) };
      }),
  );

  server.registerTool(
    "generate_image",
    {
      description:
        "Generate an image using the image-flux recipe (lazy-boots a Colab GPU if needed), archives the PNG locally, and returns local file path and metadata.",
      inputSchema: z.object({
        prompt: z.string().min(1),
        size: z.string().optional(),
        steps: z.number().int().positive().optional(),
        seed: z.number().int().optional(),
        model: z.string().optional(),
        gpuPreferences: z.array(GpuTierSchema).optional(),
      }),
    },
    async (args) =>
      runTool(async () => {
        const { session, payload, archivedFiles } = await generateImageViaOrchestrator(
          orchestrator,
          args,
        );
        const first = archivedFiles[0];
        return {
          sessionName: session.name,
          gpu: session.gpu,
          localPath: first?.localPath ?? null,
          url: first?.url ?? null,
          files: archivedFiles,
          created: payload.created,
        };
      }),
  );

  server.registerTool(
    "generate_speech",
    {
      description:
        "Synthesize speech audio using the voice-tts recipe (lazy-boots a Colab GPU if needed), archives the WAV locally, and returns local path and metadata.",
      inputSchema: z.object({
        input: z.string().min(1),
        voice: z.string().optional(),
        speed: z.number().positive().optional(),
        response_format: z.string().optional(),
        model: z.string().optional(),
        gpuPreferences: z.array(GpuTierSchema).optional(),
      }),
    },
    async (args) =>
      runTool(async () => {
        const result = await generateSpeechViaOrchestrator(orchestrator, args);
        return {
          sessionName: result.session.name,
          gpu: result.session.gpu,
          localPath: result.localPath,
          url: result.url,
          contentType: result.contentType,
          bytes: result.audioBuffer.byteLength,
        };
      }),
  );

  server.registerTool(
    "transcribe_audio",
    {
      description:
        "Transcribe speech audio using the whisper-stt recipe (lazy-boots a Colab T4/L4 GPU if needed), archives the transcript JSON locally under outputs/transcripts/, and returns transcript text, local archive path, and session metadata.",
      inputSchema: z.object({
        audioPath: z
          .string()
          .min(1)
          .optional()
          .describe("Local path to an audio file (.wav, .mp3, .m4a, .ogg, .flac)."),
        audioBase64: z
          .string()
          .min(1)
          .optional()
          .describe("Base64-encoded audio bytes (alternative to audioPath)."),
        filename: z
          .string()
          .min(1)
          .optional()
          .describe("Optional filename hint (e.g. recording.wav) when using audioBase64."),
        language: z
          .string()
          .min(1)
          .optional()
          .describe("Optional ISO-639-1 language code (e.g. en, es, fr)."),
        prompt: z.string().optional().describe("Optional initial prompt or vocabulary hint."),
        model: z.string().optional().describe("Optional Whisper model override."),
        gpuPreferences: z.array(GpuTierSchema).optional(),
      }),
    },
    async (args) =>
      runTool(async () => {
        if (!args.audioPath && !args.audioBase64) {
          throw new Error("Missing required parameter: provide either audioPath or audioBase64.");
        }
        let validatedAudioPath: string | undefined;
        if (args.audioPath) {
          const safe = await assertSafeLocalPath(expandHomePath(args.audioPath), {
            kind: "file",
            maxBytes: 100 * 1024 * 1024,
            label: "Audio file",
          });
          validatedAudioPath = safe.realPath;
        }
        const result = await transcribeAudioViaOrchestrator(orchestrator, {
          filePath: validatedAudioPath,
          audio_base64: args.audioBase64,
          filename: args.filename,
          language: args.language,
          prompt: args.prompt,
          model: args.model,
          gpuPreferences: args.gpuPreferences,
        });
        return {
          sessionName: result.session.name,
          gpu: result.session.gpu,
          text: result.payload.text,
          ...(result.payload.language !== undefined ? { language: result.payload.language } : {}),
          ...(result.payload.duration !== undefined ? { duration: result.payload.duration } : {}),
          localPath: result.localPath,
          url: result.url,
        };
      }),
  );

  server.registerTool(
    "chat_completion",
    {
      description:
        "Run a chat completion against the llm-serve recipe (lazy-boots a Colab GPU if needed).",
      inputSchema: z.object({
        messages: z
          .array(
            z.object({
              role: z.string(),
              content: z.string(),
            }),
          )
          .min(1),
        model: z.string().optional(),
        temperature: z.number().optional(),
        max_tokens: z.number().int().positive().optional(),
        gpuPreferences: z.array(GpuTierSchema).optional(),
      }),
    },
    async (args) =>
      runTool(async () => {
        const { session, payload } = await chatCompletionViaOrchestrator(orchestrator, args);
        return {
          sessionName: session.name,
          gpu: session.gpu,
          completion: payload,
        };
      }),
  );

  server.registerTool(
    "extend_session",
    {
      description: "Extend the idle auto-stop timeout of an active GPU service session.",
      inputSchema: z.object({
        name: z.string().min(1).describe("Session name or recipe ID."),
        extraSeconds: z
          .number()
          .int()
          .positive()
          .optional()
          .describe("Seconds to add (default 600)."),
      }),
    },
    async ({ name, extraSeconds }) =>
      runTool(() => {
        const session = orchestrator.extendSession(name, extraSeconds ?? 600);
        if (!session) {
          throw new Error(`Session "${name}" not found.`);
        }
        return { session };
      }),
  );

  server.registerTool(
    "stop_session",
    {
      description: "Stop a specific active Colab GPU session and close its SSH tunnel immediately.",
      inputSchema: z.object({
        name: z.string().min(1).describe("Session name or recipe ID."),
      }),
    },
    async ({ name }) =>
      runTool(async () => {
        const stopped = await orchestrator.stopSession(name);
        return { stopped, name };
      }),
  );

  server.registerTool(
    "stop_all_sessions",
    {
      description:
        "Emergency kill switch: stop all active Colab GPU sessions and cancel active jobs.",
      inputSchema: z.object({}),
    },
    async () =>
      runTool(async () => {
        const stopped = await orchestrator.stopAllSessions();
        return { stopped };
      }),
  );

  return server;
}

export function createColabMcpHandler(
  orchestrator: Orchestrator,
  opts: MountMcpOptions = {},
): McpHttpHandler {
  return createMcpHandler(() => buildMcpServer(orchestrator, opts), {
    legacy: "stateless",
    maxRequestBodySize: MCP_BODY_LIMIT_BYTES,
    onerror: (err) => {
      opts.logger?.warn({ err: err.message }, "mcp handler error");
    },
  });
}

/**
 * Mount Streamable HTTP MCP endpoints (POST/GET/DELETE /mcp) on an Express app,
 * following the `@modelcontextprotocol/server` v2 stateless handler + `@modelcontextprotocol/node` pattern.
 */
export function mountMcp(
  app: Express,
  orchestrator: Orchestrator,
  opts: MountMcpOptions = {},
): McpHttpHandler {
  const handler = createColabMcpHandler(orchestrator, opts);
  const nodeHandler = toNodeHandler(handler, {
    maxRequestBodySize: MCP_BODY_LIMIT_BYTES,
    onerror: (err) => {
      opts.logger?.error({ err: err.message }, "mcp node adapter error");
    },
  });
  const jsonParser = express.json({ limit: MCP_BODY_LIMIT_BYTES });

  const serve = (req: Request, res: Response) => {
    void nodeHandler(req, res, req.method === "POST" ? req.body : undefined);
  };

  app.post("/mcp", jsonParser, serve);
  app.get("/mcp", serve);
  app.delete("/mcp", serve);

  return handler;
}
