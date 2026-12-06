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
  runEmbeddings,
  runMusicGeneration,
  runVideoGeneration,
  runVisionAnalysis,
  transcribeAudioViaOrchestrator,
} from "./openai-proxy.js";
import { getAppVersion } from "./version.js";

const MAX_EXTEND_SECONDS = 3600;

function expandHomePath(rawPath: string): string {
  if (rawPath === "~") return os.homedir();
  if (rawPath.startsWith("~/") || rawPath.startsWith("~\\")) {
    return path.join(os.homedir(), rawPath.slice(2));
  }
  return rawPath;
}

function sanitizeJobForMcp(
  job: JobRecord,
  includeLogs = true,
  extraSecrets?: Iterable<string>,
): JobRecord {
  return {
    ...job,
    params: redactSensitiveParams(job.params, extraSecrets),
    ...(job.error ? { error: redactSensitiveText(job.error, extraSecrets) } : {}),
    logs: includeLogs
      ? (job.logs ?? []).slice(-50).map((entry) => ({
          ...entry,
          line: redactSensitiveText(entry.line, extraSecrets),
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

function okResult(payload: unknown, compact = false) {
  return {
    content: [
      {
        type: "text" as const,
        text: compact ? JSON.stringify(payload) : JSON.stringify(payload, null, 2),
      },
    ],
  };
}

function errResult(err: unknown, extraSecrets?: Iterable<string>) {
  const message = redactSensitiveText(
    err instanceof Error ? err.message : String(err),
    extraSecrets,
  );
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

function assertTrustRemoteCodeOptIn(trustRemoteCode?: boolean): void {
  if (trustRemoteCode === true && process.env.COLAB_FORGE_ALLOW_TRUST_REMOTE_CODE !== "1") {
    const err = new Error(
      "trustRemoteCode=true is disabled by default. Set COLAB_FORGE_ALLOW_TRUST_REMOTE_CODE=1 on the daemon to allow executing remote Hugging Face model code.",
    ) as Error & { code?: string };
    err.code = "TRUST_REMOTE_CODE_DISABLED";
    throw err;
  }
}

export function buildMcpServer(orchestrator: Orchestrator, opts: MountMcpOptions = {}): McpServer {
  const version = opts.version ?? getAppVersion();
  const server = new McpServer(
    {
      name: "colab-forge",
      version,
    },
    {
      instructions: SERVER_INSTRUCTIONS,
    },
  );

  async function runTool<T>(fn: () => Promise<T> | T, compact = false) {
    try {
      const result = await fn();
      return okResult(result, compact);
    } catch (err) {
      return errResult(err, orchestrator.secretsStore.getLoadedValues());
    }
  }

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
          version,
          port: opts.port,
        });
        const extraSecrets = orchestrator.secretsStore.getLoadedValues();
        return {
          ...status,
          jobs: status.jobs.map((job) => sanitizeJobForMcp(job, false, extraSecrets)),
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
          "Optional capability filter (training, image, tts, stt, llm, music, video, vision, embeddings, custom).",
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
      inputSchema: z.object({
        model: z.string().min(1).optional().describe("Hugging Face causal LM repo ID."),
        baseModel: z.string().min(1).optional().describe("Alias for model."),
        dataset: z
          .string()
          .min(1)
          .optional()
          .describe("Local .jsonl/.json/.csv path or Hugging Face dataset ID."),
        datasetPath: z.string().min(1).optional().describe("Alias for dataset (local path)."),
        datasetId: z.string().min(1).optional().describe("Alias for dataset (HF dataset ID)."),
        textField: z.string().min(1).optional().describe("Custom text column name in dataset."),
        maxSteps: z.number().int().positive().optional(),
        epochs: z.number().positive().optional(),
        learningRate: z.number().positive().optional(),
        loraR: z.number().int().positive().optional(),
        loraAlpha: z.number().int().positive().optional(),
        batchSize: z.number().int().positive().optional(),
        gradAccum: z.number().int().positive().optional(),
        use4bit: z.boolean().optional(),
        useRslora: z.boolean().optional(),
        neftuneNoiseAlpha: z.number().min(0).max(20).optional(),
        maxSeqLen: z.number().int().positive().optional(),
        trustRemoteCode: z
          .boolean()
          .optional()
          .describe("Requires COLAB_FORGE_ALLOW_TRUST_REMOTE_CODE=1 on the daemon."),
        hfToken: z.string().min(1).optional(),
        resumeFromCheckpoint: z.union([z.boolean(), z.string().min(1)]).optional(),
        saveCheckpoints: z.boolean().optional(),
        pushToHub: z.union([z.boolean(), z.string().min(1)]).optional(),
        hubModelId: z.string().min(1).optional(),
        gpuPreferences: z.array(GpuTierSchema).optional(),
        highMem: z
          .boolean()
          .optional()
          .describe(
            "Request High-RAM runtime shape (--high-mem / shape=hm, e.g. A100 80 GB VRAM / 167 GB RAM). Ignored on single-shape tiers (G4, L4, H100).",
          ),
        keepAlive: z.boolean().optional(),
        waitOnBusy: z
          .boolean()
          .optional()
          .describe("Retry across busy/503 GPU tiers until a machine provisions (default true)."),
        maxWaitSec: z
          .number()
          .int()
          .min(10)
          .max(1800)
          .optional()
          .describe("Maximum seconds to keep retrying busy/503 GPUs (default 300)."),
      }),
    },
    async (args) =>
      runTool(async () => {
        assertTrustRemoteCodeOptIn(args.trustRemoteCode);
        const {
          gpuPreferences,
          highMem,
          keepAlive,
          waitOnBusy,
          maxWaitSec,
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
          highMem,
          keepAlive,
          waitOnBusy,
          ...(maxWaitSec !== undefined ? { maxWaitMs: maxWaitSec * 1000 } : {}),
        });
        return {
          job: sanitizeJobForMcp(job, false, orchestrator.secretsStore.getLoadedValues()),
        };
      }),
  );

  server.registerTool(
    "start_training_script",
    {
      description:
        "Upload a local Python training script or project folder and run it on a Colab GPU (train-script). Downloads /content/output locally and auto-stops the VM.",
      inputSchema: z.object({
        entrypoint: z
          .string()
          .min(1)
          .optional()
          .describe("Local path to Python script or relative path inside projectDir."),
        scriptPath: z.string().min(1).optional().describe("Alias for entrypoint."),
        projectDir: z
          .string()
          .min(1)
          .optional()
          .describe("Optional local project folder to upload."),
        dataDir: z.string().min(1).optional().describe("Optional local dataset file or directory."),
        dataPath: z.string().min(1).optional().describe("Alias for dataDir."),
        requirementsFile: z
          .string()
          .min(1)
          .optional()
          .describe("Optional local requirements.txt path."),
        requirementsPath: z.string().min(1).optional().describe("Alias for requirementsFile."),
        args: z.array(z.string()).optional().describe("CLI arguments passed to the script."),
        packages: z
          .array(z.string())
          .optional()
          .describe("Extra Python packages to install via uv."),
        env: z.record(z.string(), z.string()).optional(),
        gpuPreferences: z.array(GpuTierSchema).optional(),
        highMem: z
          .boolean()
          .optional()
          .describe(
            "Request High-RAM runtime shape (--high-mem / shape=hm, e.g. A100 80 GB VRAM / 167 GB RAM). Ignored on single-shape tiers (G4, L4, H100).",
          ),
        keepAlive: z.boolean().optional(),
        waitOnBusy: z
          .boolean()
          .optional()
          .describe("Retry across busy/503 GPU tiers until a machine provisions (default true)."),
        maxWaitSec: z
          .number()
          .int()
          .min(10)
          .max(1800)
          .optional()
          .describe("Maximum seconds to keep retrying busy/503 GPUs (default 300)."),
      }),
    },
    async (args) =>
      runTool(async () => {
        const {
          gpuPreferences,
          highMem,
          keepAlive,
          waitOnBusy,
          maxWaitSec,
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
          highMem,
          keepAlive,
          waitOnBusy,
          ...(maxWaitSec !== undefined ? { maxWaitMs: maxWaitSec * 1000 } : {}),
        });
        return {
          job: sanitizeJobForMcp(job, false, orchestrator.secretsStore.getLoadedValues()),
        };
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
          job: sanitizeJobForMcp(job, showLogs, orchestrator.secretsStore.getLoadedValues()),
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
        return {
          job: sanitizeJobForMcp(job, false, orchestrator.secretsStore.getLoadedValues()),
        };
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
        reasoning_effort: z
          .enum(["none", "minimal", "low", "medium", "high", "xhigh", "max"])
          .optional(),
        backend: z.enum(["auto", "vllm", "tensorfold", "transformers"]).optional(),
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
    "generate_music",
    {
      description:
        "Generate music audio from a text prompt using the music-gen recipe (lazy-boots a Colab GPU if needed), archives the WAV locally under outputs/music/, and returns local path and metadata.",
      inputSchema: z.object({
        prompt: z.string().min(1).describe("Text description of the music to generate."),
        durationSec: z
          .number()
          .min(2)
          .max(30)
          .optional()
          .describe("Audio duration in seconds (2..30, default 8)."),
        guidanceScale: z.number().positive().optional().describe("Classifier-free guidance scale."),
        seed: z.number().int().optional().describe("Optional random seed."),
        model: z.string().optional().describe("Optional MusicGen model override."),
        gpu: GpuTierSchema.optional().describe("Optional preferred GPU tier."),
      }),
    },
    async (args) =>
      runTool(async () => {
        const result = await runMusicGeneration(orchestrator, args);
        return {
          localPath: result.localPath,
          url: result.url,
          filename: result.filename,
          durationSec: result.durationSec,
          sampleRate: result.sampleRate,
          gpu: result.session.gpu,
        };
      }),
  );

  server.registerTool(
    "generate_video",
    {
      description:
        "Generate an MP4 video from a text prompt using the video-gen recipe (lazy-boots a Colab GPU if needed), archives the MP4 locally under outputs/videos/, and returns local path and metadata.",
      inputSchema: z.object({
        prompt: z.string().min(1).describe("Text description of the video to generate."),
        negativePrompt: z.string().optional().describe("Optional negative prompt."),
        width: z.number().int().positive().optional().describe("Video width in pixels."),
        height: z.number().int().positive().optional().describe("Video height in pixels."),
        numFrames: z.number().int().positive().optional().describe("Number of video frames."),
        steps: z.number().int().positive().optional().describe("Diffusion inference steps."),
        fps: z.number().int().positive().optional().describe("Frames per second."),
        guidanceScale: z.number().positive().optional().describe("Classifier-free guidance scale."),
        seed: z.number().int().optional().describe("Optional random seed."),
        model: z.string().optional().describe("Optional video diffusion model override."),
        gpu: GpuTierSchema.optional().describe("Optional preferred GPU tier."),
      }),
    },
    async (args) =>
      runTool(async () => {
        const result = await runVideoGeneration(orchestrator, args);
        return {
          localPath: result.localPath,
          url: result.url,
          filename: result.filename,
          frames: result.frames,
          fps: result.fps,
          width: result.width,
          height: result.height,
          gpu: result.session.gpu,
        };
      }),
  );

  server.registerTool(
    "analyze_image",
    {
      description:
        "Analyze an image with a Vision-Language Model using the vision-vlm recipe (lazy-boots a Colab GPU if needed). Provide either imagePath or imageBase64.",
      inputSchema: z.object({
        imagePath: z
          .string()
          .min(1)
          .optional()
          .describe("Local path to an image file (.png, .jpg, .jpeg, .webp)."),
        imageBase64: z
          .string()
          .min(1)
          .optional()
          .describe("Base64-encoded image bytes (alternative to imagePath)."),
        prompt: z.string().optional().describe("Question or instruction about the image."),
        maxTokens: z.number().int().positive().optional().describe("Maximum tokens to generate."),
        temperature: z.number().min(0).max(2).optional().describe("Sampling temperature."),
        model: z.string().optional().describe("Optional Vision-Language model override."),
        gpu: GpuTierSchema.optional().describe("Optional preferred GPU tier."),
      }),
    },
    async (args) =>
      runTool(async () => {
        if (!args.imagePath && !args.imageBase64) {
          throw new Error("Missing required parameter: provide either imagePath or imageBase64.");
        }
        let validatedImagePath: string | undefined;
        if (args.imagePath) {
          const safe = await assertSafeLocalPath(expandHomePath(args.imagePath), {
            kind: "file",
            maxBytes: 25 * 1024 * 1024,
            label: "Image file",
          });
          validatedImagePath = safe.realPath;
        }
        const result = await runVisionAnalysis(orchestrator, {
          imagePath: validatedImagePath,
          imageBase64: args.imageBase64,
          prompt: args.prompt,
          maxTokens: args.maxTokens,
          temperature: args.temperature,
          model: args.model,
          gpu: args.gpu,
        });
        return {
          text: result.text,
          model: result.model,
          width: result.width,
          height: result.height,
          elapsedSec: result.elapsedSec,
          gpu: result.session.gpu,
        };
      }),
  );

  server.registerTool(
    "create_embeddings",
    {
      description:
        "Generate dense vector embeddings using the embed-serve recipe (lazy-boots a Colab GPU if needed) via the OpenAI-compatible /v1/embeddings worker.",
      inputSchema: z.object({
        input: z
          .union([z.string().min(1), z.array(z.string()).min(1)])
          .describe("Single text string or non-empty array of strings to embed."),
        model: z.string().optional().describe("Optional embedding model override."),
        dimensions: z
          .number()
          .int()
          .min(16)
          .max(8192)
          .optional()
          .describe("Optional Matryoshka (MRL) output embedding dimension truncation."),
        gpu: GpuTierSchema.optional().describe("Optional preferred GPU tier."),
      }),
    },
    async (args) =>
      runTool(async () => {
        const result = await runEmbeddings(orchestrator, args);
        const data = Array.isArray(result.data) ? result.data : [];
        const dimensions = Array.isArray(data[0]?.embedding) ? data[0].embedding.length : 0;
        return {
          model: result.model,
          count: data.length,
          dimensions,
          data,
          usage: result.usage,
        };
      }, true),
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
          .max(MAX_EXTEND_SECONDS)
          .optional()
          .describe(`Seconds to add (default 600, max ${MAX_EXTEND_SECONDS}).`),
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
