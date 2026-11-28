import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { parseArgs } from "node:util";
import {
  DEFAULT_DAEMON_HOST,
  DEFAULT_DAEMON_PORT,
  GPU_TIERS,
  type GpuTier,
} from "../core/types.js";
import { getDaemonAuthHeaders, isLoopbackBaseUrl } from "./auth.js";

const GENERATE_HELP = `Usage:
  colab-forge generate image "<prompt>" [--size 1024x1024] [--model ...] [--steps N] [--seed N] [--response-format b64_json|url] [--gpu TIER] [--out file.png] [--port ${DEFAULT_DAEMON_PORT}] [--base-url URL] [--json]
  colab-forge generate speech "<text>" [--voice af_heart] [--speed 1.0] [--model ...] [--response-format wav|mp3] [--gpu TIER] [--out file.wav] [--port ${DEFAULT_DAEMON_PORT}] [--base-url URL] [--json]
  colab-forge generate transcribe <audio-file> [--language en] [--prompt "..."] [--model ...] [--response-format json|text] [--gpu TIER] [--port ${DEFAULT_DAEMON_PORT}] [--base-url URL] [--json]
  colab-forge generate chat "<prompt>" [--system "..."] [--model ...] [--temperature 0.7] [--max-tokens 512] [--stream] [--gpu TIER] [--port ${DEFAULT_DAEMON_PORT}] [--base-url URL] [--json]
  colab-forge generate music "<prompt>" [--duration 8] [--guidance-scale N] [--seed N] [--model facebook/musicgen-small] [--gpu TIER] [--out file.wav] [--port ${DEFAULT_DAEMON_PORT}] [--base-url URL] [--json]
  colab-forge generate video "<prompt>" [--frames 25] [--steps 20] [--fps 16] [--width 512] [--height 320] [--seed N] [--model ...] [--gpu TIER] [--out file.mp4] [--port ${DEFAULT_DAEMON_PORT}] [--base-url URL] [--json]
  colab-forge generate vision <imagePath> [--prompt "Describe this image"] [--model Qwen/Qwen2.5-VL-3B-Instruct] [--max-tokens N] [--temperature N] [--gpu TIER] [--port ${DEFAULT_DAEMON_PORT}] [--base-url URL] [--json]
  colab-forge generate embed "<text>" [--model BAAI/bge-small-en-v1.5] [--gpu TIER] [--port ${DEFAULT_DAEMON_PORT}] [--base-url URL] [--json]

Calls the local colab-forge OpenAI-compatible (/v1/*) and GenAI (/api/generate/*)
gateways, lazy-booting the corresponding Colab GPU service recipe when needed.
`;

function resolveBaseUrl(
  portRaw?: string,
  baseUrlRaw?: string,
): { baseUrl?: string; error?: string } {
  if (baseUrlRaw && baseUrlRaw.trim().length > 0) {
    return { baseUrl: baseUrlRaw.trim().replace(/\/+$/, "") };
  }
  const port = portRaw ? Number.parseInt(portRaw, 10) : DEFAULT_DAEMON_PORT;
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    return { error: `Invalid --port value: "${portRaw}"` };
  }
  return { baseUrl: `http://${DEFAULT_DAEMON_HOST}:${port}` };
}

function parseOptionalGpu(raw: string | undefined): { value?: GpuTier; error?: string } {
  if (raw === undefined) return {};
  const normalized = raw.trim().toUpperCase();
  if (!(GPU_TIERS as readonly string[]).includes(normalized)) {
    return {
      error: `Invalid --gpu value: "${raw}" (expected one of: ${GPU_TIERS.join(", ")})`,
    };
  }
  return { value: normalized as GpuTier };
}

function formatErrorBody(raw: string, status: number): string {
  try {
    const parsed = JSON.parse(raw) as {
      error?: string | { message?: string };
      message?: string;
    };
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
    // Use raw text fallback below
  }
  return raw.trim() || `HTTP ${status}`;
}

async function callDaemon(
  baseUrl: string,
  endpoint: string,
  init: RequestInit,
): Promise<{ ok: true; response: Response } | { ok: false; message: string }> {
  try {
    const headers = {
      ...getDaemonAuthHeaders(baseUrl),
      ...(init.headers as Record<string, string> | undefined),
    };
    const response = await fetch(`${baseUrl}${endpoint}`, { ...init, headers });
    return { ok: true, response };
  } catch (err) {
    const reason = err instanceof Error ? err.message : String(err);
    return {
      ok: false,
      message: `Unable to reach colab-forge daemon at ${baseUrl} (${reason}).\nStart the daemon with "colab-forge start" or pass --port / --base-url.`,
    };
  }
}

function parseOptionalNumber(
  raw: string | undefined,
  flagName: string,
  opts: { integer?: boolean; min?: number; max?: number } = {},
): { value?: number; error?: string } {
  if (raw === undefined) return {};
  const parsed = opts.integer ? Number.parseInt(raw, 10) : Number.parseFloat(raw);
  if (
    !Number.isFinite(parsed) ||
    (opts.integer && !/^-?\d+$/.test(raw.trim())) ||
    (opts.min !== undefined && parsed < opts.min) ||
    (opts.max !== undefined && parsed > opts.max)
  ) {
    return { error: `Invalid ${flagName} value: "${raw}"` };
  }
  return { value: parsed };
}

async function copyGeneratedArtifact(
  baseUrl: string,
  outFile: string,
  localPath?: string,
  url?: string,
): Promise<{ outPath?: string; error?: string }> {
  const outPath = path.resolve(outFile);
  let bytes: Buffer | undefined;
  // Only trust server-returned local_path when talking to a local loopback daemon.
  if (localPath && isLoopbackBaseUrl(baseUrl)) {
    try {
      bytes = await readFile(localPath);
    } catch {
      bytes = undefined;
    }
  }
  if (!bytes && url) {
    const download = await callDaemon(baseUrl, url, { method: "GET" });
    if (!download.ok) {
      return { error: download.message };
    }
    if (!download.response.ok) {
      return { error: `Failed to download artifact from ${url} (${download.response.status}).` };
    }
    bytes = Buffer.from(await download.response.arrayBuffer());
  }
  if (!bytes) {
    return { error: "Response did not include an archived file path or URL to save to --out." };
  }
  await mkdir(path.dirname(outPath), { recursive: true });
  await writeFile(outPath, bytes);
  return { outPath };
}

async function runGenerateImage(argv: string[]): Promise<number> {
  const { values, positionals } = parseArgs({
    args: argv,
    options: {
      size: { type: "string" },
      model: { type: "string" },
      steps: { type: "string" },
      seed: { type: "string" },
      "response-format": { type: "string" },
      gpu: { type: "string" },
      out: { type: "string" },
      port: { type: "string" },
      "base-url": { type: "string" },
      json: { type: "boolean", default: false },
      help: { type: "boolean", short: "h", default: false },
    },
    strict: true,
    allowPositionals: true,
  });

  if (values.help) {
    console.log(GENERATE_HELP);
    return 0;
  }

  const prompt = positionals.join(" ").trim();
  if (!prompt) {
    console.error('Missing required prompt.\nUsage: colab-forge generate image "<prompt>"');
    return 2;
  }

  const steps = parseOptionalNumber(values.steps, "--steps", { integer: true, min: 1, max: 100 });
  const seed = parseOptionalNumber(values.seed, "--seed", { integer: true });
  const gpu = parseOptionalGpu(values.gpu);
  for (const check of [steps, seed, gpu]) {
    if (check.error) {
      console.error(check.error);
      return 2;
    }
  }

  const resolved = resolveBaseUrl(values.port, values["base-url"]);
  if (!resolved.baseUrl) {
    console.error(resolved.error);
    return 2;
  }

  const call = await callDaemon(resolved.baseUrl, "/v1/images/generations", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      prompt,
      ...(values.size ? { size: values.size } : {}),
      ...(values.model ? { model: values.model } : {}),
      ...(steps.value !== undefined ? { steps: steps.value } : {}),
      ...(seed.value !== undefined ? { seed: seed.value } : {}),
      ...(values["response-format"] ? { response_format: values["response-format"] } : {}),
      ...(gpu.value ? { gpu: gpu.value } : {}),
    }),
  });
  if (!call.ok) {
    console.error(call.message);
    return 1;
  }

  if (!call.response.ok) {
    const rawErr = await call.response.text().catch(() => "");
    console.error(
      `Image generation failed (${call.response.status}): ${formatErrorBody(rawErr, call.response.status)}`,
    );
    return 1;
  }

  const payload = (await call.response.json()) as {
    created?: number;
    data?: Array<{ b64_json?: string; local_path?: string; url?: string }>;
  };

  let outPath: string | undefined;
  const first = payload.data?.[0];
  if (values.out) {
    outPath = path.resolve(values.out);
    if (first?.b64_json) {
      await mkdir(path.dirname(outPath), { recursive: true });
      await writeFile(outPath, Buffer.from(first.b64_json, "base64"));
    } else {
      const saved = await copyGeneratedArtifact(
        resolved.baseUrl,
        values.out,
        first?.local_path,
        first?.url,
      );
      if (saved.error) {
        console.error(saved.error);
        return 1;
      }
      outPath = saved.outPath;
    }
  }

  if (values.json) {
    console.log(JSON.stringify(outPath ? { ...payload, outPath } : payload, null, 2));
    return 0;
  }

  if (outPath) {
    console.log(`Saved image: ${outPath}`);
  }
  if (first?.local_path && isLoopbackBaseUrl(resolved.baseUrl)) {
    console.log(`Archived image: ${first.local_path}`);
  }
  if (first?.url) {
    console.log(`URL: ${resolved.baseUrl}${first.url}`);
  }
  return 0;
}

async function runGenerateSpeech(argv: string[]): Promise<number> {
  const { values, positionals } = parseArgs({
    args: argv,
    options: {
      voice: { type: "string", default: "af_heart" },
      speed: { type: "string" },
      model: { type: "string" },
      "response-format": { type: "string" },
      gpu: { type: "string" },
      out: { type: "string" },
      port: { type: "string" },
      "base-url": { type: "string" },
      json: { type: "boolean", default: false },
      help: { type: "boolean", short: "h", default: false },
    },
    strict: true,
    allowPositionals: true,
  });

  if (values.help) {
    console.log(GENERATE_HELP);
    return 0;
  }

  const text = positionals.join(" ").trim();
  if (!text) {
    console.error('Missing required text.\nUsage: colab-forge generate speech "<text>"');
    return 2;
  }

  let speed: number | undefined;
  if (values.speed !== undefined) {
    speed = Number.parseFloat(values.speed);
    if (!Number.isFinite(speed) || speed <= 0) {
      console.error(`Invalid --speed value: "${values.speed}"`);
      return 2;
    }
  }

  const gpu = parseOptionalGpu(values.gpu);
  if (gpu.error) {
    console.error(gpu.error);
    return 2;
  }

  const resolved = resolveBaseUrl(values.port, values["base-url"]);
  if (!resolved.baseUrl) {
    console.error(resolved.error);
    return 2;
  }

  const call = await callDaemon(resolved.baseUrl, "/v1/audio/speech", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      input: text,
      voice: values.voice,
      ...(speed !== undefined ? { speed } : {}),
      ...(values.model ? { model: values.model } : {}),
      ...(values["response-format"] ? { response_format: values["response-format"] } : {}),
      ...(gpu.value ? { gpu: gpu.value } : {}),
    }),
  });
  if (!call.ok) {
    console.error(call.message);
    return 1;
  }

  if (!call.response.ok) {
    const rawErr = await call.response.text().catch(() => "");
    console.error(
      `Speech synthesis failed (${call.response.status}): ${formatErrorBody(rawErr, call.response.status)}`,
    );
    return 1;
  }

  const audioBuffer = Buffer.from(await call.response.arrayBuffer());
  const contentType = call.response.headers.get("content-type") ?? "audio/wav";
  const rawLocalPath = call.response.headers.get("x-colab-forge-local-path") ?? undefined;
  const localPath = isLoopbackBaseUrl(resolved.baseUrl) ? rawLocalPath : undefined;
  const url = call.response.headers.get("x-colab-forge-url") ?? undefined;

  let outPath: string | undefined;
  if (values.out) {
    outPath = path.resolve(values.out);
    await mkdir(path.dirname(outPath), { recursive: true });
    await writeFile(outPath, audioBuffer);
  }

  if (values.json) {
    console.log(
      JSON.stringify(
        {
          bytes: audioBuffer.byteLength,
          contentType,
          ...(outPath ? { outPath } : {}),
          ...(localPath ? { localPath } : {}),
          ...(url ? { url } : {}),
        },
        null,
        2,
      ),
    );
    return 0;
  }

  if (outPath) {
    console.log(`Saved audio (${audioBuffer.byteLength} bytes): ${outPath}`);
  }
  if (localPath) {
    console.log(`Archived audio: ${localPath}`);
  }
  if (url) {
    console.log(`URL: ${resolved.baseUrl}${url}`);
  }
  if (!outPath && !localPath) {
    console.log(`Generated ${audioBuffer.byteLength} bytes of ${contentType} audio.`);
  }
  return 0;
}

async function runGenerateTranscribe(argv: string[]): Promise<number> {
  const { values, positionals } = parseArgs({
    args: argv,
    options: {
      language: { type: "string" },
      prompt: { type: "string" },
      model: { type: "string" },
      "response-format": { type: "string" },
      gpu: { type: "string" },
      port: { type: "string" },
      "base-url": { type: "string" },
      json: { type: "boolean", default: false },
      help: { type: "boolean", short: "h", default: false },
    },
    strict: true,
    allowPositionals: true,
  });

  if (values.help) {
    console.log(GENERATE_HELP);
    return 0;
  }

  const audioFile = positionals[0];
  if (!audioFile) {
    console.error(
      "Missing required <audio-file>.\nUsage: colab-forge generate transcribe <audio-file>",
    );
    return 2;
  }

  const gpu = parseOptionalGpu(values.gpu);
  if (gpu.error) {
    console.error(gpu.error);
    return 2;
  }

  const resolved = resolveBaseUrl(values.port, values["base-url"]);
  if (!resolved.baseUrl) {
    console.error(resolved.error);
    return 2;
  }

  const resolvedAudioPath = path.resolve(audioFile);
  let audioBytes: Buffer;
  try {
    audioBytes = await readFile(resolvedAudioPath);
  } catch (err) {
    console.error(
      `Unable to read audio file "${audioFile}": ${err instanceof Error ? err.message : String(err)}`,
    );
    return 1;
  }

  const call = await callDaemon(resolved.baseUrl, "/v1/audio/transcriptions", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      audio_base64: audioBytes.toString("base64"),
      filename: path.basename(resolvedAudioPath),
      ...(values.language ? { language: values.language } : {}),
      ...(values.prompt ? { prompt: values.prompt } : {}),
      ...(values.model ? { model: values.model } : {}),
      ...(values["response-format"] ? { response_format: values["response-format"] } : {}),
      ...(gpu.value ? { gpu: gpu.value } : {}),
    }),
  });
  if (!call.ok) {
    console.error(call.message);
    return 1;
  }

  if (!call.response.ok) {
    const rawErr = await call.response.text().catch(() => "");
    console.error(
      `Transcription failed (${call.response.status}): ${formatErrorBody(rawErr, call.response.status)}`,
    );
    return 1;
  }

  const contentType = (call.response.headers.get("content-type") ?? "").toLowerCase();
  if (contentType.includes("text/plain") && !contentType.includes("json")) {
    const plainText = await call.response.text();
    if (values.json) {
      console.log(JSON.stringify({ text: plainText }, null, 2));
      return 0;
    }
    console.log(plainText);
    return 0;
  }

  const payload = (await call.response.json()) as {
    text?: string;
    language?: string;
    duration?: number;
    local_path?: string;
    url?: string;
  };

  if (values.json) {
    console.log(JSON.stringify(payload, null, 2));
    return 0;
  }

  console.log(payload.text ?? "");
  if (payload.local_path && isLoopbackBaseUrl(resolved.baseUrl)) {
    console.log(`Archived transcript: ${payload.local_path}`);
  }
  return 0;
}

async function runGenerateChat(argv: string[]): Promise<number> {
  const { values, positionals } = parseArgs({
    args: argv,
    options: {
      system: { type: "string" },
      model: { type: "string" },
      temperature: { type: "string" },
      "max-tokens": { type: "string" },
      stream: { type: "boolean", default: false },
      gpu: { type: "string" },
      port: { type: "string" },
      "base-url": { type: "string" },
      json: { type: "boolean", default: false },
      help: { type: "boolean", short: "h", default: false },
    },
    strict: true,
    allowPositionals: true,
  });

  if (values.help) {
    console.log(GENERATE_HELP);
    return 0;
  }

  const prompt = positionals.join(" ").trim();
  if (!prompt) {
    console.error('Missing required prompt.\nUsage: colab-forge generate chat "<prompt>"');
    return 2;
  }

  const temperature = parseOptionalNumber(values.temperature, "--temperature", { min: 0, max: 2 });
  const maxTokens = parseOptionalNumber(values["max-tokens"], "--max-tokens", {
    integer: true,
    min: 1,
  });
  const gpu = parseOptionalGpu(values.gpu);
  for (const check of [temperature, maxTokens, gpu]) {
    if (check.error) {
      console.error(check.error);
      return 2;
    }
  }

  const resolved = resolveBaseUrl(values.port, values["base-url"]);
  if (!resolved.baseUrl) {
    console.error(resolved.error);
    return 2;
  }

  const messages: Array<{ role: string; content: string }> = [];
  if (values.system) {
    messages.push({ role: "system", content: values.system });
  }
  messages.push({ role: "user", content: prompt });

  const useStream = Boolean(values.stream) && !values.json;

  const call = await callDaemon(resolved.baseUrl, "/v1/chat/completions", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      messages,
      ...(values.model ? { model: values.model } : {}),
      ...(temperature.value !== undefined ? { temperature: temperature.value } : {}),
      ...(maxTokens.value !== undefined ? { max_tokens: maxTokens.value } : {}),
      ...(gpu.value ? { gpu: gpu.value } : {}),
      stream: useStream,
    }),
  });
  if (!call.ok) {
    console.error(call.message);
    return 1;
  }

  if (!call.response.ok) {
    const rawErr = await call.response.text().catch(() => "");
    console.error(
      `Chat completion failed (${call.response.status}): ${formatErrorBody(rawErr, call.response.status)}`,
    );
    return 1;
  }

  if (useStream && call.response.body) {
    const reader = call.response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let fullText = "";
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let sep = buffer.indexOf("\n\n");
        while (sep !== -1) {
          const frame = buffer.slice(0, sep);
          buffer = buffer.slice(sep + 2);
          for (const rawLine of frame.split(/\r?\n/)) {
            const line = rawLine.trim();
            if (!line.startsWith("data:")) continue;
            const dataStr = line.slice("data:".length).trim();
            if (!dataStr || dataStr === "[DONE]") continue;
            try {
              const parsed = JSON.parse(dataStr) as {
                choices?: Array<{ delta?: { content?: string } }>;
              };
              const delta = parsed.choices?.[0]?.delta?.content;
              if (typeof delta === "string" && delta.length > 0) {
                fullText += delta;
                process.stdout.write(delta);
              }
            } catch {
              // ignore non-JSON SSE chunks
            }
          }
          sep = buffer.indexOf("\n\n");
        }
      }
    } finally {
      reader.releaseLock();
    }
    if (fullText.length > 0 && !fullText.endsWith("\n")) {
      process.stdout.write("\n");
    }
    return 0;
  }

  const payload = (await call.response.json()) as {
    choices?: Array<{ message?: { content?: string } }>;
  };

  if (values.json) {
    console.log(JSON.stringify(payload, null, 2));
    return 0;
  }

  const content = payload.choices?.[0]?.message?.content ?? "";
  console.log(content);
  return 0;
}

async function runGenerateMusic(argv: string[]): Promise<number> {
  const { values, positionals } = parseArgs({
    args: argv,
    options: {
      duration: { type: "string" },
      "guidance-scale": { type: "string" },
      seed: { type: "string" },
      model: { type: "string" },
      gpu: { type: "string" },
      out: { type: "string" },
      port: { type: "string" },
      "base-url": { type: "string" },
      json: { type: "boolean", default: false },
      help: { type: "boolean", short: "h", default: false },
    },
    strict: true,
    allowPositionals: true,
  });

  if (values.help) {
    console.log(GENERATE_HELP);
    return 0;
  }

  const prompt = positionals.join(" ").trim();
  if (!prompt) {
    console.error('Missing required prompt.\nUsage: colab-forge generate music "<prompt>"');
    return 2;
  }

  const duration = parseOptionalNumber(values.duration, "--duration", { min: 1, max: 30 });
  const guidanceScale = parseOptionalNumber(values["guidance-scale"], "--guidance-scale", {
    min: 0.1,
  });
  const seed = parseOptionalNumber(values.seed, "--seed", { integer: true });
  const gpu = parseOptionalGpu(values.gpu);
  for (const check of [duration, guidanceScale, seed, gpu]) {
    if (check.error) {
      console.error(check.error);
      return 2;
    }
  }

  const resolved = resolveBaseUrl(values.port, values["base-url"]);
  if (!resolved.baseUrl) {
    console.error(resolved.error);
    return 2;
  }

  const call = await callDaemon(resolved.baseUrl, "/api/generate/music", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      prompt,
      ...(duration.value !== undefined ? { duration_sec: duration.value } : {}),
      ...(guidanceScale.value !== undefined ? { guidance_scale: guidanceScale.value } : {}),
      ...(seed.value !== undefined ? { seed: seed.value } : {}),
      ...(values.model ? { model: values.model } : {}),
      ...(gpu.value ? { gpu: gpu.value } : {}),
    }),
  });
  if (!call.ok) {
    console.error(call.message);
    return 1;
  }

  if (!call.response.ok) {
    const rawErr = await call.response.text().catch(() => "");
    console.error(
      `Music generation failed (${call.response.status}): ${formatErrorBody(rawErr, call.response.status)}`,
    );
    return 1;
  }

  const payload = (await call.response.json()) as {
    local_path?: string;
    url?: string;
    filename?: string;
    duration_sec?: number;
    sample_rate?: number;
    gpu?: string;
    session?: string;
  };

  let outPath: string | undefined;
  if (values.out) {
    const saved = await copyGeneratedArtifact(
      resolved.baseUrl,
      values.out,
      payload.local_path,
      payload.url,
    );
    if (saved.error) {
      console.error(saved.error);
      return 1;
    }
    outPath = saved.outPath;
  }

  if (values.json) {
    console.log(JSON.stringify(outPath ? { ...payload, outPath } : payload, null, 2));
    return 0;
  }

  if (outPath) {
    console.log(`Saved music: ${outPath}`);
  }
  if (payload.local_path && isLoopbackBaseUrl(resolved.baseUrl)) {
    console.log(`Archived music: ${payload.local_path}`);
  }
  if (payload.url) {
    console.log(`URL: ${resolved.baseUrl}${payload.url}`);
  }
  if (payload.duration_sec !== undefined || payload.sample_rate !== undefined) {
    console.log(
      `Audio: ${payload.duration_sec ?? "?"}s @ ${payload.sample_rate ?? "?"} Hz (GPU: ${payload.gpu ?? "?"})`,
    );
  }
  return 0;
}

async function runGenerateVideo(argv: string[]): Promise<number> {
  const { values, positionals } = parseArgs({
    args: argv,
    options: {
      frames: { type: "string" },
      steps: { type: "string" },
      fps: { type: "string" },
      width: { type: "string" },
      height: { type: "string" },
      "negative-prompt": { type: "string" },
      "guidance-scale": { type: "string" },
      seed: { type: "string" },
      model: { type: "string" },
      gpu: { type: "string" },
      out: { type: "string" },
      port: { type: "string" },
      "base-url": { type: "string" },
      json: { type: "boolean", default: false },
      help: { type: "boolean", short: "h", default: false },
    },
    strict: true,
    allowPositionals: true,
  });

  if (values.help) {
    console.log(GENERATE_HELP);
    return 0;
  }

  const prompt = positionals.join(" ").trim();
  if (!prompt) {
    console.error('Missing required prompt.\nUsage: colab-forge generate video "<prompt>"');
    return 2;
  }

  const frames = parseOptionalNumber(values.frames, "--frames", { integer: true, min: 1 });
  const steps = parseOptionalNumber(values.steps, "--steps", { integer: true, min: 1 });
  const fps = parseOptionalNumber(values.fps, "--fps", { integer: true, min: 1 });
  const width = parseOptionalNumber(values.width, "--width", { integer: true, min: 64 });
  const height = parseOptionalNumber(values.height, "--height", { integer: true, min: 64 });
  const guidanceScale = parseOptionalNumber(values["guidance-scale"], "--guidance-scale", {
    min: 0.1,
  });
  const seed = parseOptionalNumber(values.seed, "--seed", { integer: true });
  const gpu = parseOptionalGpu(values.gpu);

  for (const check of [frames, steps, fps, width, height, guidanceScale, seed, gpu]) {
    if (check.error) {
      console.error(check.error);
      return 2;
    }
  }

  const resolved = resolveBaseUrl(values.port, values["base-url"]);
  if (!resolved.baseUrl) {
    console.error(resolved.error);
    return 2;
  }

  const call = await callDaemon(resolved.baseUrl, "/api/generate/video", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      prompt,
      ...(values["negative-prompt"] ? { negative_prompt: values["negative-prompt"] } : {}),
      ...(frames.value !== undefined ? { num_frames: frames.value } : {}),
      ...(steps.value !== undefined ? { steps: steps.value } : {}),
      ...(fps.value !== undefined ? { fps: fps.value } : {}),
      ...(width.value !== undefined ? { width: width.value } : {}),
      ...(height.value !== undefined ? { height: height.value } : {}),
      ...(guidanceScale.value !== undefined ? { guidance_scale: guidanceScale.value } : {}),
      ...(seed.value !== undefined ? { seed: seed.value } : {}),
      ...(values.model ? { model: values.model } : {}),
      ...(gpu.value ? { gpu: gpu.value } : {}),
    }),
  });
  if (!call.ok) {
    console.error(call.message);
    return 1;
  }

  if (!call.response.ok) {
    const rawErr = await call.response.text().catch(() => "");
    console.error(
      `Video generation failed (${call.response.status}): ${formatErrorBody(rawErr, call.response.status)}`,
    );
    return 1;
  }

  const payload = (await call.response.json()) as {
    local_path?: string;
    url?: string;
    filename?: string;
    frames?: number;
    fps?: number;
    width?: number;
    height?: number;
    gpu?: string;
    session?: string;
  };

  let outPath: string | undefined;
  if (values.out) {
    const saved = await copyGeneratedArtifact(
      resolved.baseUrl,
      values.out,
      payload.local_path,
      payload.url,
    );
    if (saved.error) {
      console.error(saved.error);
      return 1;
    }
    outPath = saved.outPath;
  }

  if (values.json) {
    console.log(JSON.stringify(outPath ? { ...payload, outPath } : payload, null, 2));
    return 0;
  }

  if (outPath) {
    console.log(`Saved video: ${outPath}`);
  }
  if (payload.local_path && isLoopbackBaseUrl(resolved.baseUrl)) {
    console.log(`Archived video: ${payload.local_path}`);
  }
  if (payload.url) {
    console.log(`URL: ${resolved.baseUrl}${payload.url}`);
  }
  if (payload.frames !== undefined || payload.width !== undefined) {
    console.log(
      `Video: ${payload.width ?? "?"}x${payload.height ?? "?"}, ${payload.frames ?? "?"} frames @ ${payload.fps ?? "?"} fps (GPU: ${payload.gpu ?? "?"})`,
    );
  }
  return 0;
}

async function runGenerateVision(argv: string[]): Promise<number> {
  const { values, positionals } = parseArgs({
    args: argv,
    options: {
      prompt: { type: "string" },
      model: { type: "string" },
      "max-tokens": { type: "string" },
      temperature: { type: "string" },
      gpu: { type: "string" },
      port: { type: "string" },
      "base-url": { type: "string" },
      json: { type: "boolean", default: false },
      help: { type: "boolean", short: "h", default: false },
    },
    strict: true,
    allowPositionals: true,
  });

  if (values.help) {
    console.log(GENERATE_HELP);
    return 0;
  }

  const imageFile = positionals[0];
  if (!imageFile) {
    console.error("Missing required <imagePath>.\nUsage: colab-forge generate vision <imagePath>");
    return 2;
  }

  const maxTokens = parseOptionalNumber(values["max-tokens"], "--max-tokens", {
    integer: true,
    min: 1,
  });
  const temperature = parseOptionalNumber(values.temperature, "--temperature", {
    min: 0,
    max: 2,
  });
  const gpu = parseOptionalGpu(values.gpu);
  for (const check of [maxTokens, temperature, gpu]) {
    if (check.error) {
      console.error(check.error);
      return 2;
    }
  }

  const resolved = resolveBaseUrl(values.port, values["base-url"]);
  if (!resolved.baseUrl) {
    console.error(resolved.error);
    return 2;
  }

  const resolvedImagePath = path.resolve(imageFile);
  let imageBytes: Buffer;
  try {
    imageBytes = await readFile(resolvedImagePath);
  } catch (err) {
    console.error(
      `Unable to read image file "${imageFile}": ${err instanceof Error ? err.message : String(err)}`,
    );
    return 1;
  }

  const call = await callDaemon(resolved.baseUrl, "/api/generate/vision", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      image_base64: imageBytes.toString("base64"),
      ...(values.prompt ? { prompt: values.prompt } : {}),
      ...(values.model ? { model: values.model } : {}),
      ...(maxTokens.value !== undefined ? { max_tokens: maxTokens.value } : {}),
      ...(temperature.value !== undefined ? { temperature: temperature.value } : {}),
      ...(gpu.value ? { gpu: gpu.value } : {}),
    }),
  });
  if (!call.ok) {
    console.error(call.message);
    return 1;
  }

  if (!call.response.ok) {
    const rawErr = await call.response.text().catch(() => "");
    console.error(
      `Vision analysis failed (${call.response.status}): ${formatErrorBody(rawErr, call.response.status)}`,
    );
    return 1;
  }

  const payload = (await call.response.json()) as {
    text?: string;
    model?: string;
    width?: number;
    height?: number;
    elapsed_sec?: number;
    gpu?: string;
    session?: string;
  };

  if (values.json) {
    console.log(JSON.stringify(payload, null, 2));
    return 0;
  }

  console.log(payload.text ?? "");
  return 0;
}

async function runGenerateEmbed(argv: string[]): Promise<number> {
  const { values, positionals } = parseArgs({
    args: argv,
    options: {
      model: { type: "string" },
      gpu: { type: "string" },
      port: { type: "string" },
      "base-url": { type: "string" },
      json: { type: "boolean", default: false },
      help: { type: "boolean", short: "h", default: false },
    },
    strict: true,
    allowPositionals: true,
  });

  if (values.help) {
    console.log(GENERATE_HELP);
    return 0;
  }

  const text = positionals.join(" ").trim();
  if (!text) {
    console.error('Missing required text.\nUsage: colab-forge generate embed "<text>"');
    return 2;
  }

  const gpu = parseOptionalGpu(values.gpu);
  if (gpu.error) {
    console.error(gpu.error);
    return 2;
  }

  const resolved = resolveBaseUrl(values.port, values["base-url"]);
  if (!resolved.baseUrl) {
    console.error(resolved.error);
    return 2;
  }

  const call = await callDaemon(resolved.baseUrl, "/v1/embeddings", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      input: text,
      ...(values.model ? { model: values.model } : {}),
      ...(gpu.value ? { gpu: gpu.value } : {}),
    }),
  });
  if (!call.ok) {
    console.error(call.message);
    return 1;
  }

  if (!call.response.ok) {
    const rawErr = await call.response.text().catch(() => "");
    console.error(
      `Embeddings request failed (${call.response.status}): ${formatErrorBody(rawErr, call.response.status)}`,
    );
    return 1;
  }

  const payload = (await call.response.json()) as {
    object?: string;
    model?: string;
    data?: Array<{ index?: number; embedding?: number[] }>;
    usage?: { prompt_tokens?: number; total_tokens?: number };
  };

  if (values.json) {
    console.log(JSON.stringify(payload, null, 2));
    return 0;
  }

  const items = Array.isArray(payload.data) ? payload.data : [];
  const firstVec = Array.isArray(items[0]?.embedding) ? items[0].embedding : [];
  const preview = firstVec
    .slice(0, 6)
    .map((v) => v.toFixed(5))
    .join(", ");
  console.log(
    `Model: ${payload.model ?? "embed-serve"} | Vectors: ${items.length} | Dimensions: ${firstVec.length}`,
  );
  if (firstVec.length > 0) {
    console.log(`Preview: [${preview}${firstVec.length > 6 ? ", ..." : ""}]`);
  }
  if (payload.usage?.total_tokens !== undefined) {
    console.log(`Tokens: ${payload.usage.total_tokens}`);
  }
  return 0;
}

export async function runGenerateCommand(argv: string[]): Promise<number> {
  const [subcommand, ...rest] = argv;
  if (!subcommand || subcommand === "-h" || subcommand === "--help" || subcommand === "help") {
    console.log(GENERATE_HELP);
    return 0;
  }

  switch (subcommand) {
    case "image":
      return runGenerateImage(rest);
    case "speech":
      return runGenerateSpeech(rest);
    case "transcribe":
      return runGenerateTranscribe(rest);
    case "chat":
      return runGenerateChat(rest);
    case "music":
      return runGenerateMusic(rest);
    case "video":
      return runGenerateVideo(rest);
    case "vision":
      return runGenerateVision(rest);
    case "embed":
      return runGenerateEmbed(rest);
    default:
      console.error(
        `Unknown generate subcommand: "${subcommand}" (expected image, speech, transcribe, chat, music, video, vision, or embed)\n`,
      );
      console.error(GENERATE_HELP);
      return 2;
  }
}
