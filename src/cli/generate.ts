import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { parseArgs } from "node:util";
import { DEFAULT_DAEMON_HOST, DEFAULT_DAEMON_PORT } from "../core/types.js";

const GENERATE_HELP = `Usage:
  colab-forge generate image "<prompt>" [--size 1024x1024] [--out file.png] [--port ${DEFAULT_DAEMON_PORT}] [--base-url URL] [--json]
  colab-forge generate speech "<text>" [--voice af_heart] [--speed 1.0] [--out file.wav] [--port ${DEFAULT_DAEMON_PORT}] [--base-url URL] [--json]
  colab-forge generate transcribe <audio-file> [--language en] [--prompt "..."] [--model ...] [--port ${DEFAULT_DAEMON_PORT}] [--base-url URL] [--json]
  colab-forge generate chat "<prompt>" [--system "..."] [--model ...] [--port ${DEFAULT_DAEMON_PORT}] [--base-url URL] [--json]

Calls the local colab-forge OpenAI-compatible gateway (/v1/*), lazy-booting
the corresponding Colab GPU service recipe when needed.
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
    const response = await fetch(`${baseUrl}${endpoint}`, init);
    return { ok: true, response };
  } catch (err) {
    const reason = err instanceof Error ? err.message : String(err);
    return {
      ok: false,
      message: `Unable to reach colab-forge daemon at ${baseUrl} (${reason}).\nStart the daemon with "colab-forge start" or pass --port / --base-url.`,
    };
  }
}

async function runGenerateImage(argv: string[]): Promise<number> {
  const { values, positionals } = parseArgs({
    args: argv,
    options: {
      size: { type: "string" },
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
    } else if (first?.local_path) {
      const bytes = await readFile(first.local_path);
      await mkdir(path.dirname(outPath), { recursive: true });
      await writeFile(outPath, bytes);
    } else {
      console.error("Image response did not include image bytes to save to --out.");
      return 1;
    }
  }

  if (values.json) {
    console.log(JSON.stringify(outPath ? { ...payload, outPath } : payload, null, 2));
    return 0;
  }

  if (outPath) {
    console.log(`Saved image: ${outPath}`);
  }
  if (first?.local_path) {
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
  const localPath = call.response.headers.get("x-colab-forge-local-path") ?? undefined;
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
  if (payload.local_path) {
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

  const call = await callDaemon(resolved.baseUrl, "/v1/chat/completions", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      messages,
      ...(values.model ? { model: values.model } : {}),
      stream: false,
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
    default:
      console.error(
        `Unknown generate subcommand: "${subcommand}" (expected image, speech, transcribe, or chat)\n`,
      );
      console.error(GENERATE_HELP);
      return 2;
  }
}
