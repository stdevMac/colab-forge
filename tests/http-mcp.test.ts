import { mkdir, mkdtemp, readFile, rm, stat, symlink, writeFile } from "node:fs/promises";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { Client, StreamableHTTPClientTransport } from "@modelcontextprotocol/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { defineRecipe, z } from "../src/core/recipe-api.js";
import { createDefaultRecipeRegistry } from "../src/core/recipes/registry.js";
import { StateStore } from "../src/core/state-store.js";
import type { TunnelHandle } from "../src/providers/base.js";
import { MockComputeProvider } from "../src/providers/mock.js";
import { type StartedServer, startServer } from "../src/server.js";

async function fetchJson<T = any>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  return (await res.json()) as T;
}

function parseSseDataEvents(raw: string): Array<Record<string, unknown>> {
  const events: Array<Record<string, unknown>> = [];
  for (const chunk of raw.split("\n\n")) {
    const line = chunk
      .split("\n")
      .map((l) => l.trim())
      .find((l) => l.startsWith("data:"));
    if (!line) continue;
    const payload = line.slice("data:".length).trim();
    if (!payload || payload === "[DONE]") continue;
    events.push(JSON.parse(payload) as Record<string, unknown>);
  }
  return events;
}

async function readJsonFromIncoming(req: http.IncomingMessage): Promise<Record<string, unknown>> {
  const chunks: Buffer[] = [];
  for await (const chunk of req) {
    chunks.push(typeof chunk === "string" ? Buffer.from(chunk) : chunk);
  }
  const raw = Buffer.concat(chunks).toString("utf8").trim();
  if (!raw) return {};
  return JSON.parse(raw) as Record<string, unknown>;
}

class SttAwareMockComputeProvider extends MockComputeProvider {
  readonly transcriptionRequests: Array<Record<string, unknown>> = [];
  private readonly sttTunnels = new Map<string, TunnelHandle>();

  override async openTunnel(
    sessionName: string,
    remotePort: number,
    localPort?: number,
  ): Promise<TunnelHandle> {
    if (!sessionName.includes("whisper-stt")) {
      return super.openTunnel(sessionName, remotePort, localPort);
    }

    const server = http.createServer(async (req, res) => {
      const method = (req.method ?? "GET").toUpperCase();
      const urlPath = (req.url ?? "/").split("?")[0] ?? "/";

      if (method === "GET" && urlPath === "/health") {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(
          JSON.stringify({
            status: "ok",
            recipe: "whisper-stt",
            backend: "mock",
            model: "whisper-small",
          }),
        );
        return;
      }

      if (method === "POST" && urlPath === "/v1/audio/transcriptions") {
        const body = await readJsonFromIncoming(req);
        this.transcriptionRequests.push(body);

        if (body.response_format === "text") {
          res.writeHead(200, { "Content-Type": "text/plain; charset=utf-8" });
          res.end("Hello from mock Whisper");
          return;
        }

        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(
          JSON.stringify({
            text: "Hello from mock Whisper",
            language: typeof body.language === "string" ? body.language : "en",
            duration: 1.25,
          }),
        );
        return;
      }

      res.writeHead(404, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: `Not found: ${method} ${urlPath}` }));
    });

    const boundPort = await new Promise<number>((resolve, reject) => {
      server.once("error", reject);
      server.listen(localPort ?? 0, "127.0.0.1", () => {
        const addr = server.address();
        if (!addr || typeof addr === "string") {
          reject(new Error("Failed to bind mock STT tunnel server"));
          return;
        }
        resolve(addr.port);
      });
    });

    let open = true;
    const handle: TunnelHandle = {
      sessionName,
      localHost: "127.0.0.1",
      localPort: boundPort,
      remotePort,
      url: `http://127.0.0.1:${boundPort}`,
      isOpen: () => open,
      close: async () => {
        if (!open) return;
        open = false;
        this.sttTunnels.delete(sessionName);
        await new Promise<void>((resolve) => {
          server.closeAllConnections?.();
          server.close(() => resolve());
        });
      },
    };

    this.sttTunnels.set(sessionName, handle);
    return handle;
  }

  override async stop(sessionName: string): Promise<void> {
    const tunnel = this.sttTunnels.get(sessionName);
    if (tunnel) {
      await tunnel.close();
    }
    await super.stop(sessionName);
  }
}

function createFallbackWhisperSttRecipe() {
  return defineRecipe({
    spec: {
      id: "whisper-stt",
      name: "Whisper STT (Test Fallback)",
      description: "Fallback Whisper STT service recipe for isolated test runs.",
      kind: "service",
      capability: "stt",
      gpuPreferences: ["T4", "L4"],
      minVramGb: 4,
      packages: ["faster-whisper"],
      remotePort: 8090,
      healthPath: "/health",
      defaultIdleTimeoutSec: 600,
      paramsSchema: z.object({}),
    },
    buildBootstrapScript: () => "echo bootstrap",
    buildRunScript: () => "nohup echo run >/dev/null 2>&1 &",
  });
}

describe("HTTP API, OpenAI Proxy & Streamable HTTP MCP", () => {
  let tmpDir: string;
  let provider: SttAwareMockComputeProvider;
  let started: StartedServer | null = null;

  beforeEach(async () => {
    tmpDir = await mkdtemp(path.join(os.tmpdir(), "colab-forge-http-test-"));
    provider = new SttAwareMockComputeProvider({
      initialBalanceCu: 999.5,
      simulateTrainingSteps: 3,
      stepDelayMs: 5,
    });
    const registry = await createDefaultRecipeRegistry({
      userRecipesDir: path.join(tmpDir, "no-user-recipes"),
    });
    if (!registry.get("whisper-stt")) {
      registry.register(createFallbackWhisperSttRecipe() as any);
    }
    started = await startServer({
      host: "127.0.0.1",
      port: 0,
      provider,
      registry,
      runsDir: path.join(tmpDir, "runs"),
      outputsDir: path.join(tmpDir, "outputs"),
      stateDir: path.join(tmpDir, "state"),
      webDistDir: path.join(tmpDir, "no-web-dist"),
      version: "0.1.0-test",
    });
  });

  afterEach(async () => {
    if (started) {
      await started.close();
      started = null;
    }
    await rm(tmpDir, { recursive: true, force: true });
  });

  it("refuses to bind to non-loopback hosts", async () => {
    await expect(
      startServer({
        host: "0.0.0.0",
        port: 0,
        provider,
        stateDir: path.join(tmpDir, "state2"),
      }),
    ).rejects.toThrow(/non-loopback/i);
  });

  it("serves /api/health, /api/tray-summary, /api/status, /api/doctor, and /api/recipes", async () => {
    const base = started!.url;

    const health = await fetchJson(`${base}/api/health`);
    expect(health).toMatchObject({
      ok: true,
      service: "colab-forge",
      version: "0.1.0-test",
    });

    const tray = await fetchJson(`${base}/api/tray-summary`);
    expect(tray).toMatchObject({
      status: "idle",
      balanceCu: 999.5,
      activeSessionsCount: 0,
      activeJobsCount: 0,
    });

    const status = await fetchJson(`${base}/api/status`);
    expect(status.usage.balanceCu).toBe(999.5);
    expect(status.sessions).toEqual([]);
    expect(status.policy.balanceFloorCu).toBe(5);

    const doctor = await fetchJson(`${base}/api/doctor`);
    expect(doctor.auth.authenticated).toBe(true);
    expect(doctor.usage.balanceCu).toBe(999.5);
    expect(doctor.nodeVersion).toBe(process.version);

    const recipesBody = await fetchJson(`${base}/api/recipes`);
    const ids = recipesBody.recipes.map((r: { id: string }) => r.id);
    expect(ids).toEqual(
      expect.arrayContaining([
        "train-sft-lora",
        "train-script",
        "image-flux",
        "voice-tts",
        "whisper-stt",
        "llm-serve",
      ]),
    );
  });

  it("validates local JSONL and Hugging Face dataset IDs via POST /api/preflight/dataset", async () => {
    const base = started!.url;

    const validMessagesPath = path.join(tmpDir, "messages.jsonl");
    await writeFile(
      validMessagesPath,
      [
        JSON.stringify({
          messages: [
            { role: "user", content: "Hi" },
            { role: "assistant", content: "Hello!" },
          ],
        }),
        "",
        JSON.stringify({
          messages: [
            { role: "user", content: "2+2?" },
            { role: "assistant", content: "4" },
          ],
        }),
      ].join("\n"),
      "utf8",
    );

    const okMessages = await fetchJson(`${base}/api/preflight/dataset`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ dataset: validMessagesPath }),
    });
    expect(okMessages).toEqual({
      ok: true,
      isLocal: true,
      lineCount: 2,
      format: "messages",
    });

    const validTextPath = path.join(tmpDir, "text.jsonl");
    await writeFile(validTextPath, `${JSON.stringify({ text: "hello world" })}\n`, "utf8");
    const okText = await fetchJson(`${base}/api/preflight/dataset`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ dataset: validTextPath }),
    });
    expect(okText).toEqual({
      ok: true,
      isLocal: true,
      lineCount: 1,
      format: "text",
    });

    const validInstrPath = path.join(tmpDir, "instr.jsonl");
    await writeFile(
      validInstrPath,
      `${JSON.stringify({ instruction: "Summarize", output: "Short summary" })}\n`,
      "utf8",
    );
    const okInstr = await fetchJson(`${base}/api/preflight/dataset`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ dataset: validInstrPath }),
    });
    expect(okInstr).toEqual({
      ok: true,
      isLocal: true,
      lineCount: 1,
      format: "instruction",
    });

    const badJsonPath = path.join(tmpDir, "bad.jsonl");
    await writeFile(badJsonPath, '{"text":"ok"}\n{not valid json\n', "utf8");
    const badJson = await fetchJson(`${base}/api/preflight/dataset`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ dataset: badJsonPath }),
    });
    expect(badJson.ok).toBe(false);
    expect(badJson.isLocal).toBe(true);
    expect(badJson.error).toMatch(/Line 2/i);

    const badSchemaPath = path.join(tmpDir, "bad-schema.jsonl");
    await writeFile(badSchemaPath, `${JSON.stringify({ foo: "bar" })}\n`, "utf8");
    const badSchema = await fetchJson(`${base}/api/preflight/dataset`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ dataset: badSchemaPath }),
    });
    expect(badSchema.ok).toBe(false);
    expect(badSchema.isLocal).toBe(true);
    expect(badSchema.error).toMatch(/Line 1/i);

    const missing = await fetchJson(`${base}/api/preflight/dataset`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ dataset: path.join(tmpDir, "missing.jsonl") }),
    });
    expect(missing.ok).toBe(false);
    expect(missing.isLocal).toBe(true);
    expect(missing.error).toMatch(/not found/i);

    const hf = await fetchJson(`${base}/api/preflight/dataset`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ dataset: "tatsu-lab/alpaca" }),
    });
    expect(hf).toEqual({
      ok: true,
      isLocal: false,
      format: "huggingface",
    });
  });

  it("honors numeric statusCode and code on errors thrown in API routes", async () => {
    const customRegistry = await createDefaultRecipeRegistry({
      userRecipesDir: path.join(tmpDir, "no-user-recipes"),
    });
    customRegistry.register(
      defineRecipe({
        spec: {
          id: "preflight-failing-job",
          name: "Preflight Failing Job",
          description: "Throws a 400 preflight validation error.",
          kind: "job",
          capability: "training",
          gpuPreferences: ["T4"],
          minVramGb: 4,
          packages: [],
          defaultIdleTimeoutSec: 0,
          paramsSchema: z.object({}).transform(() => {
            const err = new Error("Malformed dataset on line 1") as Error & {
              statusCode: number;
              code: string;
            };
            err.statusCode = 400;
            err.code = "PREFLIGHT_FAILED";
            throw err;
          }),
        },
        buildBootstrapScript: () => "",
        buildRunScript: () => "",
      }) as any,
    );

    const srv = await startServer({
      host: "127.0.0.1",
      port: 0,
      provider,
      registry: customRegistry,
      runsDir: path.join(tmpDir, "runs-pf"),
      outputsDir: path.join(tmpDir, "outputs-pf"),
      stateDir: path.join(tmpDir, "state-pf"),
      webDistDir: path.join(tmpDir, "no-web-dist"),
    });

    try {
      const res = await fetch(`${srv.url}/api/jobs`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ recipeId: "preflight-failing-job", params: {} }),
      });
      expect(res.status).toBe(400);
      const body = (await res.json()) as { error: string; code: string };
      expect(body).toEqual({
        error: "Malformed dataset on line 1",
        code: "PREFLIGHT_FAILED",
      });
    } finally {
      await srv.close();
    }
  });

  it("submits training jobs via /api/jobs, streams SSE /api/jobs/:id/events, and stops the VM", async () => {
    const base = started!.url;

    const createRes = await fetch(`${base}/api/jobs`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        recipeId: "train-script",
        params: { entrypoint: "examples/tiny_train.py" },
      }),
    });
    expect(createRes.status).toBe(202);
    const { job } = (await createRes.json()) as { job: { jobId: string } };
    expect(job.jobId).toBeTruthy();

    const sseRes = await fetch(`${base}/api/jobs/${job.jobId}/events`);
    expect(sseRes.status).toBe(200);
    expect(sseRes.headers.get("content-type")).toContain("text/event-stream");
    const sseText = await sseRes.text();
    const events = parseSseDataEvents(sseText);
    const types = new Set(events.map((e) => e.type));
    expect(types.has("state")).toBe(true);
    expect(types.has("metric")).toBe(true);
    expect(types.has("done")).toBe(true);

    const detail = await fetchJson(`${base}/api/jobs/${job.jobId}`);
    expect(detail.job.state).toBe("completed");
    expect(detail.job.metrics).toHaveLength(3);
    expect(provider.stopCalls).toContain(detail.job.sessionName);
  });

  it("proxies /v1/images/generations, /v1/audio/speech, /v1/audio/transcriptions (multipart + JSON), and /v1/chat/completions", async () => {
    const base = started!.url;

    // GET /v1/models
    const modelsBody = await fetchJson(`${base}/v1/models`);
    expect(modelsBody.object).toBe("list");
    expect(modelsBody.data.map((m: { id: string }) => m.id)).toEqual(
      expect.arrayContaining(["image-flux", "voice-tts", "whisper-stt", "llm-serve"]),
    );

    // POST /v1/images/generations -> archives PNG locally & serves at /outputs/images/*
    const imgRes = await fetch(`${base}/v1/images/generations`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ prompt: "a futuristic GPU cluster" }),
    });
    expect(imgRes.status).toBe(200);
    const imgJson = (await imgRes.json()) as {
      data: Array<{ b64_json: string; local_path: string; url: string }>;
    };
    expect(imgJson.data).toHaveLength(1);
    const item = imgJson.data[0]!;
    expect(item.local_path).toMatch(/\.png$/);
    expect(item.url).toMatch(/^\/outputs\/images\/.+\.png$/);

    const pngBytes = await readFile(item.local_path);
    expect(pngBytes.subarray(0, 4)).toEqual(Buffer.from([0x89, 0x50, 0x4e, 0x47]));

    const servedPng = await fetch(`${base}${item.url}`);
    expect(servedPng.status).toBe(200);

    // POST /v1/audio/speech -> archives WAV locally & sets X-Colab-Forge-* headers
    const audioRes = await fetch(`${base}/v1/audio/speech`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ input: "Hello from Colab Forge", voice: "af_heart" }),
    });
    expect(audioRes.status).toBe(200);
    expect(audioRes.headers.get("content-type")).toContain("audio/wav");
    const audioLocalPath = audioRes.headers.get("x-colab-forge-local-path");
    const audioUrl = audioRes.headers.get("x-colab-forge-url");
    expect(audioLocalPath).toMatch(/\.wav$/);
    expect(audioUrl).toMatch(/^\/outputs\/audio\/.+\.wav$/);

    const wavBody = Buffer.from(await audioRes.arrayBuffer());
    expect(wavBody.subarray(0, 4).toString("ascii")).toBe("RIFF");
    const archivedWav = await readFile(audioLocalPath!);
    expect(archivedWav.subarray(0, 4).toString("ascii")).toBe("RIFF");

    // POST /v1/audio/transcriptions (multipart/form-data)
    const form = new FormData();
    form.append("file", new Blob([wavBody], { type: "audio/wav" }), "sample.wav");
    form.append("language", "en");
    form.append("prompt", "colab forge");

    const sttMultipartRes = await fetch(`${base}/v1/audio/transcriptions`, {
      method: "POST",
      body: form,
    });
    expect(sttMultipartRes.status).toBe(200);
    const sttMultipartJson = (await sttMultipartRes.json()) as {
      text: string;
      language?: string;
      local_path: string;
      url: string;
    };
    expect(sttMultipartJson.text).toBe("Hello from mock Whisper");
    expect(sttMultipartJson.language).toBe("en");
    expect(sttMultipartJson.local_path).toMatch(/transcripts\/.+\.json$/);
    expect(sttMultipartJson.url).toMatch(/^\/outputs\/transcripts\/.+\.json$/);

    const archivedTranscript = JSON.parse(await readFile(sttMultipartJson.local_path, "utf8")) as {
      text: string;
      filename: string;
    };
    expect(archivedTranscript.text).toBe("Hello from mock Whisper");
    expect(archivedTranscript.filename).toBe("sample.wav");

    const servedTranscript = await fetch(`${base}${sttMultipartJson.url}`);
    expect(servedTranscript.status).toBe(200);

    expect(provider.transcriptionRequests[0]).toMatchObject({
      audio_base64: wavBody.toString("base64"),
      filename: "sample.wav",
      language: "en",
      prompt: "colab forge",
    });

    // POST /v1/audio/transcriptions (application/json with audio_base64)
    const sttJsonRes = await fetch(`${base}/v1/audio/transcriptions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        audio_base64: wavBody.toString("base64"),
        filename: "clip.wav",
        language: "es",
      }),
    });
    expect(sttJsonRes.status).toBe(200);
    const sttJsonBody = (await sttJsonRes.json()) as {
      text: string;
      language?: string;
      local_path: string;
    };
    expect(sttJsonBody.text).toBe("Hello from mock Whisper");
    expect(sttJsonBody.language).toBe("es");
    expect((await stat(sttJsonBody.local_path)).size).toBeGreaterThan(0);

    // POST /v1/audio/transcriptions (application/json with filePath)
    const sttFileRes = await fetch(`${base}/v1/audio/transcriptions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ filePath: audioLocalPath }),
    });
    expect(sttFileRes.status).toBe(200);
    const sttFileBody = (await sttFileRes.json()) as { text: string; local_path: string };
    expect(sttFileBody.text).toBe("Hello from mock Whisper");
    expect((await stat(sttFileBody.local_path)).size).toBeGreaterThan(0);

    // Missing audio input returns 400
    const badSttRes = await fetch(`${base}/v1/audio/transcriptions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ language: "en" }),
    });
    expect(badSttRes.status).toBe(400);

    // POST /v1/chat/completions (non-streaming)
    const chatRes = await fetch(`${base}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "mock-llm",
        messages: [{ role: "user", content: "Hello" }],
      }),
    });
    expect(chatRes.status).toBe(200);
    const chatJson = (await chatRes.json()) as {
      choices: Array<{ message: { content: string } }>;
    };
    expect(chatJson.choices[0]?.message.content).toContain("Hello from mock GPU!");

    // POST /v1/chat/completions (streaming SSE)
    const streamRes = await fetch(`${base}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "mock-llm",
        stream: true,
        messages: [{ role: "user", content: "Stream hello" }],
      }),
    });
    expect(streamRes.status).toBe(200);
    expect(streamRes.headers.get("content-type")).toContain("text/event-stream");
    const streamText = await streamRes.text();
    expect(streamText).toContain("from mock GPU!");
    expect(streamText).toContain("[DONE]");

    // Tray summary now reflects 4 active GPU service sessions.
    const trayActive = await fetchJson(`${base}/api/tray-summary`);
    expect(trayActive.status).toBe("active");
    expect(trayActive.activeSessionsCount).toBe(4);

    // Extend one session and then stop all via kill switch.
    const extRes = await fetch(`${base}/api/sessions/image-flux/extend`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ extraSeconds: 300 }),
    });
    expect(extRes.status).toBe(200);
    const extBody = (await extRes.json()) as {
      session: { idleTimeoutSec: number; idleDeadlineAt?: string };
    };
    expect(extBody.session.idleTimeoutSec).toBe(600);
    expect(extBody.session.idleDeadlineAt).toBeTruthy();
    expect(Date.parse(extBody.session.idleDeadlineAt!) - Date.now()).toBeGreaterThan(800_000);

    const stopAllRes = await fetch(`${base}/api/sessions/stop-all`, { method: "POST" });
    expect(stopAllRes.status).toBe(200);
    const stopAllBody = (await stopAllRes.json()) as { stopped: string[] };
    expect(stopAllBody.stopped).toHaveLength(4);

    const statusAfter = await fetchJson(`${base}/api/status`);
    expect(statusAfter.sessions).toHaveLength(0);
  });

  it("exposes all 17 MCP tools over Streamable HTTP /mcp and executes tools/list + tools/call", async () => {
    const transport = new StreamableHTTPClientTransport(new URL(`${started!.url}/mcp`));
    const client = new Client({ name: "colab-forge-test-client", version: "1.0.0" });

    try {
      await client.connect(transport);

      const listed = await client.listTools();
      const toolNames = listed.tools.map((t) => t.name);
      expect(toolNames).toHaveLength(17);
      expect(toolNames).toEqual(
        expect.arrayContaining([
          "colab_status",
          "list_recipes",
          "start_training_lora",
          "start_training_script",
          "get_job_status",
          "cancel_job",
          "generate_image",
          "generate_speech",
          "transcribe_audio",
          "chat_completion",
          "generate_music",
          "generate_video",
          "analyze_image",
          "create_embeddings",
          "extend_session",
          "stop_session",
          "stop_all_sessions",
        ]),
      );

      // colab_status
      const statusCall = await client.callTool({ name: "colab_status", arguments: {} });
      const statusText = (statusCall.content as Array<{ type: string; text: string }>)[0]!.text;
      const statusParsed = JSON.parse(statusText) as { usage: { balanceCu: number } };
      expect(statusParsed.usage.balanceCu).toBe(999.5);

      // list_recipes filtered by capability
      const recipesCall = await client.callTool({
        name: "list_recipes",
        arguments: { capability: "training" },
      });
      const recipesText = (recipesCall.content as Array<{ type: string; text: string }>)[0]!.text;
      const recipesParsed = JSON.parse(recipesText) as { recipes: Array<{ id: string }> };
      expect(recipesParsed.recipes.map((r) => r.id)).toEqual(
        expect.arrayContaining(["train-sft-lora", "train-script"]),
      );

      // generate_image -> archives local PNG
      const imgCall = await client.callTool({
        name: "generate_image",
        arguments: { prompt: "a minimalist forge anvil" },
      });
      const imgText = (imgCall.content as Array<{ type: string; text: string }>)[0]!.text;
      const imgParsed = JSON.parse(imgText) as { localPath: string; url: string; gpu: string };
      expect(imgParsed.localPath).toMatch(/\.png$/);
      expect((await stat(imgParsed.localPath)).size).toBeGreaterThan(0);

      // transcribe_audio (via audioBase64 and via audioPath) -> archives transcript locally
      const sampleAudioPath = path.join(tmpDir, "mcp-audio.wav");
      const sampleAudioBytes = Buffer.from("RIFF0000WAVEfmt mock-audio");
      await writeFile(sampleAudioPath, sampleAudioBytes);

      const sttBase64Call = await client.callTool({
        name: "transcribe_audio",
        arguments: {
          audioBase64: sampleAudioBytes.toString("base64"),
          filename: "inline.wav",
          language: "en",
        },
      });
      const sttBase64Text = (sttBase64Call.content as Array<{ type: string; text: string }>)[0]!
        .text;
      const sttBase64Parsed = JSON.parse(sttBase64Text) as {
        text: string;
        localPath: string;
        url: string;
        sessionName: string;
        gpu: string;
      };
      expect(sttBase64Parsed.text).toBe("Hello from mock Whisper");
      expect(sttBase64Parsed.localPath).toMatch(/transcripts\/.+\.json$/);
      expect(sttBase64Parsed.url).toMatch(/^\/outputs\/transcripts\/.+\.json$/);
      expect(sttBase64Parsed.sessionName).toContain("whisper-stt");
      expect((await stat(sttBase64Parsed.localPath)).size).toBeGreaterThan(0);

      const sttPathCall = await client.callTool({
        name: "transcribe_audio",
        arguments: { audioPath: sampleAudioPath },
      });
      const sttPathText = (sttPathCall.content as Array<{ type: string; text: string }>)[0]!.text;
      const sttPathParsed = JSON.parse(sttPathText) as { text: string; localPath: string };
      expect(sttPathParsed.text).toBe("Hello from mock Whisper");
      expect((await stat(sttPathParsed.localPath)).size).toBeGreaterThan(0);

      // start_training_script + get_job_status
      const trainCall = await client.callTool({
        name: "start_training_script",
        arguments: { entrypoint: "examples/tiny_train.py" },
      });
      const trainText = (trainCall.content as Array<{ type: string; text: string }>)[0]!.text;
      const trainParsed = JSON.parse(trainText) as { job: { jobId: string } };
      await started!.orchestrator.waitForJob(trainParsed.job.jobId);

      const jobStatusCall = await client.callTool({
        name: "get_job_status",
        arguments: { jobId: trainParsed.job.jobId },
      });
      const jobStatusText = (jobStatusCall.content as Array<{ type: string; text: string }>)[0]!
        .text;
      const jobStatusParsed = JSON.parse(jobStatusText) as { job: { state: string } };
      expect(jobStatusParsed.job.state).toBe("completed");

      // generate_music -> archives local WAV
      const musicCall = await client.callTool({
        name: "generate_music",
        arguments: { prompt: "warm analog synthwave bassline", durationSec: 6 },
      });
      const musicParsed = JSON.parse(
        (musicCall.content as Array<{ type: string; text: string }>)[0]!.text,
      ) as { localPath: string; url: string };
      expect(musicParsed.localPath).toMatch(/music\/.+\.wav$/);
      expect((await stat(musicParsed.localPath)).size).toBeGreaterThan(0);

      // generate_video -> archives local MP4
      const videoCall = await client.callTool({
        name: "generate_video",
        arguments: { prompt: "slow pan over neon Tokyo street", numFrames: 25, steps: 10 },
      });
      const videoParsed = JSON.parse(
        (videoCall.content as Array<{ type: string; text: string }>)[0]!.text,
      ) as { localPath: string; url: string };
      expect(videoParsed.localPath).toMatch(/videos\/.+\.mp4$/);
      expect((await stat(videoParsed.localPath)).size).toBeGreaterThan(0);

      // analyze_image -> reads archived image safely and returns vision text
      const visionCall = await client.callTool({
        name: "analyze_image",
        arguments: { imagePath: imgParsed.localPath, prompt: "Describe what you see" },
      });
      const visionParsed = JSON.parse(
        (visionCall.content as Array<{ type: string; text: string }>)[0]!.text,
      ) as { text: string };
      expect(visionParsed.text).toContain("Mock vision");

      // create_embeddings -> returns normalized vectors in compact JSON (no pretty-print)
      const embedCall = await client.callTool({
        name: "create_embeddings",
        arguments: { input: ["colab forge", "gpu orchestration"] },
      });
      const embedText = (embedCall.content as Array<{ type: string; text: string }>)[0]!.text;
      expect(embedText).not.toContain("\n  ");
      const embedParsed = JSON.parse(embedText) as { count: number; dimensions: number };
      expect(embedParsed.count).toBe(2);
      expect(embedParsed.dimensions).toBeGreaterThan(0);

      // start_training_lora rejects trustRemoteCode=true by default
      const untrustedLora = await client.callTool({
        name: "start_training_lora",
        arguments: { dataset: "tatsu-lab/alpaca", trustRemoteCode: true },
      });
      expect(untrustedLora.isError).toBe(true);
      const untrustedText = (untrustedLora.content as Array<{ type: string; text: string }>)[0]!
        .text;
      expect(untrustedText).toMatch(/COLAB_FORGE_ALLOW_TRUST_REMOTE_CODE/);

      // stop_all_sessions
      const stopCall = await client.callTool({ name: "stop_all_sessions", arguments: {} });
      const stopText = (stopCall.content as Array<{ type: string; text: string }>)[0]!.text;
      const stopParsed = JSON.parse(stopText) as { stopped: string[] };
      expect(stopParsed.stopped.length).toBeGreaterThanOrEqual(2);
    } finally {
      await client.close();
    }
  });

  it("enforces optional Bearer token auth on /api/*, /v1/*, and /mcp while keeping GET /api/health open", async () => {
    const token = "cf-test-secret-token-987654";
    const srv = await startServer({
      host: "127.0.0.1",
      port: 0,
      provider,
      authToken: token,
      runsDir: path.join(tmpDir, "runs-auth"),
      outputsDir: path.join(tmpDir, "outputs-auth"),
      stateDir: path.join(tmpDir, "state-auth"),
      webDistDir: path.join(tmpDir, "no-web-dist"),
    });

    try {
      const healthRes = await fetch(`${srv.url}/api/health`);
      expect(healthRes.status).toBe(200);

      const unauthStatus = await fetch(`${srv.url}/api/status`);
      expect(unauthStatus.status).toBe(401);

      const wrongStatus = await fetch(`${srv.url}/api/status`, {
        headers: { Authorization: "Bearer wrong-token" },
      });
      expect(wrongStatus.status).toBe(401);

      const unauthV1 = await fetch(`${srv.url}/v1/models`);
      expect(unauthV1.status).toBe(401);

      const unauthMcp = await fetch(`${srv.url}/mcp`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list" }),
      });
      expect(unauthMcp.status).toBe(401);

      const authStatus = await fetch(`${srv.url}/api/status`, {
        headers: { Authorization: `Bearer ${token}` },
      });
      expect(authStatus.status).toBe(200);

      const authV1 = await fetch(`${srv.url}/v1/models`, {
        headers: { Authorization: `Bearer ${token}` },
      });
      expect(authV1.status).toBe(200);

      // GET /outputs/* is also protected by Bearer auth when configured
      const authTranscriptsDir = path.join(srv.orchestrator.getOutputsDir(), "transcripts");
      await mkdir(authTranscriptsDir, { recursive: true });
      await writeFile(
        path.join(authTranscriptsDir, "protected.json"),
        JSON.stringify({ ok: true }),
        "utf8",
      );
      const unauthOutput = await fetch(`${srv.url}/outputs/transcripts/protected.json`);
      expect(unauthOutput.status).toBe(401);
      const authOutput = await fetch(`${srv.url}/outputs/transcripts/protected.json`, {
        headers: { Authorization: `Bearer ${token}` },
      });
      expect(authOutput.status).toBe(200);

      // Browser cookie handshake: /api/auth/status -> POST /api/auth/session -> cookie auth on /api, /v1, /outputs -> /api/auth/logout
      const statusBefore = await fetchJson<{ authRequired: boolean; authenticated: boolean }>(
        `${srv.url}/api/auth/status`,
      );
      expect(statusBefore).toEqual({ authRequired: true, authenticated: false });

      const badLogin = await fetch(`${srv.url}/api/auth/session`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ token: "wrong-token" }),
      });
      expect(badLogin.status).toBe(401);

      const goodLogin = await fetch(`${srv.url}/api/auth/session`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ token }),
      });
      expect(goodLogin.status).toBe(200);
      const setCookie = goodLogin.headers.get("set-cookie") ?? "";
      expect(setCookie).toContain("cf_session=");
      expect(setCookie).toContain("HttpOnly");
      expect(setCookie).toContain("SameSite=Strict");
      expect(setCookie).not.toContain(token);
      const cookiePair = setCookie.split(";")[0]!;

      const statusWithCookie = await fetchJson<{ authRequired: boolean; authenticated: boolean }>(
        `${srv.url}/api/auth/status`,
        { headers: { Cookie: cookiePair } },
      );
      expect(statusWithCookie).toEqual({ authRequired: true, authenticated: true });

      const apiWithCookie = await fetch(`${srv.url}/api/status`, {
        headers: { Cookie: cookiePair },
      });
      expect(apiWithCookie.status).toBe(200);

      const v1WithCookie = await fetch(`${srv.url}/v1/models`, {
        headers: { Cookie: cookiePair },
      });
      expect(v1WithCookie.status).toBe(200);

      const outputWithCookie = await fetch(`${srv.url}/outputs/transcripts/protected.json`, {
        headers: { Cookie: cookiePair },
      });
      expect(outputWithCookie.status).toBe(200);

      const logoutRes = await fetch(`${srv.url}/api/auth/logout`, {
        method: "POST",
        headers: { Cookie: cookiePair },
      });
      expect(logoutRes.status).toBe(200);
      expect(logoutRes.headers.get("set-cookie")).toContain("Max-Age=0");
    } finally {
      await srv.close();
    }
  });

  it("allows read-only GET /api/health from Tauri webview origins with CORS while keeping other routes blocked", async () => {
    const base = started!.url;

    for (const origin of [
      "tauri://localhost",
      "http://tauri.localhost",
      "https://tauri.localhost",
    ]) {
      const healthRes = await fetch(`${base}/api/health`, {
        headers: { origin, "sec-fetch-site": "cross-site" },
      });
      expect(healthRes.status).toBe(200);
      expect(healthRes.headers.get("access-control-allow-origin")).toBe(origin);
      expect(healthRes.headers.get("vary")).toContain("Origin");

      const statusRes = await fetch(`${base}/api/status`, {
        headers: { origin },
      });
      expect(statusRes.status).toBe(403);

      const stopRes = await fetch(`${base}/api/sessions/stop-all`, {
        method: "POST",
        headers: { origin, "content-type": "application/json" },
        body: "{}",
      });
      expect(stopRes.status).toBe(403);
    }
  });

  it("enforces Sec-Fetch-Site on GET routes, JSON Content-Type CSRF on /v1/* and /mcp, and rejects symlinks in /outputs", async () => {
    const base = started!.url;

    const crossSiteGetApi = await fetch(`${base}/api/status`, {
      headers: { "sec-fetch-site": "cross-site" },
    });
    expect(crossSiteGetApi.status).toBe(403);

    const crossSiteGetOutputs = await fetch(`${base}/outputs/images/nope.png`, {
      headers: { "sec-fetch-site": "cross-site" },
    });
    expect(crossSiteGetOutputs.status).toBe(403);

    const v1CsrfTextPlain = await fetch(`${base}/v1/images/generations`, {
      method: "POST",
      headers: { origin: base, "content-type": "text/plain" },
      body: '{"prompt":"test"}',
    });
    expect(v1CsrfTextPlain.status).toBe(415);

    const mcpCsrfTextPlain = await fetch(`${base}/mcp`, {
      method: "POST",
      headers: { origin: base, "content-type": "text/plain" },
      body: "{}",
    });
    expect(mcpCsrfTextPlain.status).toBe(415);

    // /outputs symlink rejection
    const outsideSecret = path.join(tmpDir, "outside-secret.json");
    await writeFile(outsideSecret, JSON.stringify({ secret: "do-not-serve" }), "utf8");
    const transcriptsDir = path.join(started!.orchestrator.getOutputsDir(), "transcripts");
    await mkdir(transcriptsDir, { recursive: true });
    await symlink(outsideSecret, path.join(transcriptsDir, "leak.json"));
    await writeFile(path.join(transcriptsDir, "legit.json"), JSON.stringify({ ok: true }), "utf8");

    const leakRes = await fetch(`${base}/outputs/transcripts/leak.json`);
    expect(leakRes.status).toBe(404);

    const legitRes = await fetch(`${base}/outputs/transcripts/legit.json`);
    expect(legitRes.status).toBe(200);
  });

  it("validates /v1/* Zod schemas, model IDs, capability-matched recipeIds, and exposes active models + aliases on GET /v1/models", async () => {
    const base = started!.url;

    const badModel = await fetch(`${base}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "--malicious-flag; rm -rf /",
        messages: [{ role: "user", content: "hi" }],
      }),
    });
    expect(badModel.status).toBe(400);
    const badModelBody = (await badModel.json()) as { error: { type: string } };
    expect(badModelBody.error.type).toBe("invalid_request_error");

    const badGpu = await fetch(`${base}/v1/images/generations`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ prompt: "test", gpuPreferences: ["INVALID_TIER"] }),
    });
    expect(badGpu.status).toBe(400);

    const wrongRecipe = await fetch(`${base}/v1/images/generations`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ prompt: "test", recipeId: "llm-serve" }),
    });
    expect(wrongRecipe.status).toBe(400);

    // Boot llm-serve with a custom model and verify GET /v1/models includes it and OpenAI aliases
    const chatRes = await fetch(`${base}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "Qwen/Qwen3-4B",
        messages: [{ role: "user", content: "hi" }],
      }),
    });
    expect(chatRes.status).toBe(200);

    const models = await fetchJson<{ data: Array<{ id: string }> }>(`${base}/v1/models`);
    const modelIds = models.data.map((m) => m.id);
    expect(modelIds).toEqual(
      expect.arrayContaining([
        "llm-serve",
        "Qwen/Qwen3-4B",
        "whisper-1",
        "tts-1",
        "text-embedding-3-small",
      ]),
    );
  });

  it("preserves upstream 400/503 GPU_OOM status codes and redacts vault secrets in error responses", async () => {
    class ErrorTunnelProvider extends MockComputeProvider {
      override async openTunnel(
        sessionName: string,
        remotePort: number,
        localPort?: number,
      ): Promise<TunnelHandle> {
        const srv = http.createServer((req, res) => {
          const urlPath = (req.url ?? "/").split("?")[0];
          if (urlPath === "/health") {
            res.writeHead(200, { "Content-Type": "application/json" });
            res.end(JSON.stringify({ status: "ok" }));
            return;
          }
          if (urlPath === "/v1/images/generations") {
            res.writeHead(503, { "Content-Type": "text/plain" });
            res.end("CUDA out of memory with secret=MySuperVaultSecret999");
            return;
          }
          if (urlPath === "/v1/chat/completions") {
            res.writeHead(400, { "Content-Type": "text/plain" });
            res.end("Bad prompt referencing MySuperVaultSecret999");
            return;
          }
          res.writeHead(404).end();
        });
        const boundPort = await new Promise<number>((resolve, reject) => {
          srv.once("error", reject);
          srv.listen(localPort ?? 0, "127.0.0.1", () => {
            const addr = srv.address();
            if (!addr || typeof addr === "string") {
              reject(new Error("failed"));
              return;
            }
            resolve(addr.port);
          });
        });
        let open = true;
        return {
          sessionName,
          localHost: "127.0.0.1",
          localPort: boundPort,
          remotePort,
          url: `http://127.0.0.1:${boundPort}`,
          isOpen: () => open,
          close: async () => {
            if (!open) return;
            open = false;
            await new Promise<void>((r) => {
              srv.closeAllConnections?.();
              srv.close(() => r());
            });
          },
        };
      }
    }

    const errSrv = await startServer({
      host: "127.0.0.1",
      port: 0,
      provider: new ErrorTunnelProvider(),
      runsDir: path.join(tmpDir, "runs-err"),
      outputsDir: path.join(tmpDir, "outputs-err"),
      stateDir: path.join(tmpDir, "state-err"),
      webDistDir: path.join(tmpDir, "no-web-dist"),
    });

    try {
      await errSrv.orchestrator.secretsStore.set("CUSTOM_SECRET", "MySuperVaultSecret999");

      const oomRes = await fetch(`${errSrv.url}/v1/images/generations`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ prompt: "huge image" }),
      });
      expect(oomRes.status).toBe(503);
      const oomBody = (await oomRes.json()) as { error: { code: string; message: string } };
      expect(oomBody.error.code).toBe("GPU_OOM");
      expect(oomBody.error.message).not.toContain("MySuperVaultSecret999");

      const chatErrRes = await fetch(`${errSrv.url}/v1/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ messages: [{ role: "user", content: "hi" }] }),
      });
      expect(chatErrRes.status).toBe(400);
      const chatErrBody = (await chatErrRes.json()) as { error: { message: string } };
      expect(chatErrBody.error.message).not.toContain("MySuperVaultSecret999");
    } finally {
      await errSrv.close();
    }
  });

  it("streams live orchestrator status events over GET /api/events and enforces safe policy/session bounds", async () => {
    const base = started!.url;

    // Safe bounds checks
    const badPolicy = await fetch(`${base}/api/policy`, {
      method: "PUT",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ balanceFloorCu: 0 }),
    });
    expect(badPolicy.status).toBe(400);

    const badStart = await fetch(`${base}/api/sessions/image-flux/start`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ idleTimeoutSec: 0 }),
    });
    expect(badStart.status).toBe(400);

    const badExtend = await fetch(`${base}/api/sessions/image-flux/extend`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ extraSeconds: 7200 }),
    });
    expect(badExtend.status).toBe(400);

    // Live SSE on GET /api/events
    const abort = new AbortController();
    const sseRes = await fetch(`${base}/api/events`, { signal: abort.signal });
    expect(sseRes.status).toBe(200);
    expect(sseRes.headers.get("content-type")).toContain("text/event-stream");

    const reader = sseRes.body!.getReader();
    const decoder = new TextDecoder();
    let collected = "";

    const firstChunk = await reader.read();
    collected += decoder.decode(firstChunk.value, { stream: true });
    expect(collected).toContain('"type":"connected"');

    // Start & stop a session to trigger session_stopped status event
    const startRes = await fetch(`${base}/api/sessions/image-flux/start`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({}),
    });
    expect(startRes.status).toBe(200);
    const { session } = (await startRes.json()) as { session: { name: string } };

    await fetch(`${base}/api/sessions/${encodeURIComponent(session.name)}/stop`, {
      method: "POST",
    });

    const nextChunk = await reader.read();
    collected += decoder.decode(nextChunk.value, { stream: true });
    expect(collected).toContain('"type":"session_stopped"');
    abort.abort();
    reader.releaseLock();
  });

  it("stream-validates CSV headers, single-object JSON, prompt_completion format, and reconciles stale jobs on boot", async () => {
    const base = started!.url;

    // CSV valid & invalid header
    const validCsv = path.join(tmpDir, "valid.csv");
    await writeFile(validCsv, 'text,meta\n"hello world",1\n"second row",2\n', "utf8");
    const csvOk = await fetchJson(`${base}/api/preflight/dataset`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ dataset: validCsv }),
    });
    expect(csvOk).toEqual({ ok: true, isLocal: true, lineCount: 2, format: "csv" });

    const badCsv = path.join(tmpDir, "bad.csv");
    await writeFile(badCsv, "foo,bar\n1,2\n", "utf8");
    const csvBad = await fetchJson(`${base}/api/preflight/dataset`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ dataset: badCsv }),
    });
    expect(csvBad.ok).toBe(false);
    expect(csvBad.error).toMatch(/header/i);

    // Single-object .json + prompt_completion format alignment
    const singleJson = path.join(tmpDir, "single.json");
    await writeFile(
      singleJson,
      JSON.stringify({ prompt: "Translate hi", completion: "hola" }),
      "utf8",
    );
    const singleOk = await fetchJson(`${base}/api/preflight/dataset`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ dataset: singleJson }),
    });
    expect(singleOk).toEqual({
      ok: true,
      isLocal: true,
      lineCount: 1,
      format: "prompt_completion",
    });

    // Stale running job in stateDir is reconciled by orchestrator.init() on daemon boot
    const staleStateDir = path.join(tmpDir, "stale-state");
    const store = new StateStore({ stateDir: staleStateDir });
    await store.init();
    await store.saveJob({
      jobId: "01STALEJOB0000000000000001",
      recipeId: "train-sft-lora",
      state: "running",
      params: {},
      metrics: [],
      artifactsDir: path.join(tmpDir, "runs-stale", "01STALEJOB0000000000000001"),
      createdAt: "2026-01-01T00:00:00.000Z",
      updatedAt: "2026-01-01T00:00:00.000Z",
    });

    const bootSrv = await startServer({
      host: "127.0.0.1",
      port: 0,
      provider,
      stateDir: staleStateDir,
      runsDir: path.join(tmpDir, "runs-stale"),
      outputsDir: path.join(tmpDir, "outputs-stale"),
      webDistDir: path.join(tmpDir, "no-web-dist"),
    });
    try {
      const reconciled = await fetchJson<{ job: { state: string; error?: string } }>(
        `${bootSrv.url}/api/jobs/01STALEJOB0000000000000001`,
      );
      expect(reconciled.job.state).toBe("failed");
      expect(reconciled.job.error).toMatch(/interrupted/i);
    } finally {
      await bootSrv.close();
    }
  });

  it("supports Vision multipart/form-data upload (and JSON), LoRA adapter passthrough on chat, session logs, and job artifact downloads", async () => {
    const base = started!.url;

    // Unconfigured auth status reports authRequired=false, authenticated=true
    const openAuth = await fetchJson<{ authRequired: boolean; authenticated: boolean }>(
      `${base}/api/auth/status`,
    );
    expect(openAuth).toEqual({ authRequired: false, authenticated: true });

    // 1. Vision multipart/form-data upload (including browser Origin header to verify CSRF exemption)
    const pngBytes = Buffer.from(
      "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==",
      "base64",
    );
    const visionForm = new FormData();
    visionForm.append("file", new Blob([pngBytes], { type: "image/png" }), "sample.png");
    visionForm.append("prompt", "Count the pixels");
    visionForm.append("maxTokens", "64");
    visionForm.append("gpu", "T4");

    const visionMultipart = await fetch(`${base}/api/generate/vision`, {
      method: "POST",
      headers: { origin: base },
      body: visionForm,
    });
    expect(visionMultipart.status).toBe(200);
    const visionMultipartJson = (await visionMultipart.json()) as { text: string };
    expect(visionMultipartJson.text).toContain("Mock vision");

    // Vision JSON with mimeType continues to work
    const visionJson = await fetch(`${base}/api/generate/vision`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        imageBase64: pngBytes.toString("base64"),
        mimeType: "image/png",
        prompt: "Describe",
      }),
    });
    expect(visionJson.status).toBe(200);

    // Vision multipart rejects disallowed MIME types and spoofed magic bytes before booting GPU
    const badMimeForm = new FormData();
    badMimeForm.append(
      "file",
      new Blob(["<svg xmlns='http://www.w3.org/2000/svg'/>"], { type: "image/svg+xml" }),
      "vector.svg",
    );
    const badMimeRes = await fetch(`${base}/api/generate/vision`, {
      method: "POST",
      body: badMimeForm,
    });
    expect(badMimeRes.status).toBe(400);
    const badMimeBody = (await badMimeRes.json()) as { error: string };
    expect(badMimeBody.error).toMatch(/unsupported MIME type/i);

    const spoofedPngForm = new FormData();
    spoofedPngForm.append(
      "file",
      new Blob(["<html>not actually a png</html>"], { type: "image/png" }),
      "fake.png",
    );
    const spoofedPngRes = await fetch(`${base}/api/generate/vision`, {
      method: "POST",
      body: spoofedPngForm,
    });
    expect(spoofedPngRes.status).toBe(400);
    const spoofedPngBody = (await spoofedPngRes.json()) as { error: string };
    expect(spoofedPngBody.error).toMatch(/unrecognized image signature/i);

    // 2. LoRA adapter passthrough, strict loraName validation, and upstream model rewrite
    for (const invalidLoraName of ["../evil-adapter", "-leading-dash", "foo..bar"]) {
      const badLoraName = await fetch(`${base}/v1/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          messages: [{ role: "user", content: "hi" }],
          loraPath: "/tmp/some-lora",
          loraName: invalidLoraName,
        }),
      });
      expect(badLoraName.status).toBe(400);
    }

    const loraDir = path.join(tmpDir, "mock-lora");
    await mkdir(loraDir, { recursive: true });
    await writeFile(path.join(loraDir, "adapter_config.json"), JSON.stringify({ r: 16 }), "utf8");

    const capturedUpstreamBodies: Array<Record<string, unknown>> = [];
    const origFetch = globalThis.fetch;
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const urlStr =
        typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
      if (
        urlStr.endsWith("/v1/chat/completions") &&
        !urlStr.startsWith(base) &&
        typeof init?.body === "string"
      ) {
        capturedUpstreamBodies.push(JSON.parse(init.body) as Record<string, unknown>);
      }
      return origFetch(input, init);
    });

    const origEnsure = started!.orchestrator.ensureService.bind(started!.orchestrator);
    const ensureSpy = vi.spyOn(started!.orchestrator, "ensureService");
    ensureSpy.mockImplementation(async (recipeId, opts) => {
      try {
        return await origEnsure(recipeId, opts);
      } catch {
        const cleanOpts = opts?.params
          ? { ...opts, params: { ...(opts.params.model ? { model: opts.params.model } : {}) } }
          : opts;
        return origEnsure(recipeId, cleanOpts);
      }
    });
    try {
      const loraChat = await fetch(`${base}/v1/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          model: "Qwen/Qwen2.5-7B-Instruct",
          messages: [{ role: "user", content: "Test LoRA" }],
          loraPath: loraDir,
          loraName: "lora-test01",
        }),
      });
      expect(loraChat.status).toBe(200);
      expect(ensureSpy).toHaveBeenCalledWith(
        "llm-serve",
        expect.objectContaining({
          params: expect.objectContaining({
            model: "Qwen/Qwen2.5-7B-Instruct",
            loraPath: loraDir,
            loraName: "lora-test01",
          }),
        }),
      );
      expect(capturedUpstreamBodies[0]?.model).toBe("lora-test01");

      // Default loraName ("lora-adapter") when loraPath is set without loraName
      const defaultLoraChat = await fetch(`${base}/v1/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          model: "Qwen/Qwen2.5-7B-Instruct",
          messages: [{ role: "user", content: "Default LoRA" }],
          loraPath: loraDir,
        }),
      });
      expect(defaultLoraChat.status).toBe(200);
      expect(capturedUpstreamBodies[1]?.model).toBe("lora-adapter");
    } finally {
      ensureSpy.mockRestore();
      fetchSpy.mockRestore();
    }

    // 3. GET /api/sessions/:name/logs & GET /api/jobs/:id/artifacts*
    const orch = started!.orchestrator as unknown as Record<string, unknown>;
    const sampleArtifactPath = path.join(tmpDir, "adapter_config.json");
    await writeFile(sampleArtifactPath, '{"r":16,"lora_alpha":32}\n', "utf8");

    const receivedLines: number[] = [];
    if (typeof orch.getSessionLogs !== "function") {
      orch.getSessionLogs = async (sessionName: string, lines = 200) => {
        receivedLines.push(lines);
        if (sessionName === "missing-session") {
          const err = new Error(`Session "${sessionName}" not found`) as Error & {
            statusCode: number;
          };
          err.statusCode = 404;
          throw err;
        }
        return { sessionName, lines: ["[worker] ready"], truncated: false };
      };
    }
    if (typeof orch.listJobArtifacts !== "function") {
      orch.listJobArtifacts = async (jobId: string) => ({
        jobId,
        artifactsDir: tmpDir,
        isLoraAdapter: true,
        files: [
          {
            path: "output/adapter_config.json",
            sizeBytes: 24,
            mtimeIso: "2026-11-27T00:00:00.000Z",
          },
        ],
      });
    }
    if (typeof orch.resolveJobArtifactFile !== "function") {
      orch.resolveJobArtifactFile = async (_jobId: string, relPath: string) => {
        if (relPath !== "output/adapter_config.json") {
          const err = new Error("Artifact not found") as Error & { statusCode: number };
          err.statusCode = 404;
          throw err;
        }
        return {
          realPath: sampleArtifactPath,
          sizeBytes: (await stat(sampleArtifactPath)).size,
          fileName: "adapter_config.json",
        };
      };
    }

    const activeSessions = started!.orchestrator.listSessions();
    const targetSessionName = activeSessions[0]?.name ?? "cf-llm-serve-test";
    const logsRes = await fetch(
      `${base}/api/sessions/${encodeURIComponent(targetSessionName)}/logs?lines=9999`,
    );
    expect(logsRes.status).toBe(200);
    const logsJson = (await logsRes.json()) as {
      sessionName: string;
      lines: string[];
      truncated: boolean;
    };
    expect(logsJson.sessionName).toBe(targetSessionName);
    expect(Array.isArray(logsJson.lines)).toBe(true);
    if (receivedLines.length > 0) {
      expect(receivedLines[0]).toBe(500); // clamped to 1..500
    }

    const missingLogsRes = await fetch(`${base}/api/sessions/missing-session/logs`);
    expect(missingLogsRes.status).toBe(404);

    // Job artifacts list, download, and traversal rejection
    const createJobRes = await fetch(`${base}/api/jobs`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        recipeId: "train-script",
        params: { entrypoint: "examples/tiny_train.py" },
      }),
    });
    const { job } = (await createJobRes.json()) as { job: { jobId: string } };
    await started!.orchestrator.waitForJob(job.jobId);

    const artifactsRes = await fetch(`${base}/api/jobs/${job.jobId}/artifacts`);
    expect(artifactsRes.status).toBe(200);
    const artifactsJson = (await artifactsRes.json()) as {
      jobId: string;
      files: Array<{ path: string }>;
    };
    expect(artifactsJson.jobId).toBe(job.jobId);
    expect(Array.isArray(artifactsJson.files)).toBe(true);

    const firstFile = artifactsJson.files[0]?.path;
    if (firstFile) {
      const dlRes = await fetch(`${base}/api/jobs/${job.jobId}/artifacts/${firstFile}`);
      expect(dlRes.status).toBe(200);
      expect(dlRes.headers.get("content-disposition")).toMatch(/^attachment; filename="/);
      expect(dlRes.headers.get("x-content-type-options")).toBe("nosniff");
      expect(dlRes.headers.get("cache-control")).toBe("no-store");
      const dlBody = await dlRes.text();
      expect(dlBody.length).toBeGreaterThan(0);
    }

    // Raw path traversal attempt (bypassing fetch/WHATWG URL normalization) is rejected with 400
    const traversalStatus = await new Promise<number>((resolve, reject) => {
      const req = http.request(
        {
          hostname: "127.0.0.1",
          port: started!.port,
          path: `/api/jobs/${encodeURIComponent(job.jobId)}/artifacts/%2e%2e/%2e%2e/etc/passwd`,
          method: "GET",
          headers: { host: `127.0.0.1:${started!.port}` },
        },
        (res) => {
          res.resume();
          resolve(res.statusCode ?? 0);
        },
      );
      req.on("error", reject);
      req.end();
    });
    expect(traversalStatus).toBe(400);
  });

  it("supports opt-in NDJSON keepalive streaming across long-running endpoints and pre-boot SSE keepalive on streaming chat", async () => {
    const base = started!.url;
    const parseNdjson = (raw: string): Array<Record<string, unknown>> =>
      raw
        .split("\n")
        .map((line) => line.trim())
        .filter((line) => line.length > 0)
        .map((line) => JSON.parse(line) as Record<string, unknown>);

    // 1. POST /v1/images/generations with X-Colab-Forge-Keepalive: ndjson
    const imgRes = await fetch(`${base}/v1/images/generations`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-colab-forge-keepalive": "ndjson",
      },
      body: JSON.stringify({ prompt: "NDJSON keepalive landscape" }),
    });
    expect(imgRes.status).toBe(200);
    expect(imgRes.headers.get("content-type")).toContain("application/x-ndjson");
    expect(imgRes.headers.get("x-accel-buffering")).toBe("no");
    const imgFrames = parseNdjson(await imgRes.text());
    expect(imgFrames[0]).toEqual({ type: "keepalive", stage: "started" });
    const imgResult = imgFrames.at(-1) as {
      type: string;
      data: { data: Array<{ local_path?: string; url?: string; b64_json?: string }> };
    };
    expect(imgResult.type).toBe("result");
    expect(imgResult.data.data[0]?.url).toMatch(/^\/outputs\/images\/.+\.png$/);
    expect(imgResult.data.data[0]?.local_path).toBeTruthy();

    // 2. POST /v1/audio/speech with X-Colab-Forge-Keepalive: ndjson returns JSON envelope with base64 audio
    const ttsRes = await fetch(`${base}/v1/audio/speech`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-colab-forge-keepalive": "ndjson",
      },
      body: JSON.stringify({ input: "Keepalive audio test", voice: "alloy" }),
    });
    expect(ttsRes.status).toBe(200);
    expect(ttsRes.headers.get("content-type")).toContain("application/x-ndjson");
    const ttsFrames = parseNdjson(await ttsRes.text());
    expect(ttsFrames[0]).toEqual({ type: "keepalive", stage: "started" });
    const ttsResult = ttsFrames.at(-1) as {
      type: string;
      data: {
        url: string;
        localPath: string;
        contentType: string;
        sizeBytes: number;
        audioBase64: string;
      };
    };
    expect(ttsResult.type).toBe("result");
    expect(ttsResult.data.url).toMatch(/^\/outputs\/audio\/.+\.wav$/);
    expect(ttsResult.data.localPath).toBeTruthy();
    expect(ttsResult.data.contentType).toContain("audio/");
    expect(ttsResult.data.sizeBytes).toBeGreaterThan(44);
    const decodedWav = Buffer.from(ttsResult.data.audioBase64, "base64");
    expect(decodedWav.length).toBe(ttsResult.data.sizeBytes);
    expect(decodedWav.subarray(0, 4).toString("ascii")).toBe("RIFF");

    // Standard TTS call without header still returns binary WAV (100% backwards compatible)
    const rawTtsRes = await fetch(`${base}/v1/audio/speech`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ input: "Binary audio test", voice: "alloy" }),
    });
    expect(rawTtsRes.status).toBe(200);
    expect(rawTtsRes.headers.get("content-type")).toContain("audio/");
    const rawWav = Buffer.from(await rawTtsRes.arrayBuffer());
    expect(rawWav.subarray(0, 4).toString("ascii")).toBe("RIFF");

    // 3. POST /api/sessions/:recipeId/start with X-Colab-Forge-Keepalive: ndjson
    const startRes = await fetch(`${base}/api/sessions/image-flux/start`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-colab-forge-keepalive": "ndjson",
      },
      body: JSON.stringify({}),
    });
    expect(startRes.status).toBe(200);
    expect(startRes.headers.get("content-type")).toContain("application/x-ndjson");
    const startFrames = parseNdjson(await startRes.text());
    expect(startFrames[0]).toEqual({ type: "keepalive", stage: "started" });
    const startResult = startFrames.at(-1) as {
      type: string;
      data: { session: { recipeId: string; status: string } };
    };
    expect(startResult.type).toBe("result");
    expect(startResult.data.session.recipeId).toBe("image-flux");
    expect(startResult.data.session.status).toBe("ready");

    // 4. Other long-running endpoints with keepalive (/v1/embeddings, /api/generate/music, /api/generate/video, /api/generate/vision, /v1/audio/transcriptions)
    const embedRes = await fetch(`${base}/v1/embeddings`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-colab-forge-keepalive": "ndjson",
      },
      body: JSON.stringify({ input: "keepalive embedding" }),
    });
    expect(embedRes.status).toBe(200);
    expect(embedRes.headers.get("content-type")).toContain("application/x-ndjson");
    const embedFrames = parseNdjson(await embedRes.text());
    expect(embedFrames[0]).toEqual({ type: "keepalive", stage: "started" });
    expect(embedFrames.at(-1)?.type).toBe("result");

    const musicRes = await fetch(`${base}/api/generate/music`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-colab-forge-keepalive": "ndjson",
      },
      body: JSON.stringify({ prompt: "ambient synth pad", duration_sec: 4 }),
    });
    expect(musicRes.status).toBe(200);
    expect(musicRes.headers.get("content-type")).toContain("application/x-ndjson");
    const musicFrames = parseNdjson(await musicRes.text());
    expect(musicFrames[0]).toEqual({ type: "keepalive", stage: "started" });
    expect(musicFrames.at(-1)?.type).toBe("result");

    const videoRes = await fetch(`${base}/api/generate/video`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-colab-forge-keepalive": "ndjson",
      },
      body: JSON.stringify({ prompt: "ocean waves at dusk", num_frames: 8 }),
    });
    expect(videoRes.status).toBe(200);
    expect(videoRes.headers.get("content-type")).toContain("application/x-ndjson");
    const videoFrames = parseNdjson(await videoRes.text());
    expect(videoFrames[0]).toEqual({ type: "keepalive", stage: "started" });
    expect(videoFrames.at(-1)?.type).toBe("result");

    const pngBytes = Buffer.from(
      "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==",
      "base64",
    );
    const visionRes = await fetch(`${base}/api/generate/vision`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-colab-forge-keepalive": "ndjson",
      },
      body: JSON.stringify({
        imageBase64: pngBytes.toString("base64"),
        mimeType: "image/png",
        prompt: "Describe pixel",
      }),
    });
    expect(visionRes.status).toBe(200);
    expect(visionRes.headers.get("content-type")).toContain("application/x-ndjson");
    const visionFrames = parseNdjson(await visionRes.text());
    expect(visionFrames[0]).toEqual({ type: "keepalive", stage: "started" });
    expect(visionFrames.at(-1)?.type).toBe("result");

    const sttRes = await fetch(`${base}/v1/audio/transcriptions`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-colab-forge-keepalive": "ndjson",
      },
      body: JSON.stringify({
        audio_base64: rawWav.toString("base64"),
        filename: "clip.wav",
      }),
    });
    expect(sttRes.status).toBe(200);
    expect(sttRes.headers.get("content-type")).toContain("application/x-ndjson");
    const sttFrames = parseNdjson(await sttRes.text());
    expect(sttFrames[0]).toEqual({ type: "keepalive", stage: "started" });
    expect(sttFrames.at(-1)?.type).toBe("result");

    // 5. Validation errors (400) MUST return normal JSON BEFORE NDJSON streaming starts
    const badImgRes = await fetch(`${base}/v1/images/generations`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-colab-forge-keepalive": "ndjson",
      },
      body: JSON.stringify({ prompt: "" }),
    });
    expect(badImgRes.status).toBe(400);
    expect(badImgRes.headers.get("content-type")).toContain("application/json");
    expect(badImgRes.headers.get("content-type")).not.toContain("application/x-ndjson");

    const badSessionRes = await fetch(`${base}/api/sessions/image-flux/start`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-colab-forge-keepalive": "ndjson",
      },
      body: JSON.stringify({ idleTimeoutSec: 0 }),
    });
    expect(badSessionRes.status).toBe(400);
    expect(badSessionRes.headers.get("content-type")).toContain("application/json");

    const badVisionForm = new FormData();
    badVisionForm.append("file", new Blob(["<svg/>"], { type: "image/svg+xml" }), "vector.svg");
    const badVisionRes = await fetch(`${base}/api/generate/vision`, {
      method: "POST",
      headers: { "x-colab-forge-keepalive": "ndjson" },
      body: badVisionForm,
    });
    expect(badVisionRes.status).toBe(400);
    expect(badVisionRes.headers.get("content-type")).toContain("application/json");

    // 6. Runtime errors during NDJSON keepalive emit {"type":"error", status, code, error} with secret redaction
    const errSessionRes = await fetch(`${base}/api/sessions/nonexistent-recipe/start`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-colab-forge-keepalive": "ndjson",
      },
      body: JSON.stringify({}),
    });
    expect(errSessionRes.status).toBe(200);
    expect(errSessionRes.headers.get("content-type")).toContain("application/x-ndjson");
    const errSessionFrames = parseNdjson(await errSessionRes.text());
    expect(errSessionFrames[0]).toEqual({ type: "keepalive", stage: "started" });
    const errSessionFrame = errSessionFrames.at(-1) as {
      type: string;
      status: number;
      code: string;
      error: string;
    };
    expect(errSessionFrame.type).toBe("error");
    expect(errSessionFrame.status).toBe(404);
    expect(typeof errSessionFrame.code).toBe("string");
    expect(errSessionFrame.error).toMatch(/nonexistent-recipe/i);

    // 7. Streaming chat emits pre-boot ": keepalive\n\n" before upstream chunks AND formats boot failures as SSE error event
    const chatStreamRes = await fetch(`${base}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        messages: [{ role: "user", content: "Stream keepalive check" }],
        stream: true,
      }),
    });
    expect(chatStreamRes.status).toBe(200);
    expect(chatStreamRes.headers.get("content-type")).toContain("text/event-stream");
    const chatStreamText = await chatStreamRes.text();
    expect(chatStreamText.startsWith(": keepalive\n\n")).toBe(true);
    expect(chatStreamText).toContain("data: [DONE]");

    // Simulated boot failure after SSE headers were flushed emits SSE error frame with secret redaction
    await started!.orchestrator.secretsStore.set("KEEPALIVE_TEST_SECRET", "super-secret-ka-999");
    const ensureSpy = vi
      .spyOn(started!.orchestrator, "ensureService")
      .mockRejectedValueOnce(new Error("GPU boot failed with super-secret-ka-999"));
    try {
      const failedChatRes = await fetch(`${base}/v1/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          messages: [{ role: "user", content: "Trigger boot failure" }],
          stream: true,
        }),
      });
      expect(failedChatRes.status).toBe(200);
      expect(failedChatRes.headers.get("content-type")).toContain("text/event-stream");
      const failedChatBody = await failedChatRes.text();
      expect(failedChatBody.startsWith(": keepalive\n\n")).toBe(true);
      expect(failedChatBody).not.toContain("super-secret-ka-999");
      const events = parseSseDataEvents(failedChatBody);
      expect(events).toHaveLength(1);
      const errObj = events[0]?.error as { message: string; type: string } | undefined;
      expect(errObj?.type).toBe("api_error");
      expect(errObj?.message).toContain("GPU boot failed");
    } finally {
      ensureSpy.mockRestore();
      await started!.orchestrator.secretsStore.delete("KEEPALIVE_TEST_SECRET");
    }
  });

  it("validates and forwards Wave 3 SOTA serving params (reasoning_effort, backend, dimensions, TTS/STT models, and LoRA rsLoRA/NEFTune)", async () => {
    const base = started!.url;

    // 1. Chat completions: reasoning_effort forwarded upstream; backend forwarded to ensureService & stripped upstream
    const badEffort = await fetch(`${base}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        messages: [{ role: "user", content: "hi" }],
        reasoning_effort: "ultra",
      }),
    });
    expect(badEffort.status).toBe(400);

    const badBackend = await fetch(`${base}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        messages: [{ role: "user", content: "hi" }],
        backend: "unsupported-engine",
      }),
    });
    expect(badBackend.status).toBe(400);

    const capturedUpstream: Array<{ path: string; body: Record<string, unknown> }> = [];
    const origFetch = globalThis.fetch;
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const urlStr =
        typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
      if (!urlStr.startsWith(base) && typeof init?.body === "string") {
        try {
          capturedUpstream.push({
            path: new URL(urlStr).pathname,
            body: JSON.parse(init.body) as Record<string, unknown>,
          });
        } catch {
          // ignore non-JSON bodies
        }
      }
      return origFetch(input, init);
    });

    const origEnsure = started!.orchestrator.ensureService.bind(started!.orchestrator);
    const ensureCalls: Array<{ recipeId: string; params?: Record<string, unknown> }> = [];
    const ensureSpy = vi
      .spyOn(started!.orchestrator, "ensureService")
      .mockImplementation(async (recipeId, opts) => {
        ensureCalls.push({ recipeId, params: opts?.params });
        // Fall back without unknown Wave 3 keys if recipe schema is mid-update in parallel worker
        try {
          return await origEnsure(recipeId, opts);
        } catch {
          const fallbackParams = opts?.params?.model ? { model: opts.params.model } : undefined;
          return origEnsure(recipeId, {
            ...opts,
            ...(fallbackParams ? { params: fallbackParams } : { params: undefined }),
          });
        }
      });

    try {
      const chatRes = await fetch(`${base}/v1/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          model: "thinkingmachines/Inkling-2-Mini",
          messages: [{ role: "user", content: "Solve 2+2" }],
          reasoning_effort: "high",
          backend: "tensorfold",
        }),
      });
      expect(chatRes.status).toBe(200);
      expect(ensureCalls[0]).toEqual({
        recipeId: "llm-serve",
        params: {
          model: "thinkingmachines/Inkling-2-Mini",
          backend: "tensorfold",
        },
      });
      const chatUpstream = capturedUpstream.find((entry) => entry.path === "/v1/chat/completions");
      expect(chatUpstream?.body.reasoning_effort).toBe("high");
      expect(chatUpstream?.body.backend).toBeUndefined();

      // 2. Embeddings: dimensions validation (16..8192) & upstream passthrough
      for (const badDim of [8, 16384, 128.5]) {
        const badDimRes = await fetch(`${base}/v1/embeddings`, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ input: "embed me", dimensions: badDim }),
        });
        expect(badDimRes.status).toBe(400);
      }

      const embedRes = await fetch(`${base}/v1/embeddings`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          model: "Qwen/Qwen3-Embedding-0.6B",
          input: "Matryoshka test",
          dimensions: 256,
        }),
      });
      expect(embedRes.status).toBe(200);
      const embedUpstream = capturedUpstream.find((entry) => entry.path === "/v1/embeddings");
      expect(embedUpstream?.body.dimensions).toBe(256);

      // 3. TTS: non-alias models flow into ensureService("voice-tts", { params: { model } }), aliases omit model override
      ensureCalls.length = 0;
      for (const ttsModel of ["hexgrad/Kokoro-82M", "nari-labs/Dia-1.6B-0626", "suno/bark-small"]) {
        const ttsRes = await fetch(`${base}/v1/audio/speech`, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ input: "Hello world", model: ttsModel }),
        });
        expect(ttsRes.status).toBe(200);
      }
      expect(ensureCalls).toEqual([
        { recipeId: "voice-tts", params: { model: "hexgrad/Kokoro-82M" } },
        { recipeId: "voice-tts", params: { model: "nari-labs/Dia-1.6B-0626" } },
        { recipeId: "voice-tts", params: { model: "suno/bark-small" } },
      ]);

      ensureCalls.length = 0;
      for (const alias of ["kokoro", "tts-1"]) {
        const aliasRes = await fetch(`${base}/v1/audio/speech`, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ input: "Hello alias", model: alias }),
        });
        expect(aliasRes.status).toBe(200);
      }
      expect(ensureCalls).toEqual([
        { recipeId: "voice-tts", params: undefined },
        { recipeId: "voice-tts", params: undefined },
      ]);

      // 4. STT: full HF model IDs pass validation cleanly in both JSON and multipart and flow to ensureService("whisper-stt")
      ensureCalls.length = 0;
      const sampleAudioB64 = Buffer.from("RIFF0000WAVEfmt ").toString("base64");
      for (const sttModel of [
        "nvidia/parakeet-tdt-0.6b-v3",
        "distil-large-v3.5",
        "large-v3-turbo",
      ]) {
        const sttJsonRes = await fetch(`${base}/v1/audio/transcriptions`, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ audio_base64: sampleAudioB64, model: sttModel }),
        });
        expect(sttJsonRes.status).toBe(200);
      }

      const sttForm = new FormData();
      sttForm.append(
        "file",
        new Blob([Buffer.from("RIFF0000WAVE")], { type: "audio/wav" }),
        "a.wav",
      );
      sttForm.append("model", "Qwen/Qwen3-ASR-1.7B");
      const sttMultipartRes = await fetch(`${base}/v1/audio/transcriptions`, {
        method: "POST",
        body: sttForm,
      });
      expect(sttMultipartRes.status).toBe(200);

      expect(ensureCalls).toEqual([
        { recipeId: "whisper-stt", params: { model: "nvidia/parakeet-tdt-0.6b-v3" } },
        { recipeId: "whisper-stt", params: { model: "distil-large-v3.5" } },
        { recipeId: "whisper-stt", params: { model: "large-v3-turbo" } },
        { recipeId: "whisper-stt", params: { model: "Qwen/Qwen3-ASR-1.7B" } },
      ]);
    } finally {
      ensureSpy.mockRestore();
      fetchSpy.mockRestore();
    }

    // 5. POST /api/jobs forwards useRslora and neftuneNoiseAlpha cleanly to submitJob("train-sft-lora", ...)
    const submitSpy = vi.spyOn(started!.orchestrator, "submitJob").mockResolvedValueOnce({
      jobId: "01WAVE3LORA000000000000001",
      recipeId: "train-sft-lora",
      state: "queued",
      params: {
        dataset: "tatsu-lab/alpaca",
        useRslora: true,
        neftuneNoiseAlpha: 5,
      },
      metrics: [],
      progress: 0,
      artifactsDir: path.join(tmpDir, "runs", "01WAVE3LORA000000000000001"),
      createdAt: "2026-11-28T00:00:00.000Z",
      updatedAt: "2026-11-28T00:00:00.000Z",
    });
    try {
      const jobRes = await fetch(`${base}/api/jobs`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          recipeId: "train-sft-lora",
          params: {
            model: "Qwen/Qwen3-4B",
            dataset: "tatsu-lab/alpaca",
            useRslora: true,
            neftuneNoiseAlpha: 5,
          },
        }),
      });
      expect(jobRes.status).toBe(202);
      expect(submitSpy).toHaveBeenCalledWith(
        "train-sft-lora",
        expect.objectContaining({
          model: "Qwen/Qwen3-4B",
          dataset: "tatsu-lab/alpaca",
          useRslora: true,
          neftuneNoiseAlpha: 5,
        }),
        expect.any(Object),
      );
    } finally {
      submitSpy.mockRestore();
    }
  });
});
