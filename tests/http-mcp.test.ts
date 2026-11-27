import { mkdtemp, readFile, rm, stat, writeFile } from "node:fs/promises";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { Client, StreamableHTTPClientTransport } from "@modelcontextprotocol/client";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { defineRecipe, z } from "../src/core/recipe-api.js";
import { createDefaultRecipeRegistry } from "../src/core/recipes/registry.js";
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

      // create_embeddings -> returns normalized vectors
      const embedCall = await client.callTool({
        name: "create_embeddings",
        arguments: { input: ["colab forge", "gpu orchestration"] },
      });
      const embedParsed = JSON.parse(
        (embedCall.content as Array<{ type: string; text: string }>)[0]!.text,
      ) as { count: number; dimensions: number };
      expect(embedParsed.count).toBe(2);
      expect(embedParsed.dimensions).toBeGreaterThan(0);

      // stop_all_sessions
      const stopCall = await client.callTool({ name: "stop_all_sessions", arguments: {} });
      const stopText = (stopCall.content as Array<{ type: string; text: string }>)[0]!.text;
      const stopParsed = JSON.parse(stopText) as { stopped: string[] };
      expect(stopParsed.stopped.length).toBeGreaterThanOrEqual(2);
    } finally {
      await client.close();
    }
  });
});
