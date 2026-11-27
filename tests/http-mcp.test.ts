import { mkdtemp, readFile, rm, stat } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { Client, StreamableHTTPClientTransport } from "@modelcontextprotocol/client";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { createDefaultRecipeRegistry } from "../src/core/recipes/registry.js";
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

describe("HTTP API, OpenAI Proxy & Streamable HTTP MCP", () => {
  let tmpDir: string;
  let provider: MockComputeProvider;
  let started: StartedServer | null = null;

  beforeEach(async () => {
    tmpDir = await mkdtemp(path.join(os.tmpdir(), "colab-forge-http-test-"));
    provider = new MockComputeProvider({
      initialBalanceCu: 999.5,
      simulateTrainingSteps: 3,
      stepDelayMs: 5,
    });
    const registry = await createDefaultRecipeRegistry({
      userRecipesDir: path.join(tmpDir, "no-user-recipes"),
    });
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
        "llm-serve",
      ]),
    );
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

  it("proxies /v1/images/generations, /v1/audio/speech, /v1/chat/completions (JSON + SSE) and archives outputs locally", async () => {
    const base = started!.url;

    // GET /v1/models
    const modelsBody = await fetchJson(`${base}/v1/models`);
    expect(modelsBody.object).toBe("list");
    expect(modelsBody.data.map((m: { id: string }) => m.id)).toEqual(
      expect.arrayContaining(["image-flux", "voice-tts", "llm-serve"]),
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

    // Tray summary now reflects 3 active GPU service sessions.
    const trayActive = await fetchJson(`${base}/api/tray-summary`);
    expect(trayActive.status).toBe("active");
    expect(trayActive.activeSessionsCount).toBe(3);

    // Extend one session and then stop all via kill switch.
    const extRes = await fetch(`${base}/api/sessions/image-flux/extend`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ extraSeconds: 300 }),
    });
    expect(extRes.status).toBe(200);
    const extBody = (await extRes.json()) as { session: { idleTimeoutSec: number } };
    expect(extBody.session.idleTimeoutSec).toBe(900);

    const stopAllRes = await fetch(`${base}/api/sessions/stop-all`, { method: "POST" });
    expect(stopAllRes.status).toBe(200);
    const stopAllBody = (await stopAllRes.json()) as { stopped: string[] };
    expect(stopAllBody.stopped).toHaveLength(3);

    const statusAfter = await fetchJson(`${base}/api/status`);
    expect(statusAfter.sessions).toHaveLength(0);
  });

  it("exposes all 12 MCP tools over Streamable HTTP /mcp and executes tools/list + tools/call", async () => {
    const transport = new StreamableHTTPClientTransport(new URL(`${started!.url}/mcp`));
    const client = new Client({ name: "colab-forge-test-client", version: "1.0.0" });

    try {
      await client.connect(transport);

      const listed = await client.listTools();
      const toolNames = listed.tools.map((t) => t.name);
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
          "chat_completion",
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

      // stop_all_sessions
      const stopCall = await client.callTool({ name: "stop_all_sessions", arguments: {} });
      const stopText = (stopCall.content as Array<{ type: string; text: string }>)[0]!.text;
      const stopParsed = JSON.parse(stopText) as { stopped: string[] };
      expect(stopParsed.stopped.length).toBeGreaterThanOrEqual(1);
    } finally {
      await client.close();
    }
  });
});
