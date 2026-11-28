import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { getDaemonAuthHeaders } from "../src/cli/auth.js";
import { runDashboardCommand } from "../src/cli/dashboard.js";
import { runDoctorCommand } from "../src/cli/doctor.js";
import { runGenerateCommand } from "../src/cli/generate.js";
import { runJobsCommand } from "../src/cli/jobs.js";
import {
  buildLaunchAgentPlist,
  buildServiceDefinition,
  buildSystemdUserUnit,
  escapeSystemdValue,
} from "../src/cli/service.js";
import { runStopCommand } from "../src/cli/stop.js";
import { runTrainCommand } from "../src/cli/train.js";
import { runUpCommand } from "../src/cli/up.js";
import { StateStore } from "../src/core/state-store.js";
import type { JobRecord } from "../src/core/types.js";

interface CheckPackModule {
  targetsOf(pkg: Record<string, unknown>): Array<{ where: string; path: string }>;
  checkPack(pkg: Record<string, unknown>, packed: { files: Array<{ path: string }> }): string[];
}

async function loadCheckPack(): Promise<CheckPackModule> {
  const modPath = "../scripts/check-pack.mjs";
  return (await import(modPath)) as CheckPackModule;
}

const MOCK_PNG_BASE64 =
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

async function readBodyJson(req: http.IncomingMessage): Promise<Record<string, unknown>> {
  const chunks: Buffer[] = [];
  for await (const chunk of req) {
    chunks.push(typeof chunk === "string" ? Buffer.from(chunk) : chunk);
  }
  const raw = Buffer.concat(chunks).toString("utf8").trim();
  return raw ? (JSON.parse(raw) as Record<string, unknown>) : {};
}

async function captureConsole<T>(
  fn: () => Promise<T>,
): Promise<{ result: T; stdout: string; stderr: string }> {
  const outLines: string[] = [];
  const errLines: string[] = [];
  const logSpy = vi.spyOn(console, "log").mockImplementation((...args: unknown[]) => {
    outLines.push(args.map(String).join(" "));
  });
  const errSpy = vi.spyOn(console, "error").mockImplementation((...args: unknown[]) => {
    errLines.push(args.map(String).join(" "));
  });
  try {
    const result = await fn();
    return { result, stdout: outLines.join("\n"), stderr: errLines.join("\n") };
  } finally {
    logSpy.mockRestore();
    errSpy.mockRestore();
  }
}

describe("CLI commands (generate, jobs, dashboard) & check-pack", () => {
  let tmpDir: string;
  let server: http.Server | null = null;
  let baseUrl = "";
  let requests: Array<{ method: string; url: string; body: Record<string, unknown> }> = [];
  let mockJobs: JobRecord[] = [];

  beforeEach(async () => {
    tmpDir = await mkdtemp(path.join(os.tmpdir(), "colab-forge-cli-test-"));
    requests = [];
    mockJobs = [
      {
        jobId: "01JOBMOCK00000000000000001",
        recipeId: "train-sft-lora",
        sessionName: "cf-job-00000001",
        gpu: "L4",
        state: "running",
        params: { model: "Qwen/Qwen2.5-3B-Instruct", dataset: "examples/sample_sft.jsonl" },
        metrics: [
          {
            step: 5,
            maxSteps: 10,
            loss: 0.7123,
            gpuMemGb: 8.4,
            timestamp: "2026-11-27T01:00:00.000Z",
          },
        ],
        latestMetrics: {
          step: 5,
          maxSteps: 10,
          loss: 0.7123,
          gpuMemGb: 8.4,
          timestamp: "2026-11-27T01:00:00.000Z",
        },
        progress: 0.5,
        artifactsDir: "/tmp/runs/01JOBMOCK00000000000000001",
        createdAt: "2026-11-27T00:55:00.000Z",
        updatedAt: "2026-11-27T01:00:00.000Z",
        logs: [
          {
            timestamp: "2026-11-27T00:56:00.000Z",
            stream: "stdout",
            line: "Loading base model...",
          },
          {
            timestamp: "2026-11-27T01:00:00.000Z",
            stream: "stdout",
            line: "step=5 loss=0.7123",
          },
        ],
      },
    ];

    server = http.createServer(async (req, res) => {
      const method = (req.method ?? "GET").toUpperCase();
      const urlPath = (req.url ?? "/").split("?")[0] ?? "/";
      const body = method === "POST" ? await readBodyJson(req) : {};
      requests.push({ method, url: req.url ?? "/", body });

      if (method === "POST" && urlPath === "/v1/images/generations") {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(
          JSON.stringify({
            created: 1700000000,
            data: [
              {
                b64_json: MOCK_PNG_BASE64,
                local_path: "/tmp/outputs/images/mock.png",
                url: "/outputs/images/mock.png",
              },
            ],
          }),
        );
        return;
      }

      if (method === "POST" && urlPath === "/v1/audio/speech") {
        const wav = Buffer.from("RIFF0000WAVEfmt mock");
        res.writeHead(200, {
          "Content-Type": "audio/wav",
          "X-Colab-Forge-Local-Path": "/tmp/outputs/audio/mock.wav",
          "X-Colab-Forge-Url": "/outputs/audio/mock.wav",
        });
        res.end(wav);
        return;
      }

      if (method === "POST" && urlPath === "/v1/audio/transcriptions") {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(
          JSON.stringify({
            text: "Mock CLI transcript output",
            language: body.language ?? "en",
            duration: 2.1,
            local_path: "/tmp/outputs/transcripts/mock.json",
            url: "/outputs/transcripts/mock.json",
          }),
        );
        return;
      }

      if (method === "POST" && urlPath === "/v1/chat/completions") {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(
          JSON.stringify({
            id: "chatcmpl-1",
            object: "chat.completion",
            choices: [
              {
                index: 0,
                message: { role: "assistant", content: "Hello from mock CLI chat!" },
                finish_reason: "stop",
              },
            ],
          }),
        );
        return;
      }

      if (method === "GET" && urlPath === "/api/jobs") {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ jobs: mockJobs }));
        return;
      }

      const jobDetailMatch = /^\/api\/jobs\/([^/]+)$/.exec(urlPath);
      if (method === "GET" && jobDetailMatch) {
        const found = mockJobs.find((j) => j.jobId === decodeURIComponent(jobDetailMatch[1]!));
        if (!found) {
          res.writeHead(404, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ error: "Not found" }));
          return;
        }
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ job: found }));
        return;
      }

      const cancelMatch = /^\/api\/jobs\/([^/]+)\/cancel$/.exec(urlPath);
      if (method === "POST" && cancelMatch) {
        const found = mockJobs.find((j) => j.jobId === decodeURIComponent(cancelMatch[1]!));
        if (!found) {
          res.writeHead(404, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ error: "Not found" }));
          return;
        }
        found.state = "cancelled";
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ job: found }));
        return;
      }

      res.writeHead(404, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "Not found" }));
    });

    await new Promise<void>((resolve, reject) => {
      server!.once("error", reject);
      server!.listen(0, "127.0.0.1", () => {
        const addr = server!.address();
        if (!addr || typeof addr === "string") {
          reject(new Error("Failed to bind mock CLI server"));
          return;
        }
        baseUrl = `http://127.0.0.1:${addr.port}`;
        resolve();
      });
    });
  });

  afterEach(async () => {
    if (server) {
      await new Promise<void>((resolve) => {
        server!.closeAllConnections?.();
        server!.close(() => resolve());
      });
      server = null;
    }
    await rm(tmpDir, { recursive: true, force: true });
  });

  it("runs `generate image`, `generate speech`, `generate transcribe`, and `generate chat` against the gateway", async () => {
    // 1. generate image
    const outPng = path.join(tmpDir, "out.png");
    const imgRun = await captureConsole(() =>
      runGenerateCommand([
        "image",
        "neon cyberpunk forge",
        "--size",
        "1024x1024",
        "--out",
        outPng,
        "--base-url",
        baseUrl,
        "--json",
      ]),
    );
    expect(imgRun.result).toBe(0);
    const imgJson = JSON.parse(imgRun.stdout) as { outPath: string; data: unknown[] };
    expect(imgJson.outPath).toBe(outPng);
    expect((await readFile(outPng)).subarray(0, 4)).toEqual(Buffer.from([0x89, 0x50, 0x4e, 0x47]));
    expect(requests[0]?.body).toEqual({ prompt: "neon cyberpunk forge", size: "1024x1024" });

    // 2. generate speech
    const outWav = path.join(tmpDir, "out.wav");
    const speechRun = await captureConsole(() =>
      runGenerateCommand([
        "speech",
        "Welcome to Colab Forge",
        "--voice",
        "bf_emma",
        "--speed",
        "1.2",
        "--out",
        outWav,
        "--base-url",
        baseUrl,
        "--json",
      ]),
    );
    expect(speechRun.result).toBe(0);
    const speechJson = JSON.parse(speechRun.stdout) as { outPath: string; localPath: string };
    expect(speechJson.outPath).toBe(outWav);
    expect(speechJson.localPath).toBe("/tmp/outputs/audio/mock.wav");
    expect((await readFile(outWav)).subarray(0, 4).toString("ascii")).toBe("RIFF");
    expect(requests[1]?.body).toEqual({
      input: "Welcome to Colab Forge",
      voice: "bf_emma",
      speed: 1.2,
    });

    // 3. generate transcribe
    const inputAudio = path.join(tmpDir, "voice-note.wav");
    await writeFile(inputAudio, Buffer.from("RIFFmock-audio-bytes"));
    const sttRun = await captureConsole(() =>
      runGenerateCommand([
        "transcribe",
        inputAudio,
        "--language",
        "en",
        "--prompt",
        "technical terms",
        "--base-url",
        baseUrl,
      ]),
    );
    expect(sttRun.result).toBe(0);
    expect(sttRun.stdout).toContain("Mock CLI transcript output");
    expect(sttRun.stdout).toContain("/tmp/outputs/transcripts/mock.json");
    expect(requests[2]?.body).toMatchObject({
      filename: "voice-note.wav",
      language: "en",
      prompt: "technical terms",
    });

    // 4. generate chat
    const chatRun = await captureConsole(() =>
      runGenerateCommand([
        "chat",
        "Explain LoRA in one sentence",
        "--system",
        "Be concise.",
        "--model",
        "Qwen/Qwen2.5-7B-Instruct",
        "--base-url",
        baseUrl,
      ]),
    );
    expect(chatRun.result).toBe(0);
    expect(chatRun.stdout).toContain("Hello from mock CLI chat!");
    expect(requests[3]?.body).toEqual({
      messages: [
        { role: "system", content: "Be concise." },
        { role: "user", content: "Explain LoRA in one sentence" },
      ],
      model: "Qwen/Qwen2.5-7B-Instruct",
      stream: false,
    });
  });

  it("prints an actionable message when `generate` cannot reach the daemon", async () => {
    const offlineRun = await captureConsole(() =>
      runGenerateCommand(["chat", "hello", "--base-url", "http://127.0.0.1:1"]),
    );
    expect(offlineRun.result).toBe(1);
    expect(offlineRun.stderr).toContain("colab-forge start");
    expect(offlineRun.stderr).toContain("--port");
  });

  it("runs `jobs list`, `jobs status`, `jobs logs`, and `jobs cancel` against a running daemon", async () => {
    const jobId = "01JOBMOCK00000000000000001";

    const listRun = await captureConsole(() =>
      runJobsCommand(["list", "--base-url", baseUrl, "--json"]),
    );
    expect(listRun.result).toBe(0);
    const listed = JSON.parse(listRun.stdout) as { source: string; jobs: JobRecord[] };
    expect(listed.source).toBe("daemon");
    expect(listed.jobs).toHaveLength(1);

    const statusRun = await captureConsole(() =>
      runJobsCommand(["status", jobId, "--base-url", baseUrl]),
    );
    expect(statusRun.result).toBe(0);
    expect(statusRun.stdout).toContain(jobId);
    expect(statusRun.stdout).toContain("loss=0.7123");

    const logsRun = await captureConsole(() =>
      runJobsCommand(["logs", jobId, "--base-url", baseUrl]),
    );
    expect(logsRun.result).toBe(0);
    expect(logsRun.stdout).toContain("Loading base model...");
    expect(logsRun.stdout).toContain("step=5 loss=0.7123");

    const cancelRun = await captureConsole(() =>
      runJobsCommand(["cancel", jobId, "--base-url", baseUrl, "--json"]),
    );
    expect(cancelRun.result).toBe(0);
    const cancelled = JSON.parse(cancelRun.stdout) as { job: JobRecord };
    expect(cancelled.job.state).toBe("cancelled");
  });

  it("falls back to local StateStore for `jobs list`, `status`, and `logs` when daemon is offline", async () => {
    const stateDir = path.join(tmpDir, "offline-state");
    const store = new StateStore({ stateDir });
    await store.init();
    await store.saveJob(mockJobs[0]!);

    const offlineBase = "http://127.0.0.1:1";
    const jobId = mockJobs[0]!.jobId;

    const listRun = await captureConsole(() =>
      runJobsCommand(["list", "--base-url", offlineBase, "--json"], { stateDir }),
    );
    expect(listRun.result).toBe(0);
    const listed = JSON.parse(listRun.stdout) as { source: string; jobs: JobRecord[] };
    expect(listed.source).toBe("local");
    expect(listed.jobs[0]?.jobId).toBe(jobId);

    const statusRun = await captureConsole(() =>
      runJobsCommand(["status", jobId, "--base-url", offlineBase, "--json"], { stateDir }),
    );
    expect(statusRun.result).toBe(0);
    const detail = JSON.parse(statusRun.stdout) as { source: string; job: JobRecord };
    expect(detail.source).toBe("local");
    expect(detail.job.recipeId).toBe("train-sft-lora");

    const logsRun = await captureConsole(() =>
      runJobsCommand(["logs", jobId, "--base-url", offlineBase], { stateDir }),
    );
    expect(logsRun.result).toBe(0);
    expect(logsRun.stdout).toContain("Loading base model...");

    const cancelRun = await captureConsole(() =>
      runJobsCommand(["cancel", jobId, "--base-url", offlineBase], { stateDir }),
    );
    expect(cancelRun.result).toBe(1);
    expect(cancelRun.stderr).toContain("not reachable");
  });

  it("handles `dashboard --print` and browser opening cleanly", async () => {
    const printDefault = await captureConsole(() => runDashboardCommand(["--print"]));
    expect(printDefault.result).toBe(0);
    expect(printDefault.stdout.trim()).toBe("http://127.0.0.1:7860/");

    const printCustom = await captureConsole(() =>
      runDashboardCommand(["--port", "8123", "--print"]),
    );
    expect(printCustom.result).toBe(0);
    expect(printCustom.stdout.trim()).toBe("http://127.0.0.1:8123/");

    const opened: string[] = [];
    const openRun = await captureConsole(() =>
      runDashboardCommand(["--port", "9000"], {
        openUrl: (url) => opened.push(url),
      }),
    );
    expect(openRun.result).toBe(0);
    expect(opened).toEqual(["http://127.0.0.1:9000/"]);
    expect(openRun.stdout.trim()).toBe("http://127.0.0.1:9000/");
  });

  it("validates tarball contents with checkPack and rejects forbidden or missing files", async () => {
    const { checkPack, targetsOf } = await loadCheckPack();
    const pkg = {
      bin: { "colab-forge": "dist/src/cli.js" },
      exports: {
        "./recipe": {
          types: "./dist/src/core/recipe-api.d.ts",
          "colab-forge-source": "./src/core/recipe-api.ts",
          import: "./dist/src/core/recipe-api.js",
        },
      },
    };

    const targets = targetsOf(pkg);
    expect(targets.map((t) => t.path)).toEqual([
      "dist/src/cli.js",
      "dist/src/core/recipe-api.d.ts",
      "dist/src/core/recipe-api.js",
    ]);

    const cleanPacked = {
      files: [
        { path: "package.json" },
        { path: "README.md" },
        { path: "LICENSE" },
        { path: "dist/src/cli.js" },
        { path: "dist/src/core/recipe-api.js" },
        { path: "dist/src/core/recipe-api.d.ts" },
        { path: "dist/recipes/whisper-stt.js" },
        { path: "web/dist/index.html" },
        { path: "plugin/skills/colab-forge/SKILL.md" },
      ],
    };
    expect(checkPack(pkg, cleanPacked)).toEqual([]);

    const dirtyPacked = {
      files: [
        ...cleanPacked.files,
        { path: ".env.local" },
        { path: "id_ed25519" },
        { path: "dist/src/secret.pem" },
        { path: "dist/src/cli.js.map" },
        { path: "dist/src/raw.ts" },
        { path: "PLAN.md" },
        { path: "stage1-plan.md" },
        { path: "tests/http-mcp.test.ts" },
        { path: "runs/job1/model.pt" },
        { path: "outputs/images/a.png" },
      ],
    };
    const problems = checkPack(pkg, dirtyPacked);
    expect(problems.some((p) => p.includes(".env.local"))).toBe(true);
    expect(problems.some((p) => p.includes("id_ed25519"))).toBe(true);
    expect(problems.some((p) => p.includes("secret.pem"))).toBe(true);
    expect(problems.some((p) => p.includes("cli.js.map"))).toBe(true);
    expect(problems.some((p) => p.includes("raw.ts"))).toBe(true);
    expect(problems.some((p) => p.includes("PLAN.md"))).toBe(true);
    expect(problems.some((p) => p.includes("stage1-plan.md"))).toBe(true);
    expect(problems.some((p) => p.includes("tests/"))).toBe(true);
    expect(problems.some((p) => p.includes("runs/"))).toBe(true);
    expect(problems.some((p) => p.includes("outputs/"))).toBe(true);

    // Missing required files/targets
    const incompletePacked = {
      files: [{ path: "package.json" }, { path: "dist/src/server.js" }],
    };
    const missingProblems = checkPack(pkg, incompletePacked);
    expect(missingProblems.some((p) => p.includes("dist/src/cli.js"))).toBe(true);
    expect(missingProblems.some((p) => p.includes("web/dist/"))).toBe(true);
    expect(missingProblems.some((p) => p.includes("plugin/"))).toBe(true);
    expect(missingProblems.some((p) => p.includes("README.md"))).toBe(true);
    expect(missingProblems.some((p) => p.includes("LICENSE"))).toBe(true);
  });

  it("supports new generate flags (model, gpu, steps, seed, temperature, max-tokens, response-format, stream)", async () => {
    const imgRun = await captureConsole(() =>
      runGenerateCommand([
        "image",
        "orbital station",
        "--model",
        "stabilityai/sdxl-turbo",
        "--steps",
        "8",
        "--seed",
        "42",
        "--gpu",
        "T4",
        "--response-format",
        "b64_json",
        "--base-url",
        baseUrl,
        "--json",
      ]),
    );
    expect(imgRun.result).toBe(0);
    expect(requests[0]?.body).toEqual({
      prompt: "orbital station",
      model: "stabilityai/sdxl-turbo",
      steps: 8,
      seed: 42,
      response_format: "b64_json",
      gpu: "T4",
    });

    const chatRun = await captureConsole(() =>
      runGenerateCommand([
        "chat",
        "Say hello",
        "--temperature",
        "0.3",
        "--max-tokens",
        "128",
        "--gpu",
        "L4",
        "--base-url",
        baseUrl,
      ]),
    );
    expect(chatRun.result).toBe(0);
    expect(requests[1]?.body).toMatchObject({
      temperature: 0.3,
      max_tokens: 128,
      gpu: "L4",
      stream: false,
    });
  });

  it("supports `up` with --model, repeatable --param, and --json, and strict `doctor` flag parsing", async () => {
    const upServer = http.createServer(async (req, res) => {
      const urlPath = (req.url ?? "/").split("?")[0];
      if (req.method === "POST" && urlPath === "/api/sessions/llm-serve/start") {
        const body = await readBodyJson(req);
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(
          JSON.stringify({
            session: {
              name: "cf-llm-serve-test",
              recipeId: "llm-serve",
              kind: "service",
              gpu: "L4",
              status: "ready",
              localPort: 9001,
              remotePort: 8090,
              startedAt: new Date().toISOString(),
              lastActivityAt: new Date().toISOString(),
              idleTimeoutSec: 300,
              activeModel: (body.params as Record<string, unknown> | undefined)?.model,
              estimatedCuSpent: 0,
              endpoint: "http://127.0.0.1:9001",
              urls: { openai: "http://127.0.0.1:9001/v1" },
            },
            receivedBody: body,
          }),
        );
        return;
      }
      res.writeHead(404).end();
    });

    const upPort = await new Promise<number>((resolve, reject) => {
      upServer.once("error", reject);
      upServer.listen(0, "127.0.0.1", () => {
        const addr = upServer.address();
        if (!addr || typeof addr === "string") {
          reject(new Error("failed"));
          return;
        }
        resolve(addr.port);
      });
    });

    try {
      const upRun = await captureConsole(() =>
        runUpCommand([
          "llm-serve",
          "--model",
          "Qwen/Qwen3-4B",
          "--param",
          "maxModelLen=4096",
          "--param",
          "quantization=fp8",
          "--gpu",
          "L4,T4",
          "--idle",
          "300",
          "--port",
          String(upPort),
          "--json",
        ]),
      );
      expect(upRun.result).toBe(0);
      const parsed = JSON.parse(upRun.stdout) as { session: { activeModel: string } };
      expect(parsed.session.activeModel).toBe("Qwen/Qwen3-4B");
    } finally {
      await new Promise<void>((r) => {
        upServer.closeAllConnections?.();
        upServer.close(() => r());
      });
    }

    // doctor rejects unknown flags with exit code 2
    const badDoctor = await captureConsole(() => runDoctorCommand(["--unknown-flag"]));
    expect(badDoctor.result).toBe(2);
    expect(badDoctor.stderr).toMatch(/invalid arguments|unknown option/i);
  });

  it("emits WorkingDirectory, COLAB_FORGE_OUTPUTS_DIR, COLAB_FORGE_RUNS_DIR, and escapes systemd values", () => {
    const macDef = buildServiceDefinition({
      port: 7860,
      home: "/Users/alice",
      platform: "darwin",
      nodePath: "/usr/local/bin/node",
      cliPath: "/usr/local/bin/colab-forge",
    });
    expect(macDef.content).toContain("<key>WorkingDirectory</key>");
    expect(macDef.content).toContain("<key>COLAB_FORGE_OUTPUTS_DIR</key>");
    expect(macDef.content).toContain("<key>COLAB_FORGE_RUNS_DIR</key>");

    const linuxDef = buildServiceDefinition({
      port: 7860,
      home: "/home/alice",
      platform: "linux",
      nodePath: "/usr/bin/node",
      cliPath: "/usr/bin/colab-forge",
      pathEnv: '/usr/bin:/opt/100%/"quoted"\nExecStart=/evil',
    });
    expect(linuxDef.content).toContain("WorkingDirectory=");
    expect(linuxDef.content).toContain("COLAB_FORGE_OUTPUTS_DIR=");
    expect(linuxDef.content).toContain("COLAB_FORGE_RUNS_DIR=");
    expect(linuxDef.content).toContain("100%%");
    expect(linuxDef.content).not.toContain("\nExecStart=/evil");
    expect(escapeSystemdValue('a\\b"c%d\ne')).toBe('a\\\\b\\"c%%d e');

    // Direct helper calls also include default dirs
    expect(
      buildLaunchAgentPlist({
        nodePath: "/usr/bin/node",
        cliPath: "/cli.js",
        port: 7860,
        logsDir: "/tmp/logs",
      }),
    ).toContain("COLAB_FORGE_OUTPUTS_DIR");
    expect(
      buildSystemdUserUnit({
        nodePath: "/usr/bin/node",
        cliPath: "/cli.js",
        port: 7860,
      }),
    ).toContain("COLAB_FORGE_RUNS_DIR");
  });

  it("forwards extended `train lora` and `train script` flags and supports --json", async () => {
    const submitted: Array<Record<string, unknown>> = [];
    const trainServer = http.createServer(async (req, res) => {
      const urlPath = (req.url ?? "/").split("?")[0];
      if (req.method === "GET" && urlPath === "/api/health") {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ ok: true }));
        return;
      }
      if (req.method === "POST" && urlPath === "/api/jobs") {
        const body = await readBodyJson(req);
        submitted.push(body);
        res.writeHead(202, { "Content-Type": "application/json" });
        res.end(
          JSON.stringify({
            job: {
              ...mockJobs[0],
              jobId: "01TRAINFLAGTEST00000000001",
              state: "completed",
            },
          }),
        );
        return;
      }
      if (req.method === "GET" && urlPath === "/api/jobs/01TRAINFLAGTEST00000000001/logs") {
        res.writeHead(200, { "Content-Type": "text/event-stream" });
        res.end(
          `data: ${JSON.stringify({
            type: "done",
            jobId: "01TRAINFLAGTEST00000000001",
            timestamp: new Date().toISOString(),
            data: {
              job: { ...mockJobs[0], jobId: "01TRAINFLAGTEST00000000001", state: "completed" },
            },
          })}\n\n`,
        );
        return;
      }
      res.writeHead(404).end();
    });

    const trainPort = await new Promise<number>((resolve, reject) => {
      trainServer.once("error", reject);
      trainServer.listen(0, "127.0.0.1", () => {
        const addr = trainServer.address();
        if (!addr || typeof addr === "string") {
          reject(new Error("failed"));
          return;
        }
        resolve(addr.port);
      });
    });

    try {
      const loraRun = await captureConsole(() =>
        runTrainCommand([
          "lora",
          "--dataset",
          "tatsu-lab/alpaca",
          "--epochs",
          "2",
          "--grad-accum",
          "8",
          "--lora-alpha",
          "64",
          "--max-seq-len",
          "2048",
          "--no-4bit",
          "--text-field",
          "body",
          "--push-to-hub",
          "my-org/my-lora",
          "--resume",
          "true",
          "--save-checkpoints",
          "--port",
          String(trainPort),
          "--json",
        ]),
      );
      expect(loraRun.result).toBe(0);
      expect(submitted[0]?.params).toMatchObject({
        dataset: "tatsu-lab/alpaca",
        epochs: 2,
        gradAccum: 8,
        loraAlpha: 64,
        maxSeqLen: 2048,
        use4bit: false,
        textField: "body",
        pushToHub: "my-org/my-lora",
        resumeFromCheckpoint: true,
        saveCheckpoints: true,
      });

      const scriptRun = await captureConsole(() =>
        runTrainCommand([
          "script",
          "examples/tiny_train.py",
          "--requirements",
          "requirements.txt",
          "--packages",
          "einops,accelerate",
          "--env",
          "FOO=bar",
          "--port",
          String(trainPort),
          "--json",
        ]),
      );
      expect(scriptRun.result).toBe(0);
      expect(submitted[1]?.params).toMatchObject({
        entrypoint: "examples/tiny_train.py",
        requirementsFile: "requirements.txt",
        packages: ["einops", "accelerate"],
        env: { FOO: "bar" },
      });
    } finally {
      await new Promise<void>((r) => {
        trainServer.closeAllConnections?.();
        trainServer.close(() => r());
      });
    }
  });

  it("only attaches Bearer token to loopback URLs and surfaces 401 Unauthorized cleanly in `stop`", async () => {
    const prevToken = process.env.COLAB_FORGE_AUTH_TOKEN;
    process.env.COLAB_FORGE_AUTH_TOKEN = "cf-local-secret-token";
    try {
      expect(getDaemonAuthHeaders("http://127.0.0.1:7860")).toEqual({
        Authorization: "Bearer cf-local-secret-token",
      });
      expect(getDaemonAuthHeaders("http://localhost:7860/api/jobs")).toEqual({
        Authorization: "Bearer cf-local-secret-token",
      });
      expect(getDaemonAuthHeaders("https://remote.example.com")).toEqual({});
      expect(getDaemonAuthHeaders("http://10.0.0.5:7860")).toEqual({});
    } finally {
      if (prevToken === undefined) {
        delete process.env.COLAB_FORGE_AUTH_TOKEN;
      } else {
        process.env.COLAB_FORGE_AUTH_TOKEN = prevToken;
      }
    }

    const authServer = http.createServer((_req, res) => {
      res.writeHead(401, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "Unauthorized" }));
    });
    const authPort = await new Promise<number>((resolve, reject) => {
      authServer.once("error", reject);
      authServer.listen(0, "127.0.0.1", () => {
        const addr = authServer.address();
        if (!addr || typeof addr === "string") {
          reject(new Error("failed"));
          return;
        }
        resolve(addr.port);
      });
    });

    try {
      const stopAll = await captureConsole(() =>
        runStopCommand(["--all", "--port", String(authPort)]),
      );
      expect(stopAll.result).toBe(1);
      expect(stopAll.stderr).toMatch(/401 Unauthorized/);
      expect(stopAll.stderr).toMatch(/COLAB_FORGE_AUTH_TOKEN/);

      const stopOne = await captureConsole(() =>
        runStopCommand(["cf-llm-serve-abc", "--port", String(authPort)]),
      );
      expect(stopOne.result).toBe(1);
      expect(stopOne.stderr).toMatch(/401 Unauthorized/);
    } finally {
      await new Promise<void>((r) => {
        authServer.closeAllConnections?.();
        authServer.close(() => r());
      });
    }
  });
});
