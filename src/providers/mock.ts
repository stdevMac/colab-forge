import { mkdir, writeFile } from "node:fs/promises";
import http from "node:http";
import path from "node:path";
import { type AccountUsage, type AuthStatus, GPU_SPECS, type GpuTier } from "../core/types.js";
import {
  type ComputeProvider,
  ProviderError,
  type ProviderSessionInfo,
  type ProvisionOptions,
  type ProvisionResult,
  type RunScriptOptions,
  type RunScriptResult,
  type TunnelHandle,
  type TunnelOptions,
} from "./base.js";

// Valid 1x1 PNG (RGBA) encoded as base64
const MOCK_PNG_BASE64 =
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

function createMockWavBuffer(): Buffer {
  const sampleRate = 16_000;
  const numChannels = 1;
  const bitsPerSample = 16;
  const byteRate = (sampleRate * numChannels * bitsPerSample) / 8;
  const blockAlign = (numChannels * bitsPerSample) / 8;
  const dataSize = 160; // 5 ms of silence
  const buf = Buffer.alloc(44 + dataSize);

  buf.write("RIFF", 0, "ascii");
  buf.writeUInt32LE(36 + dataSize, 4);
  buf.write("WAVE", 8, "ascii");
  buf.write("fmt ", 12, "ascii");
  buf.writeUInt32LE(16, 16); // PCM header length
  buf.writeUInt16LE(1, 20); // PCM format
  buf.writeUInt16LE(numChannels, 22);
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(byteRate, 28);
  buf.writeUInt16LE(blockAlign, 32);
  buf.writeUInt16LE(bitsPerSample, 34);
  buf.write("data", 36, "ascii");
  buf.writeUInt32LE(dataSize, 40);

  return buf;
}

function createMockMp4Buffer(): Buffer {
  const buf = Buffer.alloc(24);
  buf.writeUInt32BE(24, 0);
  buf.write("ftyp", 4, "ascii");
  buf.write("isom", 8, "ascii");
  buf.writeUInt32BE(0x200, 12);
  buf.write("isom", 16, "ascii");
  buf.write("mp41", 20, "ascii");
  return buf;
}

function createMockNormalizedEmbedding(text: string, dim = 8): number[] {
  const raw: number[] = [];
  for (let i = 0; i < dim; i++) {
    let acc = (i + 1) * 31;
    for (let j = 0; j < text.length; j++) {
      acc = (acc * 33 + text.charCodeAt(j) + i) % 10007;
    }
    raw.push(((acc % 2001) - 1000) / 1000);
  }
  const norm = Math.sqrt(raw.reduce((sum, v) => sum + v * v, 0)) || 1;
  return raw.map((v) => v / norm);
}

async function readJsonBody(req: http.IncomingMessage): Promise<Record<string, unknown>> {
  const chunks: Buffer[] = [];
  for await (const chunk of req) {
    chunks.push(typeof chunk === "string" ? Buffer.from(chunk) : chunk);
  }
  const raw = Buffer.concat(chunks).toString("utf8").trim();
  if (!raw) return {};
  try {
    const parsed: unknown = JSON.parse(raw);
    return typeof parsed === "object" && parsed !== null ? (parsed as Record<string, unknown>) : {};
  } catch {
    return {};
  }
}

async function delayWithSignal(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) {
    throw new ProviderError("Script execution cancelled", {
      code: "CANCELLED",
      retryable: false,
    });
  }
  if (ms <= 0) return;

  await new Promise<void>((resolve, reject) => {
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(
        new ProviderError("Script execution cancelled", {
          code: "CANCELLED",
          retryable: false,
        }),
      );
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

export interface MockComputeProviderOptions {
  initialBalanceCu?: number;
  burnRateCuHr?: number;
  busyGpus?: GpuTier[];
  failAuth?: boolean;
  simulateTrainingSteps?: number;
  stepDelayMs?: number;
  runError?: Error;
}

interface MockSessionState {
  name: string;
  gpu: GpuTier;
  startedAt: string;
}

export class MockComputeProvider implements ComputeProvider {
  readonly name = "mock";

  readonly stopCalls: string[] = [];
  readonly provisionCalls: Array<{ sessionName: string; gpuPreferences: GpuTier[] }> = [];
  readonly uploadedPaths: Array<{ sessionName: string; localPath: string; remotePath: string }> =
    [];
  readonly watchdogTouchCalls: Array<{ sessionName: string; body: Record<string, unknown> }> = [];
  readonly deadlineWrites: Array<{ sessionName: string; script: string }> = [];

  private balanceCu: number;
  private readonly fixedBurnRateCuHr?: number;
  private busyGpus: Set<GpuTier>;
  private readonly failAuth: boolean;
  private readonly simulateTrainingSteps: number;
  private readonly stepDelayMs: number;
  private nextRunError: Error | null;

  private readonly sessions = new Map<string, MockSessionState>();
  private readonly tunnels = new Map<string, Set<TunnelHandle>>();
  private readonly activeLoras = new Map<string, string>();
  private readonly loraJobSessions = new Set<string>();
  private readonly customWorkerLogs = new Map<string, string[]>();

  constructor(options: MockComputeProviderOptions = {}) {
    this.balanceCu = options.initialBalanceCu ?? 1000;
    this.fixedBurnRateCuHr = options.burnRateCuHr;
    this.busyGpus = new Set(options.busyGpus ?? []);
    this.failAuth = options.failAuth ?? false;
    this.simulateTrainingSteps = options.simulateTrainingSteps ?? 3;
    this.stepDelayMs = options.stepDelayMs ?? 5;
    this.nextRunError = options.runError ?? null;
  }

  setBalance(cu: number): void {
    this.balanceCu = cu;
  }

  setBusyGpus(gpus: GpuTier[]): void {
    this.busyGpus = new Set(gpus);
  }

  failNextRun(err: Error | null): void {
    this.nextRunError = err;
  }

  setMockWorkerLogs(sessionName: string, lines: string[]): void {
    this.customWorkerLogs.set(sessionName, [...lines]);
  }

  adoptSession(sessionName: string, gpu: GpuTier): void {
    if (!this.sessions.has(sessionName)) {
      this.sessions.set(sessionName, {
        name: sessionName,
        gpu,
        startedAt: new Date().toISOString(),
      });
    }
  }

  async checkAuth(): Promise<AuthStatus> {
    if (this.failAuth) {
      return {
        colabInstalled: true,
        colabVersion: "0.8.0-mock",
        authenticated: false,
        email: null,
        sshKeyReady: true,
        sshKeyPath: "/tmp/mock_id_ed25519",
        issues: ["Mock provider configured with failAuth=true"],
      };
    }

    return {
      colabInstalled: true,
      colabVersion: "0.8.0-mock",
      authenticated: true,
      email: "mock@colab-forge.local",
      sshKeyReady: true,
      sshKeyPath: "/tmp/mock_id_ed25519",
      issues: [],
    };
  }

  async getUsage(): Promise<AccountUsage> {
    if (this.failAuth) {
      throw new ProviderError("Mock authentication failed (HTTP 401)", {
        code: "NOT_AUTHENTICATED",
        httpStatus: 401,
        retryable: false,
      });
    }

    let burnRateCuHr: number;
    if (this.fixedBurnRateCuHr !== undefined) {
      burnRateCuHr = this.fixedBurnRateCuHr;
    } else {
      burnRateCuHr = 0;
      for (const session of this.sessions.values()) {
        burnRateCuHr += GPU_SPECS[session.gpu].estCuPerHr;
      }
      burnRateCuHr = Number(burnRateCuHr.toFixed(2));
    }

    return {
      balanceCu: this.balanceCu,
      burnRateCuHr,
      activeAssignments: this.sessions.size,
      checkedAt: new Date().toISOString(),
    };
  }

  async listSessions(): Promise<ProviderSessionInfo[]> {
    return [...this.sessions.values()].map((s) => ({
      name: s.name,
      gpu: s.gpu,
      status: "IDLE",
      endpoint: `mock-${s.name}`,
      startedAt: s.startedAt,
    }));
  }

  async getSessionUrl(sessionName: string): Promise<string | null> {
    if (!this.sessions.has(sessionName)) {
      return null;
    }
    return `https://colab.research.google.com/notebooks/empty.ipynb#mock=${encodeURIComponent(sessionName)}`;
  }

  async provision(
    sessionName: string,
    gpuPreferences: GpuTier[],
    opts: ProvisionOptions = {},
  ): Promise<ProvisionResult> {
    const preferences: GpuTier[] = gpuPreferences.length > 0 ? [...gpuPreferences] : ["T4"];
    this.provisionCalls.push({ sessionName, gpuPreferences: preferences });

    if (this.failAuth) {
      throw new ProviderError("Mock authentication failed (HTTP 401)", {
        code: "NOT_AUTHENTICATED",
        httpStatus: 401,
        retryable: false,
      });
    }

    for (let i = 0; i < preferences.length; i++) {
      const gpu = preferences[i]!;
      if (opts.signal?.aborted) {
        throw new ProviderError("Provisioning cancelled", {
          code: "CANCELLED",
          retryable: false,
        });
      }

      opts.onAttempt?.({ gpu, attempt: i + 1 });

      if (this.busyGpus.has(gpu)) {
        continue;
      }

      const spec = GPU_SPECS[gpu];
      const provisionedAt = new Date().toISOString();
      this.sessions.set(sessionName, {
        name: sessionName,
        gpu,
        startedAt: provisionedAt,
      });

      return {
        sessionName,
        gpu,
        vramGb: spec.vramGb,
        ramGb: spec.ramGb,
        estCuPerHr: spec.estCuPerHr,
        provisionedAt,
      };
    }

    throw new ProviderError(
      `All requested GPUs are currently busy (503 Service Unavailable): ${preferences.join(", ")}`,
      {
        code: "GPU_UNAVAILABLE",
        httpStatus: 503,
        retryable: true,
      },
    );
  }

  async stop(sessionName: string): Promise<void> {
    this.stopCalls.push(sessionName);

    const sessionTunnels = this.tunnels.get(sessionName);
    if (sessionTunnels) {
      const toClose = [...sessionTunnels];
      this.tunnels.delete(sessionName);
      await Promise.allSettled(toClose.map((t) => t.close()));
    }

    this.sessions.delete(sessionName);
    this.activeLoras.delete(sessionName);
    this.loraJobSessions.delete(sessionName);
  }

  async runRemoteScript(
    sessionName: string,
    script: string,
    opts: RunScriptOptions = {},
  ): Promise<RunScriptResult> {
    if (this.nextRunError) {
      const err = this.nextRunError;
      this.nextRunError = null;
      throw err;
    }

    if (opts.signal?.aborted) {
      throw new ProviderError("Script execution cancelled", {
        code: "CANCELLED",
        retryable: false,
      });
    }

    const startMs = Date.now();
    const isBackgroundService = opts.background === true || /\bnohup\b/.test(script);

    if (isBackgroundService) {
      const loraMatch = script.match(/--lora-modules\s+'?([a-zA-Z0-9._-]+)=/);
      if (loraMatch?.[1]) {
        this.activeLoras.set(sessionName, loraMatch[1]);
      } else if (script.includes("vllm.entrypoints.openai.api_server")) {
        this.activeLoras.delete(sessionName);
      }
      const line = `[mock:${sessionName}] background service started`;
      opts.onStdout?.(line);
      return {
        exitCode: 0,
        stdout: `${line}\n`,
        stderr: "",
        durationMs: Date.now() - startMs,
      };
    }

    if (script.includes("/tmp/colab_forge_watchdog_deadline")) {
      this.deadlineWrites.push({ sessionName, script });
      return {
        exitCode: 0,
        stdout: "",
        stderr: "",
        durationMs: Date.now() - startMs,
      };
    }

    if (script.includes("/tmp/colab_forge_worker.log")) {
      const tailMatch = script.match(/tail\s+-n\s+(\d+)/);
      const count = tailMatch?.[1] ? Number.parseInt(tailMatch[1], 10) : 120;
      const custom = this.customWorkerLogs.get(sessionName);
      const gpu = this.sessions.get(sessionName)?.gpu ?? "L4";
      const defaultLogs = [
        `[mock:${sessionName}] Starting Colab Forge worker on ${gpu}`,
        `[mock:${sessionName}] Model weights loaded and ready`,
        `[mock:${sessionName}] Uvicorn running on http://127.0.0.1:8090`,
        `[mock:${sessionName}] GET /health 200 OK`,
      ];
      const source = custom ?? defaultLogs;
      const sliced = count > 0 ? source.slice(-count) : source;
      return {
        exitCode: 0,
        stdout: sliced.length > 0 ? `${sliced.join("\n")}\n` : "",
        stderr: "",
        durationMs: Date.now() - startMs,
      };
    }

    if (script.includes("colab_forge_sft_lora.py") || script.includes("SFTTrainer")) {
      this.loraJobSessions.add(sessionName);
    }

    const lines: string[] = [];
    const totalSteps = Math.max(0, this.simulateTrainingSteps);
    for (let step = 1; step <= totalSteps; step++) {
      await delayWithSignal(this.stepDelayMs, opts.signal);
      const loss = Number((2.0 / (step + 0.5)).toFixed(4));
      const payload = JSON.stringify({
        event: "step",
        step,
        max_steps: totalSteps,
        loss,
        gpu_mem_gb: 4.2,
      });
      lines.push(payload);
      opts.onStdout?.(payload);
    }

    return {
      exitCode: 0,
      stdout: lines.length > 0 ? `${lines.join("\n")}\n` : "",
      stderr: "",
      durationMs: Date.now() - startMs,
    };
  }

  async uploadPath(sessionName: string, localPath: string, remotePath: string): Promise<void> {
    this.uploadedPaths.push({ sessionName, localPath, remotePath });
    if (remotePath.includes("/lora/")) {
      const loraName = path.posix.basename(remotePath.replace(/\/+$/, ""));
      if (loraName) {
        this.activeLoras.set(sessionName, loraName);
      }
    }
  }

  async downloadPath(sessionName: string, _remotePath: string, localPath: string): Promise<void> {
    await mkdir(localPath, { recursive: true });
    const writes: Promise<void>[] = [
      writeFile(path.join(localPath, "model.pt"), Buffer.from("MOCK_PYTORCH_CHECKPOINT_V1\n")),
      writeFile(
        path.join(localPath, "metrics.json"),
        JSON.stringify({ final_loss: 0.42, steps: this.simulateTrainingSteps }, null, 2),
        "utf8",
      ),
    ];

    if (this.loraJobSessions.has(sessionName)) {
      const adapterDir = path.join(localPath, "adapter");
      await mkdir(adapterDir, { recursive: true });
      writes.push(
        writeFile(
          path.join(adapterDir, "adapter_config.json"),
          JSON.stringify(
            {
              peft_type: "LORA",
              r: 16,
              lora_alpha: 32,
              base_model_name_or_path: "Qwen/Qwen2.5-3B-Instruct",
            },
            null,
            2,
          ),
          "utf8",
        ),
        writeFile(
          path.join(adapterDir, "adapter_model.safetensors"),
          Buffer.from("MOCK_LORA_ADAPTER_WEIGHTS_V1\n"),
        ),
      );
    }

    await Promise.all(writes);
  }

  async openTunnel(
    sessionName: string,
    remotePort: number,
    localPort?: number,
    _opts?: TunnelOptions,
  ): Promise<TunnelHandle> {
    const session = this.sessions.get(sessionName);
    const gpu: GpuTier = session?.gpu ?? "T4";
    const wavBuffer = createMockWavBuffer();
    const mp4Buffer = createMockMp4Buffer();

    const server = http.createServer(async (req, res) => {
      const method = (req.method ?? "GET").toUpperCase();
      const urlPath = (req.url ?? "/").split("?")[0] ?? "/";

      if (method === "GET" && urlPath === "/health") {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ status: "ok", sessionName, gpu }));
        return;
      }

      if (method === "POST" && urlPath === "/_watchdog/touch") {
        const body = await readJsonBody(req);
        this.watchdogTouchCalls.push({ sessionName, body });
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ ok: true }));
        return;
      }

      if (method === "GET" && urlPath === "/v1/models") {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(
          JSON.stringify({
            object: "list",
            data: [{ id: "mock-llm", object: "model", owned_by: "colab-forge" }],
          }),
        );
        return;
      }

      if (method === "POST" && urlPath === "/v1/images/generations") {
        await readJsonBody(req);
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(
          JSON.stringify({
            created: Math.floor(Date.now() / 1000),
            data: [{ b64_json: MOCK_PNG_BASE64 }],
          }),
        );
        return;
      }

      if (method === "POST" && urlPath === "/v1/audio/speech") {
        await readJsonBody(req);
        res.writeHead(200, {
          "Content-Type": "audio/wav",
          "Content-Length": String(wavBuffer.length),
        });
        res.end(wavBuffer);
        return;
      }

      if (method === "POST" && urlPath === "/v1/audio/transcriptions") {
        const contentType = String(req.headers["content-type"] ?? "").toLowerCase();
        let language = "en";
        let responseFormat = "json";

        if (contentType.includes("multipart/form-data")) {
          const chunks: Buffer[] = [];
          for await (const chunk of req) {
            chunks.push(typeof chunk === "string" ? Buffer.from(chunk) : chunk);
          }
          const rawStr = Buffer.concat(chunks).toString("latin1");
          const langMatch = rawStr.match(/name="language"\r?\n\r?\n([^\r\n]+)/i);
          if (langMatch?.[1]?.trim()) {
            language = langMatch[1].trim();
          }
          const fmtMatch = rawStr.match(/name="response_format"\r?\n\r?\n([^\r\n]+)/i);
          if (fmtMatch?.[1]?.trim()) {
            responseFormat = fmtMatch[1].trim().toLowerCase();
          }
        } else {
          const body = await readJsonBody(req);
          if (typeof body.language === "string" && body.language.trim()) {
            language = body.language.trim();
          }
          if (typeof body.response_format === "string" && body.response_format.trim()) {
            responseFormat = body.response_format.trim().toLowerCase();
          }
        }

        const text = "Mock transcription from Colab Forge GPU.";
        if (responseFormat === "text") {
          res.writeHead(200, { "Content-Type": "text/plain; charset=utf-8" });
          res.end(text);
          return;
        }
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(
          JSON.stringify({
            text,
            language,
            duration: 1.5,
          }),
        );
        return;
      }

      if (method === "POST" && urlPath === "/generate") {
        await readJsonBody(req);
        if (sessionName.toLowerCase().includes("video") || remotePort === 8095) {
          res.writeHead(200, {
            "Content-Type": "video/mp4",
            "Content-Length": String(mp4Buffer.length),
            "X-Frames": "25",
            "X-Fps": "16",
            "X-Width": "512",
            "X-Height": "320",
          });
          res.end(mp4Buffer);
          return;
        }
        res.writeHead(200, {
          "Content-Type": "audio/wav",
          "Content-Length": String(wavBuffer.length),
          "X-Sample-Rate": "32000",
          "X-Duration-Sec": "8.00",
        });
        res.end(wavBuffer);
        return;
      }

      if (method === "POST" && urlPath === "/analyze") {
        await readJsonBody(req);
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(
          JSON.stringify({
            text: "Mock vision analysis: studio desk scene.",
            model: "Qwen/Qwen2.5-VL-3B-Instruct",
            width: 512,
            height: 512,
            elapsed_sec: 0.12,
          }),
        );
        return;
      }

      if (method === "POST" && urlPath === "/v1/embeddings") {
        const body = await readJsonBody(req);
        const inputs =
          typeof body.input === "string"
            ? [body.input]
            : Array.isArray(body.input)
              ? body.input.map((item) => String(item))
              : [""];
        const model =
          typeof body.model === "string" && body.model ? body.model : "BAAI/bge-small-en-v1.5";
        const totalTokens = inputs.reduce(
          (acc, text) => acc + Math.max(1, text.trim().split(/\s+/).filter(Boolean).length),
          0,
        );
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(
          JSON.stringify({
            object: "list",
            data: inputs.map((text, index) => ({
              object: "embedding",
              index,
              embedding: createMockNormalizedEmbedding(text, 8),
            })),
            model,
            usage: {
              prompt_tokens: totalTokens,
              total_tokens: totalTokens,
            },
          }),
        );
        return;
      }

      if (method === "POST" && urlPath === "/v1/chat/completions") {
        const body = await readJsonBody(req);
        const model = typeof body.model === "string" && body.model ? body.model : "mock-llm";
        const created = Math.floor(Date.now() / 1000);
        const id = `chatcmpl-mock-${created}`;
        const activeLora = this.activeLoras.get(sessionName);
        const replyTail = activeLora ? `from mock GPU (LoRA: ${activeLora})!` : "from mock GPU!";

        if (body.stream === true) {
          res.writeHead(200, {
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            Connection: "keep-alive",
          });
          const chunk1 = {
            id,
            object: "chat.completion.chunk",
            created,
            model,
            choices: [
              { index: 0, delta: { role: "assistant", content: "Hello " }, finish_reason: null },
            ],
          };
          const chunk2 = {
            id,
            object: "chat.completion.chunk",
            created,
            model,
            choices: [{ index: 0, delta: { content: replyTail }, finish_reason: "stop" }],
          };
          res.write(`data: ${JSON.stringify(chunk1)}\n\n`);
          res.write(`data: ${JSON.stringify(chunk2)}\n\n`);
          res.write("data: [DONE]\n\n");
          res.end();
          return;
        }

        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(
          JSON.stringify({
            id,
            object: "chat.completion",
            created,
            model,
            choices: [
              {
                index: 0,
                message: {
                  role: "assistant",
                  content: `Hello ${replyTail}`,
                },
                finish_reason: "stop",
              },
            ],
            usage: {
              prompt_tokens: 10,
              completion_tokens: 5,
              total_tokens: 15,
            },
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
          reject(new Error("Failed to bind mock tunnel server"));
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
        this.tunnels.get(sessionName)?.delete(handle);
        await new Promise<void>((resolve) => {
          server.closeAllConnections?.();
          server.close(() => resolve());
        });
      },
    };

    let set = this.tunnels.get(sessionName);
    if (!set) {
      set = new Set();
      this.tunnels.set(sessionName, set);
    }
    set.add(handle);

    return handle;
  }

  async dispose(): Promise<void> {
    const allTunnels: TunnelHandle[] = [];
    for (const set of this.tunnels.values()) {
      for (const handle of set) {
        allTunnels.push(handle);
      }
    }
    this.tunnels.clear();
    await Promise.allSettled(allTunnels.map((t) => t.close()));
  }
}
