import { mkdtemp, readFile, rm, stat } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { ProviderError } from "../src/providers/base.js";
import {
  ColabCliProvider,
  type ExecCallOptions,
  type ExecResult,
  buildProvisionArgs,
  classifyColabError,
  ensureEd25519Key,
  parseColabStatusOutput,
  parseColabUsageOutput,
  stripRichBoxBorders,
} from "../src/providers/colab-cli.js";
import { MockComputeProvider } from "../src/providers/mock.js";

const tempDirs: string[] = [];

async function makeTempDir(prefix = "colab-forge-test-"): Promise<string> {
  const dir = await mkdtemp(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

afterEach(async () => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    await rm(dir, { recursive: true, force: true });
  }
});

describe("parseColabUsageOutput", () => {
  it("parses real google-colab-cli v0.8.0 idle output", () => {
    const out = [
      "Current balance: 999.84 compute units",
      "Usage rate: 0.00/hr",
      "Active assignments: 0",
    ].join("\n");

    const usage = parseColabUsageOutput(out);
    expect(usage.balanceCu).toBe(999.84);
    expect(usage.burnRateCuHr).toBe(0);
    expect(usage.activeAssignments).toBe(0);
    expect(Date.parse(usage.checkedAt)).not.toBeNaN();
  });

  it("parses active burn rate and formatted variants", () => {
    const out = [
      "Balance: 1,234.50 Compute Units",
      "Usage rate: 10.05 CU/hr",
      "Active assignments: 2",
    ].join("\n");

    const usage = parseColabUsageOutput(out);
    expect(usage.balanceCu).toBe(1234.5);
    expect(usage.burnRateCuHr).toBe(10.05);
    expect(usage.activeAssignments).toBe(2);
  });

  it("throws ProviderError on unparseable output", () => {
    expect(() => parseColabUsageOutput("nothing useful here")).toThrow(ProviderError);
  });
});

describe("parseColabStatusOutput", () => {
  it("parses active sessions and ignores empty/no-session notices", () => {
    expect(parseColabStatusOutput("[colab] No active sessions.\n")).toEqual([]);

    const out = [
      "[train-01] m-s-abc123 | Hardware: L4 | Shape: Standard | Variant: GPU | Status: IDLE",
      "  Last Execution: train.py at 2026-11-26T10:00:00Z",
      "[llm-01] m-s-def456 | Hardware: G4 | Shape: High-RAM | Variant: GPU | Status: BUSY (run)",
      "[cpu-01] m-s-ghi789 | Hardware: CPU | Shape: Standard | Variant: DEFAULT",
    ].join("\n");

    const sessions = parseColabStatusOutput(out);
    expect(sessions).toEqual([
      {
        name: "train-01",
        gpu: "L4",
        status: "IDLE",
        endpoint: "m-s-abc123",
        startedAt: undefined,
      },
      {
        name: "llm-01",
        gpu: "G4",
        status: "BUSY (run)",
        endpoint: "m-s-def456",
        startedAt: undefined,
      },
      {
        name: "cpu-01",
        gpu: "CPU",
        status: "ACTIVE",
        endpoint: "m-s-ghi789",
        startedAt: undefined,
      },
    ]);
  });
});

describe("stripRichBoxBorders & classifyColabError", () => {
  it("strips Rich traceback code frames so `except TooManyAssignmentsError` does not mask a 503", () => {
    const richTraceback = [
      "╭───────────────────── Traceback (most recent call last) ──────────────────────╮",
      "│ /site-packages/colab_cli/commands/session.py:170 in new                      │",
      "│   168 │       res = state.client.assign(...)                                 │",
      "│   170 │   except TooManyAssignmentsError:                                    │",
      "│   171 │       typer.echo('Allocation refused')                               │",
      "╰──────────────────────────────────────────────────────────────────────────────╯",
      "ColabRequestError: 503 Server Error: Service Unavailable for url: https://colab.research.google.com/tun/m/assign",
    ].join("\n");

    const stripped = stripRichBoxBorders(richTraceback);
    expect(stripped).not.toContain("TooManyAssignmentsError");
    expect(stripped).toContain("503 Server Error: Service Unavailable");

    const classified = classifyColabError(richTraceback);
    expect(classified.code).toBe("GPU_UNAVAILABLE");
    expect(classified.httpStatus).toBe(503);
    expect(classified.retryable).toBe(true);
  });

  it("preserves single-column Rich error panel contents while stripping borders", () => {
    const panel = [
      "╭─ Error ──────────────────────────────────────────────────────────────────────╮",
      "│ HTTP 429 Too Many Requests                                                   │",
      "╰──────────────────────────────────────────────────────────────────────────────╯",
    ].join("\n");

    expect(stripRichBoxBorders(panel)).toBe("HTTP 429 Too Many Requests");
    const classified = classifyColabError(panel);
    expect(classified.code).toBe("RATE_LIMITED");
    expect(classified.httpStatus).toBe(429);
    expect(classified.retryable).toBe(false);
  });

  it("hard-stops on HTTP 400, 401, 403, 412, and 429", () => {
    const cases: Array<{ input: string; code: string; status: number }> = [
      {
        input: "HTTP 400 Bad Request: Backend rejected accelerator 'G4'",
        code: "BAD_REQUEST",
        status: 400,
      },
      {
        input: "Authentication failed (HTTP 401): invalid_grant token expired",
        code: "NOT_AUTHENTICATED",
        status: 401,
      },
      {
        input: "HTTP 403 Forbidden: caller lacks permission",
        code: "NOT_AUTHENTICATED",
        status: 403,
      },
      {
        input: "[colab] Allocation refused (precondition failed) HTTP 412",
        code: "QUOTA_EXCEEDED",
        status: 412,
      },
      {
        input: "HTTP 429 Too Many Requests: SSH session limit reached",
        code: "RATE_LIMITED",
        status: 429,
      },
    ];

    for (const tc of cases) {
      const classified = classifyColabError(tc.input);
      expect(classified.code).toBe(tc.code);
      expect(classified.httpStatus).toBe(tc.status);
      expect(classified.retryable).toBe(false);
    }
  });

  it("marks HTTP 502, 503, 504 and capacity messages as retryable GPU_UNAVAILABLE", () => {
    for (const msg of [
      "HTTP 502 Bad Gateway",
      "503 Server Error: Service Unavailable",
      "HTTP 504 Gateway Timeout",
      "Resource Exhausted: no capacity available right now",
    ]) {
      const classified = classifyColabError(msg);
      expect(classified.code).toBe("GPU_UNAVAILABLE");
      expect(classified.retryable).toBe(true);
    }
  });
});

describe("buildProvisionArgs", () => {
  it("never passes --high-mem for G4 or L4, and allows it for T4/A100/H100/CPU", () => {
    const configPath = "/tmp/colab-forge/sessions.json";

    expect(buildProvisionArgs("s1", "G4", { configPath, highMem: true })).toEqual([
      "--config",
      configPath,
      "new",
      "-s",
      "s1",
      "--gpu",
      "G4",
    ]);

    expect(buildProvisionArgs("s2", "L4", { configPath, highMem: true })).toEqual([
      "--config",
      configPath,
      "new",
      "-s",
      "s2",
      "--gpu",
      "L4",
    ]);

    expect(buildProvisionArgs("s3", "A100", { configPath, highMem: true })).toEqual([
      "--config",
      configPath,
      "new",
      "-s",
      "s3",
      "--gpu",
      "A100",
      "--high-mem",
    ]);

    expect(buildProvisionArgs("s4", "T4", { configPath, highMem: true })).toEqual([
      "--config",
      configPath,
      "new",
      "-s",
      "s4",
      "--gpu",
      "T4",
      "--high-mem",
    ]);

    expect(buildProvisionArgs("s5", "CPU", { configPath, highMem: true })).toEqual([
      "--config",
      configPath,
      "new",
      "-s",
      "s5",
      "--high-mem",
    ]);
  });
});

describe("ensureEd25519Key", () => {
  it("generates an Ed25519 key with 0600 permissions and is idempotent", async () => {
    const tmpDir = await makeTempDir();
    const keyPath = path.join(tmpDir, "nested", "id_ed25519");

    const first = await ensureEd25519Key(keyPath);
    expect(first.created).toBe(true);
    expect(first.privateKeyPath).toBe(keyPath);
    expect(first.publicKeyPath).toBe(`${keyPath}.pub`);

    const privStat = await stat(first.privateKeyPath);
    expect(privStat.mode & 0o777).toBe(0o600);

    const pubText = await readFile(first.publicKeyPath, "utf8");
    expect(pubText.startsWith("ssh-ed25519 ")).toBe(true);

    const second = await ensureEd25519Key(keyPath);
    expect(second.created).toBe(false);
    expect(await readFile(second.publicKeyPath, "utf8")).toBe(pubText);
  });
});

describe("ColabCliProvider provisioning, env & SSH execution", () => {
  it("walks GPU preference fallback chain (G4 [503] -> A100 [503] -> L4 [OK]), sets COLAB_CLI_ASSIGN_RETRIES=0, and omits --high-mem on G4/L4", async () => {
    const tmpDir = await makeTempDir();
    const calls: Array<{
      command: string;
      args: string[];
      env?: Record<string, string | undefined>;
    }> = [];

    const execFn = async (
      command: string,
      args: string[],
      options?: ExecCallOptions,
    ): Promise<ExecResult> => {
      calls.push({ command, args, env: options?.env });
      const gpuIdx = args.indexOf("--gpu");
      const gpu = gpuIdx !== -1 ? args[gpuIdx + 1] : "CPU";

      if (gpu === "G4" || gpu === "A100") {
        return {
          exitCode: 1,
          stdout: "",
          stderr: `ColabRequestError: 503 Server Error: Service Unavailable for ${gpu}`,
        };
      }
      return {
        exitCode: 0,
        stdout: "[colab] Creating session 'job-1'...\n[colab] Session READY.\n",
        stderr: "",
      };
    };

    const provider = new ColabCliProvider({
      configDir: tmpDir,
      defaultHighMem: true,
      enableCaffeinate: false,
      execFn,
    });

    const attempts: string[] = [];
    const result = await provider.provision("job-1", ["G4", "A100", "L4"], {
      onAttempt: ({ gpu }) => attempts.push(gpu),
    });

    expect(attempts).toEqual(["G4", "A100", "L4"]);
    expect(result.gpu).toBe("L4");
    expect(result.sessionName).toBe("job-1");
    expect(result.vramGb).toBe(23);

    expect(calls).toHaveLength(3);
    for (const call of calls) {
      expect(call.env?.COLAB_CLI_ASSIGN_RETRIES).toBe("0");
      expect(call.args).toContain("--config");
      expect(call.args).toContain(path.join(tmpDir, "sessions.json"));
    }

    // G4 and L4 MUST NOT include --high-mem; A100 SHOULD include --high-mem
    expect(calls[0]!.args).not.toContain("--high-mem");
    expect(calls[1]!.args).toContain("--high-mem");
    expect(calls[2]!.args).not.toContain("--high-mem");
  });

  it("hard-stops immediately on 412 quota error without trying fallback GPUs", async () => {
    const tmpDir = await makeTempDir();
    let callCount = 0;

    const provider = new ColabCliProvider({
      configDir: tmpDir,
      enableCaffeinate: false,
      execFn: async () => {
        callCount += 1;
        return {
          exitCode: 1,
          stdout: "",
          stderr: "[colab] Allocation refused (precondition failed) HTTP 412",
        };
      },
    });

    await expect(provider.provision("job-2", ["G4", "A100", "L4"])).rejects.toMatchObject({
      name: "ProviderError",
      code: "QUOTA_EXCEEDED",
      httpStatus: 412,
      retryable: false,
    });
    expect(callCount).toBe(1);
  });

  it("runs remote scripts over SSH with ProxyCommand and CUDA PATH preamble", async () => {
    const tmpDir = await makeTempDir();
    let captured: { command: string; args: string[]; input?: string } | null = null;

    const provider = new ColabCliProvider({
      configDir: tmpDir,
      colabBin: "/usr/local/bin/colab",
      sshBin: "/usr/bin/ssh",
      enableCaffeinate: false,
      execFn: async (command, args, opts) => {
        captured = { command, args, input: opts?.input };
        return { exitCode: 0, stdout: "ok\n", stderr: "" };
      },
    });

    const res = await provider.runRemoteScript("sess-1", "nvidia-smi\n", {
      env: { HF_HUB_ENABLE_HF_TRANSFER: "1" },
    });

    expect(res.exitCode).toBe(0);
    expect(captured).not.toBeNull();
    expect(captured!.command).toBe("/usr/bin/ssh");
    expect(captured!.args).toContain("root@colab");
    expect(captured!.args).toContain("bash -s");
    expect(
      captured!.args.some(
        (a) =>
          a.startsWith("ProxyCommand=") && a.includes("--proxy-mode") && a.includes("-s sess-1"),
      ),
    ).toBe(true);
    expect(
      captured!.input?.startsWith(
        'export PATH="/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin:$PATH"\n',
      ),
    ).toBe(true);
    expect(captured!.input).toContain("export HF_HUB_ENABLE_HF_TRANSFER=1");
    expect(captured!.input).toContain("nvidia-smi");
  });
});

describe("MockComputeProvider", () => {
  it("handles GPU fallback, tunnel HTTP endpoints, training logs, and artifact download", async () => {
    const provider = new MockComputeProvider({
      initialBalanceCu: 500,
      busyGpus: ["G4", "A100"],
      simulateTrainingSteps: 3,
      stepDelayMs: 1,
    });

    const auth = await provider.checkAuth();
    expect(auth.authenticated).toBe(true);

    const provisioned = await provider.provision("mock-sess", ["G4", "A100", "L4"]);
    expect(provisioned.gpu).toBe("L4");
    expect(provider.provisionCalls).toHaveLength(1);

    const usage = await provider.getUsage();
    expect(usage.balanceCu).toBe(500);
    expect(usage.activeAssignments).toBe(1);
    expect(usage.burnRateCuHr).toBe(2.33);

    // Open local HTTP mock tunnel and test every OpenAI & health endpoint
    const tunnel = await provider.openTunnel("mock-sess", 8090);
    expect(tunnel.isOpen()).toBe(true);

    const healthRes = await fetch(`${tunnel.url}/health`);
    expect(healthRes.status).toBe(200);
    expect(await healthRes.json()).toEqual({
      status: "ok",
      sessionName: "mock-sess",
      gpu: "L4",
    });

    const modelsRes = await fetch(`${tunnel.url}/v1/models`);
    expect(modelsRes.status).toBe(200);
    const modelsJson = (await modelsRes.json()) as { data: Array<{ id: string }> };
    expect(modelsJson.data[0]?.id).toBe("mock-llm");

    const imgRes = await fetch(`${tunnel.url}/v1/images/generations`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt: "a robot painting" }),
    });
    expect(imgRes.status).toBe(200);
    const imgJson = (await imgRes.json()) as { data: Array<{ b64_json: string }> };
    const pngBytes = Buffer.from(imgJson.data[0]!.b64_json, "base64");
    // Verify PNG signature bytes
    expect(pngBytes.subarray(0, 4).toString("hex")).toBe("89504e47");

    const audioRes = await fetch(`${tunnel.url}/v1/audio/speech`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ input: "hello world" }),
    });
    expect(audioRes.status).toBe(200);
    expect(audioRes.headers.get("content-type")).toContain("audio/wav");
    const wavBytes = Buffer.from(await audioRes.arrayBuffer());
    expect(wavBytes.length).toBeGreaterThanOrEqual(44);
    expect(wavBytes.subarray(0, 4).toString("ascii")).toBe("RIFF");
    expect(wavBytes.subarray(8, 12).toString("ascii")).toBe("WAVE");

    // Non-streaming chat completion
    const chatRes = await fetch(`${tunnel.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "mock-llm",
        messages: [{ role: "user", content: "hi" }],
      }),
    });
    expect(chatRes.status).toBe(200);
    const chatJson = (await chatRes.json()) as {
      choices: Array<{ message: { content: string } }>;
    };
    expect(chatJson.choices[0]?.message.content).toContain("mock GPU");

    // Streaming SSE chat completion
    const streamRes = await fetch(`${tunnel.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "mock-llm",
        stream: true,
        messages: [{ role: "user", content: "stream please" }],
      }),
    });
    expect(streamRes.status).toBe(200);
    expect(streamRes.headers.get("content-type")).toContain("text/event-stream");
    const sseText = await streamRes.text();
    expect(sseText).toContain("data: ");
    expect(sseText).toContain("data: [DONE]");

    // Training script emits structured JSON lines
    const streamedLines: string[] = [];
    const runRes = await provider.runRemoteScript("mock-sess", "python3 train.py", {
      onStdout: (line) => streamedLines.push(line),
    });
    expect(runRes.exitCode).toBe(0);
    expect(streamedLines).toHaveLength(3);
    const parsedStep = JSON.parse(streamedLines[2]!) as {
      event: string;
      step: number;
      max_steps: number;
      loss: number;
      gpu_mem_gb: number;
    };
    expect(parsedStep.event).toBe("step");
    expect(parsedStep.step).toBe(3);
    expect(parsedStep.max_steps).toBe(3);
    expect(parsedStep.gpu_mem_gb).toBe(4.2);

    // Artifact download creates model.pt and metrics.json
    const downloadDir = path.join(await makeTempDir(), "artifacts");
    await provider.downloadPath("mock-sess", "/content/output", downloadDir);
    const metricsRaw = await readFile(path.join(downloadDir, "metrics.json"), "utf8");
    expect(JSON.parse(metricsRaw)).toEqual({ final_loss: 0.42, steps: 3 });
    const modelBytes = await readFile(path.join(downloadDir, "model.pt"));
    expect(modelBytes.length).toBeGreaterThan(0);

    // Stopping closes tunnel cleanly and records stop call
    await provider.stop("mock-sess");
    expect(tunnel.isOpen()).toBe(false);
    expect(provider.stopCalls).toContain("mock-sess");
  });

  it("supports failNextRun and aborting training runs via AbortSignal", async () => {
    const provider = new MockComputeProvider({
      simulateTrainingSteps: 10,
      stepDelayMs: 50,
    });
    await provider.provision("abort-sess", ["T4"]);

    provider.failNextRun(new Error("boom"));
    await expect(provider.runRemoteScript("abort-sess", "python3 train.py")).rejects.toThrow(
      "boom",
    );

    // Cleared after throwing once; now test AbortSignal
    const ac = new AbortController();
    setTimeout(() => ac.abort(), 30);
    await expect(
      provider.runRemoteScript("abort-sess", "python3 train.py", { signal: ac.signal }),
    ).rejects.toMatchObject({
      name: "ProviderError",
      code: "CANCELLED",
    });

    await provider.stop("abort-sess");
  });
});
