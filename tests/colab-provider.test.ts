import {
  chmod,
  link,
  mkdir,
  mkdtemp,
  readFile,
  rm,
  stat,
  symlink,
  writeFile,
} from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { PassThrough } from "node:stream";
import { afterEach, describe, expect, it } from "vitest";
import { ProviderError } from "../src/providers/base.js";
import {
  ColabCliProvider,
  DEFAULT_SSH_CONTROL_DIR,
  type ExecCallOptions,
  type ExecResult,
  attachLineReader,
  buildControlSocketPath,
  buildProvisionArgs,
  classifyColabError,
  copyVerifiedTree,
  ensureEd25519Key,
  isProxyBlockedSshError,
  isTransientSshTransportError,
  parseColabStatusOutput,
  parseColabUsageOutput,
  runPipedProcesses,
  sanitizeExtractedTree,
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
  it("never passes --high-mem for G4, L4, or H100, and allows it for T4/A100/CPU", () => {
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

    expect(buildProvisionArgs("s6", "H100", { configPath, highMem: true })).toEqual([
      "--config",
      configPath,
      "new",
      "-s",
      "s6",
      "--gpu",
      "H100",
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

  it("rejects invalid GPU tiers in buildProvisionArgs and newlines in colabBin/configDir", () => {
    expect(() =>
      buildProvisionArgs("s1", "EVIL_GPU --flag" as never, { configPath: "/tmp/sessions.json" }),
    ).toThrow(ProviderError);

    expect(
      () =>
        new ColabCliProvider({
          colabBin: "/usr/bin/colab\nProxyCommand=evil",
        }),
    ).toThrow(ProviderError);

    expect(
      () =>
        new ColabCliProvider({
          configDir: "/tmp/bad\nconfig",
        }),
    ).toThrow(ProviderError);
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

  it("uses native origin-free colab-ssh-proxy by default and allows opting into colab ssh --proxy-mode", async () => {
    const tmpDir = await makeTempDir();
    const capturedProxies: string[] = [];

    for (const mode of ["native", "colab"] as const) {
      const provider = new ColabCliProvider({
        configDir: tmpDir,
        colabBin: "/usr/local/bin/colab",
        sshBin: "/usr/bin/ssh",
        sshProxyMode: mode,
        enableCaffeinate: false,
        execFn: async (_cmd, args) => {
          const proxyArg = args.find((a) => a.startsWith("ProxyCommand=")) ?? "";
          capturedProxies.push(proxyArg);
          return { exitCode: 0, stdout: "ok\n", stderr: "" };
        },
      });
      await provider.runRemoteScript("sess-proxy", "echo hi\n");
    }

    expect(capturedProxies[0]).toContain("colab-ssh-proxy.js");
    expect(capturedProxies[0]).toContain("--colab-bin /usr/local/bin/colab");
    expect(capturedProxies[1]).toContain("/usr/local/bin/colab");
    expect(capturedProxies[1]).toContain("ssh --proxy-mode");
    expect(capturedProxies[1]).not.toContain("colab-ssh-proxy.js");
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

  it("handles POST /v1/audio/transcriptions in JSON, text, and multipart modes", async () => {
    const provider = new MockComputeProvider({ initialBalanceCu: 500 });
    await provider.provision("stt-sess", ["T4"]);
    const tunnel = await provider.openTunnel("stt-sess", 8090);

    try {
      const jsonRes = await fetch(`${tunnel.url}/v1/audio/transcriptions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ audio_base64: "AAAA", language: "es" }),
      });
      expect(jsonRes.status).toBe(200);
      expect(await jsonRes.json()).toEqual({
        text: "Mock transcription from Colab Forge GPU.",
        language: "es",
        duration: 1.5,
      });

      const textRes = await fetch(`${tunnel.url}/v1/audio/transcriptions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ audio_base64: "AAAA", response_format: "text" }),
      });
      expect(textRes.status).toBe(200);
      expect(textRes.headers.get("content-type")).toContain("text/plain");
      expect(await textRes.text()).toBe("Mock transcription from Colab Forge GPU.");

      const form = new FormData();
      form.append("file", new Blob([Buffer.from("RIFF")], { type: "audio/wav" }), "clip.wav");
      form.append("language", "fr");
      const mpRes = await fetch(`${tunnel.url}/v1/audio/transcriptions`, {
        method: "POST",
        body: form,
      });
      expect(mpRes.status).toBe(200);
      const mpBody = (await mpRes.json()) as { text: string; language: string };
      expect(mpBody.text).toContain("Mock transcription");
      expect(mpBody.language).toBe("fr");
    } finally {
      await provider.stop("stt-sess");
    }
  });
});

describe("ColabCliProvider stream, archive & transfer hardening", () => {
  it("attachLineReader splits on \\r tqdm updates and enforces 64 KiB line cap", () => {
    const stream = new PassThrough();
    const lines: string[] = [];
    attachLineReader(stream, (line) => lines.push(line), 64);

    stream.write("step 1\rstep 2\r\nstep 3\n");
    stream.write(`${"A".repeat(120)}\nafter\n`);
    stream.end();

    expect(lines[0]).toBe("step 1");
    expect(lines[1]).toBe("step 2");
    expect(lines[2]).toBe("step 3");
    expect(lines[3]).toBe("A".repeat(64));
    expect(lines[4]).toBe("after");
  });

  it("sanitizeExtractedTree rejects hardlinks and copyVerifiedTree refuses symlink destinations", async () => {
    const staging = await makeTempDir("colab-forge-stage-");
    const fileA = path.join(staging, "a.txt");
    const fileB = path.join(staging, "b.txt");
    await writeFile(fileA, "hello", "utf8");
    await link(fileA, fileB);

    await expect(sanitizeExtractedTree(staging)).rejects.toThrow(/hardlink/i);

    const src = await makeTempDir("colab-forge-src-");
    const dst = await makeTempDir("colab-forge-dst-");
    const outside = path.join(await makeTempDir("colab-forge-out-"), "secret.txt");
    await writeFile(outside, "untouched", "utf8");
    await writeFile(path.join(src, "model.pt"), "weights", "utf8");
    await symlink(outside, path.join(dst, "model.pt"));

    await expect(copyVerifiedTree(src, dst)).rejects.toThrow(/symlink/i);
    expect(await readFile(outside, "utf8")).toBe("untouched");
  });

  it("runPipedProcesses enforces maxBytes cap, decompressed gzip tar-bomb cap, and AbortSignal cancellation", async () => {
    await expect(
      runPipedProcesses(
        { command: process.execPath, args: ["-e", "process.stdout.write('x'.repeat(4096))"] },
        { command: process.execPath, args: ["-e", "process.stdin.resume()"] },
        { maxBytes: 512 },
      ),
    ).rejects.toThrow(/maximum allowed size/i);

    // Gzip tar-bomb: <200 bytes compressed expands to 64 KiB decompressed -> rejected by gunzip maxBytes!
    await expect(
      runPipedProcesses(
        {
          command: process.execPath,
          args: [
            "-e",
            "const z = require('node:zlib'); process.stdout.write(z.gzipSync(Buffer.alloc(65536)));",
          ],
        },
        { command: process.execPath, args: ["-e", "process.stdin.resume()"] },
        { gunzip: true, maxBytes: 1024 },
      ),
    ).rejects.toThrow(/decompressed size/i);

    const ac = new AbortController();
    setTimeout(() => ac.abort(), 30);
    await expect(
      runPipedProcesses(
        { command: process.execPath, args: ["-e", "setTimeout(() => {}, 5000)"] },
        { command: process.execPath, args: ["-e", "process.stdin.resume()"] },
        { signal: ac.signal },
      ),
    ).rejects.toMatchObject({ code: "CANCELLED" });
  });

  it("uploadPath re-validates assertSafeLocalPath and blocks sensitive paths before tarring", async () => {
    const tmpDir = await makeTempDir();
    const envFile = path.join(tmpDir, ".env");
    await writeFile(envFile, "SECRET=123\n", "utf8");

    const provider = new ColabCliProvider({
      configDir: tmpDir,
      enableCaffeinate: false,
    });

    await expect(provider.uploadPath("sess-1", envFile, "/content/work/.env")).rejects.toThrow(
      /sensitive/i,
    );
    await expect(provider.uploadPath("sess-1", os.homedir(), "/content/work")).rejects.toThrow(
      /protected|ancestor/i,
    );
  });

  it("enables OpenSSH ControlMaster multiplexing with short <80-char ControlPath and cleans up on stop()", async () => {
    const tmpDir = await makeTempDir();
    const calls: Array<{ command: string; args: string[] }> = [];

    const provider = new ColabCliProvider({
      configDir: tmpDir,
      colabBin: "/usr/local/bin/colab",
      sshBin: "/usr/bin/ssh",
      enableCaffeinate: false,
      execFn: async (command, args) => {
        calls.push({ command, args });
        return { exitCode: 0, stdout: "ok\n", stderr: "" };
      },
    });

    const sockPath = buildControlSocketPath("cf-llm-serve-12345678", tmpDir);
    expect(sockPath.length).toBeLessThan(80);
    expect(sockPath).toMatch(/cf-ssh-[0-9a-f]{12}\.sock$/);

    await provider.runRemoteScript("cf-llm-serve-12345678", "echo hi\n");
    const sshCall = calls.find((c) => c.command === "/usr/bin/ssh");
    expect(sshCall).toBeDefined();
    expect(sshCall!.args).toContain("ControlMaster=auto");
    expect(sshCall!.args).toContain("ControlPersist=120s");
    const controlPathArg = sshCall!.args.find((a) => a.startsWith("ControlPath="));
    expect(controlPathArg).toBeDefined();
    expect(controlPathArg!.slice("ControlPath=".length).length).toBeLessThan(80);

    await provider.stop("cf-llm-serve-12345678");
    const exitCall = calls.find(
      (c) =>
        c.command === "/usr/bin/ssh" &&
        c.args.includes("-O") &&
        c.args.includes("exit") &&
        c.args.some((a) => a.startsWith("ControlPath=")),
    );
    expect(exitCall).toBeDefined();
  });

  it("uses per-UID SSH control dir by default and throws ProviderError on symlinked controlDir without fallback", async () => {
    if (process.platform !== "win32" && typeof process.getuid === "function") {
      expect(DEFAULT_SSH_CONTROL_DIR).toBe(`/tmp/cf-ssh-${process.getuid()}`);
    }

    const tmpDir = await makeTempDir();
    const realTarget = path.join(tmpDir, "real-target");
    await mkdir(realTarget, { recursive: true });
    const symlinkControlDir = path.join(tmpDir, "symlink-cf-ssh");
    await symlink(realTarget, symlinkControlDir);

    const provider = new ColabCliProvider({
      configDir: tmpDir,
      controlDir: symlinkControlDir,
      enableCaffeinate: false,
      execFn: async () => ({ exitCode: 0, stdout: "", stderr: "" }),
    });

    await expect(provider.runRemoteScript("sess-sym", "echo hi\n")).rejects.toMatchObject({
      name: "ProviderError",
      code: "SSH_FAILED",
      retryable: false,
    });
  });

  it("stopOrphan unassigns untracked [?] Colab assignments via synthetic config and throws if still active", async () => {
    const tmpDir = await makeTempDir();
    const endpoint = "gpu-l4-s-ass1b0-1wvmhs0f0hcdo";
    let unassigned = false;
    let syntheticConfigContent: Record<string, unknown> | null = null;

    const provider = new ColabCliProvider({
      configDir: tmpDir,
      enableCaffeinate: false,
      execFn: async (_cmd, args) => {
        if (args.includes("sessions")) {
          return {
            exitCode: 0,
            stdout: unassigned
              ? "[colab] No active sessions found on server.\n"
              : `[?] ${endpoint} | GPU: L4 | STANDARD\n`,
            stderr: "",
          };
        }
        const configIdx = args.indexOf("--config");
        const configPath = configIdx >= 0 ? args[configIdx + 1] : undefined;
        if (args.includes("stop") && configPath && configPath.includes("cf-orphan-stop-")) {
          syntheticConfigContent = JSON.parse(await readFile(configPath, "utf8")) as Record<
            string,
            unknown
          >;
          unassigned = true;
          return { exitCode: 0, stdout: "[colab] Session terminated.\n", stderr: "" };
        }
        // Standard `colab stop -s <ep>` prints not found with exit 0 for untracked assignments
        return { exitCode: 0, stdout: `[colab] Session '${endpoint}' not found.\n`, stderr: "" };
      },
    });

    await provider.stopOrphan(endpoint);
    expect(unassigned).toBe(true);
    expect(syntheticConfigContent).not.toBeNull();
    const firstEntry = Object.values(syntheticConfigContent!)[0] as { endpoint?: string };
    expect(firstEntry.endpoint).toBe(endpoint);

    // If the assignment STILL remains active on server after stop, stopOrphan MUST throw
    const stuckProvider = new ColabCliProvider({
      configDir: tmpDir,
      enableCaffeinate: false,
      execFn: async (_cmd, args) => {
        if (args.includes("sessions")) {
          return {
            exitCode: 0,
            stdout: `[?] ${endpoint} | GPU: L4 | STANDARD\n`,
            stderr: "",
          };
        }
        return { exitCode: 0, stdout: `[colab] Session '${endpoint}' not found.\n`, stderr: "" };
      },
    });

    await expect(stuckProvider.stopOrphan(endpoint)).rejects.toMatchObject({
      name: "ProviderError",
      code: "UNKNOWN",
    });
  });

  it("includes captured SSH stderr in TUNNEL_FAILED timeout errors", async () => {
    if (process.platform === "win32") return;
    const tmpDir = await makeTempDir();
    const fakeSsh = path.join(tmpDir, "fake-ssh.sh");
    await writeFile(
      fakeSsh,
      "#!/bin/sh\necho 'ssh: connect to host colab: HTTP 429 proxy busy' >&2\nexec sleep 10\n",
      "utf8",
    );
    await chmod(fakeSsh, 0o755);

    const provider = new ColabCliProvider({
      configDir: tmpDir,
      sshBin: fakeSsh,
      enableCaffeinate: false,
      tunnelReadyTimeoutMs: 2_500,
      execFn: async () => ({ exitCode: 0, stdout: "", stderr: "" }),
    });
    provider.adoptSession("cf-tunnel-test", "L4");

    await expect(provider.openTunnel("cf-tunnel-test", 8095)).rejects.toThrow(
      /Timed out waiting for SSH tunnel.*HTTP 429 proxy busy/i,
    );
    await provider.dispose();
  }, 10_000);

  it("openTunnel avoids -N with ControlMaster, uses -T with foreground keepalive, and runs -O cancel -L on close", async () => {
    if (process.platform === "win32") return;
    const tmpDir = await makeTempDir();
    const argsFile = path.join(tmpDir, "ssh-args.json");
    const fakeSsh = path.join(tmpDir, "fake-tunnel-ssh.mjs");
    await writeFile(
      fakeSsh,
      [
        `#!${process.execPath}`,
        'import fs from "node:fs";',
        'import net from "node:net";',
        "const args = process.argv.slice(2);",
        `fs.writeFileSync(${JSON.stringify(argsFile)}, JSON.stringify(args), "utf8");`,
        'const lIdx = args.indexOf("-L");',
        'const spec = lIdx >= 0 ? args[lIdx + 1] : "";',
        'const localPort = Number.parseInt(spec.split(":")[1] || "0", 10);',
        "const server = net.createServer((sock) => sock.end());",
        'server.listen(localPort, "127.0.0.1");',
        'process.on("SIGTERM", () => server.close(() => process.exit(0)));',
      ].join("\n"),
      "utf8",
    );
    await chmod(fakeSsh, 0o755);

    const execCalls: Array<{ command: string; args: string[] }> = [];
    const provider = new ColabCliProvider({
      configDir: tmpDir,
      sshBin: fakeSsh,
      enableCaffeinate: false,
      tunnelReadyTimeoutMs: 5_000,
      execFn: async (command, args) => {
        execCalls.push({ command, args });
        return { exitCode: 0, stdout: "", stderr: "" };
      },
    });
    provider.adoptSession("cf-mux-keepalive", "T4");

    const tunnel = await provider.openTunnel("cf-mux-keepalive", 8090);
    try {
      const capturedArgs = JSON.parse(await readFile(argsFile, "utf8")) as string[];
      expect(capturedArgs).not.toContain("-N");
      expect(capturedArgs).toContain("-T");
      expect(capturedArgs).toContain("ControlMaster=auto");
      expect(capturedArgs).toContain("ControlPersist=120s");
      expect(capturedArgs).toContain(`127.0.0.1:${tunnel.localPort}:127.0.0.1:8090`);
      expect(capturedArgs.some((a) => a.includes("while sleep 3600"))).toBe(true);
    } finally {
      await tunnel.close();
      await provider.dispose();
    }

    const cancelCall = execCalls.find(
      (c) =>
        c.args.includes("-O") &&
        c.args.includes("cancel") &&
        c.args.includes("-L") &&
        c.args.includes(`127.0.0.1:${tunnel.localPort}:127.0.0.1:8090`) &&
        c.args.includes("-S"),
    );
    expect(cancelCall).toBeDefined();

    const exitCall = execCalls.find((c) => c.args.includes("-O") && c.args.includes("exit"));
    expect(exitCall).toBeDefined();
  }, 10_000);

  it("strips wrapped Rich tracebacks, infers 503 status, and distinguishes proxy-blocked 403 WebSocket errors", () => {
    const wrappedTraceback = [
      "[colab] Creating session 'cf-job-xwf51rsr'...",
      "╭───────────────────── Traceback (most recent call last) ──────────────────────╮",
      "│ /Users/maceo/.local/share/uv/tools/google-colab-cli/lib/python3.14/site-pack │",
      "│   shape=shape                                                                │",
      "│   361 │   raise ColabRequestError(...)                                       │",
      "╰──────────────────────────────────────────────────────────────────────────────╯",
      "ColabRequestError: Failed to issue request POST https://colab.research.google.com/tun/m/assign?variant=GPU&accelerator=T4: Service Unavailable",
    ].join("\n");

    const stripped = stripRichBoxBorders(wrappedTraceback);
    expect(stripped).not.toContain("site-pack");
    expect(stripped).not.toContain("shape=shape");
    expect(stripped).toContain("ColabRequestError: Failed to issue request POST");

    const classified503 = classifyColabError(wrappedTraceback);
    expect(classified503.code).toBe("GPU_UNAVAILABLE");
    expect(classified503.httpStatus).toBe(503);
    expect(classified503.retryable).toBe(true);

    const proxy403 =
      "[colab] WebSocket upgrade rejected (HTTP 403): 403 Forbidden: WebSocket upgrades are not allowed from the agent sandbox proxy";
    expect(isProxyBlockedSshError(proxy403)).toBe(true);
    expect(isTransientSshTransportError(255, proxy403)).toBe(false);
    const classifiedProxy = classifyColabError(proxy403);
    expect(classifiedProxy.code).toBe("SSH_FAILED");
    expect(classifiedProxy.httpStatus).toBe(403);
    expect(classifiedProxy.retryable).toBe(false);
    expect(classifiedProxy.message).toMatch(/sandboxed proxy/i);

    const nativeProxyConnect403 = "[colab-proxy] HTTP proxy rejected CONNECT (HTTP 403): Forbidden";
    expect(isProxyBlockedSshError(nativeProxyConnect403)).toBe(true);

    // Colab's own runtime-proxy HTTP 403 must NOT be misclassified as a local sandbox proxy block.
    const colabRuntime403 =
      "[colab] Forbidden (HTTP 403): the server refused this request; the runtime-proxy token may lack permission for this action. (A runtime without SSH enabled returns 404, not 403.) Connection closed by UNKNOWN port 65535";
    expect(isProxyBlockedSshError(colabRuntime403)).toBe(false);
    expect(isTransientSshTransportError(255, colabRuntime403)).toBe(false);
    const classifiedColab403 = classifyColabError(colabRuntime403);
    expect(classifiedColab403.code).toBe("SSH_FAILED");
    expect(classifiedColab403.httpStatus).toBe(403);
    expect(classifiedColab403.retryable).toBe(false);
    expect(classifiedColab403.message).not.toMatch(/sandboxed proxy/i);

    expect(isTransientSshTransportError(255, "Connection closed by UNKNOWN port 65535\n")).toBe(
      true,
    );
    expect(isTransientSshTransportError(255, "Permission denied (publickey).\n")).toBe(false);
    expect(isTransientSshTransportError(1, "Traceback: ValueError: bad tensor shape\n")).toBe(
      false,
    );
  });

  it("skips HTTP 400 rejected GPUs (e.g. G4), auto-downgrades --high-mem 400, and retries 503s across rounds", async () => {
    const tmpDir = await makeTempDir();
    const calls: Array<{ gpu: string; highMem: boolean }> = [];
    let l4Attempts = 0;

    const provider = new ColabCliProvider({
      configDir: tmpDir,
      defaultHighMem: true,
      enableCaffeinate: false,
      retryDelaysMs: [10, 10],
      execFn: async (_cmd, args) => {
        const gpuIdx = args.indexOf("--gpu");
        const gpu = gpuIdx !== -1 ? args[gpuIdx + 1]! : "CPU";
        const highMem = args.includes("--high-mem");
        calls.push({ gpu, highMem });

        // G4 is permanently rejected with HTTP 400 on this account
        if (gpu === "G4") {
          return {
            exitCode: 1,
            stdout: "",
            stderr: "[colab] Backend rejected accelerator 'G4' (HTTP 400 Bad Request)",
          };
        }
        // A100 hits 400 with --high-mem, then hits 503 with standard shape
        if (gpu === "A100") {
          if (highMem) {
            return {
              exitCode: 1,
              stdout: "",
              stderr: "ColabRequestError: 400 Bad Request (shape=hm unsupported)",
            };
          }
          return {
            exitCode: 1,
            stdout: "",
            stderr:
              "ColabRequestError: Failed to issue request POST /tun/m/assign: Service Unavailable",
          };
        }
        // L4 hits 503 on round 1, succeeds on round 2
        if (gpu === "L4") {
          l4Attempts += 1;
          if (l4Attempts === 1) {
            return {
              exitCode: 1,
              stdout: "",
              stderr:
                "ColabRequestError: Failed to issue request POST /tun/m/assign: Service Unavailable",
            };
          }
          return {
            exitCode: 0,
            stdout: "[colab] Creating session 'retry-job'...\n[colab] Session READY.\n",
            stderr: "",
          };
        }
        return { exitCode: 1, stdout: "", stderr: "unexpected gpu" };
      },
    });

    const events: string[] = [];
    const result = await provider.provision("retry-job", ["G4", "A100", "L4"], {
      waitOnBusy: true,
      maxWaitMs: 5_000,
      onProgress: (ev) => events.push(`${ev.type}:${ev.gpu}:r${ev.round}`),
    });

    expect(result.gpu).toBe("L4");
    // Round 1: G4 (rejected, no --high-mem), A100 (+hm -> 400 -> retry without hm -> 503), L4 (503)
    // Round 2: G4 skipped!, A100 (retried), L4 (OK!)
    expect(calls.filter((c) => c.gpu === "G4")).toHaveLength(1);
    expect(calls.some((c) => c.gpu === "A100" && c.highMem)).toBe(true);
    expect(calls.some((c) => c.gpu === "A100" && !c.highMem)).toBe(true);
    expect(events).toContain("rejected:G4:r1");
    expect(events).toContain("busy:L4:r1");
    expect(events).toContain("waiting:A100:r2");
  });

  it("throws clean structured summary when all tiers are rejected with 400 without sleeping", async () => {
    const tmpDir = await makeTempDir();
    const provider = new ColabCliProvider({
      configDir: tmpDir,
      enableCaffeinate: false,
      retryDelaysMs: [60_000],
      execFn: async (_cmd, args) => {
        const gpu = args[args.indexOf("--gpu") + 1] ?? "CPU";
        return {
          exitCode: 1,
          stdout: "",
          stderr: `[colab] Backend rejected accelerator '${gpu}' (HTTP 400)`,
        };
      },
    });

    const startMs = Date.now();
    await expect(
      provider.provision("all-bad", ["G4", "H100"], { waitOnBusy: true, maxWaitMs: 60_000 }),
    ).rejects.toMatchObject({
      code: "BAD_REQUEST",
      httpStatus: 400,
      retryable: false,
    });
    expect(Date.now() - startMs).toBeLessThan(2_000);
  });

  it("isolates SSH from ~/.ssh/config and ssh-agent, retries Connection closed by UNKNOWN port 65535, and falls back to ControlMaster=no", async () => {
    const tmpDir = await makeTempDir();
    const sshCalls: string[][] = [];

    const provider = new ColabCliProvider({
      configDir: tmpDir,
      colabBin: "/usr/local/bin/colab",
      sshBin: "/usr/bin/ssh",
      enableCaffeinate: false,
      sshRetryDelaysMs: [0, 0, 0],
      execFn: async (_cmd, args) => {
        if (args.includes("-O") && args.includes("exit")) {
          return { exitCode: 0, stdout: "", stderr: "" };
        }
        sshCalls.push(args);
        if (sshCalls.length <= 2) {
          return {
            exitCode: 255,
            stdout: "",
            stderr: "Connection closed by UNKNOWN port 65535\n",
          };
        }
        return { exitCode: 0, stdout: "ok-after-fallback\n", stderr: "" };
      },
    });

    const res = await provider.runRemoteScript("sess-ssh-retry", "echo ok\n");
    expect(res.exitCode).toBe(0);
    expect(res.stdout).toContain("ok-after-fallback");
    expect(sshCalls).toHaveLength(3);

    // Every SSH call isolates user ~/.ssh/config and restricts auth to the dedicated colab-forge key
    for (const args of sshCalls) {
      expect(args).toContain("-F");
      expect(args).toContain("IdentitiesOnly=yes");
      expect(args).toContain("PreferredAuthentications=publickey");
      expect(args).toContain("PasswordAuthentication=no");
    }
    // Attempts 0 & 1 use ControlMaster=auto; attempt 2 falls back to ControlMaster=no
    expect(sshCalls[0]).toContain("ControlMaster=auto");
    expect(sshCalls[1]).toContain("ControlMaster=auto");
    expect(sshCalls[2]).toContain("ControlMaster=no");
    expect(sshCalls[2]).toContain("ControlPath=none");

    // Never retry non-255 Python/script failures or scripts that already emitted stdout
    let scriptFailCalls = 0;
    const nonRetryProvider = new ColabCliProvider({
      configDir: tmpDir,
      sshBin: "/usr/bin/ssh",
      enableCaffeinate: false,
      sshRetryDelaysMs: [0, 0],
      execFn: async () => {
        scriptFailCalls += 1;
        return { exitCode: 1, stdout: "", stderr: "RuntimeError: CUDA OOM\n" };
      },
    });
    const failedRes = await nonRetryProvider.runRemoteScript("sess-py-fail", "python3 train.py\n");
    expect(failedRes.exitCode).toBe(1);
    expect(scriptFailCalls).toBe(1);
  });

  it("retries uploadPath and downloadPath across Connection closed by UNKNOWN port 65535 and switches to ControlMaster=no", async () => {
    if (process.platform === "win32") return;
    const tmpDir = await makeTempDir();
    const workFile = path.join(tmpDir, "train.py");
    await writeFile(workFile, "print('hello colab')\n", "utf8");

    const attemptCounterFile = path.join(tmpDir, "upload-attempts.txt");
    const argsLogFile = path.join(tmpDir, "upload-args.jsonl");
    const remoteArchiveFile = path.join(tmpDir, "uploaded.tar.gz");
    const fakeSsh = path.join(tmpDir, "fake-upload-ssh.mjs");
    await writeFile(
      fakeSsh,
      [
        `#!${process.execPath}`,
        'import fs from "node:fs";',
        "const args = process.argv.slice(2);",
        `if (args.includes("-O")) { process.exit(0); }`,
        `fs.appendFileSync(${JSON.stringify(argsLogFile)}, JSON.stringify(args) + "\\n");`,
        `let n = 0; try { n = Number(fs.readFileSync(${JSON.stringify(attemptCounterFile)}, "utf8").trim()) || 0; } catch {}`,
        `n += 1; fs.writeFileSync(${JSON.stringify(attemptCounterFile)}, String(n));`,
        'if (n <= 2) { process.stderr.write("Connection closed by UNKNOWN port 65535\\n"); process.exit(255); }',
        `const out = fs.createWriteStream(${JSON.stringify(remoteArchiveFile)});`,
        "process.stdin.pipe(out);",
        'out.on("finish", () => process.exit(0));',
      ].join("\n"),
      "utf8",
    );
    await chmod(fakeSsh, 0o755);

    const provider = new ColabCliProvider({
      configDir: tmpDir,
      sshBin: fakeSsh,
      enableCaffeinate: false,
      sshRetryDelaysMs: [0, 0, 0],
      execFn: async () => ({ exitCode: 0, stdout: "", stderr: "" }),
    });

    await provider.uploadPath("sess-up", workFile, "/content/train.py");

    const loggedAttempts = (await readFile(argsLogFile, "utf8"))
      .trim()
      .split("\n")
      .map((l) => JSON.parse(l) as string[]);
    expect(loggedAttempts).toHaveLength(3);
    expect(loggedAttempts[0]).toContain("ControlMaster=auto");
    expect(loggedAttempts[2]).toContain("ControlMaster=no");
    const uploadedStat = await stat(remoteArchiveFile);
    expect(uploadedStat.size).toBeGreaterThan(0);

    // Now test downloadPath recovering from Connection closed by UNKNOWN port 65535 on attempt 1
    const dlCounterFile = path.join(tmpDir, "dl-attempts.txt");
    const fakeDlSsh = path.join(tmpDir, "fake-dl-ssh.mjs");
    await writeFile(
      fakeDlSsh,
      [
        `#!${process.execPath}`,
        'import fs from "node:fs";',
        "const args = process.argv.slice(2);",
        `if (args.includes("-O")) { process.exit(0); }`,
        `let n = 0; try { n = Number(fs.readFileSync(${JSON.stringify(dlCounterFile)}, "utf8").trim()) || 0; } catch {}`,
        `n += 1; fs.writeFileSync(${JSON.stringify(dlCounterFile)}, String(n));`,
        'if (n === 1) { process.stderr.write("Connection closed by UNKNOWN port 65535\\n"); process.exit(255); }',
        `fs.createReadStream(${JSON.stringify(remoteArchiveFile)}).pipe(process.stdout);`,
      ].join("\n"),
      "utf8",
    );
    await chmod(fakeDlSsh, 0o755);

    const dlProvider = new ColabCliProvider({
      configDir: tmpDir,
      sshBin: fakeDlSsh,
      enableCaffeinate: false,
      sshRetryDelaysMs: [0, 0],
      execFn: async () => ({ exitCode: 0, stdout: "", stderr: "" }),
    });

    const dlTargetDir = path.join(tmpDir, "downloaded");
    await dlProvider.downloadPath("sess-dl", "/content/output", dlTargetDir);
    const extracted = await readFile(path.join(dlTargetDir, "train.py"), "utf8");
    expect(extracted).toBe("print('hello colab')\n");
  }, 10_000);
});
