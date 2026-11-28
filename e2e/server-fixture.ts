// e2e/server-fixture.ts
//
// Isolated ephemeral server helpers for specialized E2E scenarios
// (unauthenticated onboarding, slow-step training cancellation, and Bearer/cookie AuthGate).

import { type ChildProcess, spawn } from "node:child_process";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

export interface IsolatedServerHandle {
  url: string;
  port: number;
  tmpRoot: string;
  outputsDir: string;
  runsDir: string;
  close(): Promise<void>;
}

interface StartedServerLike {
  url: string;
  port: number;
  close(): Promise<void>;
}

export async function getFreeLoopbackPort(): Promise<number> {
  return await new Promise<number>((resolve, reject) => {
    const srv = net.createServer();
    srv.once("error", reject);
    srv.listen(0, "127.0.0.1", () => {
      const addr = srv.address();
      if (!addr || typeof addr === "string") {
        srv.close();
        reject(new Error("Failed to acquire free loopback port"));
        return;
      }
      const { port } = addr;
      srv.close((err) => (err ? reject(err) : resolve(port)));
    });
  });
}

/**
 * Starts a compiled in-process server on an ephemeral loopback port (`port: 0`)
 * with configurable MockComputeProvider options and isolated temp directories.
 */
export async function startMockProgrammaticServer(opts: {
  failAuth?: boolean;
  initialBalanceCu?: number;
  simulateTrainingSteps?: number;
  stepDelayMs?: number;
  authToken?: string;
}): Promise<IsolatedServerHandle> {
  const tmpRoot = await mkdtemp(path.join(os.tmpdir(), "colab-forge-pw-prog-"));
  const stateDir = path.join(tmpRoot, "state");
  const runsDir = path.join(tmpRoot, "runs");
  const outputsDir = path.join(tmpRoot, "outputs");
  const userRecipesDir = path.join(tmpRoot, "user-recipes");
  await Promise.all([
    mkdir(stateDir, { recursive: true }),
    mkdir(runsDir, { recursive: true }),
    mkdir(outputsDir, { recursive: true }),
    mkdir(userRecipesDir, { recursive: true }),
  ]);

  const serverMod = (await import(
    pathToFileURL(path.join(REPO_ROOT, "dist/src/server.js")).href
  )) as {
    startServer: (o: Record<string, unknown>) => Promise<StartedServerLike>;
  };
  const mockMod = (await import(
    pathToFileURL(path.join(REPO_ROOT, "dist/src/providers/mock.js")).href
  )) as {
    MockComputeProvider: new (o: Record<string, unknown>) => unknown;
  };
  const regMod = (await import(
    pathToFileURL(path.join(REPO_ROOT, "dist/src/core/recipes/registry.js")).href
  )) as {
    createDefaultRecipeRegistry: (o: Record<string, unknown>) => Promise<unknown>;
  };

  const provider = new mockMod.MockComputeProvider({
    failAuth: opts.failAuth ?? false,
    initialBalanceCu: opts.initialBalanceCu ?? 482.5,
    simulateTrainingSteps: opts.simulateTrainingSteps ?? 6,
    stepDelayMs: opts.stepDelayMs ?? 250,
  });
  const registry = await regMod.createDefaultRecipeRegistry({ userRecipesDir });

  const started = await serverMod.startServer({
    host: "127.0.0.1",
    port: 0,
    provider,
    registry,
    stateDir,
    runsDir,
    outputsDir,
    watchdogIntervalMs: 60_000,
    ...(opts.authToken ? { authToken: opts.authToken } : {}),
  });

  return {
    url: started.url,
    port: started.port,
    tmpRoot,
    outputsDir,
    runsDir,
    close: async () => {
      await started.close().catch(() => undefined);
      await rm(tmpRoot, { recursive: true, force: true }).catch(() => undefined);
    },
  };
}

/**
 * Spawns the compiled CLI server (`node dist/src/server.js`) as a real child process
 * on a free loopback port with isolated temp directories and optional `COLAB_FORGE_AUTH_TOKEN`.
 */
export async function spawnCompiledMockServer(opts: {
  authToken?: string;
}): Promise<IsolatedServerHandle> {
  const port = await getFreeLoopbackPort();
  const tmpRoot = await mkdtemp(path.join(os.tmpdir(), "colab-forge-pw-auth-"));
  const stateDir = path.join(tmpRoot, "state");
  const runsDir = path.join(tmpRoot, "runs");
  const outputsDir = path.join(tmpRoot, "outputs");
  await Promise.all([
    mkdir(stateDir, { recursive: true }),
    mkdir(runsDir, { recursive: true }),
    mkdir(outputsDir, { recursive: true }),
  ]);

  const url = `http://127.0.0.1:${port}`;
  const child: ChildProcess = spawn(
    process.execPath,
    [path.join(REPO_ROOT, "dist/src/server.js")],
    {
      cwd: REPO_ROOT,
      env: {
        ...process.env,
        HOME: tmpRoot,
        COLAB_FORGE_HOST: "127.0.0.1",
        COLAB_FORGE_PORT: String(port),
        COLAB_FORGE_PROVIDER: "mock",
        COLAB_FORGE_STATE_DIR: stateDir,
        COLAB_FORGE_RUNS_DIR: runsDir,
        COLAB_FORGE_OUTPUTS_DIR: outputsDir,
        COLAB_FORGE_AUTH_TOKEN: opts.authToken ?? "",
      },
      stdio: ["ignore", "pipe", "pipe"],
    },
  );

  let logs = "";
  child.stdout?.on("data", (d: Buffer) => {
    logs += d.toString("utf8");
  });
  child.stderr?.on("data", (d: Buffer) => {
    logs += d.toString("utf8");
  });

  let ready = false;
  for (let i = 0; i < 60; i++) {
    await new Promise((r) => setTimeout(r, 150));
    try {
      const res = await fetch(`${url}/api/health`);
      if (res.status === 200) {
        ready = true;
        break;
      }
    } catch {
      // Server still booting
    }
  }

  if (!ready) {
    child.kill("SIGKILL");
    await rm(tmpRoot, { recursive: true, force: true }).catch(() => undefined);
    throw new Error(`Compiled server failed to start on ${url}.\nLogs:\n${logs}`);
  }

  return {
    url,
    port,
    tmpRoot,
    outputsDir,
    runsDir,
    close: async () => {
      if (child.exitCode === null) {
        child.kill("SIGTERM");
        await new Promise<void>((resolve) => {
          const timer = setTimeout(() => {
            if (child.exitCode === null) child.kill("SIGKILL");
            resolve();
          }, 6000);
          timer.unref();
          child.once("close", () => {
            clearTimeout(timer);
            resolve();
          });
        });
      }
      await rm(tmpRoot, { recursive: true, force: true }).catch(() => undefined);
    },
  };
}

/** Creates a minimal valid 16 kHz mono PCM WAV buffer for Whisper STT tests. */
export function createTinyWavBuffer(): Buffer {
  const dataSize = 160;
  const buf = Buffer.alloc(44 + dataSize);
  buf.write("RIFF", 0, "ascii");
  buf.writeUInt32LE(36 + dataSize, 4);
  buf.write("WAVE", 8, "ascii");
  buf.write("fmt ", 12, "ascii");
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(16_000, 24);
  buf.writeUInt32LE(32_000, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write("data", 36, "ascii");
  buf.writeUInt32LE(dataSize, 40);
  return buf;
}
