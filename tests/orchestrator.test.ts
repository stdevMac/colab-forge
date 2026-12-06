import { mkdir, mkdtemp, readFile, realpath, rm, stat, symlink, writeFile } from "node:fs/promises";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { CostGuard, CostGuardError, PolicyValidationError } from "../src/core/cost-guard.js";
import {
  InvalidRequestError,
  type JobEvent,
  NotFoundError,
  Orchestrator,
  TECHNICAL_LOG_DELIMITER,
  appendCappedMetric,
  extractCleanWorkerError,
  filterCompatibleGpuPreferences,
} from "../src/core/orchestrator.js";
import { createDefaultRecipeRegistry } from "../src/core/recipes/registry.js";
import { SecretsStore } from "../src/core/secrets-store.js";
import { StateStore } from "../src/core/state-store.js";
import type { JobMetricPoint, JobRecord } from "../src/core/types.js";
import { ProviderError } from "../src/providers/base.js";
import { MockComputeProvider } from "../src/providers/mock.js";

describe("CostGuard, StateStore & Orchestrator", () => {
  let tmpDir: string;
  let stateDir: string;
  let runsDir: string;
  let outputsDir: string;

  beforeEach(async () => {
    tmpDir = await mkdtemp(path.join(os.tmpdir(), "colab-forge-orch-test-"));
    stateDir = path.join(tmpDir, "state");
    runsDir = path.join(tmpDir, "runs");
    outputsDir = path.join(tmpDir, "outputs");
  });

  afterEach(async () => {
    await rm(tmpDir, { recursive: true, force: true });
  });

  async function buildHarness(opts?: {
    provider?: MockComputeProvider;
    balanceFloorCu?: number;
    maxSessionCu?: number;
    stopOnDaemonExit?: boolean;
  }) {
    const provider = opts?.provider ?? new MockComputeProvider({ initialBalanceCu: 500 });
    const registry = await createDefaultRecipeRegistry({
      userRecipesDir: path.join(tmpDir, "no-user-recipes"),
    });
    const stateStore = new StateStore({ stateDir });
    await stateStore.init();
    const costGuard = new CostGuard(provider, {
      balanceFloorCu: opts?.balanceFloorCu ?? 5,
      maxSessionCu: opts?.maxSessionCu ?? 25,
      stopOnDaemonExit: opts?.stopOnDaemonExit ?? true,
    });
    const orchestrator = new Orchestrator({
      provider,
      registry,
      costGuard,
      stateStore,
      runsDir,
      outputsDir,
      healthPollIntervalMs: 25,
      healthTimeoutMs: 5_000,
    });
    return { provider, registry, stateStore, costGuard, orchestrator };
  }

  it("lazy-boots a service and deduplicates concurrent single-flight requests onto one VM", async () => {
    const { provider, orchestrator } = await buildHarness();

    try {
      const [s1, s2, s3] = await Promise.all([
        orchestrator.ensureService("image-flux"),
        orchestrator.ensureService("image-flux"),
        orchestrator.ensureService("image-flux"),
      ]);

      expect(provider.provisionCalls).toHaveLength(1);
      expect(s1.name).toBe(s2.name);
      expect(s2.name).toBe(s3.name);
      expect(s1.status).toBe("ready");
      expect(s1.gpu).toBe("L4");
      expect(s1.endpoint).toMatch(/^http:\/\/127\.0\.0\.1:\d+$/);

      // Reuses warm session on subsequent call without provisioning again.
      const s4 = await orchestrator.ensureService("image-flux");
      expect(s4.name).toBe(s1.name);
      expect(provider.provisionCalls).toHaveLength(1);

      // Health endpoint over tunnel responds 200 OK.
      const healthRes = await fetch(`${s1.endpoint}/health`);
      expect(healthRes.ok).toBe(true);
    } finally {
      await orchestrator.shutdown();
    }
  });

  it("falls back along the recipe GPU preference chain when primary GPUs are busy", async () => {
    const provider = new MockComputeProvider({
      initialBalanceCu: 500,
      busyGpus: ["L4", "A100"],
    });
    const { orchestrator } = await buildHarness({ provider });

    try {
      const session = await orchestrator.ensureService("image-flux");
      expect(session.gpu).toBe("G4");
      expect(session.status).toBe("ready");
    } finally {
      await orchestrator.shutdown();
    }
  });

  it("extends idle timeout and auto-stops idle service sessions via runIdleCheck", async () => {
    const { provider, orchestrator } = await buildHarness();

    try {
      const session = await orchestrator.ensureService("voice-tts", {
        idleTimeoutSec: 60,
      });
      const baseMs = Date.parse(session.lastActivityAt);

      // Before idle timeout -> stays alive.
      const stoppedEarly = await orchestrator.runIdleCheck(baseMs + 30_000);
      expect(stoppedEarly).toEqual([]);
      expect(orchestrator.listSessions()).toHaveLength(1);

      // Extend by 120s -> idleTimeoutSec remains 60 while idleDeadlineAt advances by ~120s.
      const extended = orchestrator.extendSession(session.name, 120);
      expect(extended?.idleTimeoutSec).toBe(60);
      expect(extended?.idleDeadlineAt).toBeTruthy();

      const extendedBaseMs = Date.parse(extended!.lastActivityAt);
      const deadlineMs = Date.parse(extended!.idleDeadlineAt!);
      expect(deadlineMs - extendedBaseMs).toBeGreaterThanOrEqual(170_000);
      expect(await orchestrator.runIdleCheck(extendedBaseMs + 100_000)).toEqual([]);

      // Past deadline (~180s) -> automatically stopped.
      const stopped = await orchestrator.runIdleCheck(deadlineMs + 5_000);
      expect(stopped).toEqual([session.name]);
      expect(provider.stopCalls).toContain(session.name);
      expect(orchestrator.listSessions()).toHaveLength(0);
    } finally {
      await orchestrator.shutdown();
    }
  });

  it("enforces CostGuard usage cache, balanceFloorCu block, and maxSessionCu termination", async () => {
    const provider = new MockComputeProvider({ initialBalanceCu: 100 });
    const usageSpy = vi.spyOn(provider, "getUsage");
    const { costGuard, orchestrator } = await buildHarness({
      provider,
      balanceFloorCu: 10,
      maxSessionCu: 2,
    });

    try {
      // Usage caching within TTL.
      await costGuard.getUsage(false);
      await costGuard.getUsage(false);
      expect(usageSpy).toHaveBeenCalledTimes(1);

      await costGuard.getUsage(true);
      expect(usageSpy).toHaveBeenCalledTimes(2);

      // Balance floor enforcement blocks both services and jobs before provisioning.
      provider.setBalance(10);
      await expect(orchestrator.ensureService("image-flux")).rejects.toThrow(CostGuardError);
      await expect(
        orchestrator.submitJob("train-script", { entrypoint: "examples/tiny_train.py" }),
      ).rejects.toThrow(CostGuardError);
      expect(provider.provisionCalls).toHaveLength(0);

      // Restore balance and test maxSessionCu cap termination.
      provider.setBalance(100);
      const session = await orchestrator.ensureService("image-flux", {
        idleTimeoutSec: 86_400,
      });
      const startMs = Date.parse(session.startedAt);
      // L4 burns 2.33 CU/hr; after 1 hour spent (2.33 >= 2.0 maxSessionCu), watchdog must stop it.
      const stopped = await orchestrator.runIdleCheck(startMs + 3_600_000);
      expect(stopped).toEqual([session.name]);
      expect(provider.stopCalls).toContain(session.name);
      expect(orchestrator.listSessions()).toHaveLength(0);
    } finally {
      await orchestrator.shutdown();
    }
  });

  it("runs a training job end-to-end, streams events, downloads artifacts, persists state, and always stops the VM", async () => {
    const provider = new MockComputeProvider({
      initialBalanceCu: 500,
      simulateTrainingSteps: 3,
      stepDelayMs: 5,
    });
    const { orchestrator } = await buildHarness({ provider });

    try {
      const submitted = await orchestrator.submitJob("train-script", {
        entrypoint: "examples/tiny_train.py",
      });
      expect(submitted.state).toBe("queued");

      const seenEvents: JobEvent[] = [];
      const unsubscribe = orchestrator.subscribeJobEvents(submitted.jobId, (evt) => {
        seenEvents.push(evt);
      });

      const finalJob = await orchestrator.waitForJob(submitted.jobId);
      unsubscribe();

      expect(finalJob.state).toBe("completed");
      expect(finalJob.progress).toBe(1);
      expect(finalJob.metrics).toHaveLength(3);
      expect(finalJob.latestMetrics?.step).toBe(3);
      expect(finalJob.sessionName).toBeTruthy();

      // Guaranteed VM teardown on success!
      expect(provider.stopCalls).toContain(finalJob.sessionName!);
      expect(orchestrator.listSessions()).toHaveLength(0);

      // Downloaded artifacts exist locally.
      const modelStat = await stat(path.join(finalJob.artifactsDir, "output", "model.pt"));
      expect(modelStat.size).toBeGreaterThan(0);
      const metricsJson = JSON.parse(
        await readFile(path.join(finalJob.artifactsDir, "output", "metrics.json"), "utf8"),
      );
      expect(metricsJson.steps).toBe(3);

      // Events streamed state/metric/done.
      const types = new Set(seenEvents.map((e) => e.type));
      expect(types.has("done")).toBe(true);

      // Atomic persistence verified by reloading a fresh StateStore.
      const reloaded = new StateStore({ stateDir });
      await reloaded.init();
      const persistedJob = reloaded.getJob(finalJob.jobId);
      expect(persistedJob?.state).toBe("completed");
      expect(persistedJob?.metrics).toHaveLength(3);
    } finally {
      await orchestrator.shutdown();
    }
  });

  it("guarantees provider.stop() teardown even when a training job fails", async () => {
    const provider = new MockComputeProvider({ initialBalanceCu: 500 });
    provider.failNextRun(new Error("Simulated CUDA out of memory"));
    const { orchestrator } = await buildHarness({ provider });

    try {
      const job = await orchestrator.submitJob("train-sft-lora", {
        dataset: "tatsu-lab/alpaca",
        maxSteps: 10,
      });

      const finalJob = await orchestrator.waitForJob(job.jobId);
      expect(finalJob.state).toBe("failed");
      expect(finalJob.error).toContain("Simulated CUDA out of memory");
      expect(finalJob.sessionName).toBeTruthy();

      // Unconditional finally teardown MUST stop the VM!
      expect(provider.stopCalls).toContain(finalJob.sessionName!);
      expect(orchestrator.listSessions()).toHaveLength(0);
    } finally {
      await orchestrator.shutdown();
    }
  });

  it("cancels an active training job and stops its GPU VM", async () => {
    const provider = new MockComputeProvider({
      initialBalanceCu: 500,
      simulateTrainingSteps: 40,
      stepDelayMs: 25,
    });
    const { orchestrator } = await buildHarness({ provider });

    try {
      const job = await orchestrator.submitJob("train-script", {
        entrypoint: "examples/tiny_train.py",
      });
      await new Promise<void>((resolve) => {
        const timer = setTimeout(resolve, 1000);
        const unsub = orchestrator.subscribeJobEvents(job.jobId, (evt) => {
          const state =
            evt.type === "state" && evt.data && typeof evt.data === "object"
              ? (evt.data as { state?: string }).state
              : undefined;
          if (evt.type === "metric" || state === "running") {
            clearTimeout(timer);
            unsub();
            resolve();
          }
        });
      });

      const cancelled = await orchestrator.cancelJob(job.jobId);
      expect(cancelled?.state).toBe("cancelled");
      expect(cancelled?.sessionName).toBeTruthy();
      expect(provider.stopCalls).toContain(cancelled!.sessionName!);
      expect(orchestrator.listSessions()).toHaveLength(0);
    } finally {
      await orchestrator.shutdown();
    }
  });

  it("hot-swaps models on the same warm GPU VM without re-provisioning", async () => {
    const { provider, orchestrator } = await buildHarness();

    try {
      const first = await orchestrator.ensureService("llm-serve", {
        params: { model: "LiquidAI/LFM2.5-1.2B-Instruct" },
      });
      expect(first.activeModel).toBe("LiquidAI/LFM2.5-1.2B-Instruct");
      expect(provider.provisionCalls).toHaveLength(1);

      // Clear post-boot reservation by simulating one completed request
      orchestrator.beginServiceRequest(first.name);
      orchestrator.endServiceRequest(first.name);

      const swapped = await orchestrator.ensureService("llm-serve", {
        params: { model: "huihui-ai/Huihui-Qwen3-8B-abliterated-v2" },
      });
      expect(swapped.name).toBe(first.name);
      expect(swapped.activeModel).toBe("huihui-ai/Huihui-Qwen3-8B-abliterated-v2");
      expect(provider.provisionCalls).toHaveLength(1);
      expect(provider.stopCalls).toHaveLength(0);
    } finally {
      await orchestrator.shutdown();
    }
  });

  it("stops managed sessions on shutdown() when stopOnDaemonExit is true", async () => {
    const { provider, orchestrator } = await buildHarness({ stopOnDaemonExit: true });

    const session = await orchestrator.ensureService("voice-tts");
    expect(orchestrator.listSessions()).toHaveLength(1);

    await orchestrator.shutdown();
    expect(provider.stopCalls).toContain(session.name);
    expect(orchestrator.listSessions()).toHaveLength(0);
  });

  it("rejects wrong workload kind with statusCode=400 on submitJob and ensureService", async () => {
    const { provider, orchestrator } = await buildHarness();
    try {
      const jobErr = await orchestrator.submitJob("llm-serve", {}).catch((e) => e);
      expect(jobErr).toBeInstanceOf(InvalidRequestError);
      expect(jobErr.statusCode).toBe(400);

      const svcErr = await orchestrator.ensureService("train-sft-lora").catch((e) => e);
      expect(svcErr).toBeInstanceOf(InvalidRequestError);
      expect(svcErr.statusCode).toBe(400);

      expect(provider.provisionCalls).toHaveLength(0);
    } finally {
      await orchestrator.shutdown();
    }
  });

  it("auto-imports untracked provider sessions into active rack, deduplicates sync, and keeps failed stops controllable", async () => {
    const provider = new MockComputeProvider({ initialBalanceCu: 500 });
    // Pre-populate a live Colab session directly in the provider (simulating daemon restart or external CLI session)
    await provider.provision("cf-ghost-1234", ["L4"]);
    const listSpy = vi.spyOn(provider, "listSessions");
    const { orchestrator } = await buildHarness({ provider });

    try {
      // Concurrent syncProviderSessions deduplicates onto 1 provider.listSessions() call
      const [s1, s2] = await Promise.all([
        orchestrator.syncProviderSessions(false),
        orchestrator.syncProviderSessions(false),
      ]);
      expect(listSpy).toHaveBeenCalledTimes(1);
      expect(s1.some((s) => s.name === "cf-ghost-1234" && s.managedBy === "imported")).toBe(true);
      expect(s2.some((s) => s.name === "cf-ghost-1234")).toBe(true);
      // No separate orphan bucket — all live Colab runtimes are controllable in sessions
      expect(orchestrator.getOrphans()).toEqual([]);

      // Imported session can be stopped cleanly via stopSession()
      expect(await orchestrator.stopSession("cf-ghost-1234")).toBe(true);
      expect(orchestrator.getSession("cf-ghost-1234")).toBeUndefined();

      // Failed provider.stop() re-syncs so the still-live session remains controllable in active sessions (not hidden as an orphan)
      const live = await orchestrator.ensureService("voice-tts");
      vi.spyOn(provider, "stop").mockRejectedValueOnce(new Error("transient stop failure"));
      await expect(orchestrator.stopSession(live.name)).rejects.toThrow("transient stop failure");
      expect(orchestrator.getOrphans()).toEqual([]);
      expect(orchestrator.listSessions().some((s) => s.name === live.name)).toBe(true);
    } finally {
      vi.restoreAllMocks();
      await orchestrator.shutdown();
    }
  });

  it("avoids 5s self-deadlock on hotSwapService failure and captures remote worker log tail", async () => {
    const provider = new MockComputeProvider({ initialBalanceCu: 500 });
    const { orchestrator } = await buildHarness({ provider });

    try {
      const first = await orchestrator.ensureService("llm-serve", {
        params: { model: "LiquidAI/LFM2.5-1.2B-Instruct" },
      });
      orchestrator.beginServiceRequest(first.name);
      orchestrator.endServiceRequest(first.name);

      let scriptCalls = 0;
      vi.spyOn(provider, "runRemoteScript").mockImplementation(async (_session, script) => {
        scriptCalls += 1;
        if (script.includes("tail -n 35 /tmp/colab_forge_worker.log")) {
          return { exitCode: 0, stdout: "CUDA OOM during swap\n", stderr: "", durationMs: 1 };
        }
        return { exitCode: 1, stdout: "", stderr: "worker crashed", durationMs: 1 };
      });

      const startedAt = Date.now();
      const err = await orchestrator
        .ensureService("llm-serve", {
          params: { model: "Qwen/Qwen3-4B" },
        })
        .catch((e) => e);
      const elapsedMs = Date.now() - startedAt;

      expect(err).toBeInstanceOf(Error);
      expect(err.message).toContain("CUDA OOM during swap");
      // Must NOT hit the 5000ms IN_FLIGHT_ABORT_WAIT_MS self-deadlock!
      expect(elapsedMs).toBeLessThan(2000);
      expect(scriptCalls).toBe(2);
      expect(orchestrator.listSessions()).toHaveLength(0);
    } finally {
      vi.restoreAllMocks();
      await orchestrator.shutdown();
    }
  });

  it("never calls runRemoteScript concurrently while SSH tunnel is open during waitForHealth, and closes tunnel before fetching log on timeout", async () => {
    const provider = new MockComputeProvider({ initialBalanceCu: 500 });
    let tunnelOpenDuringLogTail: boolean | undefined;
    let openTunnelHandle: { isOpen: () => boolean; close: () => Promise<void> } | undefined;

    vi.spyOn(provider, "openTunnel").mockImplementation(async (sessionName, remotePort) => {
      let open = true;
      const handle = {
        sessionName,
        localHost: "127.0.0.1",
        localPort: 1, // unreachable port -> health checks fail until timeout
        remotePort,
        url: "http://127.0.0.1:1",
        isOpen: () => open,
        close: async () => {
          open = false;
        },
      };
      openTunnelHandle = handle;
      return handle;
    });

    const runScriptSpy = vi
      .spyOn(provider, "runRemoteScript")
      .mockImplementation(async (_session, script) => {
        if (script.includes("tail -n")) {
          tunnelOpenDuringLogTail = openTunnelHandle?.isOpen();
          return { exitCode: 0, stdout: "model still loading\n", stderr: "", durationMs: 1 };
        }
        return { exitCode: 0, stdout: "started\n", stderr: "", durationMs: 1 };
      });

    const registry = await createDefaultRecipeRegistry({
      userRecipesDir: path.join(tmpDir, "no-user-recipes"),
    });
    const stateStore = new StateStore({ stateDir });
    await stateStore.init();
    const costGuard = new CostGuard(provider);
    const orchestrator = new Orchestrator({
      provider,
      registry,
      costGuard,
      stateStore,
      runsDir,
      outputsDir,
      healthPollIntervalMs: 25,
      healthTimeoutMs: 120,
    });

    try {
      await expect(orchestrator.ensureService("voice-tts")).rejects.toThrow(
        /health check timed out[\s\S]*model still loading/i,
      );
      expect(tunnelOpenDuringLogTail).toBe(false);
      // Only 2 runRemoteScript calls: boot + post-close log tail (zero concurrent liveness probes)
      expect(runScriptSpy).toHaveBeenCalledTimes(2);
    } finally {
      vi.restoreAllMocks();
      await orchestrator.shutdown();
    }
  });

  it("enforces extendSession <= 3600s and sends extraSeconds/extendUntilEpochSec to /_watchdog/touch", async () => {
    const { provider, orchestrator } = await buildHarness();
    try {
      const session = await orchestrator.ensureService("voice-tts", { idleTimeoutSec: 60 });
      expect(() => orchestrator.extendSession(session.name, 7200)).toThrow(InvalidRequestError);
      expect(() => orchestrator.extendSession(session.name, -10)).toThrow(InvalidRequestError);

      const extended = orchestrator.extendSession(session.name, 900);
      expect(extended?.idleDeadlineAt).toBeTruthy();

      // Wait briefly for async fire-and-forget /_watchdog/touch POST to reach mock tunnel server
      await new Promise((resolve) => setTimeout(resolve, 60));
      expect(provider.watchdogTouchCalls.length).toBeGreaterThanOrEqual(1);
      const lastTouch = provider.watchdogTouchCalls[provider.watchdogTouchCalls.length - 1]!;
      expect(lastTouch.body.extraSeconds).toBe(900);
      expect(typeof lastTouch.body.extendUntilEpochSec).toBe("number");
    } finally {
      await orchestrator.shutdown();
    }
  });

  it("resolves default image-flux activeModel, hot-swaps on configKey mismatch, re-provisions on gpuPreferences mismatch, and restarts watchdog on policy update", async () => {
    const { provider, orchestrator } = await buildHarness();
    try {
      // image-flux booted without explicit model resolves ungated Z-Image-Turbo default on L4 (23 GB)
      const img = await orchestrator.ensureService("image-flux");
      expect(img.activeModel).toBe("Tongyi-MAI/Z-Image-Turbo");
      expect(provider.provisionCalls).toHaveLength(1);

      orchestrator.beginServiceRequest(img.name);
      orchestrator.endServiceRequest(img.name);

      // Requesting sdxl-turbo hot-swaps on same VM instead of ignoring mismatch
      const swappedImg = await orchestrator.ensureService("image-flux", {
        params: { model: "stabilityai/sdxl-turbo" },
      });
      expect(swappedImg.name).toBe(img.name);
      expect(swappedImg.activeModel).toBe("stabilityai/sdxl-turbo");
      expect(provider.provisionCalls).toHaveLength(1);

      // Changing non-model configKey (computeType on whisper-stt) triggers hot-swap
      const stt1 = await orchestrator.ensureService("whisper-stt", {
        params: { model: "small", computeType: "float16" },
      });
      orchestrator.beginServiceRequest(stt1.name);
      orchestrator.endServiceRequest(stt1.name);
      const stt2 = await orchestrator.ensureService("whisper-stt", {
        params: { model: "small", computeType: "int8" },
      });
      expect(stt2.name).toBe(stt1.name);
      expect(stt2.configKey).not.toBe(stt1.configKey);

      // Explicit gpuPreferences mismatch tears down and re-provisions on requested GPU
      orchestrator.beginServiceRequest(stt2.name);
      orchestrator.endServiceRequest(stt2.name);
      const sttL4 = await orchestrator.ensureService("whisper-stt", {
        gpuPreferences: ["L4"],
        params: { model: "small", computeType: "int8" },
      });
      expect(sttL4.gpu).toBe("L4");
      expect(sttL4.name).not.toBe(stt2.name);

      // hotSwapService re-checks CostGuard before swapping
      orchestrator.beginServiceRequest(sttL4.name);
      orchestrator.endServiceRequest(sttL4.name);
      provider.setBalance(1);
      await expect(
        orchestrator.ensureService("whisper-stt", {
          params: { model: "base", computeType: "int8" },
        }),
      ).rejects.toThrow(CostGuardError);
      provider.setBalance(500);

      // updatePolicy adjusts watchdog interval when defaultServiceIdleSec drops below 60s
      orchestrator.startWatchdog();
      expect(orchestrator.getWatchdogIntervalMs()).toBe(15_000);
      await orchestrator.updatePolicy({ defaultServiceIdleSec: 20 });
      expect(orchestrator.getWatchdogIntervalMs()).toBe(4_000);
    } finally {
      await orchestrator.shutdown();
    }
  });

  it("enforces CostGuard safe policy bounds, blocks idleTimeoutSec=0 without opt-in, and prevents concurrent provisioning race past balanceFloorCu", async () => {
    const provider = new MockComputeProvider({ initialBalanceCu: 11.5 });
    const { costGuard, orchestrator } = await buildHarness({
      provider,
      balanceFloorCu: 10,
      maxSessionCu: 25,
    });

    try {
      // Disallows idleTimeoutSec: 0 and out-of-bounds policy unless COLAB_FORGE_ALLOW_UNSAFE_POLICY=1
      expect(() => costGuard.updatePolicy({ defaultServiceIdleSec: 0 })).toThrow(
        PolicyValidationError,
      );
      await expect(orchestrator.ensureService("voice-tts", { idleTimeoutSec: 0 })).rejects.toThrow(
        PolicyValidationError,
      );
      expect(() => costGuard.updatePolicy({ maxSessionCu: 100_000 })).toThrow();

      // Opt-in allows defaultServiceIdleSec: 0
      process.env.COLAB_FORGE_ALLOW_UNSAFE_POLICY = "1";
      try {
        expect(costGuard.updatePolicy({ defaultServiceIdleSec: 0 }).defaultServiceIdleSec).toBe(0);
      } finally {
        delete process.env.COLAB_FORGE_ALLOW_UNSAFE_POLICY;
      }
      costGuard.updatePolicy({ defaultServiceIdleSec: 600 });

      // Concurrent provision race test: balance=11.5, floor=10, L4=2.33 CU/hr.
      // First provision reserves 2.33 CU; second concurrent provision sees 11.5 - 2.33 = 9.17 <= 10 -> rejected!
      const origProvision = provider.provision.bind(provider);
      vi.spyOn(provider, "provision").mockImplementation(async (name, gpus, opts) => {
        await new Promise((resolve) => setTimeout(resolve, 40));
        return origProvision(name, gpus, opts);
      });

      const results = await Promise.allSettled([
        orchestrator.ensureService("image-flux", { gpuPreferences: ["L4"] }),
        orchestrator.ensureService("video-gen", { gpuPreferences: ["L4"] }),
      ]);
      const fulfilled = results.filter((r) => r.status === "fulfilled");
      const rejected = results.filter((r) => r.status === "rejected");
      expect(fulfilled).toHaveLength(1);
      expect(rejected).toHaveLength(1);
      expect((rejected[0] as PromiseRejectedResult).reason).toBeInstanceOf(CostGuardError);
    } finally {
      vi.restoreAllMocks();
      await orchestrator.shutdown();
    }
  });

  it("scales StateStore with summaries, active-job count, terminal eviction (>200), compact JSON, debounced writes, and capped job metrics", async () => {
    const store = new StateStore({ stateDir, debounceMs: 50 });
    await store.init();

    // Create 205 terminal jobs + 2 active jobs -> terminal jobs evicted down to 200
    const baseMs = Date.now() - 300_000;
    for (let i = 0; i < 205; i += 1) {
      const ts = new Date(baseMs + i * 1000).toISOString();
      const job: JobRecord = {
        jobId: `term-${String(i).padStart(3, "0")}`,
        recipeId: "train-script",
        state: "completed",
        params: { entrypoint: "train.py" },
        metrics: [{ step: 1, loss: 0.5, timestamp: ts }],
        latestMetrics: { step: 1, loss: 0.5, timestamp: ts },
        progress: 1,
        artifactsDir: path.join(runsDir, `term-${i}`),
        createdAt: ts,
        updatedAt: ts,
        finishedAt: ts,
        logs: [{ timestamp: ts, stream: "stdout", line: "done" }],
      };
      await store.saveJob(job, { immediate: false });
    }
    for (let i = 0; i < 2; i += 1) {
      const ts = new Date(baseMs + (210 + i) * 1000).toISOString();
      await store.saveJob(
        {
          jobId: `active-${i}`,
          recipeId: "train-script",
          state: "running",
          params: { entrypoint: "train.py" },
          metrics: [{ step: 2, loss: 0.4, timestamp: ts }],
          latestMetrics: { step: 2, loss: 0.4, timestamp: ts },
          progress: 0.5,
          artifactsDir: path.join(runsDir, `active-${i}`),
          createdAt: ts,
          updatedAt: ts,
          logs: [{ timestamp: ts, stream: "stdout", line: "running" }],
        },
        { immediate: true },
      );
    }

    expect(store.countActiveJobs()).toBe(2);
    expect(store.listJobs()).toHaveLength(202); // 200 terminal + 2 active
    expect(store.getJob("term-000")).toBeUndefined(); // oldest evicted
    expect(store.getJob("term-204")).toBeDefined();

    // Summaries omit bulky logs/metrics while keeping counts & latestMetrics; getJob retains full data
    const summaries = store.listJobSummaries(5);
    expect(summaries).toHaveLength(5);
    expect(summaries[0]!.logs).toEqual([]);
    expect(summaries[0]!.metrics).toEqual([]);
    expect(summaries[0]!.logCount).toBe(1);
    expect(summaries[0]!.metricsCount).toBe(1);
    expect(summaries[0]!.latestMetrics?.step).toBe(2);

    const fullJob = store.getJob("active-1");
    expect(fullJob?.logs).toHaveLength(1);
    expect(fullJob?.metrics).toHaveLength(1);

    // Compact JSON persisted (no pretty-print newlines/indentation inside array)
    const rawDisk = await readFile(path.join(stateDir, "jobs.json"), "utf8");
    expect(rawDisk.trim().includes("\n  ")).toBe(false);

    // appendCappedMetric caps at 2000 while preserving first and latest points
    const metrics: JobMetricPoint[] = [];
    for (let step = 1; step <= 2500; step += 1) {
      appendCappedMetric(
        metrics,
        { step, loss: 1 / step, timestamp: new Date().toISOString() },
        2000,
      );
    }
    expect(metrics.length).toBeLessThanOrEqual(2000);
    expect(metrics[0]!.step).toBe(1);
    expect(metrics[metrics.length - 1]!.step).toBe(2500);
  });

  it("transitions finished keepAlive jobs to idle auto-stop, caps stacked extendSession at 24h, and reads version from getAppVersion()", async () => {
    const provider = new MockComputeProvider({
      initialBalanceCu: 500,
      simulateTrainingSteps: 2,
      stepDelayMs: 5,
    });
    const { orchestrator } = await buildHarness({ provider });

    try {
      // Finished keepAlive: true job transitions to defaultServiceIdleSec (600s) and auto-stops past deadline
      const job = await orchestrator.submitJob(
        "train-script",
        { entrypoint: "examples/tiny_train.py" },
        { keepAlive: true },
      );
      const done = await orchestrator.waitForJob(job.jobId);
      expect(done.state).toBe("completed");
      const kept = orchestrator.getSession(done.sessionName!);
      expect(kept).toBeDefined();
      expect(kept?.idleTimeoutSec).toBe(600);
      expect(kept?.stage).toBe("idle");
      expect(kept?.idleDeadlineAt).toBeTruthy();

      const keptDeadlineMs = Date.parse(kept!.idleDeadlineAt!);
      const stopped = await orchestrator.runIdleCheck(keptDeadlineMs + 5_000);
      expect(stopped).toEqual([done.sessionName!]);
      expect(provider.stopCalls).toContain(done.sessionName!);

      // Stacked extendSession() caps deadline at now + 24h (86400s)
      const svc = await orchestrator.ensureService("voice-tts", { idleTimeoutSec: 600 });
      let latest = svc;
      for (let i = 0; i < 30; i += 1) {
        latest = orchestrator.extendSession(svc.name, 3600)!;
      }
      const nowMs = Date.now();
      const cappedDeadlineMs = Date.parse(latest.idleDeadlineAt!);
      expect(cappedDeadlineMs - nowMs).toBeLessThanOrEqual(86_400_000 + 2_000);
      expect(cappedDeadlineMs - nowMs).toBeGreaterThanOrEqual(86_300_000);

      // getStatus() uses package.json version via getAppVersion()
      const pkg = JSON.parse(
        await readFile(path.resolve(process.cwd(), "package.json"), "utf8"),
      ) as { version: string };
      const status = await orchestrator.getStatus();
      expect(status.version).toBe(pkg.version);
    } finally {
      await orchestrator.shutdown();
    }
  });

  it("streams redacted live worker logs via getSessionLogs() with clamping & 404 handling", async () => {
    const provider = new MockComputeProvider({ initialBalanceCu: 500 });
    const secretsStore = new SecretsStore(path.join(tmpDir, "config"));
    await secretsStore.load();
    await secretsStore.set("MY_CUSTOM_KEY", "TopSecretWorkerToken999");

    const registry = await createDefaultRecipeRegistry({
      userRecipesDir: path.join(tmpDir, "no-user-recipes"),
    });
    const stateStore = new StateStore({ stateDir });
    await stateStore.init();
    const orchestrator = new Orchestrator({
      provider,
      registry,
      costGuard: new CostGuard(provider),
      stateStore,
      secretsStore,
      runsDir,
      outputsDir,
      healthPollIntervalMs: 25,
      healthTimeoutMs: 5_000,
    });

    try {
      await expect(orchestrator.getSessionLogs("nonexistent")).rejects.toBeInstanceOf(
        NotFoundError,
      );

      const session = await orchestrator.ensureService("voice-tts");
      provider.setMockWorkerLogs(session.name, [
        "line 1: boot",
        "line 2: leaked TopSecretWorkerToken999",
        "line 3: hf_SuperSecretTokenValue123456",
        "line 4: ready",
      ]);

      const result = await orchestrator.getSessionLogs(session.name, 2);
      expect(result.sessionName).toBe(session.name);
      expect(result.truncated).toBe(true);
      expect(result.lines).toHaveLength(2);
      expect(result.lines[0]).not.toContain("SuperSecretTokenValue");
      expect(result.lines[0]).toContain("hf_[REDACTED]");
      expect(result.lines[1]).toBe("line 4: ready");

      const full = await orchestrator.getSessionLogs(session.name, 999);
      expect(full.truncated).toBe(false);
      expect(full.lines[1]).not.toContain("TopSecretWorkerToken999");
      expect(full.lines[1]).toContain("[REDACTED]");
    } finally {
      await orchestrator.shutdown();
    }
  });

  it("persists active sessions to state/sessions.json and re-attaches live healthy services on init()", async () => {
    const provider = new MockComputeProvider({ initialBalanceCu: 500 });
    const { orchestrator: orch1 } = await buildHarness({
      provider,
      stopOnDaemonExit: false,
    });

    const booted = await orch1.ensureService("llm-serve", {
      params: { model: "LiquidAI/LFM2.5-1.2B-Instruct" },
      idleTimeoutSec: 300,
    });
    const extended = orch1.extendSession(booted.name, 600)!;
    await orch1.shutdown();

    // Verify VM is still alive on provider and session persisted on disk
    expect((await provider.listSessions()).some((s) => s.name === booted.name)).toBe(true);

    // Boot a brand-new StateStore + Orchestrator against the same stateDir & provider
    const stateStore2 = new StateStore({ stateDir });
    await stateStore2.init();
    // Also seed a stale dead session that no longer exists on provider
    await stateStore2.saveSession({
      ...extended,
      name: "cf-gone-session",
    });

    const registry2 = await createDefaultRecipeRegistry({
      userRecipesDir: path.join(tmpDir, "no-user-recipes"),
    });
    const orch2 = new Orchestrator({
      provider,
      registry: registry2,
      costGuard: new CostGuard(provider),
      stateStore: stateStore2,
      runsDir,
      outputsDir,
      healthPollIntervalMs: 25,
      healthTimeoutMs: 5_000,
    });

    try {
      await orch2.init();
      const restored = orch2.getSession(booted.name);
      expect(restored).toBeDefined();
      expect(restored?.status).toBe("ready");
      expect(restored?.activeModel).toBe("LiquidAI/LFM2.5-1.2B-Instruct");
      expect(restored?.idleDeadlineAt).toBe(extended.idleDeadlineAt);
      expect(restored?.configKey).toBe(extended.configKey);
      // Restored session is tracked (NOT an orphan), and gone session was pruned
      expect(orch2.getOrphans()).toEqual([]);
      expect(stateStore2.listPersistedSessions().map((s) => s.name)).toEqual([booted.name]);
    } finally {
      await orch2.shutdown();
    }
  });

  it("writes /tmp/colab_forge_watchdog_deadline over SSH when extendSession() hits 404 on vLLM", async () => {
    const provider = new MockComputeProvider({ initialBalanceCu: 500 });
    // Spin up a mock server that returns 200 on /health but 404 on /_watchdog/touch (like vLLM)
    const vllmServer = http.createServer((req, res) => {
      if (req.url === "/health") {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end('{"status":"ok"}');
        return;
      }
      res.writeHead(404, { "Content-Type": "application/json" });
      res.end('{"detail":"Not Found"}');
    });
    const port = await new Promise<number>((resolve) => {
      vllmServer.listen(0, "127.0.0.1", () => {
        const addr = vllmServer.address();
        resolve(typeof addr === "object" && addr ? addr.port : 0);
      });
    });

    vi.spyOn(provider, "openTunnel").mockImplementation(async (sessionName, remotePort) => ({
      sessionName,
      localHost: "127.0.0.1",
      localPort: port,
      remotePort,
      url: `http://127.0.0.1:${port}`,
      isOpen: () => true,
      close: async () => undefined,
    }));

    const { orchestrator } = await buildHarness({ provider });
    try {
      const session = await orchestrator.ensureService("llm-serve");
      orchestrator.extendSession(session.name, 900);
      await new Promise((resolve) => setTimeout(resolve, 100));

      expect(provider.deadlineWrites).toHaveLength(1);
      expect(provider.deadlineWrites[0]?.sessionName).toBe(session.name);
      expect(provider.deadlineWrites[0]?.script).toContain("/tmp/colab_forge_watchdog_deadline");
    } finally {
      vi.restoreAllMocks();
      await orchestrator.shutdown();
      await new Promise<void>((resolve) => vllmServer.close(() => resolve()));
    }
  });

  it("uploads LoRA adapter for llm-serve, hot-swaps on loraPath change, and acknowledges LoRA in mock chat", async () => {
    const { provider, orchestrator } = await buildHarness();
    const adapterDir = path.join(tmpDir, "lora-adapter-dir");
    await mkdir(adapterDir, { recursive: true });
    await writeFile(path.join(adapterDir, "adapter_config.json"), '{"peft_type":"LORA"}\n', "utf8");

    try {
      const base = await orchestrator.ensureService("llm-serve", {
        params: { model: "LiquidAI/LFM2.5-1.2B-Instruct" },
      });
      orchestrator.beginServiceRequest(base.name);
      orchestrator.endServiceRequest(base.name);

      // Switching to LoRA adapter hot-swaps on same VM and uploads adapter dir
      const withLora = await orchestrator.ensureService("llm-serve", {
        params: {
          model: "LiquidAI/LFM2.5-1.2B-Instruct",
          loraPath: adapterDir,
          loraName: "lora-demo",
        },
      });
      expect(withLora.name).toBe(base.name);
      expect(withLora.configKey).not.toBe(base.configKey);
      expect(
        provider.uploadedPaths.some((u) => u.remotePath === "/content/colab-forge/lora/lora-demo"),
      ).toBe(true);

      const chatRes = await fetch(`${withLora.endpoint}/v1/chat/completions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "lora-demo",
          messages: [{ role: "user", content: "hi" }],
        }),
      });
      const chatJson = (await chatRes.json()) as {
        choices: Array<{ message: { content: string } }>;
      };
      expect(chatJson.choices[0]?.message.content).toContain("LoRA: lora-demo");

      // Clearing loraPath back to base model MUST trigger hot-swap to un-adapted model
      orchestrator.beginServiceRequest(withLora.name);
      orchestrator.endServiceRequest(withLora.name);
      const cleared = await orchestrator.ensureService("llm-serve", {
        params: { model: "LiquidAI/LFM2.5-1.2B-Instruct" },
      });
      expect(cleared.name).toBe(base.name);
      expect(cleared.configKey).toBe(base.configKey);

      const baseChatRes = await fetch(`${cleared.endpoint}/v1/chat/completions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "LiquidAI/LFM2.5-1.2B-Instruct",
          messages: [{ role: "user", content: "hi" }],
        }),
      });
      const baseChatJson = (await baseChatRes.json()) as {
        choices: Array<{ message: { content: string } }>;
      };
      expect(baseChatJson.choices[0]?.message.content).not.toContain("LoRA:");
    } finally {
      await orchestrator.shutdown();
    }
  });

  it("emits mock LoRA adapter artifacts for train-sft-lora jobs and filters blank tqdm lines", async () => {
    const provider = new MockComputeProvider({
      initialBalanceCu: 500,
      simulateTrainingSteps: 2,
      stepDelayMs: 5,
    });
    const origRun = provider.runRemoteScript.bind(provider);
    vi.spyOn(provider, "runRemoteScript").mockImplementation(async (sessionName, script, opts) => {
      if (script.includes("colab_forge_sft_lora.py")) {
        opts?.onStdout?.("   ");
        opts?.onStdout?.("\t");
        // Trailing summary event without loss must be ignored by parseSftLoraProgressLine
        opts?.onStdout?.(JSON.stringify({ event: "step", step: 2, max_steps: 2, epoch: 1.0 }));
      }
      return origRun(sessionName, script, opts);
    });

    const { orchestrator } = await buildHarness({ provider });
    try {
      const job = await orchestrator.submitJob("train-sft-lora", {
        dataset: "yahma/alpaca-cleaned",
        maxSteps: 2,
      });
      const done = await orchestrator.waitForJob(job.jobId);
      expect(done.state).toBe("completed");
      // Blank stdout lines filtered out
      expect((done.logs ?? []).every((l) => l.line.trim().length > 0)).toBe(true);
      // Every recorded metric point has a finite loss
      expect(done.metrics.length).toBeGreaterThanOrEqual(2);
      expect(done.metrics.every((m) => typeof m.loss === "number")).toBe(true);

      const artifacts = await orchestrator.listJobArtifacts(job.jobId);
      expect(artifacts.isLoraAdapter).toBe(true);
      expect(artifacts.files.map((f) => f.path)).toContain("output/adapter/adapter_config.json");
      expect(artifacts.files.map((f) => f.path)).toContain(
        "output/adapter/adapter_model.safetensors",
      );
    } finally {
      vi.restoreAllMocks();
      await orchestrator.shutdown();
    }
  });

  it("retries worker startup up to 3x on SSH 429, retries openTunnel once on TUNNEL_FAILED, and syncs activeModel from /health", async () => {
    const provider = new MockComputeProvider({ initialBalanceCu: 500 });
    const healthServer = http.createServer((req, res) => {
      if (req.url === "/health") {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ status: "ok", model: "Tongyi-MAI/Z-Image-Turbo" }));
        return;
      }
      res.writeHead(404);
      res.end();
    });
    const port = await new Promise<number>((resolve) => {
      healthServer.listen(0, "127.0.0.1", () => {
        const addr = healthServer.address();
        resolve(typeof addr === "object" && addr ? addr.port : 0);
      });
    });

    let scriptAttempts = 0;
    const origRun = provider.runRemoteScript.bind(provider);
    vi.spyOn(provider, "runRemoteScript").mockImplementation(async (sessionName, script, opts) => {
      scriptAttempts += 1;
      if (scriptAttempts <= 3) {
        return {
          exitCode: 255,
          stdout: "",
          stderr: "[colab] Already-active SSH session (HTTP 429): another colab ssh is connected",
          durationMs: 1,
        };
      }
      return origRun(sessionName, script, opts);
    });

    let tunnelAttempts = 0;
    vi.spyOn(provider, "openTunnel").mockImplementation(async (sessionName, remotePort) => {
      tunnelAttempts += 1;
      if (tunnelAttempts === 1) {
        throw new ProviderError("Timed out waiting for SSH tunnel", {
          code: "TUNNEL_FAILED",
          retryable: true,
        });
      }
      return {
        sessionName,
        localHost: "127.0.0.1",
        localPort: port,
        remotePort,
        url: `http://127.0.0.1:${port}`,
        isOpen: () => true,
        close: async () => undefined,
      };
    });

    const { orchestrator } = await buildHarness({ provider });
    try {
      const session = await orchestrator.ensureService("image-flux", {
        gpuPreferences: ["L4"],
      });
      expect(scriptAttempts).toBe(4); // 1 initial + 3 retries
      expect(tunnelAttempts).toBe(2); // 1 initial + 1 retry
      expect(session.activeModel).toBe("Tongyi-MAI/Z-Image-Turbo");
    } finally {
      vi.restoreAllMocks();
      await orchestrator.shutdown();
      await new Promise<void>((resolve) => healthServer.close(() => resolve()));
    }
  });

  it("waitForHealth fails fast on colab-cli when remote worker PID dies (OOM/crash) with worker log tail", async () => {
    const provider = new MockComputeProvider({ initialBalanceCu: 500 });
    Object.defineProperty(provider, "name", { value: "colab-cli", configurable: true });

    // Local server that always returns 503 so /health never succeeds
    const deadHealthServer = http.createServer((_req, res) => {
      res.writeHead(503);
      res.end("not ready");
    });
    const port = await new Promise<number>((resolve) => {
      deadHealthServer.listen(0, "127.0.0.1", () => {
        const addr = deadHealthServer.address();
        resolve(typeof addr === "object" && addr ? addr.port : 0);
      });
    });

    vi.spyOn(provider, "openTunnel").mockImplementation(async (sessionName, remotePort) => ({
      sessionName,
      localHost: "127.0.0.1",
      localPort: port,
      remotePort,
      url: `http://127.0.0.1:${port}`,
      isOpen: () => true,
      close: async () => undefined,
    }));

    const origRun = provider.runRemoteScript.bind(provider);
    vi.spyOn(provider, "runRemoteScript").mockImplementation(async (sessionName, script, opts) => {
      if (script.includes("colab_forge_worker.pid") && script.includes("echo DEAD")) {
        return { exitCode: 0, stdout: "DEAD\n", stderr: "", durationMs: 1 };
      }
      if (script.includes("tail -n 35 /tmp/colab_forge_worker.log")) {
        return {
          exitCode: 0,
          stdout: "RuntimeError: Model requires >=20 GB RAM (L4/A100/G4)\n",
          stderr: "",
          durationMs: 1,
        };
      }
      return origRun(sessionName, script, opts);
    });

    const registry = await createDefaultRecipeRegistry({
      userRecipesDir: path.join(tmpDir, "no-user-recipes"),
    });
    const stateStore = new StateStore({ stateDir });
    await stateStore.init();
    const orchestrator = new Orchestrator({
      provider,
      registry,
      costGuard: new CostGuard(provider),
      stateStore,
      runsDir,
      outputsDir,
      healthPollIntervalMs: 15,
      healthTimeoutMs: 15_000,
      workerLivenessCheckIntervalMs: 30,
    });

    try {
      const t0 = Date.now();
      const caught = await orchestrator.ensureService("image-flux").catch((e: unknown) => e);
      expect(caught).toBeInstanceOf(Error);
      const msg = (caught as Error).message;
      // Clean extracted RuntimeError headline must appear FIRST, before Technical Log delimiter
      expect(msg.startsWith("RuntimeError: Model requires >=20 GB RAM (L4/A100/G4)")).toBe(true);
      expect(msg).toContain(TECHNICAL_LOG_DELIMITER);
      // Must fail fast well under the 15s healthTimeoutMs (accounts for colab-cli 1.5s pre-tunnel pause)
      expect(Date.now() - t0).toBeLessThan(5_000);
    } finally {
      vi.restoreAllMocks();
      await orchestrator.shutdown();
      await new Promise<void>((resolve) => deadHealthServer.close(() => resolve()));
    }
  });

  it("filters out undersized T4 before provisioning heavy models and extracts clean 1-line worker errors", async () => {
    // 1. Pre-provision GPU filtering unit checks
    expect(
      filterCompatibleGpuPreferences(["L4", "A100", "G4", "T4"], "Tongyi-MAI/Z-Image-Turbo").gpus,
    ).toEqual(["L4", "A100", "G4"]);
    expect(
      filterCompatibleGpuPreferences(["L4", "A100", "G4", "T4"], "black-forest-labs/FLUX.2-dev")
        .gpus,
    ).toEqual(["L4", "A100", "G4"]);
    expect(
      filterCompatibleGpuPreferences(["L4", "A100", "G4", "T4"], "stabilityai/sdxl-turbo").gpus,
    ).toEqual(["L4", "A100", "G4", "T4"]);
    expect(
      filterCompatibleGpuPreferences(["G4", "A100", "L4", "T4"], "Qwen/Qwen3-8B").gpus,
    ).toEqual(["G4", "A100", "L4", "T4"]);
    expect(
      filterCompatibleGpuPreferences(["G4", "A100", "L4", "T4"], "Qwen/Qwen2.5-7B-Instruct").gpus,
    ).toEqual(["G4", "A100", "L4"]);

    // 2. When L4/A100/G4 are all busy for FLUX.2-dev, Orchestrator MUST NOT fall back to T4 and surfaces crisp error
    const busyProvider = new MockComputeProvider({
      initialBalanceCu: 500,
      busyGpus: ["L4", "A100", "G4"],
    });
    const { orchestrator } = await buildHarness({ provider: busyProvider });
    try {
      await expect(
        orchestrator.ensureService("image-flux", {
          params: { model: "black-forest-labs/FLUX.2-dev" },
        }),
      ).rejects.toThrow(
        /No compatible GPU \(L4, A100, G4\) is currently available on Colab for black-forest-labs\/FLUX\.2-dev\. Retry shortly or switch to a T4-compatible model\./,
      );
      expect(busyProvider.provisionCalls).toHaveLength(1);
      expect(busyProvider.provisionCalls[0]?.gpuPreferences).toEqual(["L4", "A100", "G4"]);
    } finally {
      await orchestrator.shutdown();
    }

    // 3. extractCleanWorkerError strips FutureWarning/traceback noise and promotes root cause before delimiter
    const noisyLog = [
      "/usr/local/lib/python3.13/site-packages/diffusers/foo.py:10: FutureWarning: deprecated",
      "warnings.warn('old api')",
      "[colab-forge] ERROR: Model black-forest-labs/FLUX.2-dev requires >=20 GB RAM (L4/A100/G4).",
      "Traceback (most recent call last):",
      '  File "/tmp/colab_forge_image_worker.py", line 42, in <module>',
      "RuntimeError: Model black-forest-labs/FLUX.2-dev requires >=20 GB RAM (L4/A100/G4).",
    ].join("\n");
    const extracted = extractCleanWorkerError(noisyLog, "Generic fallback");
    expect(
      extracted.startsWith("Model black-forest-labs/FLUX.2-dev requires >=20 GB RAM (L4/A100/G4)."),
    ).toBe(true);
    expect(extracted).toContain(TECHNICAL_LOG_DELIMITER);

    const oomExtracted = extractCleanWorkerError(
      "torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB",
      "Generic fallback",
    );
    expect(oomExtracted.startsWith("GPU ran out of memory (CUDA OOM).")).toBe(true);

    const gatedExtracted = extractCleanWorkerError(
      "huggingface_hub.errors.GatedRepoError: 401 Client Error: Cannot access gated repo",
      "Generic fallback",
    );
    expect(gatedExtracted).toMatch(/^This Hugging Face model requires access approval/);
  });

  it("lists job artifacts, detects LoRA adapters, and safely resolves files while blocking traversal & symlinks", async () => {
    const { stateStore, orchestrator } = await buildHarness();
    const jobDir = path.join(runsDir, "job-art-1");
    const adapterDir = path.join(jobDir, "output", "adapter");
    await mkdir(adapterDir, { recursive: true });
    await writeFile(path.join(adapterDir, "adapter_config.json"), '{"peft_type":"LORA"}\n', "utf8");
    await writeFile(path.join(jobDir, "output", "metrics.json"), '{"loss":0.2}\n', "utf8");

    const outsideSecret = path.join(tmpDir, "outside-secret.txt");
    await writeFile(outsideSecret, "TOP_SECRET", "utf8");
    await symlink(outsideSecret, path.join(jobDir, "output", "leak.txt"));

    const now = new Date().toISOString();
    await stateStore.saveJob({
      jobId: "job-art-1",
      recipeId: "train-sft-lora",
      state: "completed",
      params: { dataset: "tatsu-lab/alpaca" },
      metrics: [],
      artifactsDir: jobDir,
      createdAt: now,
      updatedAt: now,
    });

    try {
      const listed = await orchestrator.listJobArtifacts("job-art-1");
      expect(listed.jobId).toBe("job-art-1");
      expect(listed.isLoraAdapter).toBe(true);
      expect(listed.files.map((f) => f.path)).toEqual([
        "output/adapter/adapter_config.json",
        "output/metrics.json",
      ]);

      const resolved = await orchestrator.resolveJobArtifactFile(
        "job-art-1",
        "output/metrics.json",
      );
      expect(resolved.fileName).toBe("metrics.json");
      expect(resolved.sizeBytes).toBeGreaterThan(0);
      expect(resolved.realPath).toBe(await realpath(path.join(jobDir, "output", "metrics.json")));

      // Traversal & symlink attempts must be refused with 400 InvalidRequestError
      await expect(
        orchestrator.resolveJobArtifactFile("job-art-1", "../outside-secret.txt"),
      ).rejects.toBeInstanceOf(InvalidRequestError);
      await expect(
        orchestrator.resolveJobArtifactFile("job-art-1", "output/leak.txt"),
      ).rejects.toBeInstanceOf(InvalidRequestError);
      await expect(
        orchestrator.resolveJobArtifactFile("job-art-1", "/etc/passwd"),
      ).rejects.toBeInstanceOf(InvalidRequestError);
      await expect(
        orchestrator.resolveJobArtifactFile("job-art-1", "output/nope.bin"),
      ).rejects.toBeInstanceOf(NotFoundError);
      await expect(orchestrator.listJobArtifacts("unknown-job")).rejects.toBeInstanceOf(
        NotFoundError,
      );
    } finally {
      await orchestrator.shutdown();
    }
  });

  it("re-provisions a replacement VM when a freshly provisioned job VM fails SSH upload with retryable SSH_FAILED", async () => {
    const provider = new MockComputeProvider({
      initialBalanceCu: 500,
      simulateTrainingSteps: 2,
      stepDelayMs: 5,
    });
    let uploadAttempts = 0;
    const origUpload = provider.uploadPath.bind(provider);
    vi.spyOn(provider, "uploadPath").mockImplementation(async (sess, local, remote) => {
      uploadAttempts += 1;
      if (uploadAttempts === 1) {
        throw new ProviderError(
          "Transfer pipeline failed (tar exit 0, ssh exit 255): Connection closed by UNKNOWN port 65535",
          { code: "SSH_FAILED", retryable: true },
        );
      }
      return origUpload(sess, local, remote);
    });

    const { orchestrator } = await buildHarness({ provider });

    try {
      const submitted = await orchestrator.submitJob("train-script", {
        entrypoint: "examples/tiny_train.py",
      });
      const finalJob = await orchestrator.waitForJob(submitted.jobId);

      expect(finalJob.state).toBe("completed");
      expect(uploadAttempts).toBe(2);
      expect(provider.provisionCalls).toHaveLength(2);
      expect(provider.provisionCalls[1]!.sessionName).toMatch(/-r2$/);
      // Both the unhealthy first VM and the replacement VM were cleanly stopped
      expect(provider.stopCalls).toHaveLength(2);
      expect(
        finalJob.logs?.some((l) =>
          /stopping unhealthy VM and provisioning a replacement/i.test(l.line),
        ),
      ).toBe(true);
    } finally {
      vi.restoreAllMocks();
      await orchestrator.shutdown();
    }
  });

  it("does NOT re-provision a replacement VM when SSH fails with non-retryable proxy 403", async () => {
    const provider = new MockComputeProvider({ initialBalanceCu: 500 });
    vi.spyOn(provider, "uploadPath").mockRejectedValue(
      new ProviderError("WebSocket upgrade blocked by proxy (HTTP 403).", {
        code: "SSH_FAILED",
        httpStatus: 403,
        retryable: false,
      }),
    );

    const { orchestrator } = await buildHarness({ provider });

    try {
      const submitted = await orchestrator.submitJob("train-script", {
        entrypoint: "examples/tiny_train.py",
      });
      const finalJob = await orchestrator.waitForJob(submitted.jobId);

      expect(finalJob.state).toBe("failed");
      expect(finalJob.error).toMatch(/WebSocket upgrade blocked by proxy/i);
      expect(provider.provisionCalls).toHaveLength(1);
      expect(provider.stopCalls).toHaveLength(1);
    } finally {
      vi.restoreAllMocks();
      await orchestrator.shutdown();
    }
  });

  it("stops the Colab VM when an SSH tunnel dies and retries via watchdog if stop fails transiently", async () => {
    const provider = new MockComputeProvider({ initialBalanceCu: 500 });
    let capturedOnDead: ((reason: string) => void) | undefined;
    const origOpenTunnel = provider.openTunnel.bind(provider);
    vi.spyOn(provider, "openTunnel").mockImplementation(
      async (sessionName, remotePort, localPort, opts) => {
        capturedOnDead = opts?.onDead;
        return origOpenTunnel(sessionName, remotePort, localPort, opts);
      },
    );

    const { orchestrator } = await buildHarness({ provider });
    try {
      // 1. Tunnel dies and provider.stop() succeeds immediately -> VM is stopped, not orphaned.
      const svc1 = await orchestrator.ensureService("voice-tts", { idleTimeoutSec: 60 });
      expect(capturedOnDead).toBeTypeOf("function");
      capturedOnDead!("reconnect_exhausted");
      await new Promise((resolve) => setTimeout(resolve, 40));

      expect(provider.stopCalls).toContain(svc1.name);
      expect((await provider.listSessions()).some((s) => s.name === svc1.name)).toBe(false);
      expect(orchestrator.listSessions()).toHaveLength(0);

      // 2. Tunnel dies and initial provider.stop() fails transiently -> watchdog retries and stops it.
      const svc2 = await orchestrator.ensureService("voice-tts", { idleTimeoutSec: 60 });
      vi.spyOn(provider, "stop").mockRejectedValueOnce(new Error("network offline"));
      capturedOnDead!("reconnect_exhausted");
      await new Promise((resolve) => setTimeout(resolve, 40));

      expect((await provider.listSessions()).some((s) => s.name === svc2.name)).toBe(true);
      const retried = await orchestrator.runIdleCheck(Date.now());
      expect(retried).toContain(svc2.name);
      expect((await provider.listSessions()).some((s) => s.name === svc2.name)).toBe(false);
      expect(orchestrator.listSessions()).toHaveLength(0);
    } finally {
      vi.restoreAllMocks();
      await orchestrator.shutdown();
    }
  });

  it("retries idle auto-stop and job teardown on subsequent watchdog ticks after transient provider.stop() failures", async () => {
    const provider = new MockComputeProvider({
      initialBalanceCu: 500,
      simulateTrainingSteps: 2,
      stepDelayMs: 5,
    });
    const { orchestrator } = await buildHarness({ provider });

    try {
      // 1. Service idle stop hits transient error -> next runIdleCheck() retries and succeeds.
      const svc = await orchestrator.ensureService("voice-tts", { idleTimeoutSec: 60 });
      const deadlineMs = Date.parse(svc.idleDeadlineAt!);
      vi.spyOn(provider, "stop").mockRejectedValueOnce(new Error("colab stop timed out"));

      const firstPass = await orchestrator.runIdleCheck(deadlineMs + 5_000);
      expect(firstPass).toEqual([]);
      expect((await provider.listSessions()).some((s) => s.name === svc.name)).toBe(true);

      const secondPass = await orchestrator.runIdleCheck(deadlineMs + 20_000);
      expect(secondPass).toEqual([svc.name]);
      expect((await provider.listSessions()).some((s) => s.name === svc.name)).toBe(false);

      // 2. Job teardown hits transient error -> next runIdleCheck() retries and stops the leaked VM.
      vi.spyOn(provider, "stop").mockRejectedValueOnce(
        new Error("Command timed out after 45000ms"),
      );
      const job = await orchestrator.submitJob("train-script", {
        entrypoint: "examples/tiny_train.py",
      });
      const done = await orchestrator.waitForJob(job.jobId);
      expect(done.state).toBe("completed");
      expect((await provider.listSessions()).some((s) => s.name === done.sessionName)).toBe(true);

      const reaped = await orchestrator.runIdleCheck(Date.now());
      expect(reaped).toContain(done.sessionName!);
      expect((await provider.listSessions()).some((s) => s.name === done.sessionName)).toBe(false);
    } finally {
      vi.restoreAllMocks();
      await orchestrator.shutdown();
    }
  });

  it("preserves idle auto-stop across daemon restarts for keepAlive jobs, interrupted jobs, and unreachable services", async () => {
    const provider = new MockComputeProvider({ initialBalanceCu: 500 });
    await provider.provision("cf-job-keepalive", ["L4"]);
    await provider.provision("cf-job-crashed", ["L4"]);
    await provider.provision("cf-voice-unreachable", ["T4"]);

    const nowMs = Date.now();
    const keepAliveDeadlineIso = new Date(nowMs + 120_000).toISOString();
    const svcDeadlineIso = new Date(nowMs + 180_000).toISOString();
    const stateStoreSeed = new StateStore({ stateDir });
    await stateStoreSeed.init();
    await stateStoreSeed.saveSession({
      name: "cf-job-keepalive",
      recipeId: "train-script",
      kind: "job",
      gpu: "L4",
      status: "ready",
      stage: "idle",
      localPort: 0,
      remotePort: 8090,
      startedAt: new Date(nowMs - 60_000).toISOString(),
      lastActivityAt: new Date(nowMs).toISOString(),
      idleTimeoutSec: 300,
      idleDeadlineAt: keepAliveDeadlineIso,
      estimatedCuSpent: 0,
      endpoint: null,
      urls: {},
    });
    await stateStoreSeed.saveSession({
      name: "cf-job-crashed",
      recipeId: "train-script",
      kind: "job",
      gpu: "L4",
      status: "ready",
      stage: "running",
      localPort: 0,
      remotePort: 8090,
      startedAt: new Date(nowMs - 60_000).toISOString(),
      lastActivityAt: new Date(nowMs).toISOString(),
      idleTimeoutSec: 0,
      estimatedCuSpent: 0,
      endpoint: null,
      urls: {},
    });
    await stateStoreSeed.saveSession({
      name: "cf-voice-unreachable",
      recipeId: "voice-tts",
      kind: "service",
      gpu: "T4",
      status: "ready",
      stage: "ready",
      localPort: 0,
      remotePort: 8091,
      startedAt: new Date(nowMs - 60_000).toISOString(),
      lastActivityAt: new Date(nowMs).toISOString(),
      idleTimeoutSec: 300,
      idleDeadlineAt: svcDeadlineIso,
      estimatedCuSpent: 0,
      endpoint: null,
      urls: {},
    });

    // Simulate unreachable tunnel on restart for cf-voice-unreachable.
    vi.spyOn(provider, "openTunnel").mockRejectedValueOnce(new Error("worker process exited"));

    const { orchestrator } = await buildHarness({ provider });
    try {
      await orchestrator.init();

      const kept = orchestrator.getSession("cf-job-keepalive");
      expect(kept?.idleTimeoutSec).toBe(300);
      expect(kept?.idleDeadlineAt).toBe(keepAliveDeadlineIso);

      const crashed = orchestrator.getSession("cf-job-crashed");
      expect(crashed?.idleTimeoutSec).toBe(600);
      expect(crashed?.idleDeadlineAt).toBeTruthy();

      const unreachable = orchestrator.getSession("cf-voice-unreachable");
      expect(unreachable?.idleTimeoutSec).toBe(300);
      expect(unreachable?.idleDeadlineAt).toBe(svcDeadlineIso);

      // Past keepAlive + service deadlines (at +200s): those two stop, crashed job (600s) stays alive.
      const firstBatch = await orchestrator.runIdleCheck(nowMs + 200_000);
      expect(firstBatch).toContain("cf-job-keepalive");
      expect(firstBatch).toContain("cf-voice-unreachable");
      expect(firstBatch).not.toContain("cf-job-crashed");

      // Past crashed job's default 600s idle timeout -> auto-stopped too.
      const secondBatch = await orchestrator.runIdleCheck(nowMs + 650_000);
      expect(secondBatch).toContain("cf-job-crashed");
      expect(orchestrator.listSessions()).toHaveLength(0);
    } finally {
      vi.restoreAllMocks();
      await orchestrator.shutdown();
    }
  });

  it("auto-reaps imported cf-* sessions, leaves external Colab runtimes untouched unless extended, and applies explicit idleTimeoutSec on warm ensureService", async () => {
    const provider = new MockComputeProvider({ initialBalanceCu: 500 });
    await provider.provision("gpu-t4-s-external-nb", ["T4"]);
    await provider.provision("cf-ghost-9999", ["L4"]);
    const { orchestrator } = await buildHarness({ provider });

    try {
      await orchestrator.syncProviderSessions(true);
      const ext = orchestrator.getSession("gpu-t4-s-external-nb");
      const ghost = orchestrator.getSession("cf-ghost-9999");
      expect(ext?.idleTimeoutSec).toBe(0);
      expect(ext?.idleDeadlineAt).toBeUndefined();
      expect(ghost?.idleTimeoutSec).toBe(600);
      expect(ghost?.idleDeadlineAt).toBeTruthy();

      // Past 600s: leaked cf-ghost-9999 is auto-stopped, external notebook stays alive!
      const nowMs = Date.now();
      const stopped = await orchestrator.runIdleCheck(nowMs + 700_000);
      expect(stopped).toEqual(["cf-ghost-9999"]);
      expect(orchestrator.getSession("gpu-t4-s-external-nb")).toBeDefined();

      // Extending an external adopted session activates its idle timeout & deadline.
      const extendedExt = orchestrator.extendSession("gpu-t4-s-external-nb", 120);
      expect(extendedExt?.idleTimeoutSec).toBe(120);
      expect(extendedExt?.idleDeadlineAt).toBeTruthy();
      const extDeadlineMs = Date.parse(extendedExt!.idleDeadlineAt!);
      expect(await orchestrator.runIdleCheck(extDeadlineMs + 5_000)).toEqual([
        "gpu-t4-s-external-nb",
      ]);

      // Calling ensureService() on a warm service with explicit idleTimeoutSec updates its deadline.
      const warm = await orchestrator.ensureService("voice-tts", { idleTimeoutSec: 600 });
      const tightened = await orchestrator.ensureService("voice-tts", { idleTimeoutSec: 45 });
      expect(tightened.name).toBe(warm.name);
      expect(tightened.idleTimeoutSec).toBe(45);
      const tightenedDeadlineMs = Date.parse(tightened.idleDeadlineAt!);
      expect(await orchestrator.runIdleCheck(tightenedDeadlineMs + 5_000)).toEqual([warm.name]);
    } finally {
      await orchestrator.shutdown();
    }
  });

  it("deduplicates adopted raw-endpoint shadow sessions once the managed session is synced", async () => {
    const provider = new MockComputeProvider({ initialBalanceCu: 500 });
    const { orchestrator } = await buildHarness({ provider });

    try {
      const svc = await orchestrator.ensureService("voice-tts", { idleTimeoutSec: 60 });
      const rawEndpoint = "m-s-ase1a0-shadow1234";

      // Simulate a pre-existing adopted shadow entry created under the raw Colab endpoint
      // while the managed session was provisioning, then Colab reports svc with that endpoint.
      vi.spyOn(provider, "listSessions")
        .mockResolvedValueOnce([
          {
            name: rawEndpoint,
            endpoint: rawEndpoint,
            gpu: "T4",
            status: "running",
            orphaned: true,
          },
        ])
        .mockResolvedValueOnce([
          {
            name: svc.name,
            endpoint: rawEndpoint,
            gpu: svc.gpu,
            status: "running",
            orphaned: false,
          },
          {
            name: rawEndpoint,
            endpoint: rawEndpoint,
            gpu: svc.gpu,
            status: "running",
            orphaned: true,
          },
        ]);

      await orchestrator.syncProviderSessions(true);
      expect(orchestrator.getSession(rawEndpoint)).toBeDefined();

      const synced = await orchestrator.syncProviderSessions(true);
      expect(synced.map((s) => s.name)).toEqual([svc.name]);
      expect(orchestrator.listSessions()).toHaveLength(1);
      expect(orchestrator.getSession(rawEndpoint)?.name).toBe(svc.name);
      expect(orchestrator.getSession(svc.name)?.providerEndpoint).toBe(rawEndpoint);
    } finally {
      vi.restoreAllMocks();
      await orchestrator.shutdown();
    }
  });

  it("forwards highMem option to provider.provision for both jobs and services", async () => {
    const provider = new MockComputeProvider({ initialBalanceCu: 500 });
    const provisionSpy = vi.spyOn(provider, "provision");
    const { orchestrator } = await buildHarness({ provider });

    try {
      const job = await orchestrator.submitJob(
        "train-script",
        { entrypoint: "examples/tiny_train.py" },
        { gpuPreferences: ["A100"], highMem: true },
      );
      await orchestrator.waitForJob(job.jobId);

      await orchestrator.ensureService("voice-tts", {
        gpuPreferences: ["A100"],
        highMem: true,
      });

      expect(provisionSpy).toHaveBeenCalledTimes(2);
      expect(provisionSpy.mock.calls[0]?.[2]?.highMem).toBe(true);
      expect(provisionSpy.mock.calls[1]?.[2]?.highMem).toBe(true);
    } finally {
      vi.restoreAllMocks();
      await orchestrator.shutdown();
    }
  });
});
