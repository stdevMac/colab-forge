import { mkdtemp, readFile, rm, stat } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { CostGuard, CostGuardError } from "../src/core/cost-guard.js";
import { type JobEvent, Orchestrator } from "../src/core/orchestrator.js";
import { createDefaultRecipeRegistry } from "../src/core/recipes/registry.js";
import { StateStore } from "../src/core/state-store.js";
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
});
