import express, { type Request, type Response, type Router } from "express";
import { z } from "zod";
import { CostGuardError } from "../core/cost-guard.js";
import type { JobEvent, Orchestrator } from "../core/orchestrator.js";
import { CostPolicySchema, GpuTierSchema, type JobState } from "../core/types.js";
import { ProviderError } from "../providers/base.js";

export interface ApiRouterOptions {
  version?: string;
  port?: number;
}

const StartSessionBodySchema = z.object({
  gpuPreferences: z.array(GpuTierSchema).optional(),
  params: z.record(z.string(), z.unknown()).optional(),
  idleTimeoutSec: z.number().int().nonnegative().optional(),
  waitOnBusy: z.boolean().optional(),
});

const ExtendSessionBodySchema = z.object({
  extraSeconds: z.number().int().positive().optional(),
});

const SubmitJobBodySchema = z.object({
  recipeId: z.string().min(1),
  params: z.record(z.string(), z.unknown()).default({}),
  gpuPreferences: z.array(GpuTierSchema).optional(),
  keepAlive: z.boolean().optional(),
  waitOnBusy: z.boolean().optional(),
});

const TERMINAL_STATES = new Set<JobState>(["completed", "failed", "cancelled"]);

function sendApiError(res: Response, err: unknown): void {
  if (err instanceof z.ZodError) {
    res.status(400).json({
      error: "Invalid request parameters",
      issues: err.issues,
    });
    return;
  }
  if (err instanceof CostGuardError) {
    res.status(402).json({
      error: err.message,
      code: err.code,
    });
    return;
  }
  if (err instanceof ProviderError) {
    const status = err.httpStatus ?? (err.retryable ? 503 : 500);
    res.status(status).json({
      error: err.message,
      code: err.code,
    });
    return;
  }
  const message = err instanceof Error ? err.message : String(err);
  const status = /unknown recipe|not found/i.test(message) ? 404 : 500;
  res.status(status).json({ error: message });
}

function writeSseEvent(res: Response, event: JobEvent): void {
  if (res.writableEnded || res.destroyed) return;
  res.write(`data: ${JSON.stringify(event)}\n\n`);
}

export function createApiRouter(orchestrator: Orchestrator, opts: ApiRouterOptions = {}): Router {
  const router = express.Router();
  const startedAtMs = Date.now();
  const version = opts.version ?? "0.1.0";

  router.get("/health", (_req: Request, res: Response) => {
    res.json({
      ok: true,
      service: "colab-forge",
      version,
      uptimeSec: Math.max(0, Math.floor((Date.now() - startedAtMs) / 1000)),
    });
  });

  router.get("/tray-summary", async (_req: Request, res: Response) => {
    try {
      const summary = await orchestrator.getTraySummary();
      res.json(summary);
    } catch (err) {
      sendApiError(res, err);
    }
  });

  router.get("/status", async (_req: Request, res: Response) => {
    try {
      const status = await orchestrator.getStatus({
        version,
        port: opts.port,
      });
      res.json(status);
    } catch (err) {
      sendApiError(res, err);
    }
  });

  router.get("/doctor", async (_req: Request, res: Response) => {
    try {
      const auth = await orchestrator.checkAuth();
      let usage: Awaited<ReturnType<Orchestrator["getUsage"]>> | undefined;
      if (auth.authenticated) {
        try {
          usage = await orchestrator.getUsage(true);
        } catch {
          usage = undefined;
        }
      }
      res.json({
        auth,
        ...(usage ? { usage } : {}),
        nodeVersion: process.version,
        platform: process.platform,
      });
    } catch (err) {
      sendApiError(res, err);
    }
  });

  router.get("/recipes", (_req: Request, res: Response) => {
    res.json({ recipes: orchestrator.listRecipes() });
  });

  router.get("/policy", (_req: Request, res: Response) => {
    res.json({ policy: orchestrator.getCostGuard().getPolicy() });
  });

  router.put("/policy", (req: Request, res: Response) => {
    try {
      const patch = CostPolicySchema.partial().parse(req.body ?? {});
      const policy = orchestrator.getCostGuard().updatePolicy(patch);
      res.json({ policy });
    } catch (err) {
      sendApiError(res, err);
    }
  });

  // Register static path `/sessions/stop-all` before parameterized `/sessions/:name/*` routes.
  router.post("/sessions/stop-all", async (_req: Request, res: Response) => {
    try {
      const stopped = await orchestrator.stopAllSessions();
      res.json({ stopped });
    } catch (err) {
      sendApiError(res, err);
    }
  });

  router.post("/sessions/:recipeId/start", async (req: Request, res: Response) => {
    try {
      const recipeId = String(req.params.recipeId ?? "");
      const parsed = StartSessionBodySchema.parse(req.body ?? {});
      const session = await orchestrator.ensureService(recipeId, parsed);
      res.status(200).json({ session });
    } catch (err) {
      sendApiError(res, err);
    }
  });

  router.post("/sessions/:name/extend", (req: Request, res: Response) => {
    try {
      const name = String(req.params.name ?? "");
      const parsed = ExtendSessionBodySchema.parse(req.body ?? {});
      const session = orchestrator.extendSession(name, parsed.extraSeconds ?? 600);
      if (!session) {
        res.status(404).json({ error: `Session "${name}" not found` });
        return;
      }
      res.status(200).json({ session });
    } catch (err) {
      sendApiError(res, err);
    }
  });

  router.post("/sessions/:name/stop", async (req: Request, res: Response) => {
    try {
      const name = String(req.params.name ?? "");
      const stopped = await orchestrator.stopSession(name);
      res.status(200).json({ stopped, name });
    } catch (err) {
      sendApiError(res, err);
    }
  });

  router.post("/jobs", async (req: Request, res: Response) => {
    try {
      const parsed = SubmitJobBodySchema.parse(req.body ?? {});
      const job = await orchestrator.submitJob(parsed.recipeId, parsed.params, {
        gpuPreferences: parsed.gpuPreferences,
        keepAlive: parsed.keepAlive,
        waitOnBusy: parsed.waitOnBusy,
      });
      res.status(202).json({ job });
    } catch (err) {
      sendApiError(res, err);
    }
  });

  router.get("/jobs", (req: Request, res: Response) => {
    const rawLimit = req.query.limit;
    const limit =
      typeof rawLimit === "string" && /^\d+$/.test(rawLimit)
        ? Number.parseInt(rawLimit, 10)
        : undefined;
    res.json({ jobs: orchestrator.listJobs(limit) });
  });

  router.get("/jobs/:id", (req: Request, res: Response) => {
    const id = String(req.params.id ?? "");
    const job = orchestrator.getJob(id);
    if (!job) {
      res.status(404).json({ error: `Job "${id}" not found` });
      return;
    }
    res.json({ job });
  });

  router.get("/jobs/:id/events", (req: Request, res: Response) => {
    const id = String(req.params.id ?? "");
    const job = orchestrator.getJob(id);
    if (!job) {
      res.status(404).json({ error: `Job "${id}" not found` });
      return;
    }

    res.status(200);
    res.setHeader("Content-Type", "text/event-stream");
    res.setHeader("Cache-Control", "no-cache");
    res.setHeader("Connection", "keep-alive");
    res.flushHeaders?.();

    const now = new Date().toISOString();
    writeSseEvent(res, {
      type: "state",
      jobId: job.jobId,
      timestamp: now,
      data: {
        state: job.state,
        sessionName: job.sessionName,
        gpu: job.gpu,
        progress: job.progress,
        error: job.error,
      },
    });

    for (const log of job.logs ?? []) {
      writeSseEvent(res, {
        type: "log",
        jobId: job.jobId,
        timestamp: log.timestamp,
        data: log,
      });
    }

    for (const metric of job.metrics) {
      writeSseEvent(res, {
        type: "metric",
        jobId: job.jobId,
        timestamp: metric.timestamp,
        data: metric,
      });
    }

    if (TERMINAL_STATES.has(job.state)) {
      if (job.state === "failed") {
        writeSseEvent(res, {
          type: "error",
          jobId: job.jobId,
          timestamp: job.finishedAt ?? now,
          data: { message: job.error ?? "Job failed", job },
        });
      } else {
        writeSseEvent(res, {
          type: "done",
          jobId: job.jobId,
          timestamp: job.finishedAt ?? now,
          data: { job },
        });
      }
      res.end();
      return;
    }

    const keepAlive = setInterval(() => {
      if (!res.writableEnded && !res.destroyed) {
        res.write(": ping\n\n");
      }
    }, 15_000);
    keepAlive.unref();

    const cleanup = () => {
      clearInterval(keepAlive);
      unsubscribe();
    };

    const unsubscribe = orchestrator.subscribeJobEvents(id, (event) => {
      writeSseEvent(res, event);
      if (event.type === "done" || event.type === "error") {
        cleanup();
        if (!res.writableEnded) {
          res.end();
        }
      }
    });

    req.on("close", cleanup);
  });

  router.post("/jobs/:id/cancel", async (req: Request, res: Response) => {
    try {
      const id = String(req.params.id ?? "");
      const job = await orchestrator.cancelJob(id);
      if (!job) {
        res.status(404).json({ error: `Job "${id}" not found` });
        return;
      }
      res.json({ job });
    } catch (err) {
      sendApiError(res, err);
    }
  });

  return router;
}
