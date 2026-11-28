import type { Request, Response } from "express";

export const KEEPALIVE_HEADER_NAME = "x-colab-forge-keepalive";
export const KEEPALIVE_INTERVAL_MS = 10_000;

export interface FormattedKeepaliveError {
  status: number;
  code: string;
  error: string;
}

export function wantsNdjsonKeepalive(req: Request): boolean {
  return req.header(KEEPALIVE_HEADER_NAME)?.trim().toLowerCase() === "ndjson";
}

/**
 * Executes a long-running async handler with opt-in NDJSON keepalive streaming
 * when the caller sends `X-Colab-Forge-Keepalive: ndjson`.
 *
 * Call strictly AFTER auth (401), CSRF (403/415), and Zod input validation (400)
 * have already passed. Writes `{"type":"keepalive","stage":"started"}\n` immediately
 * and `{"type":"keepalive"}\n` every 10s to prevent WKWebView / Safari 60s idle aborts.
 *
 * Returns `true` if handled via NDJSON streaming, or `false` if the caller did not
 * opt into keepalive.
 */
export async function runWithKeepalive<T>(
  req: Request,
  res: Response,
  work: () => Promise<T>,
  formatError: (err: unknown) => FormattedKeepaliveError,
  opts: { intervalMs?: number } = {},
): Promise<boolean> {
  if (!wantsNdjsonKeepalive(req)) {
    return false;
  }

  res.status(200);
  res.setHeader("Content-Type", "application/x-ndjson; charset=utf-8");
  res.setHeader("Cache-Control", "no-cache, no-transform");
  res.setHeader("X-Accel-Buffering", "no");
  res.flushHeaders?.();

  const safeWrite = (line: string): void => {
    if (!res.writableEnded && !res.destroyed) {
      res.write(line);
    }
  };

  safeWrite(`${JSON.stringify({ type: "keepalive", stage: "started" })}\n`);

  const intervalMs = opts.intervalMs ?? KEEPALIVE_INTERVAL_MS;
  const timer = setInterval(() => {
    safeWrite(`${JSON.stringify({ type: "keepalive" })}\n`);
  }, intervalMs);
  timer.unref();

  const cleanup = () => {
    clearInterval(timer);
    res.off("close", cleanup);
  };
  res.on("close", cleanup);

  try {
    const data = await work();
    cleanup();
    if (!res.writableEnded && !res.destroyed) {
      safeWrite(`${JSON.stringify({ type: "result", data })}\n`);
      res.end();
    }
  } catch (err) {
    cleanup();
    if (!res.writableEnded && !res.destroyed) {
      const formatted = formatError(err);
      safeWrite(
        `${JSON.stringify({
          type: "error",
          status: formatted.status,
          code: formatted.code,
          error: formatted.error,
        })}\n`,
      );
      res.end();
    }
  }
  return true;
}
