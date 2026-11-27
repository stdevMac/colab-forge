import { afterEach, describe, expect, it, vi } from "vitest";
import {
  cancelJob,
  fetchDoctor,
  fetchStatus,
  fileToBase64,
  preflightDataset,
  transcribeAudio,
} from "../src/api";
import { jsonResponse } from "./render-helper";

afterEach(() => {
  vi.restoreAllMocks();
});

describe("api helpers", () => {
  it("fetches doctor status from /api/doctor", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({
        auth: {
          colabInstalled: true,
          colabVersion: "0.2.0",
          authenticated: true,
          email: "user@example.com",
          sshKeyReady: true,
          issues: [],
        },
        usage: {
          balanceCu: 98.5,
          burnRateCuHr: 0,
          activeAssignments: 0,
          checkedAt: "2026-11-26T00:00:00Z",
        },
        nodeVersion: "v22.0.0",
        platform: "darwin",
      }),
    );

    const res = await fetchDoctor();
    expect(fetchSpy).toHaveBeenCalledWith("/api/doctor");
    expect(res.auth.authenticated).toBe(true);
    expect(res.usage?.balanceCu).toBe(98.5);
  });

  it("fetches daemon status from /api/status", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({
        version: "0.1.0",
        port: 7860,
        uptimeSec: 42,
        sessions: [],
        jobs: [],
        policy: {
          balanceFloorCu: 5,
          maxSessionCu: 25,
          defaultServiceIdleSec: 600,
          stopOnDaemonExit: true,
        },
      }),
    );

    const status = await fetchStatus();
    expect(status.port).toBe(7860);
    expect(status.sessions).toEqual([]);
  });

  it("preflightDataset handles valid JSONL, validation errors, and 404 gracefully", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      jsonResponse({ ok: true, isLocal: true, lineCount: 12, format: "messages" }),
    );
    const okRes = await preflightDataset("examples/sample_sft.jsonl");
    expect(okRes).toEqual({
      ok: true,
      isLocal: true,
      lineCount: 12,
      format: "messages",
      error: undefined,
    });

    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      jsonResponse({ ok: false, isLocal: true, error: "Line 3: missing output field" }, 400),
    );
    const errRes = await preflightDataset("./bad.jsonl");
    expect(errRes.ok).toBe(false);
    expect(errRes.error).toContain("Line 3");

    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(new Response("Not Found", { status: 404 }));
    const fallbackRes = await preflightDataset("examples/sample_sft.jsonl");
    expect(fallbackRes.ok).toBe(true);
    expect(fallbackRes.unsupported).toBe(true);
  });

  it("transcribeAudio submits base64 or filePath payloads and parses response", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      jsonResponse({
        text: "Hello from Whisper",
        language: "en",
        duration: 2.4,
        local_path: "./outputs/stt-1.txt",
      }),
    );

    const r1 = await transcribeAudio({
      audioBase64: "UklGRg==",
      filename: "clip.wav",
      language: "en",
      prompt: "GPU",
    });
    expect(r1.text).toBe("Hello from Whisper");
    expect(r1.local_path).toBe("./outputs/stt-1.txt");
    const body1 = JSON.parse(String(fetchSpy.mock.calls[0]?.[1]?.body));
    expect(body1).toEqual({
      audio_base64: "UklGRg==",
      filename: "clip.wav",
      language: "en",
      prompt: "GPU",
    });

    fetchSpy.mockResolvedValueOnce(jsonResponse({ text: "From path" }));
    const r2 = await transcribeAudio({ filePath: "./outputs/demo.wav" });
    expect(r2.text).toBe("From path");
    const body2 = JSON.parse(String(fetchSpy.mock.calls[1]?.[1]?.body));
    expect(body2).toEqual({ filePath: "./outputs/demo.wav" });
  });

  it("encodes File to base64 with fileToBase64", async () => {
    const file = new File(["hello"], "sample.wav", { type: "audio/wav" });
    const b64 = await fileToBase64(file);
    expect(b64).toBe(btoa("hello"));
  });

  it("cancelJob posts to /api/jobs/:id/cancel", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      jsonResponse({
        job: {
          jobId: "job-42",
          recipeId: "train-sft-lora",
          state: "cancelled",
          params: {},
          metrics: [],
          artifactsDir: "./runs/job-42",
          createdAt: "2026-11-26T00:00:00Z",
          updatedAt: "2026-11-26T00:01:00Z",
        },
      }),
    );

    const job = await cancelJob("job-42");
    expect(fetchSpy).toHaveBeenCalledWith("/api/jobs/job-42/cancel", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    });
    expect(job.state).toBe("cancelled");
  });
});
