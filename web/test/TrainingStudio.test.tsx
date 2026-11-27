import { afterEach, describe, expect, it, vi } from "vitest";
import type { JobRecord } from "../src/api";
import { TrainingStudio } from "../src/components/TrainingStudio";
import {
  blur,
  cleanup,
  click,
  flushMicrotasks,
  jsonResponse,
  mockClipboard,
  render,
  setInputValue,
} from "./render-helper";

afterEach(async () => {
  await cleanup();
  vi.restoreAllMocks();
});

function makeJob(overrides: Partial<JobRecord> = {}): JobRecord {
  return {
    jobId: "job-101",
    recipeId: "train-sft-lora",
    gpu: "L4",
    state: "running",
    params: {},
    metrics: [{ step: 1, loss: 2.15, timestamp: "2026-11-26T00:00:01Z" }],
    artifactsDir: "./runs/job-101/",
    createdAt: "2026-11-26T00:00:00Z",
    updatedAt: "2026-11-26T00:00:01Z",
    ...overrides,
  };
}

describe("TrainingStudio", () => {
  it("quick-fills sample dataset and shows green pre-flight JSONL badge", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      jsonResponse({
        ok: true,
        isLocal: true,
        lineCount: 12,
        format: "messages",
      }),
    );

    const { container } = await render(<TrainingStudio jobs={[]} onRefresh={async () => {}} />);

    const sampleBtn = Array.from(container.querySelectorAll("button")).find((b) =>
      b.textContent?.includes("Use Sample Dataset"),
    );
    expect(sampleBtn).toBeDefined();
    await click(sampleBtn!);
    await flushMicrotasks();

    const datasetInput = container.querySelector<HTMLInputElement>("#lora-dataset")!;
    const stepsInput = container.querySelector<HTMLInputElement>("#lora-steps")!;
    expect(datasetInput.value).toBe("examples/sample_sft.jsonl");
    expect(stepsInput.value).toBe("10");

    expect(fetchSpy).toHaveBeenCalledWith(
      "/api/preflight/dataset",
      expect.objectContaining({ method: "POST" }),
    );
    expect(container.textContent).toContain("Valid JSONL · 12 examples");
  });

  it("shows inline red error on pre-flight failure and degrades gracefully on 404", async () => {
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        jsonResponse({ ok: false, isLocal: true, error: "Line 2: invalid JSON" }, 400),
      )
      .mockResolvedValueOnce(new Response("Not Found", { status: 404 }));

    const { container } = await render(<TrainingStudio jobs={[]} onRefresh={async () => {}} />);

    const datasetInput = container.querySelector<HTMLInputElement>("#lora-dataset")!;
    await setInputValue(datasetInput, "./broken.jsonl");
    await blur(datasetInput);
    await flushMicrotasks();

    const alert = container.querySelector('[role="alert"]');
    expect(alert?.textContent).toContain("Line 2: invalid JSON");

    // Trigger 404 graceful fallback via Check button
    await setInputValue(datasetInput, "./legacy.jsonl");
    const checkBtn = Array.from(container.querySelectorAll("button")).find(
      (b) => b.textContent?.trim() === "Check",
    );
    expect(checkBtn).toBeDefined();
    await click(checkBtn!);
    await flushMicrotasks();

    expect(fetchSpy).toHaveBeenCalledTimes(2);
    expect(container.querySelector('[role="alert"]')).toBeNull();
  });

  it("shows cancel buttons for active jobs, calls /api/jobs/:id/cancel, and copies local artifact path", async () => {
    const writeText = mockClipboard();
    const onRefresh = vi.fn().mockResolvedValue(undefined);
    const activeJob = makeJob({
      jobId: "job-boot",
      state: "bootstrapping",
      artifactsDir: "./runs/job-boot/",
    });
    const doneJob = makeJob({
      jobId: "job-done",
      state: "completed",
      artifactsDir: "./runs/job-done/",
    });

    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith("/cancel")) {
        return jsonResponse({ job: { ...activeJob, state: "cancelled" } });
      }
      return jsonResponse({ job: activeJob });
    });

    // Stub EventSource cleanly for this test
    class FakeEventSource {
      onmessage: ((e: MessageEvent) => void) | null = null;
      onerror: (() => void) | null = null;
      close() {}
    }
    vi.stubGlobal("EventSource", FakeEventSource);

    const { container } = await render(
      <TrainingStudio jobs={[activeJob, doneJob]} onRefresh={onRefresh} />,
    );
    await flushMicrotasks();

    // Cancel Job button visible in monitor header AND active row in table, NOT on completed row
    const cancelMonitorBtn = Array.from(container.querySelectorAll("button")).find(
      (b) => b.textContent?.trim() === "Cancel Job",
    );
    expect(cancelMonitorBtn).toBeDefined();

    const tableRows = container.querySelectorAll("tbody tr");
    expect(tableRows.length).toBe(2);
    expect(tableRows[0]?.textContent).toContain("Cancel");
    expect(tableRows[1]?.textContent).not.toContain("Cancel");

    // Copy artifact path with "Copied!" feedback
    const copyMonitorBtn = container.querySelector(
      'button[aria-label="Copy artifact path for job-boot"]',
    );
    expect(copyMonitorBtn).not.toBeNull();
    await click(copyMonitorBtn!);
    expect(writeText).toHaveBeenCalledWith("./runs/job-boot/");
    expect(copyMonitorBtn?.textContent).toBe("Copied!");

    // Click Cancel Job
    await click(cancelMonitorBtn!);
    await flushMicrotasks();

    expect(fetchSpy).toHaveBeenCalledWith("/api/jobs/job-boot/cancel", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    });
    expect(onRefresh).toHaveBeenCalled();

    vi.unstubAllGlobals();
  });
});
