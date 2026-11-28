import { afterEach, describe, expect, it, vi } from "vitest";
import type { JobRecord } from "../src/api";
import { TrainingStudio } from "../src/components/TrainingStudio";
import {
  blur,
  cleanup,
  click,
  flushMicrotasks,
  inspectForgeSelect,
  jsonResponse,
  mockClipboard,
  render,
  setInputValue,
  setSelectValue,
  submitForm,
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

  it("deduplicates SSE replayed logs and fetchJob logs on completion even with timestamp skew", async () => {
    const onRefresh = vi.fn().mockResolvedValue(undefined);
    const stepLine1 = JSON.stringify({ event: "step", step: 1, max_steps: 2, loss: 2.1 });
    const stepLine2 = JSON.stringify({ event: "step", step: 2, max_steps: 2, loss: 1.4 });
    const baseJob = makeJob({
      jobId: "job-dedupe",
      state: "running",
      logs: [
        { timestamp: "2026-11-27T10:00:01.000Z", stream: "stdout", line: stepLine1 },
        { timestamp: "2026-11-27T10:00:02.000Z", stream: "stdout", line: stepLine2 },
      ],
    });

    let fetchCount = 0;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/artifacts")) {
        return jsonResponse({
          jobId: "job-dedupe",
          artifactsDir: "/tmp/job-dedupe/artifacts",
          isLoraAdapter: false,
          files: [],
        });
      }
      fetchCount++;
      return jsonResponse({
        job:
          fetchCount === 1
            ? baseJob
            : {
                ...baseJob,
                state: "completed",
                logs: [
                  ...baseJob.logs!,
                  {
                    timestamp: "2026-11-27T10:00:03.000Z",
                    stream: "stdout",
                    line: JSON.stringify({ event: "completed" }),
                  },
                ],
              },
      });
    });

    let esInstance: { onmessage: ((e: MessageEvent) => void) | null; close: () => void } | null =
      null;
    class FakeEventSource {
      onmessage: ((e: MessageEvent) => void) | null = null;
      onerror: (() => void) | null = null;
      close = vi.fn();
      constructor() {
        esInstance = this;
      }
    }
    vi.stubGlobal("EventSource", FakeEventSource);

    const { container } = await render(<TrainingStudio jobs={[baseJob]} onRefresh={onRefresh} />);
    await flushMicrotasks();

    // Replay the exact same step lines over SSE with slightly skewed timestamps (simulating orchestrator skew)
    await (async () => {
      const { act } = await import("react");
      await act(async () => {
        esInstance?.onmessage?.(
          new MessageEvent("message", {
            data: JSON.stringify({
              type: "state",
              jobId: "job-dedupe",
              timestamp: "2026-11-27T10:00:01.050Z",
              data: { state: "running" },
            }),
          }),
        );
        esInstance?.onmessage?.(
          new MessageEvent("message", {
            data: JSON.stringify({
              type: "log",
              jobId: "job-dedupe",
              timestamp: "2026-11-27T10:00:01.015Z",
              data: { stream: "stdout", line: stepLine1 },
            }),
          }),
        );
        esInstance?.onmessage?.(
          new MessageEvent("message", {
            data: JSON.stringify({
              type: "log",
              jobId: "job-dedupe",
              timestamp: "2026-11-27T10:00:02.020Z",
              data: { stream: "stdout", line: stepLine2 },
            }),
          }),
        );
        esInstance?.onmessage?.(
          new MessageEvent("message", {
            data: JSON.stringify({
              type: "done",
              jobId: "job-dedupe",
              timestamp: "2026-11-27T10:00:03.050Z",
              data: { state: "completed" },
            }),
          }),
        );
      });
    })();
    await flushMicrotasks();

    // Initial replay state must NOT trigger extra fetchJob storms (1 initial + 1 on done = 2)
    expect(fetchCount).toBe(2);

    const logLines = Array.from(container.querySelectorAll(".log-line")).map(
      (el) => el.textContent ?? "",
    );
    expect(logLines.filter((l) => l.includes("Step 1/2")).length).toBe(1);
    expect(logLines.filter((l) => l.includes("Step 2/2")).length).toBe(1);
    expect(logLines.filter((l) => l.includes("Training completed")).length).toBe(1);

    vi.unstubAllGlobals();
  });

  it("selects verified LoRA base models via ForgeSelect and forwards rsLoRA + NEFTune knobs", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      jsonResponse({
        job: makeJob({ jobId: "job-rslora-1", state: "queued" }),
      }),
    );

    const { container } = await render(<TrainingStudio jobs={[]} onRefresh={async () => {}} />);

    const modelSelect = container.querySelector<HTMLButtonElement>("#lora-model-select")!;
    expect(modelSelect).not.toBeNull();
    const { values, groups } = await inspectForgeSelect(modelSelect);
    expect(groups).toEqual(["Live-Verified LoRA Bases", "Custom / Untested"]);
    expect(values).toEqual([
      "Qwen/Qwen2.5-3B-Instruct",
      "Qwen/Qwen3-1.7B",
      "Qwen/Qwen2.5-0.5B-Instruct",
      "__custom__",
    ]);

    await setSelectValue(modelSelect, "Qwen/Qwen3-1.7B");
    const rsloraCheckbox = container.querySelector<HTMLInputElement>("#lora-rslora")!;
    const neftuneInput = container.querySelector<HTMLInputElement>("#lora-neftune")!;
    await click(rsloraCheckbox);
    await setInputValue(neftuneInput, "5");

    await submitForm(modelSelect.closest("form")!);
    await flushMicrotasks();

    const submitCall = fetchSpy.mock.calls.find(([u]) => String(u) === "/api/jobs");
    expect(submitCall).toBeDefined();
    expect(JSON.parse(String(submitCall?.[1]?.body))).toMatchObject({
      recipeId: "train-sft-lora",
      params: {
        model: "Qwen/Qwen3-1.7B",
        useRslora: true,
        neftuneNoiseAlpha: 5,
      },
    });
  });
});
