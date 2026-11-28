import { act } from "react";
import { afterEach, describe, expect, it } from "vitest";
import type { JobMetricPoint } from "../src/api";
import { LossChart } from "../src/components/LossChart";
import { cleanup, render } from "./render-helper";

afterEach(async () => {
  await cleanup();
});

describe("LossChart", () => {
  it("renders 50,000 metric points safely without stack overflow and downsamples DOM nodes", async () => {
    const metrics: JobMetricPoint[] = [];
    for (let i = 1; i <= 50_000; i++) {
      metrics.push({
        step: i,
        loss: 3.5 / (1 + i / 5000) + (i % 7) * 0.01,
        timestamp: "2026-11-27T00:00:00Z",
      });
    }

    const { container } = await render(<LossChart metrics={metrics} jobState="completed" />);

    expect(container.textContent).toContain("50,000 steps");
    const hitCols = container.querySelectorAll("rect[data-hit-step]");
    expect(hitCols.length).toBeGreaterThan(2);
    expect(hitCols.length).toBeLessThanOrEqual(200);
    expect(container.querySelector("polyline")).not.toBeNull();
  });

  it("supports keyboard Left/Right arrow inspection on the loss chart", async () => {
    const metrics: JobMetricPoint[] = [
      { step: 1, loss: 2.5, gpuMemGb: 8.2, timestamp: "2026-11-27T00:00:01Z" },
      { step: 2, loss: 1.8, gpuMemGb: 8.4, timestamp: "2026-11-27T00:00:02Z" },
      { step: 3, loss: 1.1, gpuMemGb: 8.5, timestamp: "2026-11-27T00:00:03Z" },
    ];

    const { container } = await render(<LossChart metrics={metrics} jobState="running" />);
    const svg = container.querySelector<SVGSVGElement>('svg[role="img"]')!;
    expect(svg).not.toBeNull();
    expect(svg.getAttribute("tabindex")).toBe("0");

    await act(async () => {
      svg.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }));
    });
    expect(container.querySelector(".chart-readout")?.textContent).toContain("Step 1");
    expect(container.querySelector(".chart-readout")?.textContent).toContain("2.5000");

    await act(async () => {
      svg.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }));
    });
    expect(container.querySelector(".chart-readout")?.textContent).toContain("Step 2");
    expect(container.querySelector(".chart-readout")?.textContent).toContain("1.8000");

    await act(async () => {
      svg.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowLeft", bubbles: true }));
    });
    expect(container.querySelector(".chart-readout")?.textContent).toContain("Step 1");
  });
});
