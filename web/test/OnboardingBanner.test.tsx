import { afterEach, describe, expect, it, vi } from "vitest";
import { OnboardingBanner } from "../src/components/OnboardingBanner";
import {
  cleanup,
  click,
  flushMicrotasks,
  jsonResponse,
  mockClipboard,
  render,
} from "./render-helper";

afterEach(async () => {
  await cleanup();
  vi.restoreAllMocks();
});

describe("OnboardingBanner", () => {
  it("stays hidden when google-colab-cli is installed and authenticated on load", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      jsonResponse({
        auth: {
          colabInstalled: true,
          colabVersion: "0.2.1",
          authenticated: true,
          email: "pro@example.com",
          sshKeyReady: true,
          issues: [],
        },
        usage: {
          balanceCu: 100,
          burnRateCuHr: 0,
          activeAssignments: 0,
          checkedAt: "2026-11-26T00:00:00Z",
        },
        nodeVersion: "v22.0.0",
        platform: "darwin",
      }),
    );

    const { container } = await render(<OnboardingBanner />);
    await flushMicrotasks();

    expect(container.textContent).toBe("");
  });

  it("renders banner, opens step-by-step modal with copy buttons, and re-checks to connected CU balance", async () => {
    const writeText = mockClipboard();
    const onReady = vi.fn();

    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        jsonResponse({
          auth: {
            colabInstalled: false,
            authenticated: false,
            sshKeyReady: false,
            issues: ["google-colab-cli not installed"],
          },
          nodeVersion: "v22.0.0",
          platform: "darwin",
        }),
      )
      .mockResolvedValueOnce(
        jsonResponse({
          auth: {
            colabInstalled: true,
            colabVersion: "0.2.1",
            authenticated: true,
            email: "ultra@example.com",
            sshKeyReady: true,
            issues: [],
          },
          usage: {
            balanceCu: 94.5,
            burnRateCuHr: 0,
            activeAssignments: 0,
            checkedAt: "2026-11-26T00:05:00Z",
          },
          nodeVersion: "v22.0.0",
          platform: "darwin",
        }),
      );

    const { container } = await render(<OnboardingBanner onReady={onReady} />);
    await flushMicrotasks();

    expect(container.textContent).toContain("Finish 2-minute Colab setup");
    expect(container.textContent).toContain("zero GCP project");

    // Open Setup Guide modal
    const openBtn = Array.from(container.querySelectorAll("button")).find((b) =>
      b.textContent?.includes("Open Setup Guide"),
    );
    expect(openBtn).toBeDefined();
    await click(openBtn!);

    const dialog = container.querySelector("dialog");
    expect(dialog).not.toBeNull();
    expect(dialog?.textContent).toContain("uv tool install google-colab-cli");
    expect(dialog?.textContent).toContain("colab auth login");

    // Test Copy buttons for Step 1 and Step 2
    const copyBtns = Array.from(dialog!.querySelectorAll("button")).filter(
      (b) => b.textContent?.trim() === "Copy",
    );
    expect(copyBtns.length).toBe(2);
    await click(copyBtns[0]!);
    expect(writeText).toHaveBeenCalledWith("uv tool install google-colab-cli");
    await click(copyBtns[1]!);
    expect(writeText).toHaveBeenCalledWith("colab auth login");

    // Click Re-check Setup & Balance inside modal
    const recheckBtn = Array.from(dialog!.querySelectorAll("button")).find((b) =>
      b.textContent?.includes("Re-check Setup & Balance"),
    );
    expect(recheckBtn).toBeDefined();
    await click(recheckBtn!);
    await flushMicrotasks();

    expect(fetchSpy).toHaveBeenCalledTimes(2);
    expect(onReady).toHaveBeenCalledTimes(1);
    expect(dialog?.textContent).toContain("ultra@example.com");
    expect(dialog?.textContent).toContain("94.50 CU");
  });
});
