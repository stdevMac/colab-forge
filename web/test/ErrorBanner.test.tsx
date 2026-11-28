import { afterEach, describe, expect, it, vi } from "vitest";
import { ErrorBanner, parseErrorMessage } from "../src/components/ErrorBanner";
import { cleanup, click, mockClipboard, render } from "./render-helper";

afterEach(async () => {
  await cleanup();
  vi.restoreAllMocks();
});

describe("ErrorBanner & parseErrorMessage", () => {
  it("promotes [colab-forge] ERROR: line to headline and collapses raw Python traceback into technical details", async () => {
    const writeText = mockClipboard();
    const rawError = [
      "Remote worker process exited unexpectedly (exit 1).",
      "Remote worker log:",
      "/usr/local/lib/python3.12/dist-packages/diffusers/utils.py:42: FutureWarning: deprecated arg",
      "Traceback (most recent call last):",
      '  File "/tmp/worker.py", line 188, in <module>',
      "    main()",
      "[colab-forge] ERROR: Model black-forest-labs/FLUX.2-dev requires >=20 GB RAM (L4/A100/G4); this T4 VM only has 12.7 GB RAM.",
    ].join("\n");

    const parsed = parseErrorMessage(rawError);
    expect(parsed.headline).toBe(
      "Model black-forest-labs/FLUX.2-dev requires >=20 GB RAM (L4/A100/G4); this T4 VM only has 12.7 GB RAM.",
    );
    expect(parsed.details).toContain("Traceback (most recent call last):");
    expect(parsed.details).toContain("FutureWarning");

    const { container } = await render(<ErrorBanner error={rawError} />);
    const msg = container.querySelector(".error-banner-msg");
    expect(msg?.textContent).toBe(parsed.headline);
    expect(msg?.textContent).not.toContain("Traceback");
    expect(msg?.textContent).not.toContain("FutureWarning");

    const details = container.querySelector<HTMLDetailsElement>("details.error-banner-details");
    expect(details).not.toBeNull();
    expect(details?.open).toBe(false);
    expect(container.textContent).toContain("Show technical details");

    // Copy button copies full diagnostic log
    const copyBtn = Array.from(container.querySelectorAll("button")).find((b) =>
      b.textContent?.includes("Copy"),
    )!;
    await click(copyBtn);
    expect(writeText).toHaveBeenCalledWith(rawError);
    expect(copyBtn.textContent).toContain("Copied");
  });

  it("splits cleanly on the backend --- Technical Log --- delimiter", async () => {
    const rawError =
      "L4 GPU temporarily unavailable on Colab; please retry in 60 seconds.\n--- Technical Log ---\n[colab] HTTP 503 Service Unavailable for accelerator=L4";
    const { container } = await render(<ErrorBanner error={rawError} />);

    expect(container.querySelector(".error-banner-msg")?.textContent).toBe(
      "L4 GPU temporarily unavailable on Colab; please retry in 60 seconds.",
    );
    expect(container.querySelector("pre.error-banner-pre")?.textContent).toContain(
      "HTTP 503 Service Unavailable",
    );
  });

  it("extracts RuntimeError and CUDA OOM reasons cleanly and omits details for short plain errors", async () => {
    const oomParsed = parseErrorMessage(
      'Remote worker process exited unexpectedly\nTraceback (most recent call last):\n  File "x.py", line 9\ntorch.OutOfMemoryError: CUDA out of memory. Tried to allocate 4.00 GiB.',
    );
    expect(oomParsed.headline).toContain("GPU ran out of memory");
    expect(oomParsed.details).toContain("Traceback");

    const { container } = await render(
      <ErrorBanner error="Image exceeds the 25 MB upload limit (28.0 MB)." />,
    );
    expect(container.querySelector(".error-banner-msg")?.textContent).toBe(
      "Image exceeds the 25 MB upload limit (28.0 MB).",
    );
    expect(container.querySelector("details.error-banner-details")).toBeNull();
  });
});
