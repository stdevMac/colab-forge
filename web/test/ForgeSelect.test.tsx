import { act, useState } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ForgeSelect, type ForgeSelectOption } from "../src/components/ForgeSelect";
import { cleanup, click, render, setInputValue } from "./render-helper";

afterEach(async () => {
  await cleanup();
  vi.restoreAllMocks();
});

const SAMPLE_OPTIONS: readonly ForgeSelectOption[] = [
  {
    value: "opt-1",
    label: "Z-Image-Turbo",
    description: "16 GB VRAM · 9 steps · 6B DiT",
    group: "Fast · T4/L4",
    badge: "L4 / A100",
    tag: "Fast",
    tagTone: "ok",
  },
  {
    value: "opt-2",
    label: "FLUX.1-schnell",
    description: "24 GB VRAM · 4 steps · 12B Rectified Flow",
    group: "Flagship · L4/A100",
    badge: "L4 / A100",
    tag: "HF Token",
    tagTone: "warn",
  },
  {
    value: "opt-3",
    label: "Qwen3 8B",
    description: "18 GB VRAM · Streaming SSE",
    group: "Standard LLMs",
    badge: "L4 / A100",
    tag: "Ungated",
    tagTone: "ok",
  },
  {
    value: "opt-4",
    label: "DeepSeek-R1 Distill 7B",
    description: "16 GB VRAM · Reasoning CoT",
    group: "Standard LLMs",
    badge: "L4 / A100",
    tag: "Reasoning",
    tagTone: "accent",
  },
  {
    value: "opt-5",
    label: "LFM2.5 1.2B",
    description: "3 GB VRAM · Hybrid LFM2.5",
    group: "Fast · T4/L4",
    badge: "T4 / L4",
    tag: "Fast",
    tagTone: "ok",
  },
  {
    value: "opt-6",
    label: "Inkling 2 Mini",
    description: "18 GB VRAM · 26B MoE NVFP4",
    group: "Flagship · L4/A100",
    badge: "A100 / G4",
    tag: "Ungated",
    tagTone: "ok",
  },
  {
    value: "opt-7",
    label: "Qwen3 8B Abliterated",
    description: "18 GB VRAM · Uncensored weights",
    group: "Abliterated",
    badge: "L4 / A100",
    tag: "Uncensored",
    tagTone: "accent",
  },
];

function ControlledForgeSelect({
  options = SAMPLE_OPTIONS,
  initialValue = "opt-1",
  onChangeSpy,
}: {
  options?: readonly ForgeSelectOption[];
  initialValue?: string;
  onChangeSpy?: (val: string) => void;
}) {
  const [val, setVal] = useState(initialValue);
  return (
    <div style={{ overflow: "hidden", height: 48 }}>
      <label htmlFor="test-forge-select">Model</label>
      <ForgeSelect
        id="test-forge-select"
        value={val}
        onChange={(next) => {
          setVal(next);
          onChangeSpy?.(next);
        }}
        options={options}
        ariaLabel="Model"
      />
    </div>
  );
}

describe("ForgeSelect", () => {
  it("renders portal popover with groups, badges, descriptions, and selects via click", async () => {
    const onChangeSpy = vi.fn();
    const { container } = await render(<ControlledForgeSelect onChangeSpy={onChangeSpy} />);

    const trigger = container.querySelector<HTMLButtonElement>("#test-forge-select")!;
    expect(trigger).not.toBeNull();
    expect(trigger.getAttribute("role")).toBe("combobox");
    expect(trigger.getAttribute("aria-expanded")).toBe("false");
    expect(trigger.getAttribute("aria-haspopup")).toBe("listbox");
    expect(trigger.getAttribute("data-value")).toBe("opt-1");
    expect(trigger.textContent).toContain("Z-Image-Turbo");
    expect(trigger.textContent).toContain("L4 / A100");

    // Open popover — portaled into document.body so overflow:hidden parents never clip it
    await click(trigger);
    expect(trigger.getAttribute("aria-expanded")).toBe("true");
    const popover = document.body.querySelector('[data-forge-select-popover="test-forge-select"]');
    expect(popover).not.toBeNull();
    expect(container.contains(popover)).toBe(false);

    // Rich metadata & sticky group headers rendered
    const listbox = popover!.querySelector('[role="listbox"]');
    expect(listbox).not.toBeNull();
    const groupHeaders = Array.from(popover!.querySelectorAll(".forge-select-group-label")).map(
      (el) => el.textContent?.trim(),
    );
    expect(groupHeaders).toEqual([
      "Fast · T4/L4",
      "Flagship · L4/A100",
      "Standard LLMs",
      "Abliterated",
    ]);
    expect(popover!.textContent).toContain("24 GB VRAM · 4 steps · 12B Rectified Flow");
    expect(popover!.textContent).toContain("HF Token");

    // Auto-search appears because options.length (7) > 6
    const searchInput = popover!.querySelector<HTMLInputElement>(
      'input[aria-label="Filter options"]',
    )!;
    expect(searchInput).not.toBeNull();

    // Filter by tag/description ("reasoning")
    await setInputValue(searchInput, "reasoning");
    const filteredOptions = Array.from(popover!.querySelectorAll<HTMLElement>('[role="option"]'));
    expect(filteredOptions.length).toBe(1);
    expect(filteredOptions[0]?.getAttribute("data-value")).toBe("opt-4");

    // Empty state when nothing matches
    await setInputValue(searchInput, "nonexistent-xyz");
    expect(popover!.querySelectorAll('[role="option"]').length).toBe(0);
    expect(popover!.textContent).toContain("No options match");

    // Clear search and select FLUX.1-schnell
    const clearBtn = popover!.querySelector<HTMLButtonElement>(
      'button[aria-label="Clear search"]',
    )!;
    await click(clearBtn);
    const fluxOpt = popover!.querySelector<HTMLButtonElement>(
      '[role="option"][data-value="opt-2"]',
    )!;
    await click(fluxOpt);

    expect(onChangeSpy).toHaveBeenCalledWith("opt-2");
    expect(trigger.getAttribute("data-value")).toBe("opt-2");
    expect(trigger.getAttribute("aria-expanded")).toBe("false");
    expect(trigger.textContent).toContain("FLUX.1-schnell");
  });

  it("supports full keyboard navigation (ArrowDown, End, Home, Enter, Escape) and hides search for <=6 options", async () => {
    const smallOptions = SAMPLE_OPTIONS.slice(0, 3);
    const onChangeSpy = vi.fn();
    const { container } = await render(
      <ControlledForgeSelect options={smallOptions} onChangeSpy={onChangeSpy} />,
    );

    const trigger = container.querySelector<HTMLButtonElement>("#test-forge-select")!;

    // ArrowDown opens popover
    await act(async () => {
      trigger.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true }));
    });
    expect(trigger.getAttribute("aria-expanded")).toBe("true");

    const popover = document.body.querySelector('[data-forge-select-popover="test-forge-select"]')!;
    // <=6 options -> no search box
    expect(popover.querySelector('input[aria-label="Filter options"]')).toBeNull();

    // End jumps to last option ("opt-3") and updates aria-activedescendant
    await act(async () => {
      trigger.dispatchEvent(new KeyboardEvent("keydown", { key: "End", bubbles: true }));
    });
    expect(trigger.getAttribute("aria-activedescendant")).toBe("test-forge-select-opt-opt-3");

    // Enter selects "opt-3" and closes
    await act(async () => {
      trigger.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
    });
    expect(onChangeSpy).toHaveBeenCalledWith("opt-3");
    expect(trigger.getAttribute("data-value")).toBe("opt-3");
    expect(trigger.getAttribute("aria-expanded")).toBe("false");

    // Re-open and press Escape -> closes without changing value
    await click(trigger);
    expect(trigger.getAttribute("aria-expanded")).toBe("true");
    await act(async () => {
      trigger.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
    });
    expect(trigger.getAttribute("aria-expanded")).toBe("false");
    expect(trigger.getAttribute("data-value")).toBe("opt-3");
  });

  it("accounts for search chrome in popover maxHeight and flips above when near viewport bottom", async () => {
    const origInnerHeight = window.innerHeight;
    Object.defineProperty(window, "innerHeight", { configurable: true, value: 900 });
    try {
      const { container } = await render(<ControlledForgeSelect options={SAMPLE_OPTIONS} />);
      const trigger = container.querySelector<HTMLButtonElement>("#test-forge-select")!;

      // Case 1: Opens below near bottom (spaceBelow = 292px >= 276px) -> subtracts 56+12=68px chrome -> 224px maxHeight
      vi.spyOn(trigger, "getBoundingClientRect").mockReturnValue({
        top: 554,
        bottom: 590,
        left: 100,
        right: 500,
        width: 400,
        height: 36,
        x: 100,
        y: 554,
        toJSON: () => ({}),
      });
      await click(trigger);
      const popover1 = document.body.querySelector<HTMLElement>(
        '[data-forge-select-popover="test-forge-select"]',
      )!;
      const list1 = popover1.querySelector<HTMLElement>('[role="listbox"]')!;
      expect(popover1.classList.contains("is-bottom")).toBe(true);
      expect(Number.parseInt(list1.style.maxHeight, 10)).toBe(224);
      await click(trigger);

      // Case 2: Even lower on page (spaceBelow = 232px < 220+56) -> flips upward cleanly
      vi.spyOn(trigger, "getBoundingClientRect").mockReturnValue({
        top: 614,
        bottom: 650,
        left: 100,
        right: 500,
        width: 400,
        height: 36,
        x: 100,
        y: 614,
        toJSON: () => ({}),
      });
      await click(trigger);
      const popover2 = document.body.querySelector<HTMLElement>(
        '[data-forge-select-popover="test-forge-select"]',
      )!;
      expect(popover2.classList.contains("is-top")).toBe(true);
      expect(popover2.style.bottom).toBe("292px");
    } finally {
      Object.defineProperty(window, "innerHeight", { configurable: true, value: origInnerHeight });
    }
  });
});
