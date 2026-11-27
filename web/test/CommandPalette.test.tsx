import { act } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { CommandPalette, type CommandPaletteAction } from "../src/components/CommandPalette";
import { cleanup, render, setInputValue } from "./render-helper";

afterEach(async () => {
  await cleanup();
  vi.restoreAllMocks();
});

describe("CommandPalette", () => {
  it("filters commands, navigates with arrow keys, runs on Enter, and closes on Escape", async () => {
    const onOverview = vi.fn();
    const onMusic = vi.fn();
    const onStopAll = vi.fn();
    const onClose = vi.fn();

    const actions: CommandPaletteAction[] = [
      {
        id: "nav-overview",
        label: "Overview",
        subtitle: "Compute reserve & active GPUs",
        section: "Navigation",
        icon: <span>O</span>,
        onSelect: onOverview,
      },
      {
        id: "genai-music",
        label: "GenAI: Music Generation",
        subtitle: "MusicGen composer",
        section: "GenAI Studio",
        keywords: "lofi audio",
        icon: <span>M</span>,
        onSelect: onMusic,
      },
      {
        id: "act-stop",
        label: "Stop All GPUs",
        subtitle: "Terminate all active Colab sessions",
        section: "Actions",
        danger: true,
        icon: <span>S</span>,
        onSelect: onStopAll,
      },
    ];

    const { container } = await render(
      <CommandPalette open={true} onClose={onClose} actions={actions} />,
    );

    const dialog = container.querySelector('dialog[aria-label="Command Palette"]');
    expect(dialog).not.toBeNull();

    const searchInput = container.querySelector<HTMLInputElement>(
      'input[aria-label="Search commands"]',
    )!;
    expect(searchInput).not.toBeNull();

    // Filter to music
    await setInputValue(searchInput, "music");
    expect(container.querySelectorAll("[data-cmd-option]").length).toBe(1);
    expect(container.textContent).toContain("GenAI: Music Generation");

    // Clear query, use ArrowDown twice to select Stop All GPUs, press Enter
    await setInputValue(searchInput, "");
    expect(container.querySelectorAll("[data-cmd-option]").length).toBe(3);

    await act(async () => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true }));
    });
    await act(async () => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true }));
    });
    await act(async () => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
    });

    expect(onStopAll).toHaveBeenCalledTimes(1);
    expect(onClose).toHaveBeenCalledTimes(1);

    // Escape closes palette
    await act(async () => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
    });
    expect(onClose).toHaveBeenCalledTimes(2);
  });

  it("renders nothing when closed", async () => {
    const { container } = await render(
      <CommandPalette open={false} onClose={() => {}} actions={[]} />,
    );
    expect(container.textContent).toBe("");
  });
});
