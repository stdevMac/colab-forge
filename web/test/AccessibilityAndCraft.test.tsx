import { act } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { DaemonStatus, SessionRecord } from "../src/api";
import { CommandPalette, type CommandPaletteAction } from "../src/components/CommandPalette";
import { ConnectSetup } from "../src/components/ConnectSetup";
import { GenAiStudio } from "../src/components/GenAiStudio";
import { OverviewView } from "../src/components/OverviewView";
import { RecipesView } from "../src/components/RecipesView";
import { Sidebar } from "../src/components/Sidebar";
import { TopBar } from "../src/components/TopBar";
import { TrainingStudio } from "../src/components/TrainingStudio";
import { cleanup, click, flushMicrotasks, jsonResponse, render } from "./render-helper";

afterEach(async () => {
  await cleanup();
  vi.restoreAllMocks();
});

function makeSession(name: string, recipeId: string, gpu: SessionRecord["gpu"]): SessionRecord {
  return {
    name,
    recipeId,
    kind: "service",
    gpu,
    status: "ready",
    stage: "ready",
    localPort: 18080,
    remotePort: 8080,
    startedAt: "2026-11-27T00:00:00Z",
    lastActivityAt: "2026-11-27T00:00:00Z",
    idleTimeoutSec: 600,
    idleDeadlineAt: new Date(Date.now() + 300_000).toISOString(),
    estimatedCuSpent: 0.1,
    endpoint: "http://127.0.0.1:18080",
    urls: {},
  };
}

describe("Accessibility, ARIA tabs, Multi-GPU Popover & 2-click Stop All", () => {
  it("exposes valid WAI-ARIA tab roles in TrainingStudio, RecipesView, and ConnectSetup", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url === "/api/recipes") {
        return jsonResponse({
          recipes: [
            {
              id: "embed-serve",
              name: "Embeddings Server",
              description: "Text embeddings",
              kind: "service",
              capability: "embeddings",
              gpuPreferences: ["T4", "L4"],
              minVramGb: 4,
              packages: [],
              remotePort: 8097,
              defaultIdleTimeoutSec: 600,
              estCuPerHrRange: { min: 1.24, max: 2.33 },
            },
          ],
        });
      }
      if (url === "/api/doctor") {
        return jsonResponse({
          auth: { colabInstalled: true, authenticated: true, sshKeyReady: true, issues: [] },
          nodeVersion: "v22.0.0",
          platform: "darwin",
        });
      }
      if (url === "/api/clients")
        return jsonResponse({ mcpUrl: "http://127.0.0.1:7860/mcp", clients: [] });
      if (url === "/api/secrets") return jsonResponse({ secrets: [] });
      return jsonResponse({});
    });

    // TrainingStudio tabs + human-friendly CTA
    const tMount = await render(<TrainingStudio jobs={[]} onRefresh={async () => {}} />);
    const tTabs = tMount.container.querySelectorAll('[role="tablist"] [role="tab"]');
    expect(tTabs.length).toBe(2);
    expect(tTabs[0]?.getAttribute("aria-selected")).toBe("true");
    expect(tMount.container.textContent).toContain("Start LoRA Fine-Tuning");

    // RecipesView tabs + embeddings Open in Studio deep-link
    const onNavigate = vi.fn();
    const rMount = await render(
      <RecipesView sessions={[]} onRefresh={async () => {}} onNavigate={onNavigate} />,
    );
    await flushMicrotasks();
    const rTabs = rMount.container.querySelectorAll('[role="tablist"] [role="tab"]');
    expect(rTabs.length).toBe(3);
    expect(rTabs[0]?.getAttribute("aria-selected")).toBe("true");

    const openBtn = Array.from(rMount.container.querySelectorAll("button")).find((b) =>
      b.textContent?.includes("Open in Studio"),
    )!;
    await click(openBtn);
    expect(onNavigate).toHaveBeenCalledWith("genai", { genAiTab: "embeddings" });

    // ConnectSetup tabs + no label targeting non-labelable div
    const cMount = await render(<ConnectSetup />);
    await flushMicrotasks();
    const cTabs = cMount.container.querySelectorAll('[role="tablist"] [role="tab"]');
    expect(cTabs.length).toBe(4);
    expect(cMount.container.querySelector('label[for="mcp-url-box"]')).toBeNull();
    expect(cMount.container.querySelector('label[for="openai-url-box"]')).toBeNull();
  });

  it("exposes combobox/listbox/option ARIA attributes in CommandPalette", async () => {
    const actions: CommandPaletteAction[] = [
      {
        id: "nav-overview",
        label: "Overview",
        section: "Navigation",
        icon: <span>O</span>,
        onSelect: () => {},
      },
      {
        id: "genai-embeddings",
        label: "GenAI: Text Embeddings",
        section: "GenAI Studio",
        icon: <span>E</span>,
        onSelect: () => {},
      },
    ];

    const { container } = await render(
      <CommandPalette open={true} onClose={() => {}} actions={actions} />,
    );

    const input = container.querySelector<HTMLInputElement>('input[role="combobox"]')!;
    expect(input).not.toBeNull();
    expect(input.getAttribute("aria-controls")).toBe("cmd-listbox");
    expect(input.getAttribute("aria-activedescendant")).toBe("cmd-opt-nav-overview");

    const listbox = container.querySelector('#cmd-listbox[role="listbox"]');
    expect(listbox).not.toBeNull();
    const options = container.querySelectorAll('[role="option"]');
    expect(options.length).toBe(2);
    expect(options[0]?.getAttribute("aria-selected")).toBe("true");
  });

  it("collapses >1 active GPUs in TopBar into a single summary pill with interactive popover", async () => {
    const onStopSession = vi.fn().mockResolvedValue(undefined);
    const status: DaemonStatus = {
      version: "0.2.0",
      port: 7860,
      uptimeSec: 120,
      usage: {
        balanceCu: 90,
        burnRateCuHr: 3.57,
        activeAssignments: 2,
        checkedAt: "2026-11-27T00:00:00Z",
      },
      sessions: [
        makeSession("cf-img-1", "image-flux", "L4"),
        makeSession("cf-embed-1", "embed-serve", "T4"),
      ],
      jobs: [],
      policy: {
        balanceFloorCu: 5,
        maxSessionCu: 25,
        defaultServiceIdleSec: 600,
        stopOnDaemonExit: true,
      },
    };

    const { container } = await render(
      <TopBar
        status={status}
        statusError={null}
        activeTab="genai"
        onTabChange={() => {}}
        theme="dark"
        onToggleTheme={() => {}}
        onExtendSession={async () => {}}
        onStopSession={onStopSession}
        onStopAll={async () => {}}
        stoppingAll={false}
      />,
    );

    const summaryBtn = container.querySelector<HTMLButtonElement>(".gpu-summary-pill")!;
    expect(summaryBtn).not.toBeNull();
    expect(summaryBtn.textContent).toContain("2 GPUs");
    expect(summaryBtn.textContent).toContain("3.57 CU/hr");
    expect(summaryBtn.getAttribute("aria-expanded")).toBe("false");

    await click(summaryBtn);
    expect(summaryBtn.getAttribute("aria-expanded")).toBe("true");
    const popover = container.querySelector('dialog.gpu-popover[aria-label="Active GPU sessions"]');
    expect(popover).not.toBeNull();
    expect(popover?.textContent).toContain("image-flux");
    expect(popover?.textContent).toContain("embed-serve");

    const stopBtn = popover!.querySelector<HTMLButtonElement>('button[title="Stop cf-img-1"]')!;
    await click(stopBtn);
    expect(onStopSession).toHaveBeenCalledWith("cf-img-1");
  });

  it("requires 2-click confirmation on Stop All GPUs when sessions are active and reverts after 3s", async () => {
    vi.useFakeTimers();
    const onStopAll = vi.fn().mockResolvedValue(undefined);
    const status: DaemonStatus = {
      version: "0.2.0",
      port: 7860,
      uptimeSec: 120,
      sessions: [makeSession("cf-llm-1", "llm-serve", "L4")],
      jobs: [],
      policy: {
        balanceFloorCu: 5,
        maxSessionCu: 25,
        defaultServiceIdleSec: 600,
        stopOnDaemonExit: true,
      },
    };

    const { container } = await render(
      <Sidebar
        status={status}
        statusError={null}
        activeTab="overview"
        onTabChange={() => {}}
        theme="dark"
        onToggleTheme={() => {}}
        onStopAll={onStopAll}
        stoppingAll={false}
        isDesktopOverlay={false}
      />,
    );

    // Unauthenticated state displays "—" instead of misleading 0.00 CU
    expect(container.querySelector(".cost-dock-balance")?.textContent).toBe("—");

    const stopAllBtn = container.querySelector<HTMLButtonElement>(".cost-dock-stop")!;
    expect(stopAllBtn.textContent).toContain("Stop All GPUs (1)");

    // First click arms confirmation
    await click(stopAllBtn);
    expect(onStopAll).not.toHaveBeenCalled();
    expect(stopAllBtn.textContent).toContain("Confirm Stop All? (1)");

    // Auto-reverts after 3s if user doesn't confirm
    await act(async () => {
      vi.advanceTimersByTime(3100);
    });
    expect(stopAllBtn.textContent).toContain("Stop All GPUs (1)");

    // Double click executes Stop All
    await click(stopAllBtn);
    await click(stopAllBtn);
    expect(onStopAll).toHaveBeenCalledTimes(1);

    vi.useRealTimers();
  });

  it("shows unauthenticated em-dash reserve when usageError is present or authConfigured is false", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(jsonResponse({ outputs: [] }));

    const unauthStatus: DaemonStatus = {
      version: "0.2.0",
      port: 7860,
      uptimeSec: 12,
      usage: {
        balanceCu: 0,
        burnRateCuHr: 0,
        activeAssignments: 0,
        checkedAt: "2026-11-27T00:00:00Z",
      },
      usageError: "Colab CLI not authenticated",
      sessions: [],
      jobs: [],
      policy: {
        balanceFloorCu: 5,
        maxSessionCu: 25,
        defaultServiceIdleSec: 600,
        stopOnDaemonExit: true,
      },
    };

    const overviewMount = await render(
      <OverviewView
        status={unauthStatus}
        authConfigured={false}
        onNavigate={() => {}}
        onExtendSession={async () => {}}
        onStopSession={async () => {}}
        onRefresh={async () => {}}
      />,
    );
    await flushMicrotasks();

    const heroCardText = overviewMount.container.querySelector(".hero-card")?.textContent ?? "";
    expect(overviewMount.container.querySelector(".hero-balance")?.textContent).toContain("—");
    expect(overviewMount.container.querySelector(".hero-balance")?.textContent).toContain(
      "Connect Colab to view balance",
    );
    expect(heroCardText).not.toContain("0.00 CU");
    expect(heroCardText).not.toContain("~0 hrs");

    const sidebarMount = await render(
      <Sidebar
        status={unauthStatus}
        statusError={null}
        authConfigured={false}
        activeTab="overview"
        onTabChange={() => {}}
        theme="dark"
        onToggleTheme={() => {}}
        onStopAll={async () => {}}
        stoppingAll={false}
        isDesktopOverlay={false}
      />,
    );
    expect(sidebarMount.container.querySelector(".cost-dock-balance")?.textContent).toBe("—");
    expect(sidebarMount.container.querySelector(".cost-dock-sub")?.textContent).toContain(
      "Connect Colab to view balance",
    );
  });

  it("rejects Vision image uploads larger than 25 MB client-side with a clear error", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValue(jsonResponse({ outputs: [] }));

    const { container } = await render(
      <GenAiStudio sessions={[]} onRefresh={async () => {}} initialTab="vision" />,
    );
    await flushMicrotasks();

    const fileInput = container.querySelector<HTMLInputElement>("#vision-file")!;
    const bigFile = new File(["x"], "huge.png", { type: "image/png" });
    Object.defineProperty(bigFile, "size", { value: 26 * 1024 * 1024 });

    await act(async () => {
      Object.defineProperty(fileInput, "files", {
        configurable: true,
        value: [bigFile],
      });
      fileInput.dispatchEvent(new Event("change", { bubbles: true }));
    });

    expect(container.querySelector(".banner.error")?.textContent).toContain(
      "Image exceeds the 25 MB upload limit (26.0 MB)",
    );
    expect(fetchSpy.mock.calls.some(([u]) => String(u) === "/api/generate/vision")).toBe(false);
  });
});
