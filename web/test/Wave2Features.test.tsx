import { act } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { JobRecord, SerializedRecipeSpec, SessionRecord } from "../src/api";
import { AuthGate } from "../src/components/AuthGate";
import { GenAiStudio } from "../src/components/GenAiStudio";
import { RecipesView } from "../src/components/RecipesView";
import { Sidebar } from "../src/components/Sidebar";
import { TrainingStudio } from "../src/components/TrainingStudio";
import { WorkerLogDrawer } from "../src/components/WorkerLogDrawer";
import {
  cleanup,
  click,
  flushMicrotasks,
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

function makeSession(overrides: Partial<SessionRecord> = {}): SessionRecord {
  return {
    name: "cf-llm-serve-01",
    recipeId: "llm-serve",
    kind: "service",
    gpu: "L4",
    status: "ready",
    stage: "ready",
    localPort: 18080,
    remotePort: 8000,
    startedAt: "2026-11-27T00:00:00Z",
    lastActivityAt: "2026-11-27T00:00:00Z",
    idleTimeoutSec: 600,
    activeModel: "Qwen/Qwen3-8B",
    estimatedCuSpent: 0.1,
    endpoint: "http://127.0.0.1:18080",
    urls: {},
    ...overrides,
  };
}

describe("Wave 2 Features", () => {
  it("AuthGate unlocks via POST /api/auth/session, handles invalid token, never writes localStorage, and Sidebar renders Lock Studio", async () => {
    const onUnlocked = vi.fn().mockResolvedValue(undefined);
    const setItemSpy = vi.spyOn(Storage.prototype, "setItem");
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(jsonResponse({ error: "Invalid token" }, 401))
      .mockResolvedValueOnce(jsonResponse({ ok: true }, 200));

    const { container } = await render(<AuthGate onUnlocked={onUnlocked} />);
    const tokenInput = container.querySelector<HTMLInputElement>("#auth-gate-token")!;
    expect(tokenInput.type).toBe("password");

    // Toggle visibility button works
    const toggleBtn = container.querySelector<HTMLButtonElement>(
      'button[aria-label="Show token"]',
    )!;
    await click(toggleBtn);
    expect(tokenInput.type).toBe("text");

    // Invalid token surfaces error banner
    await setInputValue(tokenInput, "wrong-secret");
    await submitForm(tokenInput.closest("form")!);
    await flushMicrotasks();
    expect(container.querySelector('[role="alert"]')?.textContent).toContain("Invalid token");
    expect(onUnlocked).not.toHaveBeenCalled();

    // Valid token unlocks and does NOT touch localStorage
    await setInputValue(tokenInput, "valid-daemon-token");
    await submitForm(tokenInput.closest("form")!);
    await flushMicrotasks();
    expect(fetchSpy).toHaveBeenLastCalledWith(
      "/api/auth/session",
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({ token: "valid-daemon-token" }),
      }),
    );
    expect(onUnlocked).toHaveBeenCalledTimes(1);
    expect(setItemSpy).not.toHaveBeenCalled();

    // Sidebar renders Lock Studio button when authenticated with authRequired
    const onLockStudio = vi.fn();
    const sidebarMount = await render(
      <Sidebar
        status={null}
        statusError={null}
        canLockStudio={true}
        onLockStudio={onLockStudio}
        activeTab="overview"
        onTabChange={() => {}}
        theme="dark"
        onToggleTheme={() => {}}
        onStopAll={async () => {}}
        stoppingAll={false}
        isDesktopOverlay={false}
      />,
    );
    const lockBtn = sidebarMount.container.querySelector<HTMLButtonElement>(
      'button[aria-label="Lock Studio"]',
    )!;
    expect(lockBtn).not.toBeNull();
    await click(lockBtn);
    expect(onLockStudio).toHaveBeenCalledTimes(1);
  });

  it("WorkerLogDrawer fetches /api/sessions/:name/logs, filters lines, copies output, and closes on Escape", async () => {
    const writeText = mockClipboard();
    const onClose = vi.fn();
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({
        sessionName: "cf-llm-serve-01",
        lines: [
          "INFO: Starting vLLM worker on L4",
          "WARN: High VRAM usage detected",
          "INFO: Model ready on 127.0.0.1:8000",
        ],
        truncated: true,
      }),
    );

    const { container } = await render(
      <WorkerLogDrawer session={makeSession()} onClose={onClose} />,
    );
    await flushMicrotasks();

    expect(fetchSpy).toHaveBeenCalledWith("/api/sessions/cf-llm-serve-01/logs?lines=200");
    expect(container.textContent).toContain("Showing latest 200 lines");
    expect(container.querySelectorAll(".log-line").length).toBe(3);

    // Live search filter
    const filterInput = container.querySelector<HTMLInputElement>(
      'input[aria-label="Filter worker logs"]',
    )!;
    await setInputValue(filterInput, "vram");
    expect(container.querySelectorAll(".log-line").length).toBe(1);
    expect(container.querySelector(".log-line")?.textContent).toContain("High VRAM usage");

    // Copy filtered logs
    const copyBtn = Array.from(container.querySelectorAll("button")).find((b) =>
      b.textContent?.includes("Copy All"),
    )!;
    await click(copyBtn);
    expect(writeText).toHaveBeenCalledWith("WARN: High VRAM usage detected");

    // Escape closes drawer
    await act(async () => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
    });
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("CustomRecipeDrawer auto-generates typed schema inputs from paramsJsonSchema and launches custom YAML recipes", async () => {
    const onRefresh = vi.fn().mockResolvedValue(undefined);
    const onNavigate = vi.fn();
    const customRecipe: SerializedRecipeSpec = {
      id: "my-yaml-eval",
      name: "Custom Eval Harness",
      description: "Runs benchmark suite on GPU",
      kind: "job",
      capability: "custom",
      source: "user-yaml",
      gpuPreferences: ["L4", "T4"],
      minVramGb: 12,
      packages: [],
      remotePort: 8080,
      defaultIdleTimeoutSec: 0,
      estCuPerHrRange: { min: 1.24, max: 2.33 },
      paramsJsonSchema: {
        type: "object",
        required: ["suite"],
        properties: {
          suite: { type: "string", enum: ["mmlu", "gsm8k"], default: "mmlu", description: "Bench" },
          batchSize: { type: "integer", default: 8, description: "Batch size" },
          dryRun: { type: "boolean", default: false, description: "Dry run mode" },
        },
      },
    };

    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url === "/api/recipes") {
        return jsonResponse({ recipes: [customRecipe] });
      }
      if (url === "/api/jobs") {
        return jsonResponse({
          job: {
            jobId: "job-yaml-99",
            recipeId: "my-yaml-eval",
            state: "queued",
            params: {},
            metrics: [],
            artifactsDir: "./runs/job-yaml-99",
            createdAt: "2026-11-27T00:00:00Z",
            updatedAt: "2026-11-27T00:00:00Z",
          },
        });
      }
      return jsonResponse({});
    });

    const { container } = await render(
      <RecipesView sessions={[]} onRefresh={onRefresh} onNavigate={onNavigate} />,
    );
    await flushMicrotasks();

    expect(container.textContent).toContain("Custom YAML");
    const configBtn = Array.from(container.querySelectorAll("button")).find((b) =>
      b.textContent?.includes("Configure & Run"),
    )!;
    expect(configBtn).toBeDefined();
    await click(configBtn);

    const dialog = container.querySelector("dialog.custom-recipe-drawer")!;
    expect(dialog).not.toBeNull();

    const suiteSelect = dialog.querySelector<HTMLButtonElement>("#custom-param-suite")!;
    const batchInput = dialog.querySelector<HTMLInputElement>("#custom-param-batchSize")!;
    const dryRunCheck = dialog.querySelector<HTMLInputElement>("#custom-param-dryRun")!;
    await setSelectValue(suiteSelect, "gsm8k");
    await setInputValue(batchInput, "16");
    await click(dryRunCheck);

    await submitForm(dialog.querySelector("form")!);
    await flushMicrotasks();

    const submitCall = fetchSpy.mock.calls.find(([u]) => String(u) === "/api/jobs");
    expect(submitCall).toBeDefined();
    expect(JSON.parse(String(submitCall?.[1]?.body))).toMatchObject({
      recipeId: "my-yaml-eval",
      gpuPreferences: ["L4", "T4"],
      params: { suite: "gsm8k", batchSize: 16, dryRun: true },
    });
    expect(onNavigate).toHaveBeenCalledWith("training", { jobId: "job-yaml-99" });
  });

  it("TrainingStudio lists completed artifacts + Test LoRA in Chat CTA, and ChatPanel forwards loraPath/loraName", async () => {
    const onTestLoraInChat = vi.fn();
    const completedJob: JobRecord = {
      jobId: "job-lora-778899",
      recipeId: "train-sft-lora",
      gpu: "L4",
      state: "completed",
      params: { model: "Qwen/Qwen3-8B" },
      metrics: [{ step: 1, loss: 1.2, timestamp: "2026-11-27T00:00:01Z" }],
      artifactsDir: "/tmp/runs/job-lora-778899/output",
      createdAt: "2026-11-27T00:00:00Z",
      updatedAt: "2026-11-27T00:01:00Z",
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url === "/api/jobs/job-lora-778899/artifacts") {
        return jsonResponse({
          jobId: "job-lora-778899",
          artifactsDir: "/tmp/runs/job-lora-778899/output",
          isLoraAdapter: true,
          files: [
            { path: "adapter_config.json", sizeBytes: 512, mtimeIso: "2026-11-27T00:01:00Z" },
            {
              path: "adapter_model.safetensors",
              sizeBytes: 12_582_912,
              mtimeIso: "2026-11-27T00:01:00Z",
            },
          ],
        });
      }
      return jsonResponse({ job: completedJob });
    });

    class FakeEventSource {
      onmessage: ((e: MessageEvent) => void) | null = null;
      onerror: (() => void) | null = null;
      close() {}
    }
    vi.stubGlobal("EventSource", FakeEventSource);

    const { container } = await render(
      <TrainingStudio
        jobs={[completedJob]}
        onRefresh={async () => {}}
        onTestLoraInChat={onTestLoraInChat}
      />,
    );
    await flushMicrotasks();

    expect(container.textContent).toContain("Artifacts & Checkpoints");
    expect(container.textContent).toContain("adapter_config.json");
    expect(container.textContent).toContain("12.0 MB");

    const dlLink = container.querySelector<HTMLAnchorElement>(
      'a[href="/api/jobs/job-lora-778899/artifacts/adapter_config.json"]',
    );
    expect(dlLink).not.toBeNull();

    const testLoraBtn = Array.from(container.querySelectorAll("button")).find((b) =>
      b.textContent?.includes("Test LoRA in Chat"),
    )!;
    expect(testLoraBtn).toBeDefined();
    await click(testLoraBtn);

    expect(onTestLoraInChat).toHaveBeenCalledWith({
      loraPath: "/tmp/runs/job-lora-778899/output",
      loraName: "lora-778899",
      baseModel: "Qwen/Qwen3-8B",
    });

    vi.unstubAllGlobals();

    // Verify ChatPanel displays Active LoRA bar & forwards loraPath/loraName to /v1/chat/completions
    const onClearLora = vi.fn();
    const chatFetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      if (String(input).startsWith("/api/outputs")) return jsonResponse({ outputs: [] });
      return jsonResponse({ choices: [{ message: { content: "LoRA reply ready!" } }] });
    });

    const chatMount = await render(
      <GenAiStudio
        sessions={[]}
        onRefresh={async () => {}}
        initialTab="chat"
        activeLora={{
          loraPath: "/tmp/runs/job-lora-778899/output",
          loraName: "lora-778899",
          baseModel: "Qwen/Qwen3-8B",
        }}
        onClearLora={onClearLora}
      />,
    );
    await flushMicrotasks();

    const loraBar = chatMount.container.querySelector('[data-testid="active-lora-bar"]');
    expect(loraBar?.textContent).toContain("lora-778899");

    const chatTextarea = chatMount.container.querySelector<HTMLTextAreaElement>(
      'textarea[aria-label="Chat message"]',
    )!;
    await setInputValue(chatTextarea, "Test adapter");
    await submitForm(chatTextarea.closest("form")!);
    await flushMicrotasks();

    const chatCall = chatFetchSpy.mock.calls.find(([u]) => String(u) === "/v1/chat/completions");
    expect(JSON.parse(String(chatCall?.[1]?.body))).toMatchObject({
      model: "Qwen/Qwen3-8B",
      loraPath: "/tmp/runs/job-lora-778899/output",
      loraName: "lora-778899",
    });

    const clearBtn = chatMount.container.querySelector<HTMLButtonElement>(
      'button[aria-label="Clear LoRA adapter"]',
    )!;
    await click(clearBtn);
    expect(onClearLora).toHaveBeenCalledTimes(1);
  });

  it("VisionPanel uploads image files up to 25 MB via multipart/form-data", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      if (String(input).startsWith("/api/outputs")) return jsonResponse({ outputs: [] });
      return jsonResponse({
        text: "High-res architectural blueprint analyzed.",
        model: "Qwen/Qwen2.5-VL-3B-Instruct",
        width: 2400,
        height: 1600,
        elapsed_sec: 1.1,
        gpu: "L4",
        session: "cf-vision-1",
      });
    });

    const { container } = await render(
      <GenAiStudio sessions={[]} onRefresh={async () => {}} initialTab="vision" />,
    );
    await flushMicrotasks();

    const fileInput = container.querySelector<HTMLInputElement>("#vision-file")!;
    const largeValidFile = new File(["PNGDATA"], "blueprint-12mb.png", { type: "image/png" });
    Object.defineProperty(largeValidFile, "size", { value: 12 * 1024 * 1024 });

    await act(async () => {
      Object.defineProperty(fileInput, "files", {
        configurable: true,
        value: [largeValidFile],
      });
      fileInput.dispatchEvent(new Event("change", { bubbles: true }));
    });

    expect(container.querySelector(".banner.error")).toBeNull();
    await submitForm(fileInput.closest("form")!);
    await flushMicrotasks();

    const visionCall = fetchSpy.mock.calls.find(([u]) => String(u) === "/api/generate/vision");
    expect(visionCall).toBeDefined();
    expect(visionCall?.[1]?.body).toBeInstanceOf(FormData);
    const fd = visionCall?.[1]?.body as FormData;
    expect(fd.get("file")).toBeInstanceOf(File);
    expect((fd.get("file") as File).name).toBe("blueprint-12mb.png");
    expect(container.textContent).toContain("High-res architectural blueprint analyzed.");
  });
});
