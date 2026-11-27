import { act } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { SessionRecord } from "../src/api";
import { GenAiStudio } from "../src/components/GenAiStudio";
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

describe("GenAiStudio", () => {
  it("switches to Whisper STT tab, transcribes via local file path, and copies transcript", async () => {
    const writeText = mockClipboard();
    const onRefresh = vi.fn().mockResolvedValue(undefined);
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.startsWith("/api/outputs")) {
        return jsonResponse({ outputs: [] });
      }
      return jsonResponse({
        text: "Welcome to colab forge audio transcription.",
        language: "en",
        duration: 3.7,
        local_path: "./outputs/stt-2026.txt",
      });
    });

    const { container } = await render(<GenAiStudio sessions={[]} onRefresh={onRefresh} />);
    await flushMicrotasks();

    // All 4 focused capability tabs are present
    expect(container.textContent).toContain("Image Generation");
    expect(container.textContent).toContain("Voice TTS");
    expect(container.textContent).toContain("Whisper STT");
    expect(container.textContent).toContain("LLM Chat");

    // Switch to Whisper STT sub-tab
    const sttTab = Array.from(container.querySelectorAll('[role="tab"]')).find((b) =>
      b.textContent?.includes("Whisper STT"),
    );
    expect(sttTab).toBeDefined();
    await click(sttTab!);

    const pathInput = container.querySelector<HTMLInputElement>("#stt-filepath");
    const langInput = container.querySelector<HTMLInputElement>("#stt-language");
    const promptInput = container.querySelector<HTMLInputElement>("#stt-prompt");
    expect(pathInput).not.toBeNull();

    await setInputValue(pathInput!, "./outputs/sample.wav");
    await setInputValue(langInput!, "en");
    await setInputValue(promptInput!, "colab-forge");

    const form = pathInput!.closest("form")!;
    await submitForm(form);
    await flushMicrotasks();

    const transcribeCall = fetchSpy.mock.calls.find(
      ([u]) => String(u) === "/v1/audio/transcriptions",
    );
    expect(transcribeCall).toBeDefined();
    expect(JSON.parse(String(transcribeCall?.[1]?.body))).toEqual({
      filePath: "./outputs/sample.wav",
      language: "en",
      prompt: "colab-forge",
    });

    expect(container.textContent).toContain("Welcome to colab forge audio transcription.");
    expect(container.textContent).toContain("3.7s");
    expect(container.textContent).toContain("./outputs/stt-2026.txt");
    expect(onRefresh).toHaveBeenCalled();

    const copyTranscriptBtn = Array.from(container.querySelectorAll("button")).find((b) =>
      b.textContent?.includes("Copy Transcript"),
    );
    expect(copyTranscriptBtn).toBeDefined();
    await click(copyTranscriptBtn!);
    expect(writeText).toHaveBeenCalledWith("Welcome to colab forge audio transcription.");
  });

  it("uploads selected audio file as base64 JSON and shows ColdStartProgress while waking", async () => {
    const onRefresh = vi.fn().mockResolvedValue(undefined);
    let resolveFetch!: (res: Response) => void;
    const pendingFetch = new Promise<Response>((resolve) => {
      resolveFetch = resolve;
    });
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
      if (String(input).startsWith("/api/outputs")) {
        return Promise.resolve(jsonResponse({ outputs: [] }));
      }
      return pendingFetch;
    });

    const wakingSession: SessionRecord = {
      name: "cf-whisper-1",
      recipeId: "whisper-stt",
      kind: "service",
      gpu: "T4",
      status: "bootstrapping",
      stage: "tunneling",
      localPort: 18090,
      remotePort: 8090,
      startedAt: "2026-11-26T00:00:00Z",
      lastActivityAt: "2026-11-26T00:00:00Z",
      idleTimeoutSec: 600,
      estimatedCuSpent: 0,
      endpoint: null,
      urls: {},
    };

    const { container } = await render(
      <GenAiStudio sessions={[wakingSession]} onRefresh={onRefresh} activeSubTab="stt" />,
    );
    await flushMicrotasks();

    // ColdStartProgress is visible immediately for the waking whisper-stt session
    expect(container.textContent).toContain("Waking whisper-stt on T4");
    expect(container.textContent).toContain("Loading Model");

    const fileInput = container.querySelector<HTMLInputElement>("#stt-file")!;
    const file = new File(["RIFFDATA"], "meeting.wav", { type: "audio/wav" });

    await act(async () => {
      Object.defineProperty(fileInput, "files", {
        configurable: true,
        value: [file],
      });
      fileInput.dispatchEvent(new Event("change", { bubbles: true }));
    });

    expect(container.textContent).toContain("meeting.wav");

    const form = fileInput.closest("form")!;
    await submitForm(form);
    await flushMicrotasks();

    const transcribeCall = fetchSpy.mock.calls.find(
      ([u]) => String(u) === "/v1/audio/transcriptions",
    );
    expect(transcribeCall).toBeDefined();
    const body = JSON.parse(String(transcribeCall?.[1]?.body));
    expect(body.filename).toBe("meeting.wav");
    expect(body.audio_base64).toBe(btoa("RIFFDATA"));

    await act(async () => {
      resolveFetch(jsonResponse({ text: "Uploaded audio transcript" }));
    });
    await flushMicrotasks();

    expect(container.textContent).toContain("Uploaded audio transcript");
  });

  it("selects Image model & formula strip and passes model to /v1/images/generations", async () => {
    const onRefresh = vi.fn().mockResolvedValue(undefined);
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.startsWith("/api/outputs")) {
        return jsonResponse({ outputs: [] });
      }
      return jsonResponse({
        created: 1732700000,
        data: [
          {
            url: "/outputs/images/forge-01.png",
            local_path: "./outputs/images/forge-01.png",
          },
        ],
      });
    });

    const { container } = await render(
      <GenAiStudio sessions={[]} onRefresh={onRefresh} initialTab="image" />,
    );
    await flushMicrotasks();

    const modelSelect = container.querySelector<HTMLSelectElement>("#img-model")!;
    expect(modelSelect).not.toBeNull();
    expect(modelSelect.value).toBe("Tongyi-MAI/Z-Image-Turbo");
    const optionValues = Array.from(modelSelect.options).map((o) => o.value);
    expect(optionValues).toEqual([
      "Tongyi-MAI/Z-Image-Turbo",
      "black-forest-labs/FLUX.1-schnell",
      "stabilityai/sdxl-turbo",
    ]);

    const formulaStrip = container.querySelector('[data-testid="model-formula-strip"]')!;
    expect(formulaStrip.textContent).toContain("Ungated");
    expect(formulaStrip.textContent).toContain("9 steps");

    await setSelectValue(modelSelect, "black-forest-labs/FLUX.1-schnell");
    expect(formulaStrip.textContent).toContain("Needs HF_TOKEN");
    expect(formulaStrip.textContent).toContain("4 steps");

    const form = modelSelect.closest("form")!;
    await submitForm(form);
    await flushMicrotasks();

    const imgCall = fetchSpy.mock.calls.find(([u]) => String(u) === "/v1/images/generations");
    expect(imgCall).toBeDefined();
    expect(JSON.parse(String(imgCall?.[1]?.body))).toMatchObject({
      model: "black-forest-labs/FLUX.1-schnell",
      size: "1024x1024",
    });
  });

  it("generates music on the Music tab with genre chip, duration, and model", async () => {
    const onRefresh = vi.fn().mockResolvedValue(undefined);
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.startsWith("/api/outputs")) {
        return jsonResponse({ outputs: [] });
      }
      return jsonResponse({
        local_path: "./outputs/music/synth-01.wav",
        url: "/outputs/music/synth-01.wav",
        filename: "synth-01.wav",
        duration_sec: 12,
        sample_rate: 32000,
        gpu: "L4",
        session: "cf-music-1",
      });
    });

    const { container } = await render(
      <GenAiStudio sessions={[]} onRefresh={onRefresh} initialTab="music" />,
    );
    await flushMicrotasks();

    const synthChip = Array.from(container.querySelectorAll("button")).find((b) =>
      b.textContent?.includes("Cyberpunk Synthwave"),
    );
    expect(synthChip).toBeDefined();
    await click(synthChip!);

    const durationInput = container.querySelector<HTMLInputElement>("#music-duration")!;
    const modelSelect = container.querySelector<HTMLSelectElement>("#music-model")!;
    const musicOptions = Array.from(modelSelect.options).map((o) => o.value);
    expect(musicOptions).toEqual([
      "facebook/musicgen-small",
      "facebook/musicgen-medium",
      "facebook/musicgen-melody",
    ]);
    await setInputValue(durationInput, "12");
    await setSelectValue(modelSelect, "facebook/musicgen-medium");

    const form = durationInput.closest("form")!;
    await submitForm(form);
    await flushMicrotasks();

    const musicCall = fetchSpy.mock.calls.find(([u]) => String(u) === "/api/generate/music");
    expect(musicCall).toBeDefined();
    const payload = JSON.parse(String(musicCall?.[1]?.body));
    expect(payload.durationSec).toBe(12);
    expect(payload.model).toBe("facebook/musicgen-medium");
    expect(payload.prompt).toContain("cyberpunk synthwave");

    const audioEl = container.querySelector("audio");
    expect(audioEl).not.toBeNull();
    expect(audioEl?.getAttribute("src")).toBe("/outputs/music/synth-01.wav");
    expect(container.textContent).toContain("./outputs/music/synth-01.wav");
  });

  it("generates video on the Video tab, auto-adjusts formula defaults, and renders inline player", async () => {
    const onRefresh = vi.fn().mockResolvedValue(undefined);
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.startsWith("/api/outputs")) {
        return jsonResponse({ outputs: [] });
      }
      return jsonResponse({
        local_path: "./outputs/videos/lake-01.mp4",
        url: "/outputs/videos/lake-01.mp4",
        filename: "lake-01.mp4",
        frames: 41,
        fps: 16,
        width: 640,
        height: 384,
        gpu: "A100",
        session: "cf-video-1",
      });
    });

    const { container } = await render(
      <GenAiStudio sessions={[]} onRefresh={onRefresh} initialTab="video" />,
    );
    await flushMicrotasks();

    const videoModelSelect = container.querySelector<HTMLSelectElement>("#video-model")!;
    const resSelect = container.querySelector<HTMLSelectElement>("#video-resolution")!;
    const framesSelect = container.querySelector<HTMLSelectElement>("#video-frames")!;
    const stepsInput = container.querySelector<HTMLInputElement>("#video-steps")!;
    const negInput = container.querySelector<HTMLInputElement>("#video-neg-prompt")!;

    expect(Array.from(videoModelSelect.options).map((o) => o.value)).toEqual([
      "Lightricks/LTX-Video",
      "Lightricks/LTX-Video-0.9.5",
      "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
      "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
    ]);

    // Switching model auto-adjusts optimal steps, resolution, and frames
    await setSelectValue(videoModelSelect, "Wan-AI/Wan2.2-TI2V-5B-Diffusers");
    expect(resSelect.value).toBe("832x480");
    expect(stepsInput.value).toBe("30");
    expect(framesSelect.value).toBe("41");
    expect(container.textContent).toContain("Diffusers WanPipeline");
    expect(container.textContent).toContain("H.264 MP4");

    await setSelectValue(resSelect, "640x384");
    await setSelectValue(framesSelect, "41");
    await setInputValue(negInput, "blurry, flicker");

    const form = resSelect.closest("form")!;
    await submitForm(form);
    await flushMicrotasks();

    const videoCall = fetchSpy.mock.calls.find(([u]) => String(u) === "/api/generate/video");
    expect(videoCall).toBeDefined();
    expect(JSON.parse(String(videoCall?.[1]?.body))).toMatchObject({
      width: 640,
      height: 384,
      numFrames: 41,
      steps: 30,
      model: "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
      negativePrompt: "blurry, flicker",
    });

    const videoEl = container.querySelector("video");
    expect(videoEl).not.toBeNull();
    expect(videoEl?.getAttribute("src")).toBe("/outputs/videos/lake-01.mp4");
    expect(container.textContent).toContain("41 frames");
    expect(container.textContent).toContain("16 fps");
    expect(container.textContent).toContain("A100");
  });

  it("analyzes a recently archived image on the Vision tab with Regular & Abliterated VLMs", async () => {
    const onRefresh = vi.fn().mockResolvedValue(undefined);
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.startsWith("/api/outputs")) {
        return jsonResponse({
          outputs: [
            {
              kind: "image",
              filename: "dashboard.png",
              relativePath: "images/dashboard.png",
              url: "/outputs/images/dashboard.png",
              localPath: "./outputs/images/dashboard.png",
              sizeBytes: 24500,
              createdAt: "2026-11-27T00:00:00Z",
            },
          ],
        });
      }
      return jsonResponse({
        text: "The UI shows a dark sidebar with clear typography and balanced spacing.",
        model: "Qwen/Qwen3-VL-8B-Instruct",
        width: 1024,
        height: 768,
        elapsed_sec: 1.4,
        gpu: "L4",
        session: "cf-vision-1",
      });
    });

    const { container } = await render(
      <GenAiStudio sessions={[]} onRefresh={onRefresh} initialTab="vision" />,
    );
    await flushMicrotasks();

    // Quick-pick the archived image
    const quickPickBtn = container.querySelector<HTMLButtonElement>(".vision-quickpick-btn");
    expect(quickPickBtn).not.toBeNull();
    await click(quickPickBtn!);

    // Click quick prompt chip & verify Vision optgroups
    const auditChip = Array.from(container.querySelectorAll("button")).find((b) =>
      b.textContent?.includes("Audit UI / layout"),
    );
    expect(auditChip).toBeDefined();
    await click(auditChip!);

    const modelSelect = container.querySelector<HTMLSelectElement>("#vision-model")!;
    const visionGroups = Array.from(modelSelect.querySelectorAll("optgroup")).map((g) => g.label);
    expect(visionGroups).toEqual(["Regular VLMs", "Abliterated / Uncensored VLMs"]);
    const visionValues = Array.from(modelSelect.options).map((o) => o.value);
    expect(visionValues).toContain("LiquidAI/LFM2-VL-1.6B");
    expect(visionValues).toContain("thinkingmachines/Inkling-2-Mini");
    expect(visionValues).toContain("huihui-ai/Qwen2.5-VL-7B-Instruct-abliterated");

    await setSelectValue(modelSelect, "Qwen/Qwen3-VL-8B-Instruct");

    const form = modelSelect.closest("form")!;
    await submitForm(form);
    await flushMicrotasks();

    const visionCall = fetchSpy.mock.calls.find(([u]) => String(u) === "/api/generate/vision");
    expect(visionCall).toBeDefined();
    expect(JSON.parse(String(visionCall?.[1]?.body))).toMatchObject({
      imagePath: "./outputs/images/dashboard.png",
      model: "Qwen/Qwen3-VL-8B-Instruct",
    });

    expect(container.textContent).toContain("dark sidebar with clear typography");
    expect(container.textContent).toContain("1.4s");
  });

  it("streams LLM Chat tokens via SSE and supports grouped 2026, Standard & Abliterated models", async () => {
    const onRefresh = vi.fn().mockResolvedValue(undefined);
    const encoder = new TextEncoder();

    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.startsWith("/api/outputs")) {
        return jsonResponse({ outputs: [] });
      }
      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(
            encoder.encode('data: {"choices":[{"delta":{"content":"Colab "}}]}\n\n'),
          );
          controller.enqueue(
            encoder.encode('data: {"choices":[{"delta":{"content":"Forge!"}}]}\n\n'),
          );
          controller.enqueue(encoder.encode("data: [DONE]\n\n"));
          controller.close();
        },
      });
      return new Response(stream, {
        status: 200,
        headers: { "Content-Type": "text/event-stream" },
      });
    });

    const { container } = await render(
      <GenAiStudio sessions={[]} onRefresh={onRefresh} initialTab="chat" />,
    );
    await flushMicrotasks();

    const modelSelect = container.querySelector<HTMLSelectElement>("#chat-model-select")!;
    expect(modelSelect).not.toBeNull();
    const groups = Array.from(modelSelect.querySelectorAll("optgroup")).map((g) => g.label);
    expect(groups).toEqual([
      "Liquid AI & Inkling (2026 Architectures)",
      "Standard Open-Weight LLMs",
      "Abliterated / Uncensored (Ungated)",
      "Custom",
    ]);

    const allChatValues = Array.from(modelSelect.options).map((o) => o.value);
    expect(allChatValues).toContain("LiquidAI/LFM2.5-1.2B-Instruct");
    expect(allChatValues).toContain("thinkingmachines/Inkling-2-Mini");
    expect(allChatValues).toContain(
      "PhillyLabs/LFM2.5-2.6B-UNCENSORED-ABLITERATED-PHILADELPHIA-CLASS",
    );

    await setSelectValue(modelSelect, "huihui-ai/Huihui-Qwen3-8B-abliterated-v2");
    const formulaStrip = container.querySelector('[data-testid="model-formula-strip"]')!;
    expect(formulaStrip.textContent).toContain("Ungated");
    expect(formulaStrip.textContent).toContain("Abliterated");
    expect(formulaStrip.textContent).toContain("18 GB VRAM");
    expect(formulaStrip.textContent).toContain("Streaming SSE");

    const chatInput = container.querySelector<HTMLInputElement>(
      'input[aria-label="Chat message"]',
    )!;
    await setInputValue(chatInput, "Hello GPU");
    await submitForm(chatInput.closest("form")!);
    await flushMicrotasks();

    const chatCall = fetchSpy.mock.calls.find(([u]) => String(u) === "/v1/chat/completions");
    expect(chatCall).toBeDefined();
    expect(JSON.parse(String(chatCall?.[1]?.body))).toMatchObject({
      model: "huihui-ai/Huihui-Qwen3-8B-abliterated-v2",
      stream: true,
    });
    expect(container.textContent).toContain("Colab Forge!");
  });
});
