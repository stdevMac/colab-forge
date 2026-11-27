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

  it("generates video on the Video tab and renders inline video player with metadata badges", async () => {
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

    const resSelect = container.querySelector<HTMLSelectElement>("#video-resolution")!;
    const framesSelect = container.querySelector<HTMLSelectElement>("#video-frames")!;
    const negInput = container.querySelector<HTMLInputElement>("#video-neg-prompt")!;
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
      negativePrompt: "blurry, flicker",
    });

    const videoEl = container.querySelector("video");
    expect(videoEl).not.toBeNull();
    expect(videoEl?.getAttribute("src")).toBe("/outputs/videos/lake-01.mp4");
    expect(container.textContent).toContain("41 frames");
    expect(container.textContent).toContain("16 fps");
    expect(container.textContent).toContain("A100");
  });

  it("analyzes a recently archived image on the Vision tab", async () => {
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
        model: "Qwen/Qwen2.5-VL-7B-Instruct",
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

    // Click quick prompt chip & select 7B VL model
    const auditChip = Array.from(container.querySelectorAll("button")).find((b) =>
      b.textContent?.includes("Audit UI / layout"),
    );
    expect(auditChip).toBeDefined();
    await click(auditChip!);

    const modelSelect = container.querySelector<HTMLSelectElement>("#vision-model")!;
    await setSelectValue(modelSelect, "Qwen/Qwen2.5-VL-7B-Instruct");

    const form = modelSelect.closest("form")!;
    await submitForm(form);
    await flushMicrotasks();

    const visionCall = fetchSpy.mock.calls.find(([u]) => String(u) === "/api/generate/vision");
    expect(visionCall).toBeDefined();
    expect(JSON.parse(String(visionCall?.[1]?.body))).toMatchObject({
      imagePath: "./outputs/images/dashboard.png",
      model: "Qwen/Qwen2.5-VL-7B-Instruct",
    });

    expect(container.textContent).toContain("dark sidebar with clear typography");
    expect(container.textContent).toContain("1.4s");
  });

  it("streams LLM Chat tokens via SSE and supports grouped Standard & Abliterated models", async () => {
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
    expect(groups).toContain("Standard Models");
    expect(groups).toContain("Abliterated / Uncensored");

    await setSelectValue(modelSelect, "huihui-ai/Qwen3-8B-abliterated");

    const chatInput = container.querySelector<HTMLInputElement>(
      'input[aria-label="Chat message"]',
    )!;
    await setInputValue(chatInput, "Hello GPU");
    await submitForm(chatInput.closest("form")!);
    await flushMicrotasks();

    const chatCall = fetchSpy.mock.calls.find(([u]) => String(u) === "/v1/chat/completions");
    expect(chatCall).toBeDefined();
    expect(JSON.parse(String(chatCall?.[1]?.body))).toMatchObject({
      model: "huihui-ai/Qwen3-8B-abliterated",
      stream: true,
    });
    expect(container.textContent).toContain("Colab Forge!");
  });
});
