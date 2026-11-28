import { act } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { SessionRecord } from "../src/api";
import { GenAiStudio } from "../src/components/GenAiStudio";
import {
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

    // All capability tabs including Embeddings are present
    expect(container.textContent).toContain("Image Generation");
    expect(container.textContent).toContain("Voice TTS");
    expect(container.textContent).toContain("Whisper STT");
    expect(container.textContent).toContain("Embeddings");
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
      model: "large-v3-turbo",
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

  it("uploads selected audio file via multipart/form-data and shows ColdStartProgress while waking", async () => {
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
      stage: "waiting-health",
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
    const formData = transcribeCall?.[1]?.body;
    expect(formData).toBeInstanceOf(FormData);
    const uploaded = (formData as FormData).get("file");
    expect(uploaded).toBeInstanceOf(File);
    expect((uploaded as File).name).toBe("meeting.wav");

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

    const modelSelect = container.querySelector<HTMLButtonElement>("#img-model")!;
    expect(modelSelect).not.toBeNull();
    expect(modelSelect.getAttribute("data-value")).toBe("Tongyi-MAI/Z-Image-Turbo");
    const { values: optionValues } = await inspectForgeSelect(modelSelect);
    expect(optionValues).toEqual([
      "Tongyi-MAI/Z-Image-Turbo",
      "Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers",
      "stabilityai/sdxl-turbo",
    ]);

    const formulaStrip = container.querySelector('[data-testid="model-formula-strip"]')!;
    expect(formulaStrip.textContent).toContain("Ungated");
    expect(formulaStrip.textContent).toContain("9 steps");

    await setSelectValue(modelSelect, "Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers");
    expect(formulaStrip.textContent).toContain("Ungated");
    expect(formulaStrip.textContent).toContain("2 steps");

    const form = modelSelect.closest("form")!;
    await submitForm(form);
    await flushMicrotasks();

    const imgCall = fetchSpy.mock.calls.find(([u]) => String(u) === "/v1/images/generations");
    expect(imgCall).toBeDefined();
    expect(JSON.parse(String(imgCall?.[1]?.body))).toMatchObject({
      model: "Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers",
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
    const modelSelect = container.querySelector<HTMLButtonElement>("#music-model")!;
    expect(modelSelect.getAttribute("data-value")).toBe("facebook/musicgen-stereo-small");
    const { values: musicOptions } = await inspectForgeSelect(modelSelect);
    expect(musicOptions).toEqual([
      "facebook/musicgen-stereo-small",
      "facebook/musicgen-small",
      "cvssp/audioldm2-music",
    ]);
    await setInputValue(durationInput, "12");
    await setSelectValue(modelSelect, "cvssp/audioldm2-music");

    const form = durationInput.closest("form")!;
    await submitForm(form);
    await flushMicrotasks();

    const musicCall = fetchSpy.mock.calls.find(([u]) => String(u) === "/api/generate/music");
    expect(musicCall).toBeDefined();
    const payload = JSON.parse(String(musicCall?.[1]?.body));
    expect(payload.durationSec).toBe(12);
    expect(payload.model).toBe("cvssp/audioldm2-music");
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

    const videoModelSelect = container.querySelector<HTMLButtonElement>("#video-model")!;
    const resSelect = container.querySelector<HTMLButtonElement>("#video-resolution")!;
    const framesSelect = container.querySelector<HTMLButtonElement>("#video-frames")!;
    const stepsInput = container.querySelector<HTMLInputElement>("#video-steps")!;
    const negInput = container.querySelector<HTMLInputElement>("#video-neg-prompt")!;

    const { values: videoOptions } = await inspectForgeSelect(videoModelSelect);
    expect(videoOptions).toEqual([
      "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
      "Lightricks/LTX-Video-0.9.5",
    ]);

    // Switching model auto-adjusts optimal steps, resolution, and frames
    await setSelectValue(videoModelSelect, "Lightricks/LTX-Video-0.9.5");
    expect(resSelect.getAttribute("data-value")).toBe("768x512");
    expect(stepsInput.value).toBe("24");
    expect(framesSelect.getAttribute("data-value")).toBe("25");
    expect(container.textContent).toContain("Diffusers LTXPipeline");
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
      steps: 24,
      model: "Lightricks/LTX-Video-0.9.5",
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

    const modelSelect = container.querySelector<HTMLButtonElement>("#vision-model")!;
    const { values: visionValues } = await inspectForgeSelect(modelSelect);
    expect(visionValues).toEqual(["Qwen/Qwen2.5-VL-3B-Instruct", "Qwen/Qwen3-VL-4B-Instruct"]);

    await setSelectValue(modelSelect, "Qwen/Qwen3-VL-4B-Instruct");

    const form = modelSelect.closest("form")!;
    await submitForm(form);
    await flushMicrotasks();

    const visionCall = fetchSpy.mock.calls.find(([u]) => String(u) === "/api/generate/vision");
    expect(visionCall).toBeDefined();
    expect(JSON.parse(String(visionCall?.[1]?.body))).toMatchObject({
      imagePath: "./outputs/images/dashboard.png",
      model: "Qwen/Qwen3-VL-4B-Instruct",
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
            encoder.encode(
              'data: {"choices":[{"delta":{"reasoning_content":"Checking GPU state..."}}]}\n\n',
            ),
          );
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

    const modelSelect = container.querySelector<HTMLButtonElement>("#chat-model-select")!;
    expect(modelSelect).not.toBeNull();
    const { groups, values: allChatValues } = await inspectForgeSelect(modelSelect);
    expect(groups).toEqual(["Live-Verified LLMs", "Custom / Untested"]);
    expect(allChatValues).toEqual([
      "Qwen/Qwen2.5-7B-Instruct",
      "Qwen/Qwen3-4B",
      "Qwen/Qwen3-8B",
      "__custom__",
    ]);

    await setSelectValue(modelSelect, "Qwen/Qwen3-8B");
    const reasoningSelect = container.querySelector<HTMLButtonElement>("#chat-reasoning-select")!;
    const backendSelect = container.querySelector<HTMLButtonElement>("#chat-backend-select")!;
    await setSelectValue(reasoningSelect, "high");
    await setSelectValue(backendSelect, "transformers");

    const formulaStrip = container.querySelector('[data-testid="model-formula-strip"]')!;
    expect(formulaStrip.textContent).toContain("Ungated");
    expect(formulaStrip.textContent).toContain("18 GB VRAM");
    expect(formulaStrip.textContent).toContain("NF4");

    const chatInput = container.querySelector<HTMLTextAreaElement>(
      'textarea[aria-label="Chat message"]',
    )!;
    expect(chatInput).not.toBeNull();
    await setInputValue(chatInput, "Hello GPU");
    await submitForm(chatInput.closest("form")!);
    await flushMicrotasks();

    const chatCall = fetchSpy.mock.calls.find(([u]) => String(u) === "/v1/chat/completions");
    expect(chatCall).toBeDefined();
    expect(JSON.parse(String(chatCall?.[1]?.body))).toMatchObject({
      model: "Qwen/Qwen3-8B",
      reasoning_effort: "high",
      backend: "transformers",
      stream: true,
    });
    expect(container.textContent).toContain("Colab Forge!");
    expect(container.textContent).toContain("Thought process");
    expect(container.textContent).toContain("Checking GPU state...");

    // Switching dropdown later MUST NOT retroactively relabel the earlier assistant message
    await setSelectValue(modelSelect, "Qwen/Qwen3-4B");
    expect(container.textContent).toContain("Qwen3-8B");
  });

  it("generates batch embeddings and renders pairwise cosine similarity matrix on Embeddings tab", async () => {
    const onRefresh = vi.fn().mockResolvedValue(undefined);
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.startsWith("/api/outputs")) {
        return jsonResponse({ outputs: [] });
      }
      return jsonResponse({
        object: "list",
        model: "Qwen/Qwen3-Embedding-0.6B",
        data: [
          { object: "embedding", index: 0, embedding: [1, 0, 0, 0] },
          { object: "embedding", index: 1, embedding: [0.8, 0.6, 0, 0] },
          { object: "embedding", index: 2, embedding: [0, 0, 1, 0] },
        ],
        usage: { prompt_tokens: 24, total_tokens: 24 },
      });
    });

    const { container } = await render(
      <GenAiStudio sessions={[]} onRefresh={onRefresh} initialTab="embeddings" />,
    );
    await flushMicrotasks();

    const modelSelect = container.querySelector<HTMLButtonElement>("#embed-model")!;
    expect(modelSelect).not.toBeNull();
    const { values: embedModels } = await inspectForgeSelect(modelSelect);
    expect(embedModels).toEqual([
      "BAAI/bge-small-en-v1.5",
      "Qwen/Qwen3-Embedding-0.6B",
      "Snowflake/snowflake-arctic-embed-l-v2.0",
    ]);
    await setSelectValue(modelSelect, "Qwen/Qwen3-Embedding-0.6B");

    const dimsSelect = container.querySelector<HTMLButtonElement>("#embed-dimensions")!;
    await setSelectValue(dimsSelect, "512");

    const textarea = container.querySelector<HTMLTextAreaElement>("#embed-input")!;
    await setInputValue(textarea, "GPU training\nLoRA fine-tuning\nBanana bread");
    await submitForm(textarea.closest("form")!);
    await flushMicrotasks();

    const embedCall = fetchSpy.mock.calls.find(([u]) => String(u) === "/v1/embeddings");
    expect(embedCall).toBeDefined();
    expect(JSON.parse(String(embedCall?.[1]?.body))).toEqual({
      input: ["GPU training", "LoRA fine-tuning", "Banana bread"],
      model: "Qwen/Qwen3-Embedding-0.6B",
      dimensions: 512,
    });

    expect(container.textContent).toContain("4 dims");
    expect(container.textContent).toContain("3 vectors");
    expect(container.textContent).toContain("24 tokens");
    const matrix = container.querySelector('table[aria-label="Pairwise cosine similarity matrix"]');
    expect(matrix).not.toBeNull();
    expect(matrix?.textContent).toContain("0.80");
    expect(matrix?.textContent).toContain("0.00");
    expect(onRefresh).toHaveBeenCalled();
  });

  it("supports 2 live-verified TTS engines and 11 grouped Kokoro voices across 4 verified languages", async () => {
    vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:http://127.0.0.1/tts-clip");
    const onRefresh = vi.fn().mockResolvedValue(undefined);
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.startsWith("/api/outputs")) {
        return jsonResponse({ outputs: [] });
      }
      return new Response(new Uint8Array([82, 73, 70, 70]), {
        status: 200,
        headers: { "Content-Type": "audio/wav" },
      });
    });

    const { container } = await render(
      <GenAiStudio sessions={[]} onRefresh={onRefresh} initialTab="tts" />,
    );
    await flushMicrotasks();

    const engineSelect = container.querySelector<HTMLButtonElement>("#tts-model")!;
    const { values: engines } = await inspectForgeSelect(engineSelect);
    expect(engines).toEqual(["hexgrad/Kokoro-82M", "suno/bark-small"]);

    const voiceSelect = container.querySelector<HTMLButtonElement>("#tts-voice")!;
    const { values: voices, groups: languages } = await inspectForgeSelect(voiceSelect);
    expect(voices.length).toBe(11);
    expect(languages).toEqual(["US English", "UK English", "Spanish", "Japanese", "Mandarin"]);

    await setSelectValue(voiceSelect, "jf_alpha");
    await submitForm(engineSelect.closest("form")!);
    await flushMicrotasks();

    const speechCall = fetchSpy.mock.calls.find(([u]) => String(u) === "/v1/audio/speech");
    expect(speechCall).toBeDefined();
    expect(JSON.parse(String(speechCall?.[1]?.body))).toMatchObject({
      model: "hexgrad/Kokoro-82M",
      voice: "jf_alpha",
    });

    // Switching to Bark hides Kokoro voice selector & shows Bark tip
    await setSelectValue(engineSelect, "suno/bark-small");
    expect(container.querySelector("#tts-voice")).toBeNull();
    expect(container.textContent).toContain("[laughter]");
  });
});
