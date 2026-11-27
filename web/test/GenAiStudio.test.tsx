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
  submitForm,
} from "./render-helper";

afterEach(async () => {
  await cleanup();
  vi.restoreAllMocks();
});

describe("GenAiStudio", () => {
  it("renders Whisper STT panel, transcribes via local file path, and copies transcript", async () => {
    const writeText = mockClipboard();
    const onRefresh = vi.fn().mockResolvedValue(undefined);
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      jsonResponse({
        text: "Welcome to colab forge audio transcription.",
        language: "en",
        duration: 3.7,
        local_path: "./outputs/stt-2026.txt",
      }),
    );

    const { container } = await render(<GenAiStudio sessions={[]} onRefresh={onRefresh} />);

    expect(container.textContent).toContain("Whisper STT (Audio Transcription)");
    expect(container.textContent).toContain("Image Generation (image-flux)");
    expect(container.textContent).toContain("Voice TTS (voice-tts)");
    expect(container.textContent).toContain("Quick LLM Chat (llm-serve)");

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

    expect(fetchSpy).toHaveBeenCalledTimes(1);
    const [url, init] = fetchSpy.mock.calls[0]!;
    expect(url).toBe("/v1/audio/transcriptions");
    expect(JSON.parse(String(init?.body))).toEqual({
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
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockReturnValueOnce(pendingFetch);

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
      <GenAiStudio sessions={[wakingSession]} onRefresh={onRefresh} />,
    );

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

    expect(fetchSpy).toHaveBeenCalledTimes(1);
    const body = JSON.parse(String(fetchSpy.mock.calls[0]?.[1]?.body));
    expect(body.filename).toBe("meeting.wav");
    expect(body.audio_base64).toBe(btoa("RIFFDATA"));

    await act(async () => {
      resolveFetch(jsonResponse({ text: "Uploaded audio transcript" }));
    });
    await flushMicrotasks();

    expect(container.textContent).toContain("Uploaded audio transcript");
  });
});
