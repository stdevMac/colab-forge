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
});
