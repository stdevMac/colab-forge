import { afterEach, describe, expect, it, vi } from "vitest";
import {
  analyzeImage,
  cancelJob,
  createEmbeddings,
  fetchDoctor,
  fetchOutputs,
  fetchStatus,
  fileToBase64,
  generateImage,
  generateMusic,
  generateSpeech,
  generateVideo,
  isSafeOutputUrl,
  preflightDataset,
  readKeepaliveOrJson,
  streamChatCompletion,
  subscribeUnauthorized,
  transcribeAudio,
} from "../src/api";
import { jsonResponse } from "./render-helper";

afterEach(() => {
  vi.restoreAllMocks();
});

describe("api helpers", () => {
  it("fetches doctor status from /api/doctor", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({
        auth: {
          colabInstalled: true,
          colabVersion: "0.2.0",
          authenticated: true,
          email: "user@example.com",
          sshKeyReady: true,
          issues: [],
        },
        usage: {
          balanceCu: 98.5,
          burnRateCuHr: 0,
          activeAssignments: 0,
          checkedAt: "2026-11-26T00:00:00Z",
        },
        nodeVersion: "v22.0.0",
        platform: "darwin",
      }),
    );

    const res = await fetchDoctor();
    expect(fetchSpy).toHaveBeenCalledWith("/api/doctor");
    expect(res.auth.authenticated).toBe(true);
    expect(res.usage?.balanceCu).toBe(98.5);
  });

  it("fetches daemon status from /api/status", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({
        version: "0.1.0",
        port: 7860,
        uptimeSec: 42,
        sessions: [],
        jobs: [],
        policy: {
          balanceFloorCu: 5,
          maxSessionCu: 25,
          defaultServiceIdleSec: 600,
          stopOnDaemonExit: true,
        },
      }),
    );

    const status = await fetchStatus();
    expect(status.port).toBe(7860);
    expect(status.sessions).toEqual([]);
  });

  it("preflightDataset handles valid JSONL, validation errors, and 404 gracefully", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      jsonResponse({ ok: true, isLocal: true, lineCount: 12, format: "messages" }),
    );
    const okRes = await preflightDataset("examples/sample_sft.jsonl");
    expect(okRes).toEqual({
      ok: true,
      isLocal: true,
      lineCount: 12,
      format: "messages",
      error: undefined,
    });

    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      jsonResponse({ ok: false, isLocal: true, error: "Line 3: missing output field" }, 400),
    );
    const errRes = await preflightDataset("./bad.jsonl");
    expect(errRes.ok).toBe(false);
    expect(errRes.error).toContain("Line 3");

    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(new Response("Not Found", { status: 404 }));
    const fallbackRes = await preflightDataset("examples/sample_sft.jsonl");
    expect(fallbackRes.ok).toBe(true);
    expect(fallbackRes.unsupported).toBe(true);
  });

  it("transcribeAudio submits base64 or filePath payloads and parses response", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      jsonResponse({
        text: "Hello from Whisper",
        language: "en",
        duration: 2.4,
        local_path: "./outputs/stt-1.txt",
      }),
    );

    const r1 = await transcribeAudio({
      audioBase64: "UklGRg==",
      filename: "clip.wav",
      language: "en",
      prompt: "GPU",
    });
    expect(r1.text).toBe("Hello from Whisper");
    expect(r1.local_path).toBe("./outputs/stt-1.txt");
    const body1 = JSON.parse(String(fetchSpy.mock.calls[0]?.[1]?.body));
    expect(body1).toEqual({
      audio_base64: "UklGRg==",
      filename: "clip.wav",
      language: "en",
      prompt: "GPU",
    });

    fetchSpy.mockResolvedValueOnce(jsonResponse({ text: "From path" }));
    const r2 = await transcribeAudio({ filePath: "./outputs/demo.wav" });
    expect(r2.text).toBe("From path");
    const body2 = JSON.parse(String(fetchSpy.mock.calls[1]?.[1]?.body));
    expect(body2).toEqual({ filePath: "./outputs/demo.wav" });
  });

  it("encodes File to base64 with fileToBase64", async () => {
    const file = new File(["hello"], "sample.wav", { type: "audio/wav" });
    const b64 = await fileToBase64(file);
    expect(b64).toBe(btoa("hello"));
  });

  it("cancelJob posts to /api/jobs/:id/cancel", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      jsonResponse({
        job: {
          jobId: "job-42",
          recipeId: "train-sft-lora",
          state: "cancelled",
          params: {},
          metrics: [],
          artifactsDir: "./runs/job-42",
          createdAt: "2026-11-26T00:00:00Z",
          updatedAt: "2026-11-26T00:01:00Z",
        },
      }),
    );

    const job = await cancelJob("job-42");
    expect(fetchSpy).toHaveBeenCalledWith("/api/jobs/job-42/cancel", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    });
    expect(job.state).toBe("cancelled");
  });

  it("generateMusic, generateVideo, and analyzeImage call the /api/generate/* endpoints", async () => {
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        jsonResponse({
          local_path: "./outputs/music/track.wav",
          url: "/outputs/music/track.wav",
          filename: "track.wav",
          duration_sec: 8,
          sample_rate: 32000,
          gpu: "T4",
          session: "cf-music-1",
        }),
      )
      .mockResolvedValueOnce(
        jsonResponse({
          local_path: "./outputs/videos/clip.mp4",
          url: "/outputs/videos/clip.mp4",
          filename: "clip.mp4",
          frames: 25,
          fps: 16,
          width: 512,
          height: 320,
          gpu: "L4",
          session: "cf-video-1",
        }),
      )
      .mockResolvedValueOnce(
        jsonResponse({
          text: "A serene mountain landscape.",
          model: "Qwen/Qwen2.5-VL-3B-Instruct",
          width: 1024,
          height: 768,
          elapsed_sec: 1.8,
          gpu: "L4",
          session: "cf-vision-1",
        }),
      );

    const music = await generateMusic({
      prompt: "lofi chill beats",
      durationSec: 8,
      model: "facebook/musicgen-small",
    });
    expect(music.filename).toBe("track.wav");
    expect(fetchSpy.mock.calls[0]?.[0]).toBe("/api/generate/music");

    const video = await generateVideo({
      prompt: "ocean waves",
      width: 512,
      height: 320,
      numFrames: 25,
      steps: 18,
    });
    expect(video.frames).toBe(25);
    expect(fetchSpy.mock.calls[1]?.[0]).toBe("/api/generate/video");

    const vision = await analyzeImage({
      imagePath: "./outputs/pic.png",
      prompt: "Describe this",
      model: "Qwen/Qwen2.5-VL-3B-Instruct",
    });
    expect(vision.text).toBe("A serene mountain landscape.");
    expect(fetchSpy.mock.calls[2]?.[0]).toBe("/api/generate/vision");
  });

  it("streamChatCompletion streams SSE delta chunks and falls back cleanly to JSON", async () => {
    const encoder = new TextEncoder();
    const sseStream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(
          encoder.encode(
            'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\ndata: {"choices":[{"delta":{"content":" world"}}]}\n\n',
          ),
        );
        controller.enqueue(encoder.encode("data: [DONE]\n\n"));
        controller.close();
      },
    });

    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(sseStream, {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        }),
      )
      .mockResolvedValueOnce(
        jsonResponse({
          choices: [{ message: { content: "Fallback JSON reply" } }],
        }),
      );

    const tokens: string[] = [];
    const streamed = await streamChatCompletion({
      model: "Qwen/Qwen2.5-7B-Instruct",
      messages: [{ role: "user", content: "Hi" }],
      onToken: (delta) => tokens.push(delta),
    });
    expect(tokens).toEqual(["Hello", " world"]);
    expect(streamed).toBe("Hello world");

    const fallbackTokens: string[] = [];
    const fallback = await streamChatCompletion({
      model: "Qwen/Qwen2.5-7B-Instruct",
      messages: [{ role: "user", content: "Hi" }],
      onToken: (delta) => fallbackTokens.push(delta),
    });
    expect(fallbackTokens).toEqual(["Fallback JSON reply"]);
    expect(fallback).toBe("Fallback JSON reply");
  });

  it("createEmbeddings posts to /v1/embeddings and transcribeAudio sends multipart FormData for File", async () => {
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        jsonResponse({
          object: "list",
          model: "BAAI/bge-small-en-v1.5",
          data: [{ object: "embedding", index: 0, embedding: [0.5, 0.5] }],
          usage: { prompt_tokens: 4, total_tokens: 4 },
        }),
      )
      .mockResolvedValueOnce(jsonResponse({ text: "Multipart audio works" }));

    const emb = await createEmbeddings({
      input: ["hello world"],
      model: "BAAI/bge-small-en-v1.5",
    });
    expect(emb.data[0]?.embedding).toEqual([0.5, 0.5]);
    expect(fetchSpy.mock.calls[0]?.[0]).toBe("/v1/embeddings");

    const file = new File(["WAVBYTES"], "voice.wav", { type: "audio/wav" });
    const stt = await transcribeAudio({ file, language: "en" });
    expect(stt.text).toBe("Multipart audio works");
    expect(fetchSpy.mock.calls[1]?.[1]?.body).toBeInstanceOf(FormData);

    // URL safety helper
    expect(isSafeOutputUrl("/outputs/images/a.png")).toBe(true);
    expect(isSafeOutputUrl("/outputs/../etc/passwd")).toBe(false);
    expect(isSafeOutputUrl("javascript:alert(1)")).toBe(false);
    expect(isSafeOutputUrl("https://evil.example/x.png")).toBe(false);
    expect(isSafeOutputUrl("data:image/png;base64,abc", { allowDataImage: true })).toBe(true);
  });

  it("fetchOutputs and preflightDataset trigger unauthorized listeners on HTTP 401", async () => {
    const onUnauthorized = vi.fn();
    const unsubscribe = subscribeUnauthorized(onUnauthorized);
    try {
      vi.spyOn(globalThis, "fetch")
        .mockResolvedValueOnce(jsonResponse({ error: "Unauthorized" }, 401))
        .mockResolvedValueOnce(jsonResponse({ error: "Session expired" }, 401));

      const outputs = await fetchOutputs(10);
      expect(outputs).toEqual([]);
      expect(onUnauthorized).toHaveBeenCalledTimes(1);

      const preflight = await preflightDataset("./data.jsonl");
      expect(preflight.ok).toBe(false);
      expect(preflight.error).toContain("Session expired");
      expect(onUnauthorized).toHaveBeenCalledTimes(2);
    } finally {
      unsubscribe();
    }
  });

  it("readKeepaliveOrJson parses chunked NDJSON keepalive streams, errors, 401s, and JSON fallback", async () => {
    const encoder = new TextEncoder();
    const ndjsonStream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode('{"type":"keepalive"}\n{"type":"keep'));
        controller.enqueue(
          encoder.encode('alive"}\n{"type":"result","data":{"ok":true,"value":42}}\n'),
        );
        controller.close();
      },
    });
    const ndjsonRes = new Response(ndjsonStream, {
      status: 200,
      headers: { "Content-Type": "application/x-ndjson; charset=utf-8" },
    });
    expect(await readKeepaliveOrJson<{ ok: boolean; value: number }>(ndjsonRes)).toEqual({
      ok: true,
      value: 42,
    });

    // Standard JSON fallback
    const plainRes = jsonResponse({ ok: true, value: 7 });
    expect(await readKeepaliveOrJson<{ ok: boolean; value: number }>(plainRes)).toEqual({
      ok: true,
      value: 7,
    });

    // NDJSON error frame with 401 triggers unauthorized listeners
    const onUnauthorized = vi.fn();
    const unsubscribe = subscribeUnauthorized(onUnauthorized);
    try {
      const errRes = new Response(
        '{"type":"keepalive"}\n{"type":"error","error":"Session expired","status":401}\n',
        { status: 200, headers: { "Content-Type": "application/x-ndjson" } },
      );
      await expect(readKeepaliveOrJson(errRes)).rejects.toThrow("Session expired");
      expect(onUnauthorized).toHaveBeenCalledTimes(1);
    } finally {
      unsubscribe();
    }
  });

  it("generateImage & generateSpeech send keepalive header and decode NDJSON responses", async () => {
    const createObjectUrlSpy = vi
      .spyOn(URL, "createObjectURL")
      .mockReturnValue("blob:http://127.0.0.1/speech-wav");

    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(
          '{"type":"keepalive"}\n{"type":"result","data":{"created":123,"data":[{"url":"/outputs/images/a.png"}]}}\n',
          { status: 200, headers: { "Content-Type": "application/x-ndjson" } },
        ),
      )
      .mockResolvedValueOnce(
        new Response(
          `{"type":"keepalive"}\n{"type":"result","data":{"url":"/outputs/audio/a.wav","localPath":"./outputs/audio/a.wav","contentType":"audio/wav","audioBase64":"${btoa("RIFFWAVE")}"}}\n`,
          { status: 200, headers: { "Content-Type": "application/x-ndjson" } },
        ),
      );

    const img = await generateImage({ prompt: "forged steel" });
    expect(img.data[0]?.url).toBe("/outputs/images/a.png");
    expect(
      (fetchSpy.mock.calls[0]?.[1]?.headers as Record<string, string>)["X-Colab-Forge-Keepalive"],
    ).toBe("ndjson");

    const speech = await generateSpeech({ input: "hello", voice: "af_heart", speed: 1 });
    expect(speech).toEqual({
      blobUrl: "blob:http://127.0.0.1/speech-wav",
      localPath: "./outputs/audio/a.wav",
      url: "/outputs/audio/a.wav",
    });
    expect(createObjectUrlSpy).toHaveBeenCalledTimes(1);
    const createdBlob = createObjectUrlSpy.mock.calls[0]?.[0];
    expect(createdBlob).toBeInstanceOf(Blob);
    expect((createdBlob as Blob).type).toBe("audio/wav");
  });

  it("streamChatCompletion ignores SSE : keepalive comments and throws on SSE error frames", async () => {
    const encoder = new TextEncoder();
    const okStream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode(": keepalive\n\n"));
        controller.enqueue(encoder.encode('data: {"choices":[{"delta":{"content":"Ready"}}]}\n\n'));
        controller.enqueue(encoder.encode("data: [DONE]\n\n"));
        controller.close();
      },
    });
    const errStream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode(": keepalive\n\n"));
        controller.enqueue(
          encoder.encode(
            'data: {"error":{"message":"Upstream vLLM boot failed","type":"api_error"}}\n\n',
          ),
        );
        controller.close();
      },
    });

    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(okStream, {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(errStream, {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        }),
      );

    const tokens: string[] = [];
    const text = await streamChatCompletion({
      model: "Qwen/Qwen2.5-7B-Instruct",
      messages: [{ role: "user", content: "hi" }],
      onToken: (t) => tokens.push(t),
    });
    expect(text).toBe("Ready");
    expect(tokens).toEqual(["Ready"]);

    await expect(
      streamChatCompletion({
        model: "Qwen/Qwen2.5-7B-Instruct",
        messages: [{ role: "user", content: "hi" }],
        onToken: () => undefined,
      }),
    ).rejects.toThrow("Upstream vLLM boot failed");
  });
});
