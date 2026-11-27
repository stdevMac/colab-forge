import { afterEach, describe, expect, it, vi } from "vitest";
import type { DaemonStatus } from "../src/api";
import { OverviewView } from "../src/components/OverviewView";
import { cleanup, click, flushMicrotasks, jsonResponse, render } from "./render-helper";

afterEach(async () => {
  await cleanup();
  vi.restoreAllMocks();
});

describe("OverviewView", () => {
  it("renders Orphaned Colab GPU alert banner with 1-click Stop GPU, usageError warning, activeModel badge, and music/video outputs", async () => {
    const onRefresh = vi.fn().mockResolvedValue(undefined);
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.startsWith("/api/outputs")) {
        return jsonResponse({
          outputs: [
            {
              kind: "music",
              filename: "lofi-track.wav",
              relativePath: "music/lofi-track.wav",
              url: "/outputs/music/lofi-track.wav",
              localPath: "./outputs/music/lofi-track.wav",
              sizeBytes: 524288,
              createdAt: "2026-11-27T00:00:00Z",
            },
            {
              kind: "video",
              filename: "alpine-lake.mp4",
              relativePath: "videos/alpine-lake.mp4",
              url: "/outputs/videos/alpine-lake.mp4",
              localPath: "./outputs/videos/alpine-lake.mp4",
              sizeBytes: 2097152,
              createdAt: "2026-11-27T00:01:00Z",
            },
          ],
        });
      }
      if (url.startsWith("/api/orphans/")) {
        return jsonResponse({ stopped: "m-orphan-gpu-1" });
      }
      return jsonResponse({});
    });

    const status: DaemonStatus = {
      version: "0.2.0",
      port: 7860,
      uptimeSec: 180,
      usage: {
        balanceCu: 72.5,
        burnRateCuHr: 2.33,
        activeAssignments: 2,
        checkedAt: "2026-11-27T00:00:00Z",
      },
      usageError: "Colab API rate-limited; showing cached balance",
      orphans: [
        {
          name: "m-orphan-gpu-1",
          gpu: "A100",
          status: "RUNNING",
          endpoint: "m-orphan-gpu-1",
        },
      ],
      sessions: [
        {
          name: "cf-llm-1",
          recipeId: "llm-serve",
          kind: "service",
          gpu: "L4",
          status: "ready",
          stage: "ready",
          localPort: 18000,
          remotePort: 8000,
          startedAt: "2026-11-27T00:00:00Z",
          lastActivityAt: "2026-11-27T00:00:00Z",
          idleTimeoutSec: 600,
          idleDeadlineAt: new Date(Date.now() + 300_000).toISOString(),
          activeModel: "huihui-ai/Qwen3-8B-abliterated",
          estimatedCuSpent: 0.12,
          endpoint: "http://127.0.0.1:18000",
          urls: {},
        },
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
      <OverviewView
        status={status}
        onNavigate={() => {}}
        onExtendSession={async () => {}}
        onStopSession={async () => {}}
        onRefresh={onRefresh}
      />,
    );
    await flushMicrotasks();

    // Orphan alert banner + usageError + activeModel badge
    expect(container.textContent).toContain("Orphaned Colab GPU Detected (1)");
    expect(container.textContent).toContain("m-orphan-gpu-1");
    expect(container.textContent).toContain("Colab API rate-limited");
    expect(container.textContent).toContain("huihui-ai/Qwen3-8B-abliterated");

    // Music and video output cards render audio and video elements
    const audioEl = container.querySelector('audio[src="/outputs/music/lofi-track.wav"]');
    const videoEl = container.querySelector('video[src="/outputs/videos/alpine-lake.mp4"]');
    expect(audioEl).not.toBeNull();
    expect(videoEl).not.toBeNull();

    // Click 1-click Stop GPU button on the orphan
    const orphanStopBtn = Array.from(container.querySelectorAll(".orphan-row button")).find((b) =>
      b.textContent?.includes("Stop GPU"),
    );
    expect(orphanStopBtn).toBeDefined();
    await click(orphanStopBtn!);
    await flushMicrotasks();

    expect(fetchSpy).toHaveBeenCalledWith(
      "/api/orphans/m-orphan-gpu-1/stop",
      expect.objectContaining({ method: "POST" }),
    );
    expect(onRefresh).toHaveBeenCalledTimes(1);
  });
});
