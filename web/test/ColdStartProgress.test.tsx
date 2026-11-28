import { act } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { SessionRecord } from "../src/api";
import {
  COLD_START_STAGES,
  ColdStartProgress,
  isSessionWaking,
  resolveColdStartStageIndex,
} from "../src/components/ColdStartProgress";
import { TopBar } from "../src/components/TopBar";
import { cleanup, render } from "./render-helper";

afterEach(async () => {
  vi.useRealTimers();
  await cleanup();
});

function makeSession(overrides: Partial<SessionRecord> = {}): SessionRecord {
  return {
    name: "cf-whisper-1",
    recipeId: "whisper-stt",
    kind: "service",
    gpu: "T4",
    status: "bootstrapping",
    stage: "bootstrapping",
    localPort: 18090,
    remotePort: 8090,
    startedAt: "2026-11-26T00:00:00Z",
    lastActivityAt: "2026-11-26T00:00:00Z",
    idleTimeoutSec: 600,
    estimatedCuSpent: 0.02,
    endpoint: null,
    urls: {},
    ...overrides,
  };
}

describe("ColdStartProgress", () => {
  it("maps live session stages (including real backend Orchestrator stages) to the 5 visual stepper indices", () => {
    expect(resolveColdStartStageIndex(undefined, 0)).toBe(0);
    expect(
      resolveColdStartStageIndex(makeSession({ status: "provisioning", stage: "provisioning" })),
    ).toBe(1);
    expect(
      resolveColdStartStageIndex(makeSession({ status: "bootstrapping", stage: "bootstrapping" })),
    ).toBe(2);
    expect(
      resolveColdStartStageIndex(
        makeSession({ status: "bootstrapping", stage: "starting-worker" }),
      ),
    ).toBe(2);
    expect(
      resolveColdStartStageIndex(makeSession({ status: "bootstrapping", stage: "opening-tunnel" })),
    ).toBe(3);
    expect(
      resolveColdStartStageIndex(makeSession({ status: "bootstrapping", stage: "waiting-health" })),
    ).toBe(3);
    expect(
      resolveColdStartStageIndex(makeSession({ status: "ready", stage: "switching-model" })),
    ).toBe(3);
    expect(
      resolveColdStartStageIndex(makeSession({ status: "bootstrapping", stage: "tunneling" })),
    ).toBe(3);
    expect(resolveColdStartStageIndex(makeSession({ status: "ready", stage: "ready" }))).toBe(4);

    // isSessionWaking recognizes real backend stages
    expect(
      isSessionWaking(makeSession({ status: "bootstrapping", stage: "starting-worker" })),
    ).toBe(true);
    expect(isSessionWaking(makeSession({ status: "ready", stage: "opening-tunnel" }))).toBe(true);
    expect(isSessionWaking(makeSession({ status: "ready", stage: "waiting-health" }))).toBe(true);
    expect(isSessionWaking(makeSession({ status: "ready", stage: "switching-model" }))).toBe(true);
    expect(isSessionWaking(makeSession({ status: "ready", stage: "ready" }))).toBe(false);
  });

  it("renders all 5 stages and highlights the active live stage", async () => {
    const { container, rerender } = await render(
      <ColdStartProgress
        recipeId="whisper-stt"
        session={makeSession({ status: "bootstrapping", stage: "bootstrapping" })}
      />,
    );

    for (const label of COLD_START_STAGES) {
      expect(container.textContent).toContain(label);
    }

    const activeStep = container.querySelector('[data-stage-state="active"]');
    expect(activeStep?.getAttribute("data-stage-index")).toBe("2");
    expect(activeStep?.textContent).toContain("Installing Packages");

    await rerender(
      <ColdStartProgress
        recipeId="whisper-stt"
        session={makeSession({ status: "bootstrapping", stage: "tunneling" })}
      />,
    );

    const nextActive = container.querySelector('[data-stage-state="active"]');
    expect(nextActive?.getAttribute("data-stage-index")).toBe("3");
    expect(nextActive?.textContent).toContain("Loading Model");
  });

  it("advances cleanly through stages during a cold-start request before session appears", async () => {
    vi.useFakeTimers();

    const { container } = await render(<ColdStartProgress recipeId="image-flux" isRequestActive />);

    expect(
      container.querySelector('[data-stage-state="active"]')?.getAttribute("data-stage-index"),
    ).toBe("0");

    await act(async () => {
      vi.advanceTimersByTime(1600);
    });
    expect(
      container.querySelector('[data-stage-state="active"]')?.getAttribute("data-stage-index"),
    ).toBe("1");

    await act(async () => {
      vi.advanceTimersByTime(5000);
    });
    expect(
      container.querySelector('[data-stage-state="active"]')?.getAttribute("data-stage-index"),
    ).toBe("2");
  });

  it("renders compact cold-start stepper in TopBar when a GPU session is waking up", async () => {
    const wakingSession = makeSession({ status: "provisioning", stage: "provisioning" });

    const { container } = await render(
      <TopBar
        status={{
          version: "0.1.0",
          port: 7860,
          uptimeSec: 120,
          usage: {
            balanceCu: 88.25,
            burnRateCuHr: 1.24,
            activeAssignments: 1,
            checkedAt: "2026-11-26T00:00:00Z",
          },
          sessions: [wakingSession],
          jobs: [],
          policy: {
            balanceFloorCu: 5,
            maxSessionCu: 25,
            defaultServiceIdleSec: 600,
            stopOnDaemonExit: true,
          },
        }}
        statusError={null}
        activeTab="genai"
        onTabChange={() => {}}
        theme="light"
        onToggleTheme={() => {}}
        onExtendSession={async () => {}}
        onStopSession={async () => {}}
        onStopAll={async () => {}}
        stoppingAll={false}
      />,
    );

    expect(container.querySelector(".coldstart-compact")).not.toBeNull();
    expect(container.textContent).toContain("Waking whisper-stt on T4");
    expect(container.textContent).toContain("Allocating GPU");
  });
});
