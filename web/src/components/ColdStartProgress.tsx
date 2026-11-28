import { useEffect, useState } from "react";
import type { SessionRecord } from "../api";

export const COLD_START_STAGES = [
  "Checking CU Guard",
  "Allocating GPU",
  "Installing Packages",
  "Loading Model",
  "Tunnel Ready",
] as const;

export type ColdStartStageLabel = (typeof COLD_START_STAGES)[number];

const WAKING_STAGES = new Set([
  "provisioning",
  "bootstrapping",
  "starting-worker",
  "opening-tunnel",
  "waiting-health",
  "switching-model",
  "tunneling",
  "loading",
  "healthcheck",
]);

export function isSessionWaking(session: SessionRecord | undefined): boolean {
  if (!session) return false;
  if (session.status === "provisioning" || session.status === "bootstrapping") {
    return true;
  }
  const stage = session.stage?.toLowerCase();
  return Boolean(stage && WAKING_STAGES.has(stage));
}

export function resolveColdStartStageIndex(
  session: SessionRecord | undefined,
  fallbackIndex = 0,
): number {
  if (!session) {
    return Math.max(0, Math.min(fallbackIndex, COLD_START_STAGES.length - 2));
  }

  const stage = session.stage?.toLowerCase();
  if (stage === "ready" || (session.status === "ready" && stage !== "switching-model")) {
    return 4;
  }
  if (
    stage === "waiting-health" ||
    stage === "opening-tunnel" ||
    stage === "switching-model" ||
    stage === "tunneling" ||
    stage === "loading" ||
    stage === "healthcheck"
  ) {
    return 3;
  }
  if (
    stage === "starting-worker" ||
    stage === "bootstrapping" ||
    session.status === "bootstrapping"
  ) {
    return 2;
  }
  if (stage === "provisioning" || session.status === "provisioning") {
    return 1;
  }
  return Math.max(0, Math.min(fallbackIndex, COLD_START_STAGES.length - 1));
}

interface ColdStartProgressProps {
  recipeId: string;
  session?: SessionRecord;
  isRequestActive?: boolean;
  compact?: boolean;
  showWhenReady?: boolean;
}

export function ColdStartProgress({
  recipeId,
  session,
  isRequestActive = false,
  compact = false,
  showWhenReady = false,
}: ColdStartProgressProps) {
  const [simulatedStage, setSimulatedStage] = useState(0);

  const waking = isSessionWaking(session);
  const coldRequestRunning = isRequestActive && (!session || session.status !== "ready");
  const shouldRender = waking || coldRequestRunning || (showWhenReady && Boolean(session));

  useEffect(() => {
    if (!coldRequestRunning || session) {
      setSimulatedStage(0);
      return;
    }

    setSimulatedStage(0);
    const t1 = window.setTimeout(() => setSimulatedStage(1), 1500);
    const t2 = window.setTimeout(() => setSimulatedStage(2), 6000);
    const t3 = window.setTimeout(() => setSimulatedStage(3), 16000);

    return () => {
      window.clearTimeout(t1);
      window.clearTimeout(t2);
      window.clearTimeout(t3);
    };
  }, [coldRequestRunning, session]);

  if (!shouldRender) {
    return null;
  }

  const activeIndex = resolveColdStartStageIndex(session, simulatedStage);
  const isAllReady = activeIndex >= COLD_START_STAGES.length - 1;
  const isHotSwapping = session?.stage?.toLowerCase() === "switching-model";

  return (
    <output
      className={compact ? "coldstart-box coldstart-compact" : "coldstart-box"}
      aria-live="polite"
      aria-label={`Cold-start progress for ${recipeId}`}
    >
      <div className="coldstart-header">
        <strong>
          {isAllReady
            ? `${recipeId} tunnel ready`
            : isHotSwapping
              ? `Switching model on ${recipeId}${session?.gpu ? ` (${session.gpu})` : ""}…`
              : `Waking ${recipeId}${session?.gpu ? ` on ${session.gpu}` : ""}…`}
        </strong>
        <span className="card-sub">
          {isAllReady
            ? "Warm GPU ready for fast requests"
            : `Step ${activeIndex + 1} of ${COLD_START_STAGES.length}: ${COLD_START_STAGES[activeIndex]}`}
        </span>
      </div>

      {/* Non-wrapping 5-segment progress stepper */}
      <ol className="coldstart-stepper" aria-label="Boot stages">
        {COLD_START_STAGES.map((label, idx) => {
          const state = isAllReady
            ? "done"
            : idx < activeIndex
              ? "done"
              : idx === activeIndex
                ? "active"
                : "pending";
          return (
            <li
              key={label}
              className={`coldstart-segment ${state}`}
              data-stage-index={idx}
              data-stage-state={state}
            >
              <span className="coldstart-track-bar" aria-hidden="true" />
              <span className="coldstart-segment-label">
                <span className="coldstart-dot" aria-hidden="true" />
                <span>{label}</span>
              </span>
            </li>
          );
        })}
      </ol>
    </output>
  );
}
