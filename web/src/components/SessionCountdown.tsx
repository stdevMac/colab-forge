import { memo, useEffect, useState } from "react";
import type { SessionRecord } from "../api";

export function computeSessionCountdown(
  session: SessionRecord,
  nowMs: number,
): { label: string; pct: number } {
  if (session.idleTimeoutSec <= 0) {
    if (session.managedBy === "imported" && session.stage !== "running") {
      return { label: "manual stop", pct: 100 };
    }
    return { label: "auto-stop on finish", pct: 100 };
  }
  const deadlineMs = session.idleDeadlineAt ? Date.parse(session.idleDeadlineAt) : Number.NaN;
  const lastMs = Date.parse(session.lastActivityAt);
  const targetMs = !Number.isNaN(deadlineMs)
    ? deadlineMs
    : !Number.isNaN(lastMs)
      ? lastMs + session.idleTimeoutSec * 1000
      : Number.NaN;

  if (Number.isNaN(targetMs)) {
    return { label: `${session.idleTimeoutSec}s`, pct: 100 };
  }
  const remaining = Math.max(0, Math.round((targetMs - nowMs) / 1000));
  const mins = Math.floor(remaining / 60);
  const secs = remaining % 60;
  const pct = Math.max(0, Math.min(100, (remaining / session.idleTimeoutSec) * 100));
  return { label: `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`, pct };
}

/** Isolated 1 Hz countdown component — only runs an interval while mounted with an active session. */
export const SessionCountdown = memo(function SessionCountdown({
  session,
  className = "gpu-countdown",
  title = "Auto-stop countdown",
}: {
  session: SessionRecord;
  className?: string;
  title?: string;
}) {
  const [nowMs, setNowMs] = useState(() => Date.now());

  useEffect(() => {
    if (session.idleTimeoutSec <= 0) return;
    const id = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [session.idleTimeoutSec]);

  const { label } = computeSessionCountdown(session, nowMs);
  return (
    <span className={className} title={title}>
      {label}
    </span>
  );
});

/** Isolated 1 Hz countdown + progress bar for Overview Live GPU Rack cards. */
export const SessionCountdownBar = memo(function SessionCountdownBar({
  session,
}: {
  session: SessionRecord;
}) {
  const [nowMs, setNowMs] = useState(() => Date.now());

  useEffect(() => {
    if (session.idleTimeoutSec <= 0) return;
    const id = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [session.idleTimeoutSec]);

  const { label, pct } = computeSessionCountdown(session, nowMs);

  return (
    <>
      <div className="rack-meta">
        <span>
          {session.localPort > 0 ? (
            <>
              Tunnel <code>127.0.0.1:{session.localPort}</code>
            </>
          ) : session.managedBy === "imported" || session.kind === "job" ? (
            <>
              Runtime{" "}
              <code title={session.providerEndpoint ?? session.endpoint ?? session.name}>
                {session.name}
              </code>
            </>
          ) : (
            <>
              Tunnel <span className="card-sub">opening…</span>
            </>
          )}
        </span>
        <span>
          Auto-stop: <strong>{label}</strong>
        </span>
      </div>
      {session.idleTimeoutSec > 0 && (
        <div className="countdown-track">
          <div className="countdown-fill" style={{ width: `${pct}%` }} />
        </div>
      )}
    </>
  );
});
