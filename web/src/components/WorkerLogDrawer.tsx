import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { type SessionRecord, fetchSessionLogs } from "../api";
import { CheckIcon, CopyIcon, RefreshIcon, SearchIcon, TerminalIcon, XIcon } from "./Icons";
import { useToast } from "./Toast";

interface WorkerLogDrawerProps {
  session: SessionRecord | null;
  onClose: () => void;
}

export function WorkerLogDrawer({ session, onClose }: WorkerLogDrawerProps) {
  const { pushToast } = useToast();
  const [lines, setLines] = useState<string[]>([]);
  const [truncated, setTruncated] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [filter, setFilter] = useState("");
  const [autoScroll, setAutoScroll] = useState(true);
  const [copied, setCopied] = useState(false);

  const consoleRef = useRef<HTMLDivElement | null>(null);
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);
  const copyTimerRef = useRef<number | null>(null);
  const inFlightRef = useRef(false);

  const sessionName = session?.name ?? null;

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
    };
  }, []);

  const loadLogs = useCallback(
    async (showSpinner = false) => {
      if (!sessionName || inFlightRef.current) return;
      inFlightRef.current = true;
      if (showSpinner) setLoading(true);
      try {
        const res = await fetchSessionLogs(sessionName, 200);
        setLines(res.lines);
        setTruncated(Boolean(res.truncated));
        setError(null);
      } catch (err: unknown) {
        setError(err instanceof Error ? err.message : String(err));
      } finally {
        inFlightRef.current = false;
        setLoading(false);
      }
    },
    [sessionName],
  );

  // Poll every 2.5s while open (pausing when tab is hidden)
  useEffect(() => {
    if (!sessionName) {
      setLines([]);
      setTruncated(false);
      setError(null);
      setFilter("");
      return;
    }
    void loadLogs(true);
    const id = window.setInterval(() => {
      if (!document.hidden) {
        void loadLogs(false);
      }
    }, 2500);
    return () => window.clearInterval(id);
  }, [sessionName, loadLogs]);

  // Escape key & focus restore
  useEffect(() => {
    if (!sessionName) return;
    previousFocusRef.current = document.activeElement as HTMLElement | null;
    const frame = window.requestAnimationFrame(() => {
      closeBtnRef.current?.focus();
    });
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.cancelAnimationFrame(frame);
      window.removeEventListener("keydown", onKeyDown);
      previousFocusRef.current?.focus?.();
    };
  }, [sessionName, onClose]);

  const filteredLines = useMemo(() => {
    const q = filter.trim().toLowerCase();
    const mapped = lines.map((text, idx) => ({ id: `${idx}-${text.slice(0, 24)}`, text }));
    if (!q) return mapped;
    return mapped.filter((entry) => entry.text.toLowerCase().includes(q));
  }, [lines, filter]);

  useEffect(() => {
    if (!autoScroll || filteredLines.length === 0) return;
    const el = consoleRef.current;
    if (el) {
      el.scrollTop = el.scrollHeight;
    }
  }, [autoScroll, filteredLines.length]);

  if (!session) return null;

  async function handleCopyAll() {
    const content = filteredLines.map((l) => l.text).join("\n");
    if (!content) return;
    try {
      await navigator.clipboard.writeText(content);
      setCopied(true);
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
      copyTimerRef.current = window.setTimeout(() => setCopied(false), 1600);
      pushToast("Copied worker logs to clipboard", "ok", 2200);
    } catch {
      // Clipboard unavailable
    }
  }

  return (
    <div
      className="drawer-backdrop"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
      onKeyDown={(e) => {
        if (e.key === "Escape") onClose();
      }}
    >
      <dialog
        open
        className="slide-drawer worker-log-drawer"
        aria-modal="true"
        aria-label={`Worker logs for ${session.name}`}
      >
        <div className="drawer-head">
          <div className="drawer-head-text">
            <div className="drawer-title-row">
              <TerminalIcon size={16} />
              <h2 className="card-title">Remote Worker Logs</h2>
              <span className="gpu-tag sm">{session.gpu}</span>
              <span className="badge">{session.recipeId}</span>
            </div>
            <div className="drawer-sub-row">
              <code className="mono-ellipsis" title={session.name}>
                {session.name}
              </code>
              {session.activeModel && (
                <span className="badge mono-badge" title={session.activeModel}>
                  {session.activeModel}
                </span>
              )}
            </div>
          </div>
          <button
            ref={closeBtnRef}
            type="button"
            className="icon-btn"
            aria-label="Close worker logs"
            onClick={onClose}
          >
            <XIcon size={16} />
          </button>
        </div>

        <div className="drawer-toolbar">
          <div className="drawer-search-box">
            <SearchIcon size={14} className="drawer-search-icon" />
            <input
              type="text"
              className="input input-compact drawer-search-input"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
              placeholder="Filter log lines…"
              aria-label="Filter worker logs"
            />
          </div>

          <label className="checkbox-row drawer-autoscroll">
            <input
              type="checkbox"
              checked={autoScroll}
              onChange={(e) => setAutoScroll(e.target.checked)}
            />
            <span>Auto-scroll</span>
          </label>

          <div className="drawer-toolbar-actions">
            <button
              type="button"
              className="btn btn-xs"
              disabled={loading}
              onClick={() => void loadLogs(true)}
            >
              <RefreshIcon size={12} />
              <span>{loading ? "Syncing…" : "Refresh"}</span>
            </button>
            <button
              type="button"
              className="btn btn-xs"
              disabled={filteredLines.length === 0}
              onClick={() => void handleCopyAll()}
            >
              {copied ? <CheckIcon size={12} /> : <CopyIcon size={12} />}
              <span>{copied ? "Copied" : "Copy All"}</span>
            </button>
          </div>
        </div>

        {error && (
          <div className="banner error" role="alert">
            {error}
          </div>
        )}

        <div className="drawer-meta-bar">
          <span className="chart-steps-pill">
            {filteredLines.length}
            {filter.trim() ? ` / ${lines.length}` : ""} line{filteredLines.length === 1 ? "" : "s"}
          </span>
          {truncated && <span className="badge warn">Showing latest 200 lines</span>}
          <span className="card-sub">Polling live every 2.5s · secrets redacted</span>
        </div>

        <div className="log-console drawer-log-console" ref={consoleRef} aria-live="polite">
          {loading && lines.length === 0 ? (
            <div className="log-empty">Fetching remote worker logs…</div>
          ) : filteredLines.length === 0 ? (
            <div className="log-empty">
              {filter.trim()
                ? `No log lines match “${filter}”.`
                : "No worker log output captured yet."}
            </div>
          ) : (
            filteredLines.map((entry) => {
              const lower = entry.text.toLowerCase();
              const tone =
                lower.includes("error") || lower.includes("traceback") || lower.includes("oom")
                  ? "stderr"
                  : lower.includes("ready") || lower.includes("started")
                    ? "ok"
                    : "";
              return (
                <div key={entry.id} className={`log-line ${tone}`}>
                  {entry.text}
                </div>
              );
            })
          )}
        </div>
      </dialog>
    </div>
  );
}
