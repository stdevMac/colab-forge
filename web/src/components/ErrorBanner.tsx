import { useEffect, useRef, useState } from "react";
import { AlertIcon, CheckIcon, CopyIcon } from "./Icons";

export interface ParsedError {
  headline: string;
  details: string | null;
}

const GENERIC_HEADLINE_RE =
  /remote worker process exited|worker startup failed|script_failed|exited unexpectedly|timed out waiting for/i;

const NOISE_LINE_RE =
  /^(?:\/[\w/.-]+:\d+:\s*)?(?:FutureWarning|DeprecationWarning|UserWarning|PendingDeprecationWarning)\b|^\s*warnings\.warn\(/i;

function stripErrorPrefix(line: string): string {
  return line
    .replace(/^\[colab-forge\]\s*ERROR:\s*/i, "")
    .replace(/^(?:RuntimeError|ValueError|OSError|MemoryError|TimeoutError|Exception):\s*/i, "")
    .trim();
}

function extractCleanReasonFromLog(text: string): string | null {
  const lines = text
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0 && !NOISE_LINE_RE.test(l));

  // 1. Explicit [colab-forge] ERROR: line (highest priority, intentionally user-facing)
  for (let i = lines.length - 1; i >= 0; i--) {
    const line = lines[i]!;
    if (/\[colab-forge\]\s*ERROR:/i.test(line)) {
      const cleaned = stripErrorPrefix(line);
      if (cleaned) return cleaned;
    }
  }

  // 2. CUDA out of memory
  if (/CUDA out of memory|OutOfMemoryError/i.test(text)) {
    const oomLine = lines.find((l) => /CUDA out of memory|OutOfMemoryError/i.test(l));
    return oomLine
      ? `GPU ran out of memory: ${stripErrorPrefix(oomLine).slice(0, 180)}`
      : "GPU ran out of memory (CUDA OOM). Try a smaller model or switch to an L4/A100 GPU.";
  }

  // 3. Hugging Face gated / auth error
  if (
    /401 Client Error|gated repo|Cannot access gated repo|Access to model .* is restricted/i.test(
      text,
    )
  ) {
    return "Hugging Face authentication required for this gated model. Add your HF_TOKEN in Connect & Secrets.";
  }

  // 4. Specific Python exception line (scan from bottom to get the final exception, not chained wrapper)
  for (let i = lines.length - 1; i >= 0; i--) {
    const line = lines[i]!;
    if (
      /^(?:RuntimeError|ValueError|ModuleNotFoundError|ImportError|OSError|MemoryError|TimeoutError|FileNotFoundError):/i.test(
        line,
      )
    ) {
      const cleaned = stripErrorPrefix(line);
      if (cleaned) return cleaned;
    }
  }

  return null;
}

export function parseErrorMessage(raw: string): ParsedError {
  const trimmed = raw.trim();
  if (!trimmed) {
    return { headline: "", details: null };
  }

  let rawHead = trimmed;
  let rawDetails: string | null = null;

  const techDelimMatch = trimmed.match(/\r?\n--- Technical Log ---\r?\n/);
  if (techDelimMatch && techDelimMatch.index !== undefined) {
    rawHead = trimmed.slice(0, techDelimMatch.index).trim();
    rawDetails = trimmed.slice(techDelimMatch.index + techDelimMatch[0].length).trim() || null;
  } else {
    const workerLogMatch = trimmed.match(/\r?\n?\s*Remote worker log:\s*\r?\n?/i);
    if (workerLogMatch && workerLogMatch.index !== undefined) {
      rawHead = trimmed.slice(0, workerLogMatch.index).trim();
      rawDetails = trimmed.slice(workerLogMatch.index + workerLogMatch[0].length).trim() || null;
    } else {
      const tbMatch = trimmed.match(/\r?\n?\s*Traceback \(most recent call last\):/i);
      if (tbMatch && tbMatch.index !== undefined) {
        rawHead = trimmed.slice(0, tbMatch.index).trim();
        rawDetails = trimmed.slice(tbMatch.index).trim() || null;
      } else if (trimmed.includes("\n") && (trimmed.length > 240 || NOISE_LINE_RE.test(trimmed))) {
        const firstUseful = trimmed
          .split(/\r?\n/)
          .map((l) => l.trim())
          .find((l) => l.length > 0 && !NOISE_LINE_RE.test(l));
        rawHead = firstUseful ?? trimmed.split(/\r?\n/)[0]!.trim();
        rawDetails = trimmed;
      }
    }
  }

  const headIsNoisyOrGeneric =
    !rawHead ||
    GENERIC_HEADLINE_RE.test(rawHead) ||
    NOISE_LINE_RE.test(rawHead) ||
    /Traceback \(most recent call last\):/i.test(rawHead);

  if (headIsNoisyOrGeneric) {
    const promoted = extractCleanReasonFromLog(rawDetails ?? trimmed);
    if (promoted) {
      return {
        headline: promoted,
        details: rawDetails ?? trimmed,
      };
    }
  }

  // Strip stray "[colab-forge] ERROR:" prefix even when already in headline
  const cleanHead = stripErrorPrefix(rawHead) || trimmed.slice(0, 200);
  return {
    headline: cleanHead,
    details: rawDetails,
  };
}

interface ErrorBannerProps {
  error: string | null | undefined;
  style?: React.CSSProperties;
  className?: string;
}

export function ErrorBanner({ error, style, className = "" }: ErrorBannerProps) {
  const [copied, setCopied] = useState(false);
  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    };
  }, []);

  if (!error || !error.trim()) return null;

  const { headline, details } = parseErrorMessage(error);
  if (!headline) return null;

  async function handleCopyDetails() {
    if (!details) return;
    try {
      await navigator.clipboard.writeText(error ?? details);
      setCopied(true);
      if (timerRef.current !== null) window.clearTimeout(timerRef.current);
      timerRef.current = window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard API unavailable
    }
  }

  return (
    <div className={`banner error error-banner ${className}`.trim()} role="alert" style={style}>
      <div className="error-banner-head">
        <AlertIcon size={15} className="error-banner-icon" />
        <div className="error-banner-msg">{headline}</div>
      </div>

      {details && (
        <details className="error-banner-details">
          <summary className="error-banner-summary">Show technical details</summary>
          <div className="error-banner-log-wrap">
            <div className="error-banner-log-actions">
              <span className="error-banner-log-label">Diagnostic log</span>
              <button type="button" className="btn btn-xs" onClick={() => void handleCopyDetails()}>
                {copied ? (
                  <>
                    <CheckIcon size={12} />
                    <span>Copied</span>
                  </>
                ) : (
                  <>
                    <CopyIcon size={12} />
                    <span>Copy</span>
                  </>
                )}
              </button>
            </div>
            <pre className="error-banner-pre">{details}</pre>
          </div>
        </details>
      )}
    </div>
  );
}
