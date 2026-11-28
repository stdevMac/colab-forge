import { useCallback, useEffect, useRef, useState } from "react";
import { type DoctorResponse, fetchDoctor } from "../api";
import { XIcon } from "./Icons";
import { useToast } from "./Toast";

interface OnboardingBannerProps {
  onReady?: () => void | Promise<void>;
  onAuthStateChange?: (ready: boolean) => void;
}

const INSTALL_CMD = "uv tool install google-colab-cli";
const LOGIN_CMD = "colab usage";

export function OnboardingBanner({ onReady, onAuthStateChange }: OnboardingBannerProps) {
  const { pushToast } = useToast();
  const [doctor, setDoctor] = useState<DoctorResponse | null>(null);
  const [checking, setChecking] = useState(true);
  const [checkError, setCheckError] = useState<string | null>(null);
  const [modalOpen, setModalOpen] = useState(false);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [wasIncomplete, setWasIncomplete] = useState(false);

  const wasIncompleteRef = useRef(false);
  const onReadyRef = useRef(onReady);
  onReadyRef.current = onReady;
  const onAuthStateChangeRef = useRef(onAuthStateChange);
  onAuthStateChangeRef.current = onAuthStateChange;
  const copyTimerRef = useRef<number | null>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
    };
  }, []);

  const runCheck = useCallback(async () => {
    setChecking(true);
    setCheckError(null);
    try {
      const res = await fetchDoctor();
      setDoctor(res);
      const ready = res.auth.colabInstalled && res.auth.authenticated;
      onAuthStateChangeRef.current?.(ready);
      if (!ready) {
        wasIncompleteRef.current = true;
        setWasIncomplete(true);
      } else if (wasIncompleteRef.current) {
        await onReadyRef.current?.();
      }
    } catch (err: unknown) {
      setCheckError(err instanceof Error ? err.message : String(err));
    } finally {
      setChecking(false);
    }
  }, []);

  useEffect(() => {
    void runCheck();
  }, [runCheck]);

  useEffect(() => {
    if (!modalOpen) return;
    previousFocusRef.current = document.activeElement as HTMLElement | null;
    const frame = window.requestAnimationFrame(() => {
      closeBtnRef.current?.focus();
    });
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") {
        setModalOpen(false);
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.cancelAnimationFrame(frame);
      window.removeEventListener("keydown", onKeyDown);
      previousFocusRef.current?.focus?.();
    };
  }, [modalOpen]);

  async function copyCommand(key: string, command: string) {
    try {
      await navigator.clipboard.writeText(command);
      setCopiedKey(key);
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
      copyTimerRef.current = window.setTimeout(() => setCopiedKey(null), 1600);
      pushToast(`Copied "${command}"`, "ok", 2200);
    } catch {
      // Clipboard API unavailable in non-secure contexts
    }
  }

  if (!doctor) {
    return null;
  }

  const isReady = doctor.auth.colabInstalled && doctor.auth.authenticated;

  // Hide completely if already configured on first load and modal isn't open
  if (isReady && !modalOpen && !wasIncomplete) {
    return null;
  }

  const missingParts: string[] = [];
  if (!doctor.auth.colabInstalled) missingParts.push("install google-colab-cli");
  if (!doctor.auth.authenticated) missingParts.push("sign in with Google");

  return (
    <>
      <section
        className={`onboarding-banner ${isReady ? "ready" : ""}`}
        aria-label="Colab setup onboarding"
      >
        <div className="onboarding-banner-body">
          {isReady ? (
            <>
              <div className="onboarding-banner-title">
                Connected to Google Colab{doctor.auth.email ? ` as ${doctor.auth.email}` : ""}
              </div>
              <div className="onboarding-banner-sub">
                {doctor.usage
                  ? `Live balance: ${doctor.usage.balanceCu.toFixed(2)} CU remaining · ${doctor.usage.burnRateCuHr.toFixed(2)} CU/hr burn rate. You're ready to launch GPUs!`
                  : "Authentication verified. You're ready to launch on-demand Colab GPUs!"}
              </div>
            </>
          ) : (
            <>
              <div className="onboarding-banner-title">
                Finish 2-minute Colab setup ({missingParts.join(" & ")})
              </div>
              <div className="onboarding-banner-sub">
                Use your existing Google AI Pro / Ultra subscription — zero GCP project, billing
                console, or API keys required.
              </div>
            </>
          )}
        </div>

        <div className="onboarding-banner-actions">
          {!isReady && (
            <button
              type="button"
              className="btn btn-primary btn-sm"
              onClick={() => setModalOpen(true)}
            >
              Open Setup Guide
            </button>
          )}
          <button
            type="button"
            className="btn btn-sm"
            disabled={checking}
            onClick={() => void runCheck()}
          >
            {checking ? "Checking..." : "Re-check Setup & Balance"}
          </button>
          {isReady && (
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => {
                setWasIncomplete(false);
                setModalOpen(false);
              }}
            >
              Dismiss
            </button>
          )}
        </div>
      </section>

      {modalOpen && (
        <div
          className="modal-backdrop"
          onClick={(e) => {
            if (e.target === e.currentTarget) setModalOpen(false);
          }}
          onKeyDown={(e) => {
            if (e.key === "Escape") setModalOpen(false);
          }}
        >
          <dialog
            open
            className="modal-dialog"
            aria-modal="true"
            aria-labelledby="onboarding-modal-title"
          >
            <div className="card-header" style={{ marginBottom: 0 }}>
              <div className="card-header-text">
                <h2 id="onboarding-modal-title" className="card-title">
                  Google Colab Quick Setup
                </h2>
                <p className="card-sub">
                  Connect your Google AI Pro or Ultra account in two terminal commands. No GCP
                  project needed.
                </p>
              </div>
              <button
                ref={closeBtnRef}
                type="button"
                className="icon-btn"
                onClick={() => setModalOpen(false)}
                aria-label="Close setup guide"
              >
                <XIcon size={16} />
              </button>
            </div>

            {checkError && <div className="banner error">{checkError}</div>}

            <div className="setup-steps">
              {/* Step 1 */}
              <div className={`setup-step ${doctor.auth.colabInstalled ? "done" : ""}`}>
                <div className="setup-step-head">
                  <div className="setup-step-title">
                    <span className="step-num">1</span>
                    <span>Install google-colab-cli</span>
                  </div>
                  <span className={`badge ${doctor.auth.colabInstalled ? "ok" : "warn"}`}>
                    {doctor.auth.colabInstalled
                      ? (doctor.auth.colabVersion ?? "Installed")
                      : "Action needed"}
                  </span>
                </div>
                <p className="card-sub">
                  Run this once in your terminal to install the official Colab CLI tool:
                </p>
                <div className="copy-row">
                  <code>{INSTALL_CMD}</code>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => void copyCommand("install", INSTALL_CMD)}
                  >
                    {copiedKey === "install" ? "Copied!" : "Copy"}
                  </button>
                </div>
              </div>

              {/* Step 2 */}
              <div className={`setup-step ${doctor.auth.authenticated ? "done" : ""}`}>
                <div className="setup-step-head">
                  <div className="setup-step-title">
                    <span className="step-num">2</span>
                    <span>Sign in with Google (zero GCP project needed)</span>
                  </div>
                  <span className={`badge ${doctor.auth.authenticated ? "ok" : "warn"}`}>
                    {doctor.auth.authenticated
                      ? (doctor.auth.email ?? "Signed in")
                      : "Action needed"}
                  </span>
                </div>
                <p className="card-sub">
                  Opens your browser to sign in with your Google AI Pro / Ultra account — no cloud
                  project or service account required:
                </p>
                <div className="copy-row">
                  <code>{LOGIN_CMD}</code>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => void copyCommand("login", LOGIN_CMD)}
                  >
                    {copiedKey === "login" ? "Copied!" : "Copy"}
                  </button>
                </div>
              </div>

              {/* Step 3 */}
              <div className={`setup-step ${isReady ? "done" : ""}`}>
                <div className="setup-step-head">
                  <div className="setup-step-title">
                    <span className="step-num">3</span>
                    <span>Verify connection &amp; live Compute Unit balance</span>
                  </div>
                  {isReady && doctor.usage && (
                    <span className="badge ok">{doctor.usage.balanceCu.toFixed(2)} CU</span>
                  )}
                </div>

                {isReady ? (
                  <div className="banner info">
                    <strong>Connected!</strong>{" "}
                    {doctor.auth.email ? `Signed in as ${doctor.auth.email}. ` : ""}
                    {doctor.usage
                      ? `Live balance: ${doctor.usage.balanceCu.toFixed(2)} CU (${doctor.usage.activeAssignments} active GPU${doctor.usage.activeAssignments === 1 ? "" : "s"}).`
                      : "Your Colab CLI is authenticated and ready."}
                  </div>
                ) : (
                  <p className="card-sub">
                    After running the command(s) above, click below to re-verify your session and
                    fetch your live CU balance.
                  </p>
                )}

                <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    disabled={checking}
                    onClick={() => void runCheck()}
                  >
                    {checking ? "Checking..." : "Re-check Setup & Balance"}
                  </button>
                  {isReady && (
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() => {
                        setWasIncomplete(false);
                        setModalOpen(false);
                      }}
                    >
                      Start Using Studio
                    </button>
                  )}
                </div>
              </div>
            </div>
          </dialog>
        </div>
      )}
    </>
  );
}
