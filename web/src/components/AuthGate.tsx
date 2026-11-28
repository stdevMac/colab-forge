import { useEffect, useRef, useState } from "react";
import { loginWithToken } from "../api";
import { AlertIcon, EyeIcon, EyeOffIcon, ForgeMark, LockIcon } from "./Icons";

interface AuthGateProps {
  onUnlocked: () => void | Promise<void>;
}

export function AuthGate({ onUnlocked }: AuthGateProps) {
  const [token, setToken] = useState("");
  const [showToken, setShowToken] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    inputRef.current?.focus();
  }, []);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const trimmed = token.trim();
    if (!trimmed || submitting) return;
    setSubmitting(true);
    setError(null);
    try {
      await loginWithToken(trimmed);
      setToken("");
      await onUnlocked();
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Invalid authentication token");
      inputRef.current?.focus();
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <main className="auth-gate-screen" aria-label="Studio authentication">
      <section className="auth-gate-card">
        <div className="auth-gate-brand">
          <ForgeMark size={40} />
          <div>
            <h1 className="auth-gate-title">Colab Forge Studio</h1>
            <p className="card-sub">Protected local daemon session</p>
          </div>
        </div>

        <div className="auth-gate-notice">
          <LockIcon size={14} style={{ flexShrink: 0 }} />
          <span>
            This daemon requires <code>COLAB_FORGE_AUTH_TOKEN</code>. Unlock once to start an{" "}
            <code>HttpOnly</code> browser session — the token is never written to{" "}
            <code>localStorage</code>.
          </span>
        </div>

        {error && (
          <div className="banner error auth-gate-error" role="alert">
            <AlertIcon size={14} style={{ flexShrink: 0 }} />
            <span>{error}</span>
          </div>
        )}

        <form className="form-stack" onSubmit={(e) => void handleSubmit(e)}>
          <div className="field">
            <label htmlFor="auth-gate-token">Daemon Auth Token</label>
            <div className="auth-token-wrap">
              <input
                ref={inputRef}
                id="auth-gate-token"
                type={showToken ? "text" : "password"}
                className="input auth-token-input"
                value={token}
                onChange={(e) => {
                  setToken(e.target.value);
                  if (error) setError(null);
                }}
                placeholder="Paste COLAB_FORGE_AUTH_TOKEN…"
                autoComplete="off"
                spellCheck={false}
                required
              />
              <button
                type="button"
                className="icon-btn auth-token-toggle"
                onClick={() => setShowToken((prev) => !prev)}
                aria-label={showToken ? "Hide token" : "Show token"}
                title={showToken ? "Hide token" : "Show token"}
              >
                {showToken ? <EyeOffIcon size={15} /> : <EyeIcon size={15} />}
              </button>
            </div>
          </div>

          <button
            type="submit"
            className="btn btn-primary auth-gate-submit"
            disabled={submitting || !token.trim()}
          >
            {submitting ? "Verifying Token…" : "Unlock Studio"}
          </button>
        </form>
      </section>
    </main>
  );
}
