import { createContext, useCallback, useContext, useEffect, useRef, useState } from "react";
import { AlertIcon, CheckIcon, XIcon } from "./Icons";

export type ToastTone = "info" | "ok" | "warn" | "error";

export interface ToastItem {
  id: string;
  message: string;
  tone: ToastTone;
}

interface ToastContextValue {
  pushToast: (message: string, tone?: ToastTone, durationMs?: number) => void;
}

const ToastContext = createContext<ToastContextValue>({
  pushToast: () => {},
});

export function useToast(): ToastContextValue {
  return useContext(ToastContext);
}

export function ToastProvider({ children }: { children: React.ReactNode }) {
  const [toasts, setToasts] = useState<ToastItem[]>([]);
  const timersRef = useRef<Map<string, number>>(new Map());
  const seqRef = useRef(0);

  const dismiss = useCallback((id: string) => {
    const timer = timersRef.current.get(id);
    if (timer !== undefined) {
      window.clearTimeout(timer);
      timersRef.current.delete(id);
    }
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const pushToast = useCallback((message: string, tone: ToastTone = "info", durationMs = 3600) => {
    const id = `toast-${++seqRef.current}-${Date.now()}`;
    setToasts((prev) => [...prev.slice(-3), { id, message, tone }]);
    const timer = window.setTimeout(() => {
      timersRef.current.delete(id);
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, durationMs);
    timersRef.current.set(id, timer);
  }, []);

  useEffect(() => {
    return () => {
      for (const timer of timersRef.current.values()) {
        window.clearTimeout(timer);
      }
      timersRef.current.clear();
    };
  }, []);

  return (
    <ToastContext.Provider value={{ pushToast }}>
      {children}
      {toasts.length > 0 && (
        <section className="toast-stack" aria-label="Notifications" aria-live="polite">
          {toasts.map((toast) => (
            <div
              key={toast.id}
              className={`toast-item toast-${toast.tone}`}
              role={toast.tone === "error" ? "alert" : "status"}
            >
              <span className="toast-icon" aria-hidden="true">
                {toast.tone === "ok" ? (
                  <CheckIcon size={14} />
                ) : toast.tone === "error" || toast.tone === "warn" ? (
                  <AlertIcon size={14} />
                ) : (
                  <span className="toast-dot" />
                )}
              </span>
              <span className="toast-message">{toast.message}</span>
              <button
                type="button"
                className="toast-dismiss"
                aria-label="Dismiss notification"
                onClick={() => dismiss(toast.id)}
              >
                <XIcon size={13} />
              </button>
            </div>
          ))}
        </section>
      )}
    </ToastContext.Provider>
  );
}
