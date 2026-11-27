import { useEffect, useMemo, useRef, useState } from "react";
import { SearchIcon } from "./Icons";

export interface CommandPaletteAction {
  id: string;
  label: string;
  subtitle?: string;
  section: "Navigation" | "GenAI Studio" | "Actions";
  keywords?: string;
  shortcut?: string;
  icon: React.ReactNode;
  danger?: boolean;
  onSelect: () => void;
}

interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  actions: CommandPaletteAction[];
}

const SECTION_ORDER: readonly CommandPaletteAction["section"][] = [
  "Navigation",
  "GenAI Studio",
  "Actions",
];

export function CommandPalette({ open, onClose, actions }: CommandPaletteProps) {
  const [query, setQuery] = useState("");
  const [activeIndex, setActiveIndex] = useState(0);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!open) return;
    setQuery("");
    setActiveIndex(0);
    const frame = window.requestAnimationFrame(() => {
      inputRef.current?.focus();
    });
    return () => window.cancelAnimationFrame(frame);
  }, [open]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return actions;
    return actions.filter((action) => {
      const hay =
        `${action.label} ${action.subtitle ?? ""} ${action.section} ${action.keywords ?? ""}`.toLowerCase();
      return hay.includes(q);
    });
  }, [actions, query]);

  const ordered = useMemo(() => {
    const list: CommandPaletteAction[] = [];
    for (const sec of SECTION_ORDER) {
      for (const item of filtered) {
        if (item.section === sec) list.push(item);
      }
    }
    return list;
  }, [filtered]);

  useEffect(() => {
    if (activeIndex >= ordered.length) {
      setActiveIndex(0);
    }
  }, [ordered.length, activeIndex]);

  useEffect(() => {
    if (!open) return;
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
        return;
      }
      if (ordered.length === 0) return;
      if (e.key === "ArrowDown") {
        e.preventDefault();
        setActiveIndex((prev) => (prev + 1) % ordered.length);
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        setActiveIndex((prev) => (prev - 1 + ordered.length) % ordered.length);
      } else if (e.key === "Enter") {
        const chosen = ordered[activeIndex];
        if (chosen) {
          e.preventDefault();
          onClose();
          chosen.onSelect();
        }
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, ordered, activeIndex, onClose]);

  if (!open) return null;

  let runningIdx = 0;

  return (
    <div
      className="modal-backdrop cmd-backdrop"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
      onKeyDown={(e) => {
        if (e.key === "Escape") onClose();
      }}
    >
      <dialog
        open
        className="cmd-dialog"
        aria-modal="true"
        aria-label="Command Palette"
        onCancel={(e) => {
          e.preventDefault();
          onClose();
        }}
      >
        <div className="cmd-input-wrap">
          <SearchIcon size={16} className="cmd-search-icon" />
          <input
            ref={inputRef}
            type="text"
            className="cmd-input"
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setActiveIndex(0);
            }}
            placeholder="Jump to view, GenAI studio tool, or action…"
            aria-label="Search commands"
          />
          <kbd className="kbd">Esc</kbd>
        </div>

        <div className="cmd-list" aria-label="Commands">
          {ordered.length === 0 ? (
            <div className="cmd-empty">No matching commands for “{query}”.</div>
          ) : (
            SECTION_ORDER.map((section) => {
              const items = ordered.filter((a) => a.section === section);
              if (items.length === 0) return null;
              return (
                <div key={section} className="cmd-group">
                  <div className="cmd-section">{section}</div>
                  {items.map((action) => {
                    const idx = runningIdx++;
                    const isActive = idx === activeIndex;
                    return (
                      <button
                        key={action.id}
                        type="button"
                        data-cmd-option="true"
                        aria-current={isActive ? "true" : undefined}
                        className={`cmd-item ${isActive ? "active" : ""} ${action.danger ? "danger" : ""}`}
                        onMouseEnter={() => setActiveIndex(idx)}
                        onClick={() => {
                          onClose();
                          action.onSelect();
                        }}
                      >
                        <span className="cmd-item-icon">{action.icon}</span>
                        <span className="cmd-item-text">
                          <span className="cmd-item-label">{action.label}</span>
                          {action.subtitle && (
                            <span className="cmd-item-sub">{action.subtitle}</span>
                          )}
                        </span>
                        {action.shortcut && <kbd className="kbd">{action.shortcut}</kbd>}
                      </button>
                    );
                  })}
                </div>
              );
            })
          )}
        </div>

        <div className="cmd-footer">
          <span>
            <kbd className="kbd">↑</kbd> <kbd className="kbd">↓</kbd> Navigate
          </span>
          <span>
            <kbd className="kbd">↵</kbd> Run
          </span>
          <span>
            <kbd className="kbd">Esc</kbd> Close
          </span>
        </div>
      </dialog>
    </div>
  );
}
