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
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const optionRefs = useRef<Map<string, HTMLButtonElement>>(new Map());
  const previousFocusRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (!open) return;
    previousFocusRef.current = document.activeElement as HTMLElement | null;
    setQuery("");
    setActiveIndex(0);
    const frame = window.requestAnimationFrame(() => {
      inputRef.current?.focus();
    });
    return () => {
      window.cancelAnimationFrame(frame);
      previousFocusRef.current?.focus?.();
    };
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

  const activeAction = ordered[activeIndex] ?? null;
  const activeOptionId = activeAction ? `cmd-opt-${activeAction.id}` : undefined;

  // Keep keyboard-selected item scrolled into view
  useEffect(() => {
    if (!open || !activeAction) return;
    const el = optionRefs.current.get(activeAction.id);
    el?.scrollIntoView?.({ block: "nearest" });
  }, [open, activeAction]);

  useEffect(() => {
    if (!open) return;
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
        return;
      }
      if (e.key === "Tab" && dialogRef.current) {
        const focusable = Array.from(
          dialogRef.current.querySelectorAll<HTMLElement>(
            'input, button:not([disabled]), [tabindex]:not([tabindex="-1"])',
          ),
        );
        if (focusable.length > 0) {
          const first = focusable[0]!;
          const last = focusable[focusable.length - 1]!;
          if (e.shiftKey && document.activeElement === first) {
            e.preventDefault();
            last.focus();
          } else if (!e.shiftKey && document.activeElement === last) {
            e.preventDefault();
            first.focus();
          }
        }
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
        ref={dialogRef}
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
            role="combobox"
            aria-expanded="true"
            aria-controls="cmd-listbox"
            aria-autocomplete="list"
            aria-activedescendant={activeOptionId}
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

        <div
          id="cmd-listbox"
          // biome-ignore lint/a11y/useSemanticElements: WAI-ARIA combobox popup listbox with rich command rows
          role="listbox"
          tabIndex={-1}
          className="cmd-list"
          aria-label="Commands"
        >
          {ordered.length === 0 ? (
            <div className="cmd-empty">No matching commands for “{query}”.</div>
          ) : (
            SECTION_ORDER.map((section) => {
              const items = ordered.filter((a) => a.section === section);
              if (items.length === 0) return null;
              return (
                <fieldset key={section} className="cmd-group" aria-label={section}>
                  <div className="cmd-section" aria-hidden="true">
                    {section}
                  </div>
                  {items.map((action) => {
                    const idx = runningIdx++;
                    const isActive = idx === activeIndex;
                    return (
                      <button
                        key={action.id}
                        id={`cmd-opt-${action.id}`}
                        ref={(node) => {
                          if (node) {
                            optionRefs.current.set(action.id, node);
                          } else {
                            optionRefs.current.delete(action.id);
                          }
                        }}
                        type="button"
                        // biome-ignore lint/a11y/useSemanticElements: custom ARIA combobox option button
                        role="option"
                        aria-selected={isActive}
                        data-cmd-option="true"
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
                </fieldset>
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
