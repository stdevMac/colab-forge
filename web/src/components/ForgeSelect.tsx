import { useCallback, useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { CheckIcon, ChevronDownIcon, SearchIcon, XIcon } from "./Icons";

export interface ForgeSelectOption {
  value: string;
  label: string;
  description?: string;
  group?: string;
  badge?: string;
  tag?: string;
  tagTone?: "neutral" | "accent" | "ok" | "warn";
  keywords?: string;
  disabled?: boolean;
}

export interface ForgeSelectProps {
  id?: string;
  value: string;
  onChange: (value: string) => void;
  options: readonly ForgeSelectOption[];
  placeholder?: string;
  ariaLabel?: string;
  ariaLabelledBy?: string;
  searchable?: boolean;
  searchPlaceholder?: string;
  disabled?: boolean;
  compact?: boolean;
  className?: string;
  popoverMinWidth?: number;
}

interface PopoverStyle {
  top?: number;
  bottom?: number;
  left: number;
  width: number;
  maxHeight: number;
  placement: "bottom" | "top";
}

function sanitizeIdPart(raw: string): string {
  return raw.replace(/[^a-zA-Z0-9_-]/g, "_").slice(0, 64);
}

export function ForgeSelect({
  id,
  value,
  onChange,
  options,
  placeholder = "Select an option…",
  ariaLabel,
  ariaLabelledBy,
  searchable,
  searchPlaceholder = "Search models or options…",
  disabled = false,
  compact = false,
  className = "",
  popoverMinWidth,
}: ForgeSelectProps) {
  const reactId = useId();
  const baseId = id ?? `forge-select-${sanitizeIdPart(reactId)}`;
  const listboxId = `${baseId}-listbox`;

  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [activeIndex, setActiveIndex] = useState(0);
  const [popoverStyle, setPopoverStyle] = useState<PopoverStyle | null>(null);

  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const popoverRef = useRef<HTMLDivElement | null>(null);
  const searchInputRef = useRef<HTMLInputElement | null>(null);
  const listRef = useRef<HTMLDivElement | null>(null);

  const showSearch = searchable ?? options.length > 6;

  const selectedOption = useMemo(
    () => options.find((opt) => opt.value === value) ?? null,
    [options, value],
  );

  const filteredOptions = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return options;
    const terms = q.split(/\s+/).filter(Boolean);
    return options.filter((opt) => {
      const hay = [
        opt.label,
        opt.description ?? "",
        opt.value,
        opt.group ?? "",
        opt.badge ?? "",
        opt.tag ?? "",
        opt.keywords ?? "",
      ]
        .join(" ")
        .toLowerCase();
      return terms.every((term) => hay.includes(term));
    });
  }, [options, query]);

  const groupedSections = useMemo(() => {
    const hasGroups = filteredOptions.some((opt) => Boolean(opt.group));
    if (!hasGroups) {
      return [{ group: null as string | null, items: filteredOptions }];
    }
    const order: string[] = [];
    const map = new Map<string, ForgeSelectOption[]>();
    for (const opt of filteredOptions) {
      const key = opt.group ?? "";
      if (!map.has(key)) {
        map.set(key, []);
        order.push(key);
      }
      map.get(key)!.push(opt);
    }
    return order.map((key) => ({
      group: key || null,
      items: map.get(key)!,
    }));
  }, [filteredOptions]);

  const orderedOptions = useMemo(
    () => groupedSections.flatMap((section) => section.items),
    [groupedSections],
  );

  const findNextEnabledIndex = useCallback(
    (startIndex: number, delta: 1 | -1): number => {
      const len = orderedOptions.length;
      if (len === 0) return -1;
      for (let step = 0; step < len; step++) {
        const idx = (startIndex + delta * step + len) % len;
        if (!orderedOptions[idx]?.disabled) return idx;
      }
      return -1;
    },
    [orderedOptions],
  );

  const updatePosition = useCallback(() => {
    const trigger = triggerRef.current;
    if (!trigger || typeof window === "undefined") return;
    const rect = trigger.getBoundingClientRect();
    const viewportW = window.innerWidth || 1280;
    const viewportH = window.innerHeight || 800;
    const margin = 12;
    const gap = 6;

    const desiredWidth = Math.max(rect.width || 240, popoverMinWidth ?? 0);
    const width = Math.min(desiredWidth, Math.max(200, viewportW - margin * 2));
    const left = Math.max(margin, Math.min(rect.left, viewportW - width - margin));

    const searchChrome = showSearch ? 56 : 0;
    const popoverChrome = searchChrome + 12;
    const spaceBelow = viewportH - rect.bottom - margin - gap;
    const spaceAbove = rect.top - margin - gap;
    const flipAbove = spaceBelow < 220 + searchChrome && spaceAbove > spaceBelow;

    const availableHeight = (flipAbove ? spaceAbove : spaceBelow) - popoverChrome;
    const maxHeight = Math.max(120, Math.min(320, availableHeight));

    if (flipAbove) {
      setPopoverStyle({
        bottom: Math.max(margin, viewportH - rect.top + gap),
        left,
        width,
        maxHeight,
        placement: "top",
      });
    } else {
      setPopoverStyle({
        top: rect.bottom + gap,
        left,
        width,
        maxHeight,
        placement: "bottom",
      });
    }
  }, [popoverMinWidth, showSearch]);

  const closePopover = useCallback((restoreFocus = false) => {
    setOpen(false);
    setQuery("");
    if (restoreFocus) {
      window.requestAnimationFrame(() => {
        triggerRef.current?.focus();
      });
    }
  }, []);

  const openPopover = useCallback(() => {
    if (disabled) return;
    setQuery("");
    const selectedIdx = options.findIndex((opt) => opt.value === value && !opt.disabled);
    const firstEnabled = options.findIndex((opt) => !opt.disabled);
    setActiveIndex(selectedIdx >= 0 ? selectedIdx : Math.max(0, firstEnabled));
    setOpen(true);
  }, [disabled, options, value]);

  const commitOption = useCallback(
    (opt: ForgeSelectOption) => {
      if (opt.disabled) return;
      onChange(opt.value);
      closePopover(true);
    },
    [onChange, closePopover],
  );

  // Measure position synchronously before paint & re-anchor on scroll/resize
  useLayoutEffect(() => {
    if (!open) return;
    updatePosition();
    const handleReposition = () => updatePosition();
    window.addEventListener("resize", handleReposition);
    window.addEventListener("scroll", handleReposition, true);
    return () => {
      window.removeEventListener("resize", handleReposition);
      window.removeEventListener("scroll", handleReposition, true);
    };
  }, [open, updatePosition]);

  // Focus search input when searchable popover opens
  useEffect(() => {
    if (!open || !showSearch) return;
    const raf = window.requestAnimationFrame(() => {
      searchInputRef.current?.focus();
    });
    return () => window.cancelAnimationFrame(raf);
  }, [open, showSearch]);

  // Close on outside click
  useEffect(() => {
    if (!open) return;
    function onPointerDown(e: MouseEvent) {
      const target = e.target as Node | null;
      if (!target) return;
      if (triggerRef.current?.contains(target)) return;
      if (popoverRef.current?.contains(target)) return;
      closePopover(false);
    }
    document.addEventListener("mousedown", onPointerDown);
    return () => document.removeEventListener("mousedown", onPointerDown);
  }, [open, closePopover]);

  // Keep activeIndex in bounds when filtering
  useEffect(() => {
    if (!open) return;
    if (orderedOptions.length === 0) {
      setActiveIndex(-1);
      return;
    }
    if (activeIndex < 0 || activeIndex >= orderedOptions.length) {
      const firstEnabled = orderedOptions.findIndex((opt) => !opt.disabled);
      setActiveIndex(firstEnabled >= 0 ? firstEnabled : 0);
    }
  }, [open, orderedOptions, activeIndex]);

  // Scroll highlighted option into view
  useEffect(() => {
    if (!open || activeIndex < 0) return;
    const activeOpt = orderedOptions[activeIndex];
    if (!activeOpt) return;
    const optEl = document.getElementById(`${baseId}-opt-${sanitizeIdPart(activeOpt.value)}`);
    optEl?.scrollIntoView?.({ block: "nearest" });
  }, [open, activeIndex, orderedOptions, baseId]);

  const activeOption = activeIndex >= 0 ? orderedOptions[activeIndex] : undefined;
  const activeOptionId = activeOption
    ? `${baseId}-opt-${sanitizeIdPart(activeOption.value)}`
    : undefined;

  function handleKeyboardNavigation(e: React.KeyboardEvent) {
    if (disabled) return;
    if (!open) {
      if (e.key === "ArrowDown" || e.key === "ArrowUp" || e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        openPopover();
      }
      return;
    }

    if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      closePopover(true);
      return;
    }

    if (e.key === "Tab") {
      closePopover(false);
      return;
    }

    if (orderedOptions.length === 0) return;

    if (e.key === "ArrowDown") {
      e.preventDefault();
      const next = findNextEnabledIndex(activeIndex < 0 ? 0 : activeIndex + 1, 1);
      if (next >= 0) setActiveIndex(next);
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      const next = findNextEnabledIndex(
        activeIndex < 0 ? orderedOptions.length - 1 : activeIndex - 1,
        -1,
      );
      if (next >= 0) setActiveIndex(next);
    } else if (e.key === "Home") {
      e.preventDefault();
      const next = findNextEnabledIndex(0, 1);
      if (next >= 0) setActiveIndex(next);
    } else if (e.key === "End") {
      e.preventDefault();
      const next = findNextEnabledIndex(orderedOptions.length - 1, -1);
      if (next >= 0) setActiveIndex(next);
    } else if (e.key === "Enter") {
      if (activeOption && !activeOption.disabled) {
        e.preventDefault();
        commitOption(activeOption);
      }
    }
  }

  let runningIdx = 0;

  const popoverNode =
    open && typeof document !== "undefined"
      ? createPortal(
          <div
            ref={popoverRef}
            className={`forge-select-popover ${popoverStyle?.placement === "top" ? "is-top" : "is-bottom"}`}
            data-forge-select-popover={baseId}
            style={
              popoverStyle
                ? {
                    position: "fixed",
                    top: popoverStyle.top,
                    bottom: popoverStyle.bottom,
                    left: popoverStyle.left,
                    width: popoverStyle.width,
                  }
                : { position: "fixed", top: 0, left: 0, width: 280 }
            }
          >
            {showSearch && (
              <div className="forge-select-search-wrap">
                <SearchIcon size={13} className="forge-select-search-icon" />
                <input
                  ref={searchInputRef}
                  type="text"
                  className="forge-select-search-input"
                  value={query}
                  onChange={(e) => {
                    setQuery(e.target.value);
                    setActiveIndex(0);
                  }}
                  onKeyDown={handleKeyboardNavigation}
                  placeholder={searchPlaceholder}
                  aria-label="Filter options"
                  aria-controls={listboxId}
                  aria-activedescendant={activeOptionId}
                />
                {query && (
                  <button
                    type="button"
                    className="forge-select-search-clear"
                    aria-label="Clear search"
                    onClick={() => {
                      setQuery("");
                      setActiveIndex(0);
                      searchInputRef.current?.focus();
                    }}
                  >
                    <XIcon size={12} />
                  </button>
                )}
              </div>
            )}

            <div
              ref={listRef}
              id={listboxId}
              // biome-ignore lint/a11y/useSemanticElements: WAI-ARIA combobox popup listbox with rich option metadata
              role="listbox"
              tabIndex={-1}
              aria-label={ariaLabel ?? "Options"}
              className="forge-select-list"
              style={{ maxHeight: popoverStyle?.maxHeight ?? 320 }}
            >
              {orderedOptions.length === 0 ? (
                <div className="forge-select-empty">No options match “{query}”.</div>
              ) : (
                groupedSections.map((section) => (
                  <fieldset
                    key={section.group ?? "__ungrouped__"}
                    className="forge-select-group"
                    aria-label={section.group ?? undefined}
                  >
                    {section.group && (
                      <div className="forge-select-group-label" aria-hidden="true">
                        {section.group}
                      </div>
                    )}
                    {section.items.map((opt) => {
                      const idx = runningIdx++;
                      const isSelected = opt.value === value;
                      const isActive = idx === activeIndex;
                      const optionDomId = `${baseId}-opt-${sanitizeIdPart(opt.value)}`;
                      return (
                        <button
                          key={opt.value}
                          id={optionDomId}
                          type="button"
                          // biome-ignore lint/a11y/useSemanticElements: WAI-ARIA option inside custom listbox popover
                          role="option"
                          aria-selected={isSelected}
                          disabled={opt.disabled}
                          data-value={opt.value}
                          className={`forge-select-option ${isSelected ? "is-selected" : ""} ${isActive ? "is-active" : ""}`}
                          onMouseEnter={() => {
                            if (!opt.disabled) setActiveIndex(idx);
                          }}
                          onMouseDown={(e) => {
                            // Keep focus stable until click commits selection
                            e.preventDefault();
                          }}
                          onClick={() => commitOption(opt)}
                        >
                          <span className="forge-select-check" aria-hidden="true">
                            {isSelected && <CheckIcon size={13} />}
                          </span>
                          <span className="forge-select-option-main">
                            <span className="forge-select-option-title">{opt.label}</span>
                            {opt.description && (
                              <span className="forge-select-option-desc">{opt.description}</span>
                            )}
                          </span>
                          {(opt.badge || opt.tag) && (
                            <span className="forge-select-option-pills">
                              {opt.badge && <span className="forge-select-gpu">{opt.badge}</span>}
                              {opt.tag && (
                                <span
                                  className={`forge-select-tag tone-${opt.tagTone ?? "neutral"}`}
                                >
                                  {opt.tag}
                                </span>
                              )}
                            </span>
                          )}
                        </button>
                      );
                    })}
                  </fieldset>
                ))
              )}
            </div>
          </div>,
          document.body,
        )
      : null;

  return (
    <div className={`forge-select-wrap ${compact ? "is-compact" : ""} ${className}`.trim()}>
      <button
        ref={triggerRef}
        id={baseId}
        type="button"
        // biome-ignore lint/a11y/useSemanticElements: Custom accessible combobox replacing native select
        role="combobox"
        aria-expanded={open}
        aria-haspopup="listbox"
        aria-controls={open ? listboxId : undefined}
        aria-activedescendant={open && !showSearch ? activeOptionId : undefined}
        aria-label={ariaLabel}
        aria-labelledby={ariaLabelledBy}
        disabled={disabled}
        data-value={value}
        className={`forge-select-trigger ${open ? "is-open" : ""}`}
        onClick={() => {
          if (open) {
            closePopover(false);
          } else {
            openPopover();
          }
        }}
        onKeyDown={handleKeyboardNavigation}
      >
        <span className="forge-select-trigger-value">
          <span className={`forge-select-trigger-label ${selectedOption ? "" : "is-placeholder"}`}>
            {selectedOption ? selectedOption.label : placeholder}
          </span>
          {selectedOption?.badge && (
            <span className="forge-select-trigger-badge">{selectedOption.badge}</span>
          )}
          {selectedOption?.tag && (
            <span
              className={`forge-select-trigger-tag tone-${selectedOption.tagTone ?? "neutral"}`}
            >
              {selectedOption.tag}
            </span>
          )}
        </span>
        <ChevronDownIcon size={14} className={`forge-select-chevron ${open ? "is-open" : ""}`} />
      </button>
      {popoverNode}
    </div>
  );
}
