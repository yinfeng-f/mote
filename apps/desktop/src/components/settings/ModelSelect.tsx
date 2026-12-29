import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { Check, ChevronDown } from "lucide-react";

export interface ModelSelectOption {
  value: string;
  /** 主名称（通常是模型名，例如 deepseek-chat / Qwen3-Reranker-0.6B） */
  title: string;
  /** 渠道商或来源（例如 DeepSeek 官方 / 本地离线），紧跟在主名称后以 `·` 拼接 */
  provider?: string;
  /** 第二行极简规格/状态说明（例如 ~572MB · 32K ctx · 可流畅运行） */
  subtitle?: string;
  disabled?: boolean;
}

interface ModelSelectProps {
  ariaLabel: string;
  value: string;
  options: ModelSelectOption[];
  placeholder?: string;
  onChange: (value: string) => void;
  className?: string;
}

interface MenuPosition {
  top?: number;
  bottom?: number;
  left: number;
  width: number;
  maxHeight: number;
  placement: "bottom" | "top";
}

function formatPrimaryLabel(opt: ModelSelectOption): string {
  const title = opt.title.trim();
  const provider = opt.provider?.trim();
  if (!provider || provider.toLowerCase() === title.toLowerCase()) {
    return title;
  }
  return `${title} · ${provider}`;
}

export function ModelSelect({
  ariaLabel,
  value,
  options,
  placeholder,
  onChange,
  className = "",
}: ModelSelectProps) {
  const [open, setOpen] = useState(false);
  const [highlightedIndex, setHighlightedIndex] = useState(-1);
  const [pos, setPos] = useState<MenuPosition | null>(null);

  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const menuRef = useRef<HTMLDivElement | null>(null);
  const optionRefs = useRef<Array<HTMLButtonElement | null>>([]);

  const selectedOption = options.find((o) => o.value === value) ?? null;

  const updatePosition = useCallback(() => {
    const el = triggerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const viewportW = window.innerWidth;
    const viewportH = window.innerHeight;
    const margin = 12;
    const gap = 6;
    const desiredWidth = Math.min(Math.max(rect.width, 300), viewportW - margin * 2);

    // 优先与触发器右对齐，超出左边界则自动钳制
    let left = rect.right - desiredWidth;
    if (left < margin) left = margin;
    if (left + desiredWidth > viewportW - margin) {
      left = Math.max(margin, viewportW - margin - desiredWidth);
    }

    const spaceBelow = viewportH - rect.bottom - margin - gap;
    const spaceAbove = rect.top - margin - gap;
    const estimatedHeight = Math.min(340, options.length * 54 + 12);

    const openTop = spaceBelow < Math.min(estimatedHeight, 220) && spaceAbove > spaceBelow;
    if (openTop) {
      setPos({
        bottom: viewportH - rect.top + gap,
        left,
        width: desiredWidth,
        maxHeight: Math.max(120, Math.min(340, spaceAbove)),
        placement: "top",
      });
    } else {
      setPos({
        top: rect.bottom + gap,
        left,
        width: desiredWidth,
        maxHeight: Math.max(120, Math.min(340, spaceBelow)),
        placement: "bottom",
      });
    }
  }, [options.length]);

  const closeMenu = useCallback((returnFocus = false) => {
    setOpen(false);
    setHighlightedIndex(-1);
    if (returnFocus) {
      triggerRef.current?.focus();
    }
  }, []);

  const openMenu = useCallback(() => {
    const selectedIdx = options.findIndex((o) => o.value === value && !o.disabled);
    const firstEnabled = options.findIndex((o) => !o.disabled);
    setHighlightedIndex(selectedIdx >= 0 ? selectedIdx : firstEnabled);
    updatePosition();
    setOpen(true);
  }, [options, updatePosition, value]);

  useLayoutEffect(() => {
    if (!open) return;
    updatePosition();
    const selectedIdx = options.findIndex((o) => o.value === value);
    if (selectedIdx >= 0) {
      requestAnimationFrame(() => {
        optionRefs.current[selectedIdx]?.scrollIntoView({ block: "nearest" });
      });
    }
  }, [open, options, updatePosition, value]);

  // 外部点击、Esc 防穿透、窗口缩放与外部滚动监听
  useEffect(() => {
    if (!open) return;

    const handlePointerDown = (e: PointerEvent) => {
      const target = e.target as Node | null;
      if (!target) return;
      if (triggerRef.current?.contains(target) || menuRef.current?.contains(target)) {
        return;
      }
      closeMenu(false);
    };

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        closeMenu(true);
        return;
      }
      if (e.key === "ArrowDown") {
        e.preventDefault();
        e.stopPropagation();
        setHighlightedIndex((prev) => {
          for (let step = 1; step <= options.length; step++) {
            const idx = (prev + step + options.length) % options.length;
            if (!options[idx]?.disabled) {
              optionRefs.current[idx]?.scrollIntoView({ block: "nearest" });
              return idx;
            }
          }
          return prev;
        });
        return;
      }
      if (e.key === "ArrowUp") {
        e.preventDefault();
        e.stopPropagation();
        setHighlightedIndex((prev) => {
          const base = prev < 0 ? 0 : prev;
          for (let step = 1; step <= options.length; step++) {
            const idx = (base - step + options.length) % options.length;
            if (!options[idx]?.disabled) {
              optionRefs.current[idx]?.scrollIntoView({ block: "nearest" });
              return idx;
            }
          }
          return prev;
        });
        return;
      }
      if (e.key === "Enter") {
        e.preventDefault();
        e.stopPropagation();
        const opt = options[highlightedIndex];
        if (opt && !opt.disabled) {
          if (opt.value !== value) {
            onChange(opt.value);
          }
          closeMenu(true);
        }
      }
    };

    const handleScroll = (e: Event) => {
      if (menuRef.current?.contains(e.target as Node)) return;
      updatePosition();
    };

    window.addEventListener("pointerdown", handlePointerDown, true);
    window.addEventListener("keydown", handleKeyDown, true);
    window.addEventListener("resize", updatePosition);
    window.addEventListener("scroll", handleScroll, true);
    return () => {
      window.removeEventListener("pointerdown", handlePointerDown, true);
      window.removeEventListener("keydown", handleKeyDown, true);
      window.removeEventListener("resize", updatePosition);
      window.removeEventListener("scroll", handleScroll, true);
    };
  }, [closeMenu, highlightedIndex, onChange, open, options, updatePosition, value]);

  const handleSelectOption = (opt: ModelSelectOption) => {
    if (opt.disabled) return;
    if (opt.value !== value) {
      onChange(opt.value);
    }
    closeMenu(true);
  };

  return (
    <>
      <button
        ref={triggerRef}
        type="button"
        role="combobox"
        aria-label={ariaLabel}
        aria-expanded={open}
        aria-haspopup="listbox"
        onClick={() => (open ? closeMenu(false) : openMenu())}
        className={`flex w-full items-center justify-between gap-2 rounded-lg border bg-[var(--mote-paper)] px-3 py-1.5 text-left text-[12px] transition-colors focus:outline-none ${
          open
            ? "border-[var(--mote-accent)]"
            : "border-[var(--mote-border-strong)] hover:border-[var(--mote-text-muted)]/55"
        } ${className}`}
      >
        <span className="min-w-0 flex-1 truncate">
          {selectedOption ? (
            <>
              <span className="font-medium text-[var(--mote-text)]">
                {selectedOption.title}
              </span>
              {selectedOption.provider &&
                selectedOption.provider.trim().toLowerCase() !==
                  selectedOption.title.trim().toLowerCase() && (
                  <span className="text-[var(--mote-text-muted)]">
                    {" · "}
                    {selectedOption.provider}
                  </span>
                )}
            </>
          ) : (
            <span className="text-[var(--mote-text-muted)]">
              {placeholder ?? ""}
            </span>
          )}
        </span>
        <ChevronDown
          className={`h-3.5 w-3.5 shrink-0 text-[var(--mote-text-muted)] transition-transform duration-150 ${
            open ? "rotate-180 text-[var(--mote-text)]" : ""
          }`}
        />
      </button>

      {open &&
        pos &&
        createPortal(
          <div
            ref={menuRef}
            role="listbox"
            aria-label={ariaLabel}
            style={{
              position: "fixed",
              top: pos.top,
              bottom: pos.bottom,
              left: pos.left,
              width: pos.width,
              maxHeight: pos.maxHeight,
            }}
            className="mote-scroll z-40 overflow-y-auto overscroll-contain rounded-2xl border border-[var(--mote-border-strong)] bg-[var(--mote-surface-elevated)] p-1.5 shadow-[var(--mote-shadow-float)]"
          >
            {options.map((opt, idx) => {
              const isSelected = opt.value === value;
              const isHighlighted = idx === highlightedIndex;
              const showProvider =
                Boolean(opt.provider?.trim()) &&
                opt.provider!.trim().toLowerCase() !==
                  opt.title.trim().toLowerCase();

              return (
                <button
                  key={opt.value}
                  ref={(el) => {
                    optionRefs.current[idx] = el;
                  }}
                  type="button"
                  role="option"
                  aria-selected={isSelected}
                  disabled={opt.disabled}
                  title={formatPrimaryLabel(opt)}
                  onMouseEnter={() => {
                    if (!opt.disabled) setHighlightedIndex(idx);
                  }}
                  onClick={() => handleSelectOption(opt)}
                  className={`flex w-full items-center justify-between gap-3 rounded-xl px-3 py-2 text-left transition-colors ${
                    opt.disabled
                      ? "cursor-not-allowed opacity-45"
                      : isHighlighted
                        ? "bg-[var(--mote-hover)]"
                        : "hover:bg-[var(--mote-hover)]"
                  }`}
                >
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-[13px] leading-snug">
                      <span className="font-medium text-[var(--mote-text)]">
                        {opt.title}
                      </span>
                      {showProvider && (
                        <span className="text-[var(--mote-text-secondary)]">
                          {" · "}
                          {opt.provider}
                        </span>
                      )}
                    </div>
                    {opt.subtitle && (
                      <div className="mt-0.5 truncate text-[11.5px] leading-snug text-[var(--mote-text-muted)]">
                        {opt.subtitle}
                      </div>
                    )}
                  </div>
                  {isSelected && (
                    <Check className="h-4 w-4 shrink-0 text-[var(--mote-accent)]" />
                  )}
                </button>
              );
            })}
          </div>,
          document.body,
        )}
    </>
  );
}
