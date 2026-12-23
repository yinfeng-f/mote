import { useEffect, useMemo, useRef, useState } from "react";
import { CornerDownLeft, Search, X } from "lucide-react";
import { useI18n } from "@/i18n";
import { isImeComposing } from "@/lib/ime";
import {
  searchSettingsItems,
  type SettingsSearchItem,
} from "./settingsSearchIndex";

interface SettingsSearchProps {
  open: boolean;
  onOpenChange: (next: boolean) => void;
  onSelect: (item: SettingsSearchItem) => void;
  focusTrigger: number;
}

export function SettingsSearch({
  open,
  onOpenChange,
  onSelect,
  focusTrigger,
}: SettingsSearchProps) {
  const { t } = useI18n();
  const [query, setQuery] = useState("");
  const [activeIndex, setActiveIndex] = useState(0);

  const containerRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const activeOptionRef = useRef<HTMLButtonElement | null>(null);

  const matches = useMemo(() => searchSettingsItems(query, t), [query, t]);
  const hasQuery = query.trim().length > 0;

  // 展开或按下 ⌘F 时自动聚焦并全选
  useEffect(() => {
    if (!open) return;
    requestAnimationFrame(() => {
      inputRef.current?.focus();
      inputRef.current?.select();
    });
  }, [open, focusTrigger]);

  // 查询词变化时重置高亮项到第一条
  useEffect(() => {
    setActiveIndex(0);
  }, [query]);

  // 键盘上下切换时保持激活项在下拉列表可视区内
  useEffect(() => {
    if (!open || !hasQuery) return;
    activeOptionRef.current?.scrollIntoView({ block: "nearest" });
  }, [activeIndex, open, hasQuery]);

  // 点击外部自动收起
  useEffect(() => {
    if (!open) return;
    const onPointerDown = (e: PointerEvent) => {
      if (containerRef.current?.contains(e.target as Node)) return;
      onOpenChange(false);
    };
    window.addEventListener("pointerdown", onPointerDown);
    return () => window.removeEventListener("pointerdown", onPointerDown);
  }, [open, onOpenChange]);

  const handleClose = () => {
    setQuery("");
    setActiveIndex(0);
    onOpenChange(false);
  };

  const handlePick = (item: SettingsSearchItem) => {
    setQuery("");
    setActiveIndex(0);
    onOpenChange(false);
    onSelect(item);
  };

  if (!open) {
    return (
      <button
        type="button"
        onClick={() => onOpenChange(true)}
        title={t("settings.search.openTooltip")}
        aria-label={t("settings.search.aria")}
        className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg text-[var(--mote-text-secondary)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
      >
        <Search className="h-3.5 w-3.5" strokeWidth={1.8} />
      </button>
    );
  }

  return (
    <div ref={containerRef} className="relative flex items-center">
      <div className="flex h-7 w-[220px] items-center gap-1.5 rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-surface)] px-2 shadow-xs transition-colors focus-within:border-[var(--mote-accent)] sm:w-[250px]">
        <Search
          className="h-3.5 w-3.5 shrink-0 text-[var(--mote-text-muted)]"
          strokeWidth={1.8}
        />
        <input
          ref={inputRef}
          type="text"
          value={query}
          aria-label={t("settings.search.aria")}
          placeholder={t("settings.search.placeholder")}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            if (isImeComposing(e)) return;
            if (e.key === "Escape") {
              e.preventDefault();
              e.stopPropagation();
              if (query) {
                setQuery("");
                setActiveIndex(0);
              } else {
                handleClose();
              }
              return;
            }
            if (!hasQuery || matches.length === 0) return;
            if (e.key === "ArrowDown") {
              e.preventDefault();
              setActiveIndex((prev) => (prev + 1) % matches.length);
            } else if (e.key === "ArrowUp") {
              e.preventDefault();
              setActiveIndex(
                (prev) => (prev - 1 + matches.length) % matches.length,
              );
            } else if (e.key === "Enter") {
              e.preventDefault();
              const target = matches[activeIndex] ?? matches[0];
              if (target) handlePick(target.item);
            }
          }}
          className="min-w-0 flex-1 bg-transparent text-[12px] text-[var(--mote-text)] outline-none placeholder:text-[var(--mote-text-muted)]"
        />
        <button
          type="button"
          onClick={() => {
            if (query) {
              setQuery("");
              setActiveIndex(0);
              inputRef.current?.focus();
            } else {
              handleClose();
            }
          }}
          title={t("settings.search.clear")}
          aria-label={t("settings.search.clear")}
          className="flex h-4 w-4 shrink-0 items-center justify-center rounded text-[var(--mote-text-muted)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
        >
          <X className="h-3 w-3" strokeWidth={2} />
        </button>
      </div>

      {hasQuery && (
        <div
          role="listbox"
          aria-label={t("settings.search.aria")}
          className="mote-scroll absolute right-0 top-[calc(100%+6px)] z-40 max-h-[340px] w-[300px] overflow-y-auto rounded-xl border border-[var(--mote-border-strong)] bg-[var(--mote-surface-elevated)] p-1.5 shadow-[var(--mote-shadow-float)] sm:w-[340px]"
        >
          {matches.length === 0 ? (
            <div className="px-3 py-5 text-center text-[12px] text-[var(--mote-text-muted)]">
              {t("settings.search.noResults")}
            </div>
          ) : (
            matches.map(({ item }, idx) => {
              const active = idx === activeIndex;
              const sectionText = t(item.sectionKey);
              const tabText = t(item.tabLabelKey);
              const breadcrumb =
                sectionText === tabText
                  ? tabText
                  : `${tabText} · ${sectionText}`;
              return (
                <button
                  key={item.id}
                  ref={active ? activeOptionRef : null}
                  type="button"
                  role="option"
                  aria-selected={active}
                  onMouseEnter={() => setActiveIndex(idx)}
                  onClick={() => handlePick(item)}
                  className={`flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-2 text-left transition-colors ${
                    active
                      ? "bg-[var(--mote-active)] text-[var(--mote-text)]"
                      : "text-[var(--mote-text-secondary)] hover:bg-[var(--mote-hover)]"
                  }`}
                >
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-[12.5px] font-medium text-[var(--mote-text)]">
                      {t(item.labelKey)}
                    </div>
                    <div className="mt-0.5 truncate text-[11px] text-[var(--mote-text-muted)]">
                      {breadcrumb}
                    </div>
                  </div>
                  {active && (
                    <CornerDownLeft className="h-3.5 w-3.5 shrink-0 text-[var(--mote-text-muted)]" />
                  )}
                </button>
              );
            })
          )}
        </div>
      )}
    </div>
  );
}
