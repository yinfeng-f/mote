import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ChevronsUp } from "lucide-react";
import { useMoteStore } from "@/store/useMoteStore";
import { useI18n } from "@/i18n";
import type { TimelineMonth } from "@/types/mote";

interface HoverTooltip {
  label: string;
  count?: number;
  top: number;
}

interface YearGroup {
  year: string;
  months: TimelineMonth[];
  totalCount: number;
}

type VisibleTick =
  | { kind: "month"; key: string; month: string; label: string; count: number; year: string }
  | { kind: "year"; key: string; year: string; firstMonth: string; count: number };

// 悬停波峰宽度衰减（距离 0 -> 3），其余保持统一默认短横杠
const WAVE_WIDTHS = [28, 20, 14, 10] as const;
const BASE_WIDTH = 7;
const YEAR_COLLAPSE_THRESHOLD = 24;
const SCRUB_JUMP_THROTTLE_MS = 120;

export function TimelineScrubber() {
  const { t } = useI18n();
  const navRef = useRef<HTMLElement | null>(null);
  const trackRef = useRef<HTMLDivElement | null>(null);
  const tickElsRef = useRef<Map<string, HTMLElement>>(new Map());
  const scrubTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const lastScrubMonthRef = useRef<string | null>(null);
  const draggingRef = useRef(false);
  const dragStartYRef = useRef(0);
  const movedDuringPointerRef = useRef(false);

  const [hoveredIndex, setHoveredIndex] = useState<number | null>(null);
  const [tooltip, setTooltip] = useState<HoverTooltip | null>(null);
  const [scrubbing, setScrubbing] = useState(false);
  const [hoveredYear, setHoveredYear] = useState<string | null>(null);
  const [pinnedYear, setPinnedYear] = useState<string | null>(null);

  const months = useMoteStore((s) => s.timelineMonths);
  const anchoredMode = useMoteStore((s) => s.anchoredMode);
  const hasNewer = useMoteStore((s) => s.hasNewer);
  const activeMonth = useMoteStore((s) => {
    const firstId = s.streamOrderIds[0];
    return firstId ? (s.cardsById[firstId]?.note.created_at.slice(0, 7) ?? null) : null;
  });
  const jumpToMonth = useMoteStore((s) => s.jumpToMonth);
  const resetToLatestStream = useMoteStore((s) => s.resetToLatestStream);

  const groupedByYear = months.length > YEAR_COLLAPSE_THRESHOLD;
  const activeYear = activeMonth?.slice(0, 4) ?? months[0]?.month.slice(0, 4) ?? null;

  const yearGroups = useMemo<YearGroup[]>(() => {
    if (!groupedByYear) return [];
    const map = new Map<string, YearGroup>();
    for (const item of months) {
      const year = item.month.slice(0, 4);
      let group = map.get(year);
      if (!group) {
        group = { year, months: [], totalCount: 0 };
        map.set(year, group);
      }
      group.months.push(item);
      group.totalCount += item.count;
    }
    return Array.from(map.values());
  }, [groupedByYear, months]);

  const expandedYear = hoveredYear ?? pinnedYear ?? activeYear;

  const visibleTicks = useMemo<VisibleTick[]>(() => {
    if (!groupedByYear) {
      return months.map((item) => ({
        kind: "month",
        key: `m:${item.month}`,
        month: item.month,
        label: item.month.replace("-", "."),
        count: item.count,
        year: item.month.slice(0, 4),
      }));
    }

    const out: VisibleTick[] = [];
    for (const group of yearGroups) {
      const isExpanded = group.year === expandedYear;
      if (isExpanded) {
        for (const item of group.months) {
          out.push({
            kind: "month",
            key: `m:${item.month}`,
            month: item.month,
            label: item.month.replace("-", "."),
            count: item.count,
            year: group.year,
          });
        }
      } else {
        out.push({
          kind: "year",
          key: `y:${group.year}`,
          year: group.year,
          firstMonth: group.months[0].month,
          count: group.totalCount,
        });
      }
    }
    return out;
  }, [groupedByYear, months, yearGroups, expandedYear]);

  useEffect(() => {
    return () => {
      if (scrubTimerRef.current) {
        clearTimeout(scrubTimerRef.current);
        scrubTimerRef.current = null;
      }
    };
  }, []);

  const showTooltipAtEl = useCallback((el: HTMLElement, label: string, count?: number) => {
    const nav = navRef.current;
    if (!nav) return;
    const navRect = nav.getBoundingClientRect();
    const elRect = el.getBoundingClientRect();
    setTooltip({
      label,
      count,
      top: elRect.top - navRect.top + elRect.height / 2,
    });
  }, []);

  const clearHover = useCallback(() => {
    if (draggingRef.current) return;
    setHoveredIndex(null);
    setTooltip(null);
    setHoveredYear(null);
  }, []);

  const scheduleScrubJump = useCallback(
    (month: string, immediate = false) => {
      if (immediate) {
        if (scrubTimerRef.current) {
          clearTimeout(scrubTimerRef.current);
          scrubTimerRef.current = null;
        }
        lastScrubMonthRef.current = month;
        void jumpToMonth(month);
        return;
      }
      if (lastScrubMonthRef.current === month) return;
      lastScrubMonthRef.current = month;
      if (scrubTimerRef.current) clearTimeout(scrubTimerRef.current);
      scrubTimerRef.current = setTimeout(() => {
        scrubTimerRef.current = null;
        if (lastScrubMonthRef.current) {
          void jumpToMonth(lastScrubMonthRef.current);
        }
      }, SCRUB_JUMP_THROTTLE_MS);
    },
    [jumpToMonth],
  );

  const findNearestTickAtY = useCallback(
    (clientY: number): { index: number; tick: VisibleTick; el: HTMLElement } | null => {
      let bestIndex = -1;
      let bestDist = Number.POSITIVE_INFINITY;
      let bestEl: HTMLElement | null = null;

      for (let i = 0; i < visibleTicks.length; i += 1) {
        const tick = visibleTicks[i];
        const el = tickElsRef.current.get(tick.key);
        if (!el) continue;
        const rect = el.getBoundingClientRect();
        const centerY = rect.top + rect.height / 2;
        const dist = Math.abs(clientY - centerY);
        if (dist < bestDist) {
          bestDist = dist;
          bestIndex = i;
          bestEl = el;
        }
      }

      if (bestIndex < 0 || !bestEl) return null;
      return { index: bestIndex, tick: visibleTicks[bestIndex], el: bestEl };
    },
    [visibleTicks],
  );

  const handleTrackPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    draggingRef.current = true;
    dragStartYRef.current = e.clientY;
    movedDuringPointerRef.current = false;
    lastScrubMonthRef.current = null;
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // 忽略不支持 pointer capture 的环境
    }

    const hit = findNearestTickAtY(e.clientY);
    if (hit) {
      setHoveredIndex(hit.index);
      if (hit.tick.kind === "month") {
        showTooltipAtEl(hit.el, hit.tick.label, hit.tick.count);
      } else {
        setHoveredYear(hit.tick.year);
        showTooltipAtEl(hit.el, hit.tick.year, hit.tick.count);
      }
    }
  };

  const handleTrackPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current) return;
    if (!movedDuringPointerRef.current && Math.abs(e.clientY - dragStartYRef.current) > 3) {
      movedDuringPointerRef.current = true;
      setScrubbing(true);
    }
    const hit = findNearestTickAtY(e.clientY);
    if (!hit) return;

    setHoveredIndex(hit.index);
    if (hit.tick.kind === "year") {
      setHoveredYear(hit.tick.year);
      showTooltipAtEl(hit.el, hit.tick.year, hit.tick.count);
      scheduleScrubJump(hit.tick.firstMonth, false);
    } else {
      if (groupedByYear) setHoveredYear(hit.tick.year);
      showTooltipAtEl(hit.el, hit.tick.label, hit.tick.count);
      scheduleScrubJump(hit.tick.month, false);
    }
  };

  const finishScrub = (e: React.PointerEvent<HTMLDivElement>, commit: boolean) => {
    if (!draggingRef.current) return;
    draggingRef.current = false;
    const wasDrag = movedDuringPointerRef.current;
    setScrubbing(false);
    try {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
    } catch {
      // 忽略释放异常
    }

    if (commit && wasDrag) {
      const hit = findNearestTickAtY(e.clientY);
      if (hit) {
        if (hit.tick.kind === "year") {
          setPinnedYear(hit.tick.year);
          scheduleScrubJump(hit.tick.firstMonth, true);
        } else {
          if (groupedByYear) setPinnedYear(hit.tick.year);
          scheduleScrubJump(hit.tick.month, true);
        }
      }
    }

    if (wasDrag) {
      // 延迟清空标记，防止拖拽结束后的 click 事件重复触发
      window.setTimeout(() => {
        movedDuringPointerRef.current = false;
      }, 0);
    }
    setHoveredIndex(null);
    setTooltip(null);
    setHoveredYear(null);
  };

  if (months.length <= 1) return null;

  return (
    <nav
      ref={navRef}
      aria-label={t("timeline.aria")}
      onMouseLeave={clearHover}
      className="pointer-events-auto absolute left-3 top-1/2 z-30 hidden max-h-[calc(100%-32px)] -translate-y-1/2 flex-col items-start select-none md:flex"
    >
      {(anchoredMode || hasNewer) && (
        <button
          type="button"
          aria-label={t("timeline.backToLatestTooltip")}
          onMouseEnter={(e) => {
            setHoveredIndex(null);
            showTooltipAtEl(e.currentTarget, t("timeline.backToLatest"));
          }}
          onFocus={(e) => {
            setHoveredIndex(null);
            showTooltipAtEl(e.currentTarget, t("timeline.backToLatest"));
          }}
          onBlur={clearHover}
          onClick={() => void resetToLatestStream()}
          className="mb-1 flex h-5 w-5 shrink-0 items-center justify-start rounded text-[var(--mote-accent)] transition-colors hover:opacity-80"
        >
          <ChevronsUp className="h-3 w-3" />
        </button>
      )}

      <div
        ref={trackRef}
        onScroll={clearHover}
        onPointerDown={handleTrackPointerDown}
        onPointerMove={handleTrackPointerMove}
        onPointerUp={(e) => finishScrub(e, true)}
        onPointerCancel={(e) => finishScrub(e, false)}
        className={`flex min-h-0 flex-col items-start overflow-y-auto py-1 no-scrollbar touch-none ${
          scrubbing ? "cursor-grabbing" : "cursor-ns-resize"
        }`}
      >
        {visibleTicks.map((tick, idx) => {
          const dist = hoveredIndex === null ? null : Math.abs(idx - hoveredIndex);
          const isHovered = dist === 0;

          if (tick.kind === "year") {
            const isCurrentYear = activeYear === tick.year;
            return (
              <button
                key={tick.key}
                ref={(el) => {
                  if (el) tickElsRef.current.set(tick.key, el);
                  else tickElsRef.current.delete(tick.key);
                }}
                type="button"
                aria-label={`${tick.year} (${tick.count})`}
                onMouseEnter={(e) => {
                  if (draggingRef.current) return;
                  setHoveredIndex(idx);
                  setHoveredYear(tick.year);
                  showTooltipAtEl(e.currentTarget, tick.year, tick.count);
                }}
                onFocus={(e) => {
                  setHoveredIndex(idx);
                  setHoveredYear(tick.year);
                  showTooltipAtEl(e.currentTarget, tick.year, tick.count);
                }}
                onBlur={clearHover}
                onClick={() => {
                  if (movedDuringPointerRef.current) return;
                  setPinnedYear(tick.year);
                  void jumpToMonth(tick.firstMonth);
                }}
                className="flex h-4 w-9 shrink-0 items-center justify-start gap-1 focus:outline-none"
              >
                <span
                  className={`text-[9.5px] font-medium leading-none tabular-nums transition-colors ${
                    isHovered
                      ? "text-[var(--mote-text)]"
                      : isCurrentYear
                        ? "text-[var(--mote-accent)]"
                        : "text-[var(--mote-text-muted)]/75"
                  }`}
                >
                  {tick.year.slice(2)}
                </span>
                <span
                  className={`block h-[2.5px] rounded-full transition-all duration-150 ${
                    isHovered
                      ? "w-4 bg-[var(--mote-text)]"
                      : isCurrentYear
                        ? "w-3 bg-[var(--mote-accent)]"
                        : "w-2.5 bg-[var(--mote-text-muted)]/45"
                  }`}
                />
              </button>
            );
          }

          const isCurrent = activeMonth === tick.month;
          const tickWidth =
            dist !== null && dist < WAVE_WIDTHS.length ? WAVE_WIDTHS[dist] : BASE_WIDTH;

          let barColorClass = "bg-[var(--mote-text-muted)]/30";
          if (isHovered) {
            barColorClass = scrubbing ? "bg-[var(--mote-accent)]" : "bg-[var(--mote-text)]";
          } else if (isCurrent) {
            barColorClass = "bg-[var(--mote-accent)]";
          } else if (dist === 1) {
            barColorClass = "bg-[var(--mote-text-muted)]/58";
          } else if (dist === 2) {
            barColorClass = "bg-[var(--mote-text-muted)]/46";
          } else if (dist === 3) {
            barColorClass = "bg-[var(--mote-text-muted)]/36";
          }

          return (
            <button
              key={tick.key}
              ref={(el) => {
                if (el) tickElsRef.current.set(tick.key, el);
                else tickElsRef.current.delete(tick.key);
              }}
              type="button"
              aria-label={t("timeline.monthTooltip", { month: tick.month, count: tick.count })}
              onMouseEnter={(e) => {
                if (draggingRef.current) return;
                setHoveredIndex(idx);
                if (groupedByYear) setHoveredYear(tick.year);
                showTooltipAtEl(e.currentTarget, tick.label, tick.count);
              }}
              onFocus={(e) => {
                setHoveredIndex(idx);
                if (groupedByYear) setHoveredYear(tick.year);
                showTooltipAtEl(e.currentTarget, tick.label, tick.count);
              }}
              onBlur={clearHover}
              onClick={() => {
                if (movedDuringPointerRef.current) return;
                if (groupedByYear) setPinnedYear(tick.year);
                void jumpToMonth(tick.month);
              }}
              className="flex h-3 w-9 shrink-0 items-center justify-start focus:outline-none"
            >
              <span
                style={{ width: `${tickWidth}px` }}
                className={`block rounded-full transition-[width,height,background-color] duration-150 ease-out ${
                  isHovered ? "h-[2.5px]" : "h-[2px]"
                } ${barColorClass}`}
              />
            </button>
          );
        })}
      </div>

      {tooltip && (
        <div
          role="tooltip"
          style={{ top: `${tooltip.top}px` }}
          className={`pointer-events-none absolute left-full ml-1.5 flex -translate-y-1/2 items-center gap-1.5 whitespace-nowrap rounded-md border bg-[var(--mote-surface-elevated)] px-2 py-0.5 text-[11px] font-medium leading-tight tabular-nums text-[var(--mote-text)] shadow-[var(--mote-shadow-subtle)] ${
            scrubbing
              ? "border-[var(--mote-accent)]/60 ring-1 ring-[var(--mote-accent-soft)]"
              : "border-[var(--mote-border)]"
          }`}
        >
          <span>{tooltip.label}</span>
          {typeof tooltip.count === "number" && (
            <span className="text-[10px] font-normal text-[var(--mote-text-muted)]">
              {tooltip.count}
            </span>
          )}
        </div>
      )}
    </nav>
  );
}
