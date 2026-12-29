import { useEffect, useState } from "react";

export interface RectSnapshot {
  left: number;
  top: number;
  width: number;
  height: number;
}

export interface MergeMotionPayload {
  id: string;
  kind: "merge";
  from: RectSnapshot;
  to: RectSnapshot;
}

export interface SplitMotionPayload {
  id: string;
  kind: "split";
  source: RectSnapshot;
}

export type CardMotionEvent = MergeMotionPayload | SplitMotionPayload;

type MotionListener = (ev: CardMotionEvent) => void;

const listeners = new Set<MotionListener>();
let motionSeq = 0;

/** 取消阻塞式纸艺剧场：合并/拆分立即落盘（0ms 阻塞），仅保留 140ms 纯视觉淡变反馈 */
export const MERGE_DELIVER_MS = 0;
export const SPLIT_CUT_MS = 0;
const LIGHT_FADE_MS = 140;

export function prefersReducedMotion(): boolean {
  if (typeof window === "undefined" || !window.matchMedia) return false;
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

export function captureCardRect(noteId: string): RectSnapshot | null {
  if (typeof document === "undefined") return null;
  const el = document.getElementById(`stream-card-${noteId}`);
  if (!el) return null;
  const r = el.getBoundingClientRect();
  if (r.width <= 0 || r.height <= 0) return null;
  return { left: r.left, top: r.top, width: r.width, height: r.height };
}

export function emitMergeMotion(from: RectSnapshot | null, to: RectSnapshot | null): number {
  if (prefersReducedMotion() || !from || !to) return MERGE_DELIVER_MS;
  const ev: MergeMotionPayload = {
    id: `merge-${++motionSeq}-${Date.now()}`,
    kind: "merge",
    from,
    to,
  };
  listeners.forEach((fn) => fn(ev));
  return MERGE_DELIVER_MS;
}

export function emitSplitMotion(source: RectSnapshot | null): number {
  if (prefersReducedMotion() || !source) return SPLIT_CUT_MS;
  const ev: SplitMotionPayload = {
    id: `split-${++motionSeq}-${Date.now()}`,
    kind: "split",
    source,
  };
  listeners.forEach((fn) => fn(ev));
  return SPLIT_CUT_MS;
}

/**
 * 极轻无阻塞 140ms 淡变兼容壳：
 * - 零数据阻塞（MERGE_DELIVER_MS / SPLIT_CUT_MS = 0），零 rAF 循环与 SVG 纸艺剧场；
 * - 平时直接返回 null，触发瞬间仅绘制 140ms 轻柔淡出轮廓，完全不阻挡点击、打字或滚动。
 */
export function CardMotionOverlay() {
  const [events, setEvents] = useState<CardMotionEvent[]>([]);

  useEffect(() => {
    const timers = new Set<ReturnType<typeof setTimeout>>();
    const onMotion: MotionListener = (ev) => {
      setEvents((prev) => [...prev.slice(-2), ev]);
      const timer = setTimeout(() => {
        timers.delete(timer);
        setEvents((prev) => prev.filter((item) => item.id !== ev.id));
      }, LIGHT_FADE_MS);
      timers.add(timer);
    };
    listeners.add(onMotion);
    return () => {
      listeners.delete(onMotion);
      timers.forEach((t) => clearTimeout(t));
      timers.clear();
    };
  }, []);

  if (events.length === 0) return null;

  return (
    <div
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 z-50 overflow-hidden select-none"
    >
      {events.map((ev) => {
        const rect = ev.kind === "merge" ? ev.to : ev.source;
        return (
          <div
            key={ev.id}
            style={{
              left: rect.left,
              top: rect.top,
              width: rect.width,
              height: rect.height,
            }}
            className="anim-qc-cancel fixed rounded-[14px] ring-1 ring-[var(--mote-accent)]/45 bg-[var(--mote-accent-soft)]/25"
          />
        );
      })}
    </div>
  );
}
