import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  ArrowUpRight,
  Loader2,
  Pause,
  Play,
  RotateCcw,
  RotateCw,
  Square,
  Volume2,
  X,
} from "lucide-react";
import { AnimatePresence, m } from "motion/react";
import { useMoteStore } from "@/store/useMoteStore";
import { useVoiceLevelStore } from "@/store/useVoiceLevelStore";
import { audioPlayer, useAudioPlaybackSelector } from "@/lib/audioPlayer";
import { useI18n } from "@/i18n";
import { formatDuration } from "./CardVoiceBar";

interface PillAudioSlice {
  noteId: string | null;
  recordingId: string | null;
  playing: boolean;
  playbackRate: number;
}

function pillAudioSliceEqual(a: PillAudioSlice, b: PillAudioSlice): boolean {
  return (
    a.noteId === b.noteId &&
    a.recordingId === b.recordingId &&
    a.playing === b.playing &&
    a.playbackRate === b.playbackRate
  );
}

interface PillClockSlice {
  currentTime: number;
  duration: number;
}

function pillClockSliceEqual(a: PillClockSlice, b: PillClockSlice): boolean {
  return (
    Math.floor(a.currentTime) === Math.floor(b.currentTime) &&
    Math.floor(a.duration) === Math.floor(b.duration)
  );
}

/** 独立订阅 10Hz 录音计时，避免浮条整体高频重绘 */
const PillRecordingClock = React.memo(function PillRecordingClock({
  recordingId,
  baseElapsedSecs,
}: {
  recordingId: string;
  baseElapsedSecs: number;
}) {
  const levelElapsed = useVoiceLevelStore((s) =>
    s.recordingId === recordingId ? s.elapsed_secs : 0,
  );
  return (
    <span className="shrink-0 font-mono text-[11.5px] tabular-nums text-[var(--mote-text-secondary)]">
      {formatDuration(Math.max(baseElapsedSecs, levelElapsed))}
    </span>
  );
});

/** 独立按整秒粒度订阅播放进度，将 4Hz 降为 1Hz 且不牵连外层浮条 */
const PillPlaybackClock = React.memo(function PillPlaybackClock() {
  const clock = useAudioPlaybackSelector<PillClockSlice>(
    (snap) => ({
      currentTime: snap.currentTime,
      duration: snap.duration,
    }),
    pillClockSliceEqual,
  );
  return (
    <span className="shrink-0 font-mono text-[11px] tabular-nums text-[var(--mote-text-secondary)]">
      {formatDuration(clock.currentTime)}
      {clock.duration > 0 ? ` / ${formatDuration(clock.duration)}` : ""}
    </span>
  );
});

/**
 * 检测目标卡片当前是否已滚出瀑布流可视区（或处于设置 / 探索视图中）。
 * 仅在存在活跃录音或播放时挂载，空闲态 0 监听 0 性能消耗。
 */
function useIsTargetCardOffscreen(targetNoteId: string): boolean {
  const settingsOpen = useMoteStore((s) => s.settingsOpen);
  const viewKind = useMoteStore((s) => s.view.kind);
  const focusModalNoteId = useMoteStore((s) => s.focusModalNoteId);
  const streamOrderIds = useMoteStore((s) => s.streamOrderIds);

  const [offscreenInStream, setOffscreenInStream] = useState(false);
  const rafRef = useRef<number | null>(null);

  const computeOffscreen = useCallback(() => {
    const scroller = document.getElementById("mote-stream-scroll");
    if (!scroller) {
      setOffscreenInStream(true);
      return;
    }
    const cardEl = scroller.querySelector<HTMLElement>(
      `[data-stream-card-id="${CSS.escape(targetNoteId)}"]`,
    );
    if (!cardEl) {
      setOffscreenInStream(true);
      return;
    }
    const sRect = scroller.getBoundingClientRect();
    const cRect = cardEl.getBoundingClientRect();
    const isVisible =
      cRect.bottom > sRect.top + 44 && cRect.top < sRect.bottom - 32;
    setOffscreenInStream(!isVisible);
  }, [targetNoteId]);

  useEffect(() => {
    if (settingsOpen || viewKind === "explorer") {
      setOffscreenInStream(true);
      return;
    }
    if (focusModalNoteId === targetNoteId) {
      setOffscreenInStream(false);
      return;
    }

    const scheduleCheck = () => {
      if (rafRef.current !== null) return;
      rafRef.current = window.requestAnimationFrame(() => {
        rafRef.current = null;
        computeOffscreen();
      });
    };

    computeOffscreen();

    const scroller = document.getElementById("mote-stream-scroll");
    scroller?.addEventListener("scroll", scheduleCheck, { passive: true });
    window.addEventListener("resize", scheduleCheck, { passive: true });

    return () => {
      if (rafRef.current !== null) {
        window.cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
      scroller?.removeEventListener("scroll", scheduleCheck);
      window.removeEventListener("resize", scheduleCheck);
    };
  }, [
    settingsOpen,
    viewKind,
    focusModalNoteId,
    targetNoteId,
    streamOrderIds,
    computeOffscreen,
  ]);

  if (settingsOpen || viewKind === "explorer") return true;
  if (focusModalNoteId === targetNoteId) return false;
  return offscreenInStream;
}

const ActiveFloatingAudioPill = React.memo(function ActiveFloatingAudioPill({
  mode,
  targetNoteId,
  playbackRate,
  isAudioPlaying,
  onDismissPlayback,
}: {
  mode: "recording" | "playing";
  targetNoteId: string;
  playbackRate: number;
  isAudioPlaying: boolean;
  onDismissPlayback: () => void;
}) {
  const { t } = useI18n();
  const activeRecording = useMoteStore((s) => s.activeRecording);
  const hasCenterBottomBanner = useMoteStore(
    (s) =>
      Boolean(
        s.noticeToast ||
          s.undoToast ||
          s.mergeSourceId ||
          s.lastAppliedAuditUndo ||
          (s.view.kind === "trash" && s.trashSelectMode),
      ),
  );
  const noteTitle = useMoteStore((s) => {
    const card = s.cardsById[targetNoteId];
    if (card?.note.title) return card.note.title;
    if (s.focusModalNote?.meta.id === targetNoteId && s.focusModalNote.meta.title) {
      return s.focusModalNote.meta.title;
    }
    const recent = s.recentNotes.find((n) => n.id === targetNoteId);
    return recent?.title || "";
  });

  const shouldShow = useIsTargetCardOffscreen(targetNoteId);

  const handleJumpBack = useCallback(() => {
    const store = useMoteStore.getState();
    if (store.settingsOpen) {
      store.closeSettings();
    }
    void store.selectNote(targetNoteId, false);
  }, [targetNoteId]);

  const isRecPaused = activeRecording?.status === "paused";
  const isRecStopping = activeRecording?.status === "stopping";
  const displayTitle = noteTitle.trim() || t("common.untitled");

  return (
    <AnimatePresence>
      {shouldShow && (
        <m.div
          key={`floating-audio-pill-${mode}`}
          role="region"
          aria-label={t("voice.pillAria")}
          initial={{ opacity: 0, y: 12, scale: 0.96 }}
          animate={{ opacity: 1, y: 0, scale: 1 }}
          exit={{ opacity: 0, y: 10, scale: 0.96 }}
          transition={{ duration: 0.16, ease: [0.22, 1, 0.36, 1] }}
          className={`pointer-events-auto absolute right-6 z-40 flex max-w-[min(92vw,420px)] items-center gap-1.5 rounded-full border bg-[var(--mote-surface-elevated)]/95 py-1.5 pl-3 pr-2 text-[12px] text-[var(--mote-text)] shadow-[var(--mote-shadow-float)] backdrop-blur-md transition-[bottom] duration-150 ${
            hasCenterBottomBanner ? "bottom-16" : "bottom-6"
          } ${
            mode === "recording"
              ? "border-[var(--mote-danger)]/35"
              : "border-[var(--mote-border-strong)]"
          }`}
        >
          {mode === "recording" && activeRecording ? (
            <>
              <button
                type="button"
                onClick={handleJumpBack}
                title={t("voice.pillJumpBack")}
                className="flex min-w-0 items-center gap-2 rounded-full pr-1 text-left transition-opacity hover:opacity-80"
              >
                <span
                  className={`h-2 w-2 shrink-0 rounded-full ${
                    isRecPaused
                      ? "bg-amber-500"
                      : "anim-breathe bg-[var(--mote-danger)]"
                  }`}
                />
                <PillRecordingClock
                  recordingId={activeRecording.recording_id}
                  baseElapsedSecs={activeRecording.elapsed_secs}
                />
                <span className="max-w-[132px] truncate text-[12px] font-medium text-[var(--mote-text)]">
                  {displayTitle}
                </span>
              </button>

              <div className="mx-0.5 h-3.5 w-px shrink-0 bg-[var(--mote-border)]" />

              <button
                type="button"
                disabled={isRecStopping}
                onClick={() =>
                  void (isRecPaused
                    ? useMoteStore.getState().resumeRecording()
                    : useMoteStore.getState().pauseRecording())
                }
                title={
                  isRecPaused
                    ? t("voice.resumeTooltip")
                    : t("voice.pauseTooltip")
                }
                aria-label={
                  isRecPaused
                    ? t("voice.resumeTooltip")
                    : t("voice.pauseTooltip")
                }
                className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-[var(--mote-text-secondary)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)] disabled:opacity-45"
              >
                {isRecPaused ? (
                  <Play className="ml-0.5 h-3 w-3 fill-current" />
                ) : (
                  <Pause className="h-3 w-3 fill-current" />
                )}
              </button>

              <button
                type="button"
                disabled={isRecStopping}
                onClick={() => void useMoteStore.getState().stopRecording()}
                title={t("voice.stop")}
                aria-label={t("voice.stop")}
                className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-[var(--mote-danger)] text-white transition-opacity hover:opacity-90 disabled:opacity-50"
              >
                {isRecStopping ? (
                  <Loader2 className="h-3 w-3 animate-spin" />
                ) : (
                  <Square className="h-2.5 w-2.5 fill-current" />
                )}
              </button>

              <button
                type="button"
                onClick={handleJumpBack}
                title={t("voice.pillJumpBack")}
                aria-label={t("voice.pillJumpBack")}
                className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-[var(--mote-text-muted)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
              >
                <ArrowUpRight className="h-3.5 w-3.5" />
              </button>
            </>
          ) : (
            <>
              <button
                type="button"
                onClick={handleJumpBack}
                title={t("voice.pillJumpBack")}
                className="flex min-w-0 items-center gap-1.5 rounded-full pr-0.5 text-left transition-opacity hover:opacity-80"
              >
                <Volume2 className="h-3.5 w-3.5 shrink-0 text-[var(--mote-accent)]" />
                <span className="max-w-[104px] truncate text-[12px] font-medium text-[var(--mote-text)]">
                  {displayTitle}
                </span>
                <PillPlaybackClock />
              </button>

              <div className="mx-0.5 h-3.5 w-px shrink-0 bg-[var(--mote-border)]" />

              <button
                type="button"
                onClick={() => audioPlayer.skipBy(-15)}
                title={t("voice.skipBack15")}
                aria-label={t("voice.skipBack15")}
                className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-[var(--mote-text-secondary)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
              >
                <RotateCcw className="h-3 w-3" />
              </button>

              <button
                type="button"
                onClick={() => void audioPlayer.toggleCurrentPlay()}
                title={
                  isAudioPlaying
                    ? t("voice.pausePlayback")
                    : t("voice.playRecording")
                }
                aria-label={
                  isAudioPlaying
                    ? t("voice.pausePlayback")
                    : t("voice.playRecording")
                }
                className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-[var(--mote-accent)] text-white transition-opacity hover:opacity-90"
              >
                {isAudioPlaying ? (
                  <Pause className="h-3 w-3 fill-current" />
                ) : (
                  <Play className="ml-0.5 h-3 w-3 fill-current" />
                )}
              </button>

              <button
                type="button"
                onClick={() => audioPlayer.skipBy(15)}
                title={t("voice.skipForward15")}
                aria-label={t("voice.skipForward15")}
                className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-[var(--mote-text-secondary)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
              >
                <RotateCw className="h-3 w-3" />
              </button>

              <button
                type="button"
                onClick={() => audioPlayer.cyclePlaybackRate()}
                title={t("voice.playbackSpeedTooltip")}
                className="shrink-0 rounded-full px-1.5 py-0.5 font-mono text-[10.5px] tabular-nums text-[var(--mote-text-secondary)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
              >
                {playbackRate}x
              </button>

              <button
                type="button"
                onClick={handleJumpBack}
                title={t("voice.pillJumpBack")}
                aria-label={t("voice.pillJumpBack")}
                className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-[var(--mote-text-muted)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
              >
                <ArrowUpRight className="h-3.5 w-3.5" />
              </button>

              <button
                type="button"
                onClick={onDismissPlayback}
                title={t("voice.pillClosePlayback")}
                aria-label={t("voice.pillClosePlayback")}
                className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full text-[var(--mote-text-muted)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
              >
                <X className="h-3 w-3" />
              </button>
            </>
          )}
        </m.div>
      )}
    </AnimatePresence>
  );
});

/**
 * 条件式离屏音频浮条：
 * - 仅当正在录音或存在活跃音频轨道（含暂停可就地续播，点击 X 关闭后隐藏），且目标卡片离屏或切去设置/探索视图时浮现；
 * - 闲置态 0 DOM、0 滚动监听，绝不常驻占位。
 */
export const FloatingAudioPill = React.memo(function FloatingAudioPill() {
  const activeRecordingNoteId = useMoteStore(
    (s) => s.activeRecording?.note_id ?? null,
  );
  const audioSlice = useAudioPlaybackSelector<PillAudioSlice>(
    (snap) => ({
      noteId: snap.noteId,
      recordingId: snap.recordingId,
      playing: snap.playing,
      playbackRate: snap.playbackRate,
    }),
    pillAudioSliceEqual,
  );

  const trackKey =
    audioSlice.noteId && audioSlice.recordingId
      ? `${audioSlice.noteId}:${audioSlice.recordingId}`
      : null;
  const [dismissedTrackKey, setDismissedTrackKey] = useState<string | null>(null);
  const [everPlayedTrackKey, setEverPlayedTrackKey] = useState<string | null>(null);

  useEffect(() => {
    if (audioSlice.playing && trackKey) {
      setEverPlayedTrackKey(trackKey);
      setDismissedTrackKey(null);
    }
  }, [audioSlice.playing, trackKey]);

  const handleDismissPlayback = useCallback(() => {
    audioPlayer.pause();
    if (trackKey) {
      setDismissedTrackKey(trackKey);
    }
  }, [trackKey]);

  if (activeRecordingNoteId) {
    return (
      <ActiveFloatingAudioPill
        mode="recording"
        targetNoteId={activeRecordingNoteId}
        playbackRate={audioSlice.playbackRate}
        isAudioPlaying={false}
        onDismissPlayback={handleDismissPlayback}
      />
    );
  }

  const showPlaybackPill = Boolean(
    trackKey &&
      dismissedTrackKey !== trackKey &&
      (audioSlice.playing || everPlayedTrackKey === trackKey),
  );

  if (showPlaybackPill && audioSlice.noteId) {
    return (
      <ActiveFloatingAudioPill
        mode="playing"
        targetNoteId={audioSlice.noteId}
        playbackRate={audioSlice.playbackRate}
        isAudioPlaying={audioSlice.playing}
        onDismissPlayback={handleDismissPlayback}
      />
    );
  }

  return null;
});
