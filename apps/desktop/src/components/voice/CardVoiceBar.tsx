import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useVirtualizer } from "@tanstack/react-virtual";
import {
  Play,
  Pause,
  Square,
  FileText,
  FileSpreadsheet,
  Sparkles,
  Copy,
  Check,
  Trash2,
  ChevronDown,
  ChevronUp,
  Download,
  Headphones,
  Loader2,
  Settings,
  Mic,
  Volume2,
  RefreshCw,
  Cloud,
  Cpu,
  MoreHorizontal,
} from "lucide-react";
import { useMoteStore } from "@/store/useMoteStore";
import { useVoiceLevelStore } from "@/store/useVoiceLevelStore";
import { translate, useI18n } from "@/i18n";
import { moteApi, resolveAudioUrl } from "@/lib/moteApi";
import { hasRemoteAsrConfig } from "@/lib/asrProviders";
import { audioPlayer, useAudioPlaybackSelector } from "@/lib/audioPlayer";
import { parseNoteSections } from "@/lib/noteSections";
import type {
  AsrPreset,
  AudioTrack,
  RecordingMeta,
  TranscriptResponse,
  TranscriptSegment,
  WritingStyle,
} from "@/types/mote";

interface CardVoiceBarProps {
  noteId: string;
  hasAudio?: boolean;
  expectedCount?: number;
  recordings?: RecordingMeta[];
  variant?: "card" | "focus";
  readOnly?: boolean;
  /** 当外层视图（如全屏右栏）已直接承担流式生成预览时，隐藏语音条内嵌重复预览 */
  hideStreamingPreview?: boolean;
}

const INCLUDE_USER_NOTES_STORAGE_KEY = "mote_include_user_notes_in_gen";

function readIncludeUserNotesPref(): boolean {
  try {
    const raw = window.localStorage.getItem(INCLUDE_USER_NOTES_STORAGE_KEY);
    if (raw === "0" || raw === "false") return false;
  } catch {
    // 忽略受限存储环境
  }
  return true;
}

function writeIncludeUserNotesPref(enabled: boolean): void {
  try {
    window.localStorage.setItem(INCLUDE_USER_NOTES_STORAGE_KEY, enabled ? "1" : "0");
  } catch {
    // 忽略受限存储环境
  }
}

export function formatDuration(totalSecs: number): string {
  const safe = Math.max(0, Math.floor(Number.isFinite(totalSecs) ? totalSecs : 0));
  const hrs = Math.floor(safe / 3600);
  const mins = Math.floor((safe % 3600) / 60);
  const secs = safe % 60;
  if (hrs > 0) {
    return `${String(hrs).padStart(2, "0")}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  }
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

export function formatMsTimestamp(ms: number): string {
  return formatDuration(Math.floor(Math.max(0, ms) / 1000));
}

function trackMeta(track: AudioTrack): { label: string; badgeClass: string; bubbleClass: string } {
  if (track === "me") {
    return {
      label: translate("voice.trackMe"),
      badgeClass:
        "bg-[var(--mote-accent-soft)] text-[var(--mote-accent)] border border-[var(--mote-accent)]/20",
      bubbleClass: "bg-[var(--mote-accent-soft)]/35",
    };
  }
  if (track === "other") {
    return {
      label: translate("voice.trackOther"),
      badgeClass:
        "bg-amber-500/12 text-amber-700 dark:text-amber-300 border border-amber-500/20",
      bubbleClass: "bg-amber-500/[0.05]",
    };
  }
  return {
    label: translate("voice.trackMixed"),
    badgeClass:
      "bg-[var(--mote-hover)] text-[var(--mote-text-secondary)] border border-[var(--mote-border)]",
    bubbleClass: "bg-[var(--mote-hover)]/60",
  };
}

function asrPresetDisplayName(preset: AsrPreset): string {
  switch (preset) {
    case "sense-voice-small-int8":
      return translate("voice.presetLight");
    case "fun-asr-nano-2512-int8":
      return translate("voice.presetHigh");
    case "remote-api":
      return translate("voice.presetRemote");
    case "disabled":
      return translate("voice.presetDisabled");
  }
}

const stopBubble = (e: React.SyntheticEvent) => {
  e.stopPropagation();
};

/**
 * 卡片内嵌极简语音条：
 * - 严格拆分「录制态」「流式纪要态」「播放回听态」三颗独立子组件，非活跃卡 0 订阅高频状态；
 * - 音频 URL 直接由 audio_rel_path + vaultPath 本地拼装，逐字稿改为展开抽屉或显式操作时按需懒加载。
 */
export const CardVoiceBar = React.memo(function CardVoiceBar({
  noteId,
  hasAudio = false,
  expectedCount = 0,
  recordings: propRecordings,
  variant = "card",
  readOnly = false,
  hideStreamingPreview = false,
}: CardVoiceBarProps) {
  const isRecordingThis = useMoteStore((s) => s.activeRecording?.note_id === noteId);
  const isGeneratingThis = useMoteStore((s) => s.generatingSummary?.noteId === noteId);
  const cachedRecordings = useMoteStore((s) => s.noteRecordingsByNoteId[noteId]);

  const recordings = useMemo(() => {
    if (propRecordings && propRecordings.length > 0) return propRecordings;
    return cachedRecordings ?? [];
  }, [propRecordings, cachedRecordings]);

  // 仅当标记有录音但本地缺少 recordings 元数据时才补拉一次列表
  useEffect(() => {
    if (isRecordingThis || !hasAudio) return;
    if (recordings.length === 0) {
      void useMoteStore.getState().loadNoteRecordings(noteId, true);
    } else if (expectedCount > 0 && recordings.length < expectedCount) {
      void useMoteStore.getState().loadNoteRecordings(noteId, true);
    }
  }, [hasAudio, isRecordingThis, noteId, recordings.length, expectedCount]);

  if (isRecordingThis) {
    return <ActiveRecordingBar variant={variant} />;
  }

  if (!hasAudio && recordings.length === 0 && !isGeneratingThis) {
    return null;
  }

  return (
    <PlaybackVoiceBar
      noteId={noteId}
      recordings={recordings}
      variant={variant}
      readOnly={readOnly}
      isGeneratingThis={isGeneratingThis}
      hideStreamingPreview={hideStreamingPreview}
    />
  );
});

// ============================================================================
// 一、录制中独立子组件（隔离 5Hz 电平与计时器，绝不牵连实时逐字稿列表重绘）
// ============================================================================

const RecordingElapsedClock = React.memo(function RecordingElapsedClock({
  recordingId,
  baseElapsedSecs,
}: {
  recordingId: string;
  baseElapsedSecs: number;
}) {
  const levelElapsedSecs = useVoiceLevelStore((s) =>
    s.recordingId === recordingId ? s.elapsed_secs : 0,
  );
  const elapsedSecs = Math.max(baseElapsedSecs, levelElapsedSecs);
  return (
    <span className="font-mono text-[12px] tabular-nums text-[var(--mote-text-secondary)]">
      {formatDuration(elapsedSecs)}
    </span>
  );
});

const RecordingLevelMeters = React.memo(function RecordingLevelMeters({
  recordingId,
  captureMic,
  captureSystem,
  isPaused,
}: {
  recordingId: string;
  captureMic: boolean;
  captureSystem: boolean;
  isPaused: boolean;
}) {
  const { t } = useI18n();
  const micLevel = useVoiceLevelStore((s) =>
    s.recordingId === recordingId ? s.mic_level : 0,
  );
  const systemLevel = useVoiceLevelStore((s) =>
    s.recordingId === recordingId ? s.system_level : 0,
  );
  const micScale = Math.min(1, Math.max(0.06, micLevel * 2.2));
  const sysScale = Math.min(1, Math.max(0.06, systemLevel * 2.2));

  return (
    <div className="flex items-center gap-2.5 text-[11px] text-[var(--mote-text-muted)]">
      {captureMic && (
        <div className="flex items-center gap-1" title={t("voice.micTrackTooltip")}>
          <Mic className="h-3 w-3 text-[var(--mote-accent)]" />
          <span>{t("voice.trackMe")}</span>
          <div className="h-1.5 w-10 overflow-hidden rounded-full bg-[var(--mote-border)]">
            <div
              className="h-full origin-left rounded-full bg-[var(--mote-accent)] transition-transform duration-100"
              style={{ transform: `scaleX(${isPaused ? 0.05 : micScale})` }}
            />
          </div>
        </div>
      )}

      {captureSystem && (
        <div className="flex items-center gap-1" title={t("voice.sysTrackTooltip")}>
          <Volume2 className="h-3 w-3 text-amber-600 dark:text-amber-400" />
          <span>{t("voice.meeting")}</span>
          <div className="h-1.5 w-10 overflow-hidden rounded-full bg-[var(--mote-border)]">
            <div
              className="h-full origin-left rounded-full bg-amber-500/85 transition-transform duration-100"
              style={{ transform: `scaleX(${isPaused ? 0.05 : sysScale})` }}
            />
          </div>
        </div>
      )}

      {captureMic && captureSystem && (
        <span
          title={t("voice.headphonesTooltip")}
          className="hidden items-center gap-1 rounded-full bg-[var(--mote-hover)] px-1.5 py-0.5 text-[10.5px] text-[var(--mote-text-muted)] sm:inline-flex"
        >
          <Headphones className="h-2.5 w-2.5" />
          <span>{t("voice.headphonesHint")}</span>
        </span>
      )}
    </div>
  );
});

const ActiveRecordingBar = React.memo(function ActiveRecordingBar({
  variant,
}: {
  variant: "card" | "focus";
}) {
  const { t } = useI18n();
  const config = useMoteStore((s) => s.config);
  const activeRecording = useMoteStore((s) => s.activeRecording);
  const liveSegments = useMoteStore((s) => s.liveSegments);
  const asrPresetsSnapshot = useMoteStore((s) => s.asrPresetsSnapshot);
  const asrDownloading = useMoteStore((s) => s.asrDownloading);
  const asrDownloadProgress = useMoteStore((s) => s.asrDownloadProgress);

  const [liveDrawerOpen, setLiveDrawerOpen] = useState(true);
  const [liveScrollEl, setLiveScrollEl] = useState<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!liveDrawerOpen || !liveScrollEl) return;
    const nearBottom =
      liveScrollEl.scrollHeight - liveScrollEl.scrollTop - liveScrollEl.clientHeight < 64;
    if (nearBottom) {
      liveScrollEl.scrollTop = liveScrollEl.scrollHeight;
    }
  }, [liveDrawerOpen, liveScrollEl, liveSegments.length]);

  if (!activeRecording) return null;

  const activeAsrPreset: AsrPreset =
    config?.asr_preset ?? asrPresetsSnapshot?.active_preset ?? "sense-voice-small-int8";
  const remoteAsrConfigured = Boolean(
    asrPresetsSnapshot?.remote_configured || hasRemoteAsrConfig(config),
  );
  const isPaused = activeRecording.status === "paused";
  const isStopping = activeRecording.status === "stopping";
  const dlPct = Math.max(2, Math.min(100, asrDownloadProgress?.percent ?? 0));
  const isRemoteActive = activeAsrPreset === "remote-api";
  const isHighActive = activeAsrPreset === "fun-asr-nano-2512-int8";
  const isDisabledActive = activeAsrPreset === "disabled";
  const effectiveModelReady =
    activeRecording.model_ready || (isRemoteActive && remoteAsrConfigured);

  return (
    <div
      onClick={stopBubble}
      onMouseDown={stopBubble}
      className={`rounded-xl border border-[var(--mote-danger)]/28 bg-[var(--mote-surface)] transition-colors ${
        variant === "focus" ? "mb-5" : "mb-3"
      }`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2">
        <div className="flex min-w-0 flex-wrap items-center gap-2.5">
          <div className="flex items-center gap-1.5">
            <span
              className={`h-2 w-2 shrink-0 rounded-full ${
                isPaused ? "bg-amber-500" : "anim-breathe bg-[var(--mote-danger)]"
              }`}
            />
            <span className="text-[12px] font-medium text-[var(--mote-text)]">
              {isStopping
                ? t("voice.statusSaving")
                : isPaused
                  ? t("voice.statusPaused")
                  : t("voice.statusRecording")}
            </span>
            <RecordingElapsedClock
              recordingId={activeRecording.recording_id}
              baseElapsedSecs={activeRecording.elapsed_secs}
            />
            {isRemoteActive && remoteAsrConfigured && (
              <span className="inline-flex items-center gap-1 rounded-full bg-[var(--mote-accent-soft)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--mote-accent)]">
                <Cloud className="h-2.5 w-2.5" />
                <span>{t("voice.badgeCloudLive")}</span>
              </span>
            )}
            {isHighActive && effectiveModelReady && (
              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/12 px-1.5 py-0.5 text-[10px] font-medium text-emerald-700 dark:text-emerald-300">
                <Cpu className="h-2.5 w-2.5" />
                <span>{t("voice.badgeHighOffline")}</span>
              </span>
            )}
          </div>

          <RecordingLevelMeters
            recordingId={activeRecording.recording_id}
            captureMic={activeRecording.capture_mic}
            captureSystem={activeRecording.capture_system}
            isPaused={isPaused}
          />
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setLiveDrawerOpen((o) => !o)}
            className="flex items-center gap-1 rounded-lg px-2 py-1 text-[11.5px] text-[var(--mote-text-secondary)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
          >
            <FileText className="h-3 w-3" />
            <span>{t("voice.liveTranscript")}</span>
            {liveSegments.length > 0 && (
              <span className="rounded-full bg-[var(--mote-accent-soft)] px-1.5 text-[10px] tabular-nums text-[var(--mote-accent)]">
                {liveSegments.length}
              </span>
            )}
            {liveDrawerOpen ? (
              <ChevronUp className="h-3 w-3 opacity-60" />
            ) : (
              <ChevronDown className="h-3 w-3 opacity-60" />
            )}
          </button>

          <button
            type="button"
            disabled={isStopping}
            onClick={() =>
              void (isPaused
                ? useMoteStore.getState().resumeRecording()
                : useMoteStore.getState().pauseRecording())
            }
            title={isPaused ? t("voice.resumeTooltip") : t("voice.pauseTooltip")}
            className="flex h-6 w-6 items-center justify-center rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-card-fresh)] text-[var(--mote-text-secondary)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)] disabled:opacity-40"
          >
            {isPaused ? (
              <Play className="h-3 w-3 fill-current" />
            ) : (
              <Pause className="h-3 w-3 fill-current" />
            )}
          </button>

          <button
            type="button"
            disabled={isStopping}
            onClick={() => void useMoteStore.getState().stopRecording()}
            className="flex items-center gap-1 rounded-lg bg-[var(--mote-danger)] px-2.5 py-1 text-[11.5px] font-medium text-white transition-opacity hover:opacity-90 disabled:opacity-50"
          >
            {isStopping ? (
              <Loader2 className="h-3 w-3 animate-spin" />
            ) : (
              <Square className="h-2.5 w-2.5 fill-current" />
            )}
            <span>{isStopping ? t("voice.stopping") : t("voice.stop")}</span>
          </button>
        </div>
      </div>

      {!effectiveModelReady && !isDisabledActive && (
        <div className="border-t border-[var(--mote-border)] bg-[var(--mote-list)]/65 px-3 py-2">
          {isRemoteActive ? (
            <div className="flex flex-wrap items-center justify-between gap-2 text-[11.5px]">
              <span className="text-[var(--mote-text-secondary)]">
                {t("voice.cloudNotConfiguredBanner")}
              </span>
              <button
                type="button"
                onClick={() => useMoteStore.getState().openSettings("voice")}
                className="flex shrink-0 items-center gap-1 rounded-md bg-[var(--mote-accent)] px-2.5 py-1 text-[11px] font-medium text-white transition-opacity hover:opacity-90"
              >
                <Settings className="h-3 w-3" />
                <span>{t("voice.goConfigCloud")}</span>
              </button>
            </div>
          ) : isHighActive ? (
            <div className="flex flex-wrap items-center justify-between gap-2 text-[11.5px]">
              <span className="text-[var(--mote-text-secondary)]">
                {t("voice.highNotDownloadedBanner")}
              </span>
              <button
                type="button"
                onClick={() => useMoteStore.getState().openSettings("voice")}
                className="flex shrink-0 items-center gap-1 rounded-md bg-[var(--mote-accent)] px-2.5 py-1 text-[11px] font-medium text-white transition-opacity hover:opacity-90"
              >
                <Settings className="h-3 w-3" />
                <span>{t("voice.goDownloadSettings")}</span>
              </button>
            </div>
          ) : (
            <>
              <div className="flex flex-wrap items-center justify-between gap-2 text-[11.5px]">
                <span className="text-[var(--mote-text-secondary)]">
                  {t("voice.lightNotDownloadedBanner")}
                </span>
                <button
                  type="button"
                  disabled={asrDownloading}
                  onClick={() => void useMoteStore.getState().downloadAsrModel()}
                  className="flex shrink-0 items-center gap-1 rounded-md bg-[var(--mote-accent)] px-2.5 py-1 text-[11px] font-medium text-white transition-opacity hover:opacity-90 disabled:opacity-55"
                >
                  <Download className="h-3 w-3" />
                  <span>
                    {asrDownloading
                      ? t("voice.downloadingPct", { pct: dlPct.toFixed(0) })
                      : t("voice.downloadOfflineModel")}
                  </span>
                </button>
              </div>
              {asrDownloading && asrDownloadProgress && (
                <div className="mt-1.5 space-y-1">
                  <div className="h-1 w-full overflow-hidden rounded-full bg-[var(--mote-border)]">
                    <div
                      className="h-full origin-left rounded-full bg-[var(--mote-accent)] transition-transform duration-150"
                      style={{ transform: `scaleX(${dlPct / 100})` }}
                    />
                  </div>
                  <div className="flex items-center justify-between font-mono text-[10px] text-[var(--mote-text-muted)]">
                    <span className="truncate">
                      {asrDownloadProgress.message || asrDownloadProgress.file_name}
                    </span>
                    <span className="tabular-nums">{dlPct.toFixed(0)}%</span>
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      )}

      {liveDrawerOpen && (
        <div
          ref={setLiveScrollEl}
          className="mote-scroll max-h-44 overflow-y-auto border-t border-[var(--mote-border)] px-3 py-2.5"
        >
          {liveSegments.length === 0 ? (
            <div className="py-2 text-[11.5px] text-[var(--mote-text-muted)]">
              {isDisabledActive
                ? t("voice.liveHintDisabled")
                : effectiveModelReady
                  ? isRemoteActive
                    ? t("voice.liveHintCloud", {
                        model: config?.asr_api_model || t("voice.openaiCompatible"),
                      })
                    : isHighActive
                      ? t("voice.liveHintHigh")
                      : t("voice.liveHintLight")
                  : t("voice.liveHintPending")}
            </div>
          ) : (
            <TranscriptSegmentList
              segments={liveSegments}
              scrollElement={liveScrollEl}
              keyPrefix="rec"
            />
          )}
        </div>
      )}
    </div>
  );
});

// ============================================================================
// 二、流式纪要打字机预览独立子组件（隔离 30~60Hz delta 订阅，绝不波及无关卡）
// ============================================================================

const SummaryGeneratingPanel = React.memo(function SummaryGeneratingPanel() {
  const { t } = useI18n();
  const generatingSummary = useMoteStore((s) => s.generatingSummary);
  const templates = useMoteStore((s) => s.templates);
  const summaryPreviewRef = useRef<HTMLDivElement | null>(null);
  const autoFollowRef = useRef(true);

  // 新一次生成开始时默认恢复自动跟随底部
  useEffect(() => {
    autoFollowRef.current = true;
  }, [generatingSummary?.noteId, generatingSummary?.recordingId]);

  const handlePreviewScroll = useCallback((e: React.UIEvent<HTMLDivElement>) => {
    const el = e.currentTarget;
    autoFollowRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 48;
  }, []);

  useEffect(() => {
    if (!autoFollowRef.current) return;
    const el = summaryPreviewRef.current;
    if (el) {
      el.scrollTop = el.scrollHeight;
    }
  }, [generatingSummary?.preview]);

  if (!generatingSummary) return null;

  const generatingTemplateName =
    templates.find((tpl) => tpl.id === generatingSummary.templateId)?.name ??
    t("voice.meetingSummaryFallback");

  return (
    <div className="border-t border-[var(--mote-accent)]/25 bg-[var(--mote-accent-soft)]/25 px-3 py-2.5">
      <div className="mb-1.5 flex items-center justify-between gap-2 text-[11.5px] font-medium text-[var(--mote-accent)]">
        <div className="flex min-w-0 items-center gap-1.5">
          <span className="anim-breathe h-1.5 w-1.5 shrink-0 rounded-full bg-[var(--mote-accent)]" />
          <span className="truncate">
            {t("voice.generatingSummaryHeader", { name: generatingTemplateName })}
          </span>
        </div>
        <button
          type="button"
          onClick={() =>
            useMoteStore
              .getState()
              .cancelGenerateSummary(generatingSummary.noteId)
          }
          title={t("voice.stopGeneratingTooltip")}
          className="flex shrink-0 items-center gap-1 rounded-md border border-[var(--mote-border-strong)] bg-[var(--mote-card-fresh)] px-2 py-0.5 text-[11px] font-normal text-[var(--mote-text-secondary)] transition-colors hover:border-[var(--mote-danger)]/40 hover:bg-[var(--mote-danger-soft)] hover:text-[var(--mote-danger)]"
        >
          <Square className="h-2.5 w-2.5 fill-current" />
          <span>{t("voice.stopGenerating")}</span>
        </button>
      </div>
      <div
        ref={summaryPreviewRef}
        onScroll={handlePreviewScroll}
        className="mote-scroll max-h-44 overflow-y-auto whitespace-pre-wrap rounded-lg bg-[var(--mote-card-fresh)]/85 px-3 py-2 text-[12.5px] leading-relaxed text-[var(--mote-text)]"
      >
        {generatingSummary.preview || t("voice.generatingSummaryPlaceholder")}
      </div>
    </div>
  );
});

// ============================================================================
// 三、已录制状态独立子组件（selector 精准订阅 + 逐字稿按需懒加载）
// ============================================================================

interface CardPlaybackSlice {
  selectedRecId: string | null;
  playingRecIdForThisNote: string | null;
  isActiveNote: boolean;
  playing: boolean;
  playbackRate: number;
}

function playbackSliceEqual(a: CardPlaybackSlice, b: CardPlaybackSlice): boolean {
  return (
    a.selectedRecId === b.selectedRecId &&
    a.playingRecIdForThisNote === b.playingRecIdForThisNote &&
    a.isActiveNote === b.isActiveNote &&
    a.playing === b.playing &&
    a.playbackRate === b.playbackRate
  );
}

interface ProgressSlice {
  isActiveTrack: boolean;
  currentTime: number;
  duration: number;
}

function progressSliceEqual(a: ProgressSlice, b: ProgressSlice): boolean {
  return (
    a.isActiveTrack === b.isActiveTrack &&
    a.currentTime === b.currentTime &&
    a.duration === b.duration
  );
}

/**
 * 隔离 4Hz audio timeupdate 高频订阅的独立进度条子组件：
 * 播放中仅重绘本进度条，不牵连 PlaybackVoiceBar 与千段逐字稿抽屉重渲染。
 */
const PlaybackProgressBar = React.memo(function PlaybackProgressBar({
  noteId,
  recordingId,
  fallbackDuration,
  playing,
  onSeek,
}: {
  noteId: string;
  recordingId: string | null;
  fallbackDuration: number;
  playing: boolean;
  onSeek: (sec: number, autoPlay: boolean) => void;
}) {
  const { t } = useI18n();
  const progress = useAudioPlaybackSelector<ProgressSlice>(
    (snap) => {
      const active = Boolean(
        recordingId && snap.noteId === noteId && snap.recordingId === recordingId,
      );
      return active
        ? {
            isActiveTrack: true,
            currentTime: snap.currentTime,
            duration: snap.duration,
          }
        : {
            isActiveTrack: false,
            currentTime: 0,
            duration: 0,
          };
    },
    progressSliceEqual,
  );

  const savedPos =
    !progress.isActiveTrack && recordingId
      ? audioPlayer.getSavedPosition(noteId, recordingId)
      : null;
  const currentTime = progress.isActiveTrack
    ? progress.currentTime
    : (savedPos?.currentTime ?? 0);
  const duration = progress.isActiveTrack
    ? progress.duration
    : (savedPos?.duration ?? fallbackDuration);
  const totalDuration = duration > 0 ? duration : fallbackDuration;
  const progressPct =
    totalDuration > 0 ? Math.min(100, (currentTime / totalDuration) * 100) : 0;

  return (
    <div className="flex min-w-[120px] flex-1 items-center gap-2">
      <span className="w-10 shrink-0 text-right font-mono text-[11px] tabular-nums text-[var(--mote-text-secondary)]">
        {formatDuration(currentTime)}
      </span>
      <div className="relative flex flex-1 items-center">
        <div className="h-1 w-full overflow-hidden rounded-full bg-[var(--mote-border-strong)]/60">
          <div
            className="h-full origin-left rounded-full bg-[var(--mote-accent)]"
            style={{ width: `${progressPct}%` }}
          />
        </div>
        <input
          type="range"
          aria-label={t("voice.audioProgressAria")}
          min={0}
          max={Math.max(1, totalDuration)}
          step={0.1}
          value={Math.min(currentTime, Math.max(1, totalDuration))}
          onChange={(e) => {
            const next = Number(e.target.value);
            onSeek(next, playing);
          }}
          className="absolute inset-0 h-4 w-full cursor-pointer opacity-0"
        />
      </div>
      <span className="w-10 shrink-0 font-mono text-[11px] tabular-nums text-[var(--mote-text-muted)]">
        {formatDuration(totalDuration)}
      </span>
    </div>
  );
});

const PlaybackVoiceBar = React.memo(function PlaybackVoiceBar({
  noteId,
  recordings,
  variant,
  readOnly,
  isGeneratingThis,
  hideStreamingPreview,
}: {
  noteId: string;
  recordings: RecordingMeta[];
  variant: "card" | "focus";
  readOnly: boolean;
  isGeneratingThis: boolean;
  hideStreamingPreview: boolean;
}) {
  const { t } = useI18n();
  const vaultPath = useMoteStore((s) => s.vaultPath);
  const config = useMoteStore((s) => s.config);
  const templates = useMoteStore((s) => s.templates);
  const writingStyles = useMoteStore((s) => s.writingStyles);
  const audioSeekTarget = useMoteStore((s) =>
    s.audioSeekTarget?.noteId === noteId ? s.audioSeekTarget : null,
  );
  const asrPresetsSnapshot = useMoteStore((s) => s.asrPresetsSnapshot);

  // 仅订阅低频播放态字段（选中录音/是否播放/倍速），4Hz currentTime 由 PlaybackProgressBar 独立订阅
  const playbackSlice = useAudioPlaybackSelector<CardPlaybackSlice>(
    (snap) => {
      const isThisNote = snap.noteId === noteId;
      return {
        selectedRecId: snap.selectedRecordingByNote[noteId] ?? null,
        playingRecIdForThisNote: isThisNote ? snap.recordingId : null,
        isActiveNote: isThisNote,
        playing: isThisNote ? snap.playing : false,
        playbackRate: snap.playbackRate,
      };
    },
    playbackSliceEqual,
  );

  const currentRecording = useMemo(() => {
    if (recordings.length === 0) return null;
    if (playbackSlice.selectedRecId) {
      const matched = recordings.find((r) => r.id === playbackSlice.selectedRecId);
      if (matched) return matched;
    }
    if (playbackSlice.playingRecIdForThisNote) {
      const playingMatch = recordings.find(
        (r) => r.id === playbackSlice.playingRecIdForThisNote,
      );
      if (playingMatch) return playingMatch;
    }
    return recordings[recordings.length - 1];
  }, [recordings, playbackSlice.selectedRecId, playbackSlice.playingRecIdForThisNote]);

  const currentRecId = currentRecording?.id ?? null;
  const currentRecordingIdRef = useRef<string | null>(currentRecId);
  currentRecordingIdRef.current = currentRecId;
  const retranscribingPreset = useMoteStore((s) =>
    currentRecId ? (s.retranscribingByRecording[`${noteId}:${currentRecId}`] ?? null) : null,
  );
  const retranscribeProgress = useMoteStore((s) =>
    currentRecId
      ? (s.retranscribeProgressByRecording[`${noteId}:${currentRecId}`] ?? null)
      : null,
  );
  const isRetranscribingThis = Boolean(retranscribingPreset);

  const [transcriptData, setTranscriptData] = useState<TranscriptResponse | null>(null);
  const [loadingTranscript, setLoadingTranscript] = useState(false);
  const [transcriptOpen, setTranscriptOpen] = useState(false);
  const [templateMenuOpen, setTemplateMenuOpen] = useState(false);
  // null 表示「按模板默认」（优先模板专属文风，未绑定则跟随全局默认文风）
  const [selectedStyle, setSelectedStyle] = useState<WritingStyle | null>(null);
  const [includeUserNotes, setIncludeUserNotes] = useState<boolean>(() =>
    readIncludeUserNotesPref(),
  );
  // 仅在模板菜单展开时才订阅当前笔记正文并 useMemo 解析分区，彻底消除所有已挂载卡片在每次 store 变更时跑 parseNoteSections 的开销
  const noteBodyForMenu = useMoteStore((s) => {
    if (!templateMenuOpen) return "";
    return s.focusModalNote?.meta.id === noteId
      ? s.focusModalNote.body
      : (s.cardsById[noteId]?.body ?? "");
  });
  const hasHandNotes = useMemo(
    () => (templateMenuOpen ? parseNoteSections(noteBodyForMenu).hasHandNotes : false),
    [templateMenuOpen, noteBodyForMenu],
  );
  const [retranscribeMenuOpen, setRetranscribeMenuOpen] = useState(false);
  const [retranscribedBanner, setRetranscribedBanner] = useState(false);
  const [copiedTranscript, setCopiedTranscript] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [deletingRec, setDeletingRec] = useState(false);

  const templateMenuRef = useRef<HTMLDivElement | null>(null);
  const retranscribeMenuRef = useRef<HTMLDivElement | null>(null);
  const copiedTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const loadedTranscriptKeyRef = useRef<string | null>(null);
  const prevRetranscribingRef = useRef<boolean>(false);
  const [transcriptScrollEl, setTranscriptScrollEl] = useState<HTMLDivElement | null>(null);

  // 转写进行中实时吐出新片段时，若用户停留在底部附近则平滑跟随滚动
  const streamingSegCount = retranscribeProgress?.liveSegments.length ?? 0;
  useEffect(() => {
    if (!isRetranscribingThis || !transcriptOpen || !transcriptScrollEl || streamingSegCount === 0)
      return;
    const nearBottom =
      transcriptScrollEl.scrollHeight -
        transcriptScrollEl.scrollTop -
        transcriptScrollEl.clientHeight <
      72;
    if (nearBottom) {
      transcriptScrollEl.scrollTop = transcriptScrollEl.scrollHeight;
    }
  }, [isRetranscribingThis, transcriptOpen, transcriptScrollEl, streamingSegCount]);

  // 监听外部发起的后台转写（如上传录音文件后自动识别）从进行中变为结束：
  // 自动失效本地逐字稿缓存并按需重拉，确保逐字稿数量与内容即时刷新。
  useEffect(() => {
    const wasBusy = prevRetranscribingRef.current;
    prevRetranscribingRef.current = isRetranscribingThis;
    if (wasBusy && !isRetranscribingThis && currentRecording) {
      loadedTranscriptKeyRef.current = null;
      let cancelled = false;
      void moteApi
        .getNoteTranscript({ noteId, recordingId: currentRecording.id })
        .then((res) => {
          if (cancelled) return;
          loadedTranscriptKeyRef.current = `${noteId}:${currentRecording.id}`;
          setTranscriptData(res);
          if (res.segments.length > 0) {
            setRetranscribedBanner(true);
          }
        })
        .catch(() => {
          // 忽略偶发读盘错误
        });
      return () => {
        cancelled = true;
      };
    }
  }, [isRetranscribingThis, noteId, currentRecording]);

  useEffect(() => {
    return () => {
      if (copiedTimerRef.current) clearTimeout(copiedTimerRef.current);
    };
  }, []);

  // 切换录音段时清空旧逐字稿缓存状态（不立刻读盘，等用户展开抽屉再按需加载）
  useEffect(() => {
    loadedTranscriptKeyRef.current = null;
    setTranscriptData(null);
    setConfirmDelete(false);
    setRetranscribedBanner(false);
  }, [
    noteId,
    currentRecording?.id,
    currentRecording?.audio_rel_path,
    currentRecording?.transcript_rel_path,
  ]);

  // 仅当用户真正展开逐字稿抽屉时才发起磁盘 I/O 拉取逐字稿（滚动 100 张录音卡 0 逐字稿 I/O）
  useEffect(() => {
    if (!transcriptOpen || !currentRecording) return;
    const key = `${noteId}:${currentRecording.id}`;
    if (loadedTranscriptKeyRef.current === key && transcriptData) return;

    let cancelled = false;
    setLoadingTranscript(true);
    void moteApi
      .getNoteTranscript({ noteId, recordingId: currentRecording.id })
      .then((res) => {
        if (!cancelled) {
          loadedTranscriptKeyRef.current = key;
          setTranscriptData(res);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setTranscriptData(null);
        }
      })
      .finally(() => {
        if (!cancelled) setLoadingTranscript(false);
      });

    return () => {
      cancelled = true;
    };
  }, [transcriptOpen, noteId, currentRecording, transcriptData]);

  // 点击外部关闭下拉菜单
  useEffect(() => {
    if (!templateMenuOpen && !retranscribeMenuOpen) return;
    const onDown = (e: MouseEvent) => {
      if (
        templateMenuOpen &&
        templateMenuRef.current &&
        !templateMenuRef.current.contains(e.target as Node)
      ) {
        setTemplateMenuOpen(false);
      }
      if (
        retranscribeMenuOpen &&
        retranscribeMenuRef.current &&
        !retranscribeMenuRef.current.contains(e.target as Node)
      ) {
        setRetranscribeMenuOpen(false);
      }
    };
    document.addEventListener("mousedown", onDown);
    return () => document.removeEventListener("mousedown", onDown);
  }, [templateMenuOpen, retranscribeMenuOpen]);

  const audioUrl = useMemo(() => {
    if (!currentRecording) return "";
    if (transcriptData?.audio_abs_path) {
      return resolveAudioUrl(transcriptData.audio_abs_path, vaultPath);
    }
    return resolveAudioUrl(currentRecording.audio_rel_path, vaultPath);
  }, [currentRecording, transcriptData?.audio_abs_path, vaultPath]);

  // 响应外部（SafeMarkdownPreview 时间戳徽章）跳转播放请求
  useEffect(() => {
    if (!audioSeekTarget || !currentRecording || !audioUrl) return;
    audioPlayer.handleExternalSeek(
      audioSeekTarget.nonce,
      {
        noteId,
        recordingId: currentRecording.id,
        audioUrl,
        fallbackDuration: currentRecording.duration_secs || 0,
      },
      audioSeekTarget.seconds,
    );
  }, [audioSeekTarget, noteId, currentRecording, audioUrl]);

  const isActiveTrack = Boolean(
    currentRecording &&
      playbackSlice.isActiveNote &&
      playbackSlice.playingRecIdForThisNote === currentRecording.id,
  );
  const playing = isActiveTrack && playbackSlice.playing;
  const playbackRate = playbackSlice.playbackRate;

  const seekToSeconds = useCallback(
    (sec: number, autoPlay = true) => {
      if (!currentRecording || !audioUrl) {
        useMoteStore.getState().showNotice(t("voice.audioNotReadyBrowser"));
        return;
      }
      audioPlayer.seekTo(
        {
          noteId,
          recordingId: currentRecording.id,
          audioUrl,
          fallbackDuration: currentRecording.duration_secs || 0,
        },
        sec,
        autoPlay,
      );
    },
    [currentRecording, audioUrl, noteId, t],
  );

  const handleSeekFromSegment = useCallback(
    (sec: number) => {
      seekToSeconds(sec, true);
    },
    [seekToSeconds],
  );

  const togglePlay = () => {
    if (!currentRecording || !audioUrl) {
      useMoteStore.getState().showNotice(t("voice.audioNotReady"));
      return;
    }
    void audioPlayer
      .togglePlay({
        noteId,
        recordingId: currentRecording.id,
        audioUrl,
        fallbackDuration: currentRecording.duration_secs || 0,
      })
      .then((res) => {
        if (res === "failed") {
          useMoteStore.getState().showNotice(t("voice.playFailed"));
        }
      });
  };

  const handleCopyTranscript = async () => {
    if (!transcriptData) return;
    const text =
      transcriptData.raw_markdown.trim() ||
      transcriptData.segments
        .map((s) => `[${formatMsTimestamp(s.start_ms)}] [${trackMeta(s.track).label}] ${s.text}`)
        .join("\n");
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopiedTranscript(true);
      useMoteStore.getState().showNotice(t("voice.copiedTranscript"));
      if (copiedTimerRef.current) clearTimeout(copiedTimerRef.current);
      copiedTimerRef.current = setTimeout(() => {
        copiedTimerRef.current = null;
        setCopiedTranscript(false);
      }, 1600);
    } catch {
      useMoteStore.getState().showNotice(t("ctx.copyFailed"));
    }
  };

  const handleDeleteRecording = async () => {
    if (!currentRecording || deletingRec) return;
    setDeletingRec(true);
    try {
      await useMoteStore.getState().deleteRecording(noteId, currentRecording.id);
      setConfirmDelete(false);
      setTranscriptOpen(false);
    } finally {
      setDeletingRec(false);
    }
  };

  const handleRetranscribe = async (preset: AsrPreset) => {
    if (!currentRecording || isRetranscribingThis) return;
    const targetRecId = currentRecording.id;
    setRetranscribeMenuOpen(false);
    setRetranscribedBanner(false);
    const updated = await useMoteStore.getState().retranscribeRecording({
      noteId,
      recordingId: targetRecId,
      presetOverride: preset,
    });
    if (updated && currentRecordingIdRef.current === targetRecId) {
      loadedTranscriptKeyRef.current = `${noteId}:${targetRecId}`;
      setTranscriptData(updated);
      setRetranscribedBanner(true);
    }
  };

  const hasLlmConfigured = Boolean(
    config?.llm_base_url?.trim() && config?.llm_model?.trim(),
  );
  const remoteAsrConfigured = Boolean(
    asrPresetsSnapshot?.remote_configured || hasRemoteAsrConfig(config),
  );
  const lightAsrDownloaded = Boolean(
    asrPresetsSnapshot?.presets.find((p) => p.preset === "sense-voice-small-int8")
      ?.downloaded,
  );
  const highAsrDownloaded = Boolean(
    asrPresetsSnapshot?.presets.find((p) => p.preset === "fun-asr-nano-2512-int8")
      ?.downloaded,
  );

  const usedTemplate = currentRecording?.template_id
    ? templates.find((tpl) => tpl.id === currentRecording.template_id)
    : null;
  const defaultTemplate = useMemo(() => {
    if (usedTemplate) return usedTemplate;
    if (config?.recording_default_template) {
      const cfgTpl = templates.find(
        (tpl) => tpl.id === config.recording_default_template,
      );
      if (cfgTpl) return cfgTpl;
    }
    return templates[0] ?? null;
  }, [usedTemplate, config?.recording_default_template, templates]);

  const runGenerateSummary = useCallback(
    async (explicitTemplateId?: string) => {
      if (!currentRecording) return;
      if (!hasLlmConfigured) {
        useMoteStore.getState().showNotice(t("voice.needLlmNotice"));
        useMoteStore.getState().openSettings("ai");
        return;
      }
      const store = useMoteStore.getState();
      if (store.templates.length === 0) {
        await store.refreshTemplates();
      }
      const latestStore = useMoteStore.getState();
      const targetTemplateId =
        explicitTemplateId ??
        currentRecording.template_id ??
        latestStore.config?.recording_default_template ??
        latestStore.templates[0]?.id ??
        "meeting-standard";
      const recId = currentRecording.id;
      await latestStore.flushActiveEditorForNote(noteId);
      const freshState = useMoteStore.getState();
      const latestBody =
        freshState.focusModalNote?.meta.id === noteId
          ? freshState.focusModalNote.body
          : (freshState.cardsById[noteId]?.body ?? "");
      const latestHasHandNotes = parseNoteSections(latestBody).hasHandNotes;
      await freshState.generateSummary({
        noteId,
        recordingId: recId,
        templateId: targetTemplateId,
        applyMode: "replace-summary-block",
        writingStyle: selectedStyle,
        includeUserNotes: latestHasHandNotes ? includeUserNotes : false,
      });
    },
    [currentRecording, hasLlmConfigured, includeUserNotes, noteId, selectedStyle, t],
  );

  return (
    <div
      onClick={stopBubble}
      onMouseDown={stopBubble}
      className={`rounded-xl border border-[var(--mote-border)] bg-[var(--mote-list)]/60 transition-colors ${
        variant === "focus" ? "mb-5" : "mb-3"
      }`}
    >
      {recordings.length > 1 && (
        <div className="flex items-center gap-1.5 overflow-x-auto border-b border-[var(--mote-border)] px-3 py-1.5 no-scrollbar">
          {recordings.map((rec, idx) => {
            const selected = rec.id === currentRecording?.id;
            return (
              <button
                key={rec.id}
                type="button"
                onClick={() => audioPlayer.setSelectedRecording(noteId, rec.id)}
                className={`shrink-0 rounded-md px-2 py-0.5 text-[11px] tabular-nums transition-colors ${
                  selected
                    ? "bg-[var(--mote-active)] font-medium text-[var(--mote-accent)]"
                    : "text-[var(--mote-text-muted)] hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
                }`}
              >
                {t("voice.recordingLabel", {
                  index: idx + 1,
                  duration: formatDuration(rec.duration_secs),
                })}
              </button>
            );
          })}
        </div>
      )}

      <div className="flex flex-wrap items-center gap-2 px-3 py-2">
        <button
          type="button"
          onClick={togglePlay}
          title={playing ? t("voice.pausePlayback") : t("voice.playRecording")}
          className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-[var(--mote-accent)] text-white transition-opacity hover:opacity-90"
        >
          {playing ? (
            <Pause className="h-3.5 w-3.5 fill-current" />
          ) : (
            <Play className="ml-0.5 h-3.5 w-3.5 fill-current" />
          )}
        </button>

        <PlaybackProgressBar
          noteId={noteId}
          recordingId={currentRecId}
          fallbackDuration={currentRecording?.duration_secs ?? 0}
          playing={playing}
          onSeek={seekToSeconds}
        />

        <button
          type="button"
          onClick={() => audioPlayer.cyclePlaybackRate()}
          title={t("voice.playbackSpeedTooltip")}
          className="rounded-md px-1.5 py-0.5 font-mono text-[11px] tabular-nums text-[var(--mote-text-secondary)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
        >
          {playbackRate}x
        </button>

        <button
          type="button"
          onClick={() => setTranscriptOpen((o) => !o)}
          className={`flex items-center gap-1 rounded-lg px-2 py-1 text-[11.5px] transition-colors ${
            transcriptOpen
              ? "bg-[var(--mote-active)] text-[var(--mote-accent)]"
              : "text-[var(--mote-text-secondary)] hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
          }`}
        >
          <FileText className="h-3 w-3" />
          <span>{t("voice.transcript")}</span>
          {(isRetranscribingThis
            ? (retranscribeProgress?.totalSegments ?? 0)
            : (transcriptData?.segments.length ?? 0)) > 0 && (
            <span className="text-[10.5px] tabular-nums opacity-75">
              (
              {isRetranscribingThis
                ? (retranscribeProgress?.totalSegments ?? 0)
                : (transcriptData?.segments.length ?? 0)}
              )
            </span>
          )}
        </button>

        {!readOnly && currentRecording && (
          <div ref={templateMenuRef} className="relative flex items-center">
            {isGeneratingThis ? (
              <div className="flex items-center overflow-hidden rounded-lg border border-[var(--mote-accent)]/30 bg-[var(--mote-accent-soft)]">
                <span className="flex items-center gap-1 px-2.5 py-1 text-[11.5px] font-medium text-[var(--mote-accent)]">
                  <Loader2 className="h-3 w-3 animate-spin" />
                  <span>{t("voice.summarizing")}</span>
                </span>
                <button
                  type="button"
                  onClick={() =>
                    useMoteStore.getState().cancelGenerateSummary(noteId)
                  }
                  title={t("voice.stopGeneratingTooltip")}
                  aria-label={t("voice.stopGeneratingTooltip")}
                  className="flex items-center gap-1 border-l border-[var(--mote-accent)]/25 px-2 py-1 text-[11px] font-medium text-[var(--mote-danger)] transition-colors hover:bg-[var(--mote-danger-soft)]"
                >
                  <Square className="h-2.5 w-2.5 fill-current" />
                  <span>{t("voice.stopGenerating")}</span>
                </button>
              </div>
            ) : (
              <div className="flex items-center overflow-hidden rounded-lg border border-[var(--mote-accent)]/30 bg-[var(--mote-accent-soft)]">
                <button
                  type="button"
                  disabled={isRetranscribingThis}
                  onClick={() => {
                    setTemplateMenuOpen(false);
                    setRetranscribeMenuOpen(false);
                    void runGenerateSummary();
                  }}
                  title={
                    defaultTemplate
                      ? t("voice.generateWithDefaultTooltip", {
                          name: defaultTemplate.name,
                        })
                      : t("voice.generateSummary")
                  }
                  className="flex items-center gap-1 px-2.5 py-1 text-[11.5px] font-medium text-[var(--mote-accent)] transition-colors hover:bg-[var(--mote-accent)] hover:text-white disabled:opacity-55"
                >
                  <Sparkles className="h-3 w-3" />
                  <span>
                    {usedTemplate
                      ? t("voice.regenerateSummary")
                      : t("voice.generateSummary")}
                  </span>
                </button>
                <button
                  type="button"
                  disabled={isRetranscribingThis}
                  onClick={() => {
                    setRetranscribeMenuOpen(false);
                    if (templates.length === 0) {
                      void useMoteStore.getState().refreshTemplates();
                    }
                    if (!templateMenuOpen) {
                      // 展开前先刷盘活跃编辑器，确保「结合我的手记生成」开关反映最新手记
                      void useMoteStore.getState().flushActiveEditorForNote(noteId);
                    }
                    setTemplateMenuOpen((o) => !o);
                  }}
                  title={t("voice.chooseTemplateTooltip")}
                  aria-label={t("voice.chooseTemplateTooltip")}
                  className="flex items-center justify-center border-l border-[var(--mote-accent)]/25 px-1.5 py-1 text-[var(--mote-accent)] transition-colors hover:bg-[var(--mote-accent)] hover:text-white disabled:opacity-55"
                >
                  <ChevronDown className="h-3 w-3" />
                </button>
              </div>
            )}

            {templateMenuOpen && (
              <div className="anim-qc-enter absolute right-0 top-8 z-40 w-72 overflow-hidden rounded-xl border border-[var(--mote-border-strong)] bg-[var(--mote-surface-elevated)] shadow-[var(--mote-shadow-float)]">
                <div className="border-b border-[var(--mote-border)] px-3 py-2">
                  <div className="text-[11.5px] font-medium text-[var(--mote-text)]">
                    {usedTemplate
                      ? t("voice.lastUsedTemplate", { name: usedTemplate.name })
                      : t("voice.chooseTemplate")}
                  </div>
                  <div className="mt-0.5 text-[10.5px] text-[var(--mote-text-muted)]">
                    {t("voice.templateKeepNotesHint")}
                  </div>
                </div>

                {/* 输出文风快速切换（默认按模板绑定，支持任意内置与自定义文风临时覆盖） */}
                <div className="border-b border-[var(--mote-border)] bg-[var(--mote-list)]/40 px-3 py-2">
                  <div className="mb-1.5 text-[10.5px] font-medium text-[var(--mote-text-muted)]">
                    {t("voice.writingStyleLabel")}
                  </div>
                  <div className="flex flex-wrap gap-1">
                    <button
                      type="button"
                      onClick={() => setSelectedStyle(null)}
                      className={`rounded-md px-2 py-0.5 text-[11px] font-medium transition-colors ${
                        selectedStyle === null
                          ? "bg-[var(--mote-accent-soft)] text-[var(--mote-accent)] ring-1 ring-[var(--mote-accent)]/35"
                          : "bg-[var(--mote-paper)]/70 text-[var(--mote-text-secondary)] hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
                      }`}
                    >
                      {t("voice.followTemplateStyle")}
                    </button>
                    {writingStyles.map((st) => {
                      const active = selectedStyle === st.id;
                      return (
                        <button
                          key={st.id}
                          type="button"
                          onClick={() => setSelectedStyle(st.id)}
                          className={`rounded-md px-2 py-0.5 text-[11px] font-medium transition-colors ${
                            active
                              ? "bg-[var(--mote-accent-soft)] text-[var(--mote-accent)] ring-1 ring-[var(--mote-accent)]/35"
                              : "bg-[var(--mote-paper)]/70 text-[var(--mote-text-secondary)] hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
                          }`}
                        >
                          {st.name}
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* 当当前笔记存在手记时，提供极简「结合我的手记生成」开关（记住上次选择，私密备忘可一键关闭） */}
                {hasHandNotes && (
                  <div className="border-b border-[var(--mote-border)] bg-[var(--mote-list)]/25 px-3 py-2">
                    <label className="flex cursor-pointer items-start gap-2 select-none">
                      <input
                        type="checkbox"
                        checked={includeUserNotes}
                        onChange={(e) => {
                          const next = e.target.checked;
                          setIncludeUserNotes(next);
                          writeIncludeUserNotesPref(next);
                        }}
                        className="mt-0.5 h-3.5 w-3.5 shrink-0 accent-[var(--mote-accent)]"
                      />
                      <span className="min-w-0 flex-1">
                        <span className="block text-[11.5px] font-medium text-[var(--mote-text)]">
                          {t("voice.includeUserNotesLabel")}
                        </span>
                        <span className="mt-0.5 block text-[10px] leading-snug text-[var(--mote-text-muted)]">
                          {t("voice.includeUserNotesHint")}
                        </span>
                      </span>
                    </label>
                  </div>
                )}

                {!hasLlmConfigured && (
                  <div className="flex items-center justify-between gap-2 border-b border-amber-500/20 bg-amber-500/[0.08] px-3 py-2 text-[11px]">
                    <span className="text-amber-700 dark:text-amber-300">
                      {t("voice.llmRequiredHint")}
                    </span>
                    <button
                      type="button"
                      onClick={() => {
                        setTemplateMenuOpen(false);
                        useMoteStore.getState().openSettings("ai");
                      }}
                      className="flex shrink-0 items-center gap-1 rounded-md bg-[var(--mote-surface)] px-2 py-0.5 font-medium text-[var(--mote-accent)] ring-1 ring-[var(--mote-border)] hover:bg-[var(--mote-hover)]"
                    >
                      <Settings className="h-2.5 w-2.5" />
                      <span>{t("voice.goConfig")}</span>
                    </button>
                  </div>
                )}

                <div className="mote-scroll max-h-60 overflow-y-auto p-1.5">
                  {templates.length === 0 ? (
                    <div className="px-2 py-3 text-center text-[11.5px] text-[var(--mote-text-muted)]">
                      {t("voice.loadingTemplates")}
                    </div>
                  ) : (
                    templates.map((tpl) => {
                      const isUsed = currentRecording.template_id === tpl.id;
                      const boundStyleName = tpl.default_style
                        ? writingStyles.find((s) => s.id === tpl.default_style)?.name ?? null
                        : null;
                      return (
                        <button
                          key={tpl.id}
                          type="button"
                          onClick={() => {
                            setTemplateMenuOpen(false);
                            void runGenerateSummary(tpl.id);
                          }}
                          className="w-full rounded-lg px-2.5 py-2 text-left transition-colors hover:bg-[var(--mote-hover)]"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="flex min-w-0 items-center gap-1.5 text-[12px] font-medium text-[var(--mote-text)]">
                              <span className="truncate">{tpl.name}</span>
                              {tpl.has_docx_template && (
                                <span
                                  title={t("export.masterTooltip")}
                                  aria-label={t("export.masterTooltip")}
                                  className="inline-flex shrink-0 items-center text-sky-600 dark:text-sky-400"
                                >
                                  <FileSpreadsheet className="h-3.5 w-3.5" />
                                </span>
                              )}
                            </span>
                            <div className="flex shrink-0 items-center gap-1">
                              {boundStyleName && (
                                <span className="rounded bg-[var(--mote-hover)] px-1.5 py-0.5 text-[10px] text-[var(--mote-text-secondary)]">
                                  {boundStyleName}
                                </span>
                              )}
                              {isUsed && (
                                <span className="rounded bg-[var(--mote-accent-soft)] px-1.5 py-0.5 text-[10px] text-[var(--mote-accent)]">
                                  {t("voice.usedBadge")}
                                </span>
                              )}
                              <span className="rounded bg-[var(--mote-hover)] px-1.5 py-0.5 text-[10px] text-[var(--mote-text-muted)]">
                                {tpl.category}
                              </span>
                            </div>
                          </div>
                          {tpl.description && (
                            <p className="mt-0.5 line-clamp-2 text-[11px] leading-relaxed text-[var(--mote-text-muted)]">
                              {tpl.description}
                            </p>
                          )}
                        </button>
                      );
                    })
                  )}
                </div>

                <div className="border-t border-[var(--mote-border)] px-3 py-1.5 text-right">
                  <button
                    type="button"
                    onClick={() => {
                      setTemplateMenuOpen(false);
                      useMoteStore.getState().openSettings("templates");
                    }}
                    className="text-[11px] text-[var(--mote-text-muted)] hover:text-[var(--mote-accent)]"
                  >
                    {t("voice.manageTemplates")}
                  </button>
                </div>
              </div>
            )}
          </div>
        )}

        {!readOnly && currentRecording && (
          <div ref={retranscribeMenuRef} className="relative">
            <button
              type="button"
              disabled={isRetranscribingThis}
              onClick={() => {
                setTemplateMenuOpen(false);
                if (!asrPresetsSnapshot) {
                  void useMoteStore.getState().refreshAsrPresetsSnapshot();
                }
                setRetranscribeMenuOpen((o) => !o);
              }}
              title={
                isRetranscribingThis
                  ? t("voice.retranscribing")
                  : t("voice.moreActionsTooltip")
              }
              aria-label={t("voice.moreActionsTooltip")}
              className={`flex h-7 w-7 items-center justify-center rounded-lg transition-colors disabled:opacity-60 ${
                retranscribeMenuOpen
                  ? "bg-[var(--mote-active)] text-[var(--mote-accent)]"
                  : "text-[var(--mote-text-secondary)] hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
              }`}
            >
              {isRetranscribingThis ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin text-[var(--mote-accent)]" />
              ) : (
                <MoreHorizontal className="h-3.5 w-3.5" />
              )}
            </button>

            {retranscribeMenuOpen && (
              <div className="anim-qc-enter absolute right-0 top-8 z-40 w-64 overflow-hidden rounded-xl border border-[var(--mote-border-strong)] bg-[var(--mote-surface-elevated)] shadow-[var(--mote-shadow-float)]">
                <div className="border-b border-[var(--mote-border)] px-3 py-2">
                  <div className="flex items-center gap-1.5 text-[11.5px] font-medium text-[var(--mote-text)]">
                    <RefreshCw className="h-3 w-3 text-[var(--mote-text-muted)]" />
                    <span>{t("voice.chooseEngineTitle")}</span>
                  </div>
                  <div className="mt-0.5 text-[10.5px] text-[var(--mote-text-muted)]">
                    {t("voice.chooseEngineSubtitle")}
                  </div>
                </div>

                <div className="space-y-0.5 p-1.5">
                  <button
                    type="button"
                    onClick={() => {
                      if (!lightAsrDownloaded) {
                        setRetranscribeMenuOpen(false);
                        useMoteStore.getState().showNotice(t("voice.lightNotReadyNotice"));
                        useMoteStore.getState().openSettings("voice");
                        return;
                      }
                      void handleRetranscribe("sense-voice-small-int8");
                    }}
                    className={`w-full rounded-lg px-2.5 py-2 text-left transition-colors ${
                      lightAsrDownloaded
                        ? "hover:bg-[var(--mote-hover)]"
                        : "opacity-60 hover:bg-[var(--mote-hover)]/60"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[12px] font-medium text-[var(--mote-text)]">
                        {t("voice.retranscribeLight")}
                      </span>
                      {!lightAsrDownloaded && (
                        <span className="shrink-0 rounded bg-[var(--mote-hover)] px-1.5 py-0.5 text-[10px] text-[var(--mote-text-muted)]">
                          {t("voice.goDownload")}
                        </span>
                      )}
                    </div>
                    <div className="mt-0.5 text-[10.5px] text-[var(--mote-text-muted)]">
                      {lightAsrDownloaded
                        ? t("voice.lightReadyDesc")
                        : t("voice.lightMissingDesc")}
                    </div>
                  </button>

                  <button
                    type="button"
                    onClick={() => {
                      if (!highAsrDownloaded) {
                        setRetranscribeMenuOpen(false);
                        useMoteStore.getState().showNotice(t("voice.highNotReadyNotice"));
                        useMoteStore.getState().openSettings("voice");
                        return;
                      }
                      void handleRetranscribe("fun-asr-nano-2512-int8");
                    }}
                    className={`w-full rounded-lg px-2.5 py-2 text-left transition-colors ${
                      highAsrDownloaded
                        ? "hover:bg-[var(--mote-hover)]"
                        : "opacity-60 hover:bg-[var(--mote-hover)]/60"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[12px] font-medium text-[var(--mote-text)]">
                        {t("voice.retranscribeHigh")}
                      </span>
                      {!highAsrDownloaded && (
                        <span className="shrink-0 rounded bg-[var(--mote-hover)] px-1.5 py-0.5 text-[10px] text-[var(--mote-text-muted)]">
                          {t("voice.goDownload")}
                        </span>
                      )}
                    </div>
                    <div className="mt-0.5 text-[10.5px] text-[var(--mote-text-muted)]">
                      {highAsrDownloaded
                        ? t("voice.highReadyDesc")
                        : t("voice.highMissingDesc")}
                    </div>
                  </button>

                  <button
                    type="button"
                    onClick={() => {
                      if (!remoteAsrConfigured) {
                        setRetranscribeMenuOpen(false);
                        useMoteStore.getState().showNotice(t("voice.cloudNotReadyNotice"));
                        useMoteStore.getState().openSettings("voice");
                        return;
                      }
                      void handleRetranscribe("remote-api");
                    }}
                    className={`w-full rounded-lg px-2.5 py-2 text-left transition-colors ${
                      remoteAsrConfigured
                        ? "hover:bg-[var(--mote-hover)]"
                        : "opacity-60 hover:bg-[var(--mote-hover)]/60"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[12px] font-medium text-[var(--mote-text)]">
                        {t("voice.retranscribeCloud")}
                      </span>
                      {!remoteAsrConfigured && (
                        <span className="shrink-0 rounded bg-[var(--mote-hover)] px-1.5 py-0.5 text-[10px] text-[var(--mote-text-muted)]">
                          {t("voice.goConfig")}
                        </span>
                      )}
                    </div>
                    <div className="mt-0.5 truncate text-[10.5px] text-[var(--mote-text-muted)]">
                      {remoteAsrConfigured
                        ? `${config?.asr_api_model || t("voice.openaiCompatibleApi")}`
                        : t("voice.cloudMissingDesc")}
                    </div>
                  </button>
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {isRetranscribingThis && retranscribingPreset && (
        <div className="space-y-1.5 border-t border-[var(--mote-border)] bg-[var(--mote-accent-soft)]/25 px-3 py-2 text-[11.5px]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex min-w-0 flex-wrap items-center gap-2 text-[var(--mote-accent)]">
              <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" />
              <span className="font-medium">
                {retranscribeProgress?.cancelling
                  ? t("voice.retranscribeCancelling")
                  : t("voice.retranscribingNotice", {
                      preset: asrPresetDisplayName(retranscribingPreset),
                    })}
              </span>
              {retranscribeProgress &&
              (retranscribeProgress.totalMs > 0 || retranscribeProgress.totalSegments > 0) ? (
                <span className="font-mono text-[11px] tabular-nums text-[var(--mote-text-secondary)]">
                  {retranscribeProgress.totalMs > 0
                    ? `${formatMsTimestamp(retranscribeProgress.processedMs)} / ${formatMsTimestamp(retranscribeProgress.totalMs)} · ${retranscribeProgress.percent}%`
                    : `${retranscribeProgress.percent}%`}
                  {retranscribeProgress.totalSegments > 0
                    ? ` · ${t("voice.retranscribeSegCount", { count: retranscribeProgress.totalSegments })}`
                    : ""}
                </span>
              ) : (
                <span className="text-[11px] text-[var(--mote-text-muted)]">
                  {t("voice.retranscribePreparing")}
                </span>
              )}
            </div>

            {currentRecording && (
              <button
                type="button"
                disabled={Boolean(retranscribeProgress?.cancelling)}
                onClick={() =>
                  void useMoteStore.getState().cancelRetranscribeRecording({
                    noteId,
                    recordingId: currentRecording.id,
                  })
                }
                className="shrink-0 rounded-md border border-[var(--mote-border-strong)] bg-[var(--mote-card-fresh)] px-2 py-0.5 text-[11px] text-[var(--mote-text-secondary)] transition-colors hover:border-[var(--mote-danger)]/40 hover:bg-[var(--mote-danger-soft)] hover:text-[var(--mote-danger)] disabled:opacity-50"
              >
                {retranscribeProgress?.cancelling
                  ? t("voice.retranscribeCancellingShort")
                  : t("voice.cancelRetranscribe")}
              </button>
            )}
          </div>

          {/* 可视化进度条 */}
          <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--mote-border)]/80">
            <div
              className={`h-full rounded-full bg-[var(--mote-accent)] transition-[width] duration-300 ${
                (retranscribeProgress?.percent ?? 0) === 0 ? "anim-breathe w-[12%] opacity-70" : ""
              }`}
              style={
                (retranscribeProgress?.percent ?? 0) > 0
                  ? { width: `${Math.max(2, Math.min(100, retranscribeProgress?.percent ?? 0))}%` }
                  : undefined
              }
            />
          </div>
        </div>
      )}

      {!isRetranscribingThis && retranscribedBanner && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-emerald-500/20 bg-emerald-500/[0.06] px-3 py-1.5 text-[11.5px]">
          <span className="text-emerald-700 dark:text-emerald-300">
            {t("voice.retranscribedDone")}
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => {
                setTranscriptOpen(true);
                setRetranscribedBanner(false);
              }}
              className="text-[11px] font-medium text-[var(--mote-accent)] hover:underline"
            >
              {t("voice.viewTranscript")}
            </button>
            <button
              type="button"
              onClick={() => setRetranscribedBanner(false)}
              className="text-[11px] text-[var(--mote-text-muted)] hover:text-[var(--mote-text)]"
            >
              {t("common.gotIt")}
            </button>
          </div>
        </div>
      )}

      {isGeneratingThis && !hideStreamingPreview && <SummaryGeneratingPanel />}

      {transcriptOpen && (
        <div className="border-t border-[var(--mote-border)] px-3 py-2.5">
          <div className="mb-2 flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5 text-[11px] text-[var(--mote-text-muted)]">
              <span>{t("voice.rawTranscript")}</span>
              {currentRecording?.dual_track && (
                <span className="rounded bg-[var(--mote-hover)] px-1.5 py-0.5 text-[10px]">
                  {t("voice.dualTrack")}
                </span>
              )}
              <span>{t("voice.clickTimestampHint")}</span>
            </div>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                disabled={!transcriptData || transcriptData.segments.length === 0}
                onClick={() => void handleCopyTranscript()}
                className="flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] text-[var(--mote-text-secondary)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)] disabled:opacity-40"
              >
                {copiedTranscript ? (
                  <Check className="h-3 w-3 text-emerald-600" />
                ) : (
                  <Copy className="h-3 w-3" />
                )}
                <span>{copiedTranscript ? t("common.copied") : t("common.copy")}</span>
              </button>

              {!readOnly &&
                currentRecording &&
                (confirmDelete ? (
                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      disabled={deletingRec}
                      onClick={() => void handleDeleteRecording()}
                      className="rounded-md bg-[var(--mote-danger)] px-2 py-0.5 text-[11px] text-white hover:opacity-90 disabled:opacity-50"
                    >
                      {deletingRec ? t("common.deleting") : t("common.confirmDelete")}
                    </button>
                    <button
                      type="button"
                      onClick={() => setConfirmDelete(false)}
                      className="rounded-md px-1.5 py-0.5 text-[11px] text-[var(--mote-text-muted)] hover:bg-[var(--mote-hover)]"
                    >
                      {t("common.cancel")}
                    </button>
                  </div>
                ) : (
                  <button
                    type="button"
                    onClick={() => setConfirmDelete(true)}
                    title={t("voice.deleteRecordingTooltip")}
                    className="flex items-center gap-0.5 rounded-md px-1.5 py-0.5 text-[11px] text-[var(--mote-text-muted)] transition-colors hover:bg-[var(--mote-danger-soft)] hover:text-[var(--mote-danger)]"
                  >
                    <Trash2 className="h-3 w-3" />
                    <span>{t("common.delete")}</span>
                  </button>
                ))}
            </div>
          </div>

          <div ref={setTranscriptScrollEl} className="mote-scroll max-h-52 overflow-y-auto">
            {isRetranscribingThis ? (
              retranscribeProgress && retranscribeProgress.liveSegments.length > 0 ? (
                <TranscriptSegmentList
                  segments={retranscribeProgress.liveSegments}
                  scrollElement={transcriptScrollEl}
                  onSeek={handleSeekFromSegment}
                  keyPrefix="live"
                />
              ) : (
                <div className="flex items-center gap-2 py-2.5 text-[11.5px] text-[var(--mote-text-muted)]">
                  <Loader2 className="h-3 w-3 shrink-0 animate-spin text-[var(--mote-accent)]" />
                  <span>{t("voice.streamingTranscriptWait")}</span>
                </div>
              )
            ) : loadingTranscript ? (
              <div className="py-3 text-center text-[11.5px] text-[var(--mote-text-muted)]">
                {t("voice.loadingTranscript")}
              </div>
            ) : !transcriptData || transcriptData.segments.length === 0 ? (
              <div className="py-2 text-[11.5px] text-[var(--mote-text-muted)]">
                {t("voice.emptyTranscript")}
              </div>
            ) : (
              <SyncedTranscriptSegmentList
                noteId={noteId}
                recordingId={currentRecId}
                isActiveTrack={isActiveTrack}
                isPlaying={playing}
                segments={transcriptData.segments}
                scrollElement={transcriptScrollEl}
                onSeek={handleSeekFromSegment}
                keyPrefix="saved"
              />
            )}
          </div>
        </div>
      )}
    </div>
  );
});

const VIRTUAL_TRANSCRIPT_THRESHOLD = 120;

/**
 * 二分查找当前播放毫秒对应的逐字稿句索引（仅跨句变化时变更返回值）。
 */
function findActiveTranscriptIndex(
  segments: TranscriptSegment[],
  timeMs: number,
): number {
  const n = segments.length;
  if (n === 0 || !Number.isFinite(timeMs) || timeMs < 0) return -1;
  if (timeMs < segments[0].start_ms) return -1;

  let lo = 0;
  let hi = n - 1;
  let candidate = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >>> 1;
    if (segments[mid].start_ms <= timeMs) {
      candidate = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  if (candidate < 0) return -1;
  const seg = segments[candidate];
  if (candidate === n - 1 && seg.end_ms > 0 && timeMs > seg.end_ms + 2500) {
    return -1;
  }
  return candidate;
}

/**
 * 隔离听写双向同步订阅：
 * 通过 useAudioPlaybackSelector 将 4Hz currentTime 折叠为整数 activeIndex，
 * 仅在跨越句子边界时触发重绘，并在播放中平滑跟读（用户手动滚轮回翻时自动让出滚动权 4 秒）。
 */
const SyncedTranscriptSegmentList = React.memo(function SyncedTranscriptSegmentList({
  noteId,
  recordingId,
  isActiveTrack,
  isPlaying,
  segments,
  scrollElement,
  onSeek,
  keyPrefix,
}: {
  noteId: string;
  recordingId: string | null;
  isActiveTrack: boolean;
  isPlaying: boolean;
  segments: TranscriptSegment[];
  scrollElement: HTMLDivElement | null;
  onSeek?: (seconds: number) => void;
  keyPrefix: string;
}) {
  const userScrollPauseUntilRef = useRef<number>(0);

  const activeIndex = useAudioPlaybackSelector<number>((snap) => {
    if (
      !isActiveTrack ||
      !recordingId ||
      snap.noteId !== noteId ||
      snap.recordingId !== recordingId
    ) {
      return -1;
    }
    if (!snap.playing && snap.currentTime <= 0.05) {
      return -1;
    }
    return findActiveTranscriptIndex(segments, Math.round(snap.currentTime * 1000));
  });

  // 监测用户主动滚动逐字稿抽屉，4 秒内暂停自动跟读，绝不和用户抢滚动条
  useEffect(() => {
    if (!scrollElement) return;
    const pauseAutoFollow = () => {
      userScrollPauseUntilRef.current = Date.now() + 4000;
    };
    scrollElement.addEventListener("wheel", pauseAutoFollow, { passive: true });
    scrollElement.addEventListener("pointerdown", pauseAutoFollow, {
      passive: true,
    });
    scrollElement.addEventListener("touchstart", pauseAutoFollow, {
      passive: true,
    });
    return () => {
      scrollElement.removeEventListener("wheel", pauseAutoFollow);
      scrollElement.removeEventListener("pointerdown", pauseAutoFollow);
      scrollElement.removeEventListener("touchstart", pauseAutoFollow);
    };
  }, [scrollElement]);

  const handleSeekAndFollow = useCallback(
    (seconds: number) => {
      userScrollPauseUntilRef.current = 0;
      onSeek?.(seconds);
    },
    [onSeek],
  );

  // 非虚拟列表模式下仅滚动逐字稿抽屉自身（绝不牵动外层瀑布流视口）
  useEffect(() => {
    if (
      segments.length > VIRTUAL_TRANSCRIPT_THRESHOLD ||
      !isPlaying ||
      activeIndex < 0 ||
      !scrollElement
    ) {
      return;
    }
    if (Date.now() < userScrollPauseUntilRef.current) return;
    const rowEl = scrollElement.querySelector<HTMLElement>(
      `[data-seg-index="${activeIndex}"]`,
    );
    if (!rowEl) return;
    const scrollerRect = scrollElement.getBoundingClientRect();
    const rowRect = rowEl.getBoundingClientRect();
    const fullyInView =
      rowRect.top >= scrollerRect.top + 8 &&
      rowRect.bottom <= scrollerRect.bottom - 8;
    if (fullyInView) return;
    const targetTop =
      scrollElement.scrollTop +
      (rowRect.top - scrollerRect.top) -
      scrollElement.clientHeight / 2 +
      rowRect.height / 2;
    scrollElement.scrollTo({
      top: Math.max(0, targetTop),
      behavior: "smooth",
    });
  }, [activeIndex, isPlaying, scrollElement, segments.length]);

  return (
    <TranscriptSegmentList
      segments={segments}
      scrollElement={scrollElement}
      onSeek={handleSeekAndFollow}
      keyPrefix={keyPrefix}
      activeIndex={activeIndex}
      autoFollowActive={isPlaying}
      userScrollPauseUntilRef={userScrollPauseUntilRef}
    />
  );
});

const VirtualizedTranscriptRows = React.memo(function VirtualizedTranscriptRows({
  segments,
  scrollElement,
  onSeek,
  keyPrefix,
  activeIndex = -1,
  autoFollowActive = false,
  userScrollPauseUntilRef,
}: {
  segments: TranscriptSegment[];
  scrollElement: HTMLDivElement | null;
  onSeek?: (seconds: number) => void;
  keyPrefix: string;
  activeIndex?: number;
  autoFollowActive?: boolean;
  userScrollPauseUntilRef?: React.RefObject<number>;
}) {
  const virtualizer = useVirtualizer({
    count: segments.length,
    getScrollElement: () => scrollElement,
    estimateSize: () => 44,
    overscan: 10,
    getItemKey: (index) => `${keyPrefix}-${segments[index]?.start_ms ?? index}-${index}`,
    measureElement: (el) => el.getBoundingClientRect().height || 44,
  });

  useEffect(() => {
    if (!autoFollowActive || activeIndex < 0) return;
    if (
      userScrollPauseUntilRef?.current &&
      Date.now() < userScrollPauseUntilRef.current
    ) {
      return;
    }
    virtualizer.scrollToIndex(activeIndex, {
      align: "center",
      behavior: "smooth",
    });
  }, [activeIndex, autoFollowActive, userScrollPauseUntilRef, virtualizer]);

  return (
    <div
      className="relative w-full"
      style={{ height: `${virtualizer.getTotalSize()}px` }}
    >
      {virtualizer.getVirtualItems().map((row) => {
        const seg = segments[row.index];
        if (!seg) return null;
        return (
          <div
            key={row.key}
            data-index={row.index}
            data-seg-index={row.index}
            ref={virtualizer.measureElement}
            className="absolute left-0 top-0 w-full pb-1.5"
            style={{ transform: `translateY(${row.start}px)` }}
          >
            <TranscriptSegmentRow
              seg={seg}
              onSeek={onSeek}
              isActive={row.index === activeIndex}
            />
          </div>
        );
      })}
    </div>
  );
});

const TranscriptSegmentList = React.memo(function TranscriptSegmentList({
  segments,
  scrollElement,
  onSeek,
  keyPrefix,
  activeIndex = -1,
  autoFollowActive = false,
  userScrollPauseUntilRef,
}: {
  segments: TranscriptSegment[];
  scrollElement: HTMLDivElement | null;
  onSeek?: (seconds: number) => void;
  keyPrefix: string;
  activeIndex?: number;
  autoFollowActive?: boolean;
  userScrollPauseUntilRef?: React.RefObject<number>;
}) {
  if (segments.length > VIRTUAL_TRANSCRIPT_THRESHOLD) {
    return (
      <VirtualizedTranscriptRows
        segments={segments}
        scrollElement={scrollElement}
        onSeek={onSeek}
        keyPrefix={keyPrefix}
        activeIndex={activeIndex}
        autoFollowActive={autoFollowActive}
        userScrollPauseUntilRef={userScrollPauseUntilRef}
      />
    );
  }
  return (
    <div className="space-y-1.5">
      {segments.map((seg, idx) => (
        <div key={`${keyPrefix}-${seg.start_ms}-${idx}`} data-seg-index={idx}>
          <TranscriptSegmentRow
            seg={seg}
            onSeek={onSeek}
            isActive={idx === activeIndex}
          />
        </div>
      ))}
    </div>
  );
});

const TranscriptSegmentRow = React.memo(function TranscriptSegmentRow({
  seg,
  onSeek,
  isActive = false,
}: {
  seg: TranscriptSegment;
  onSeek?: (seconds: number) => void;
  isActive?: boolean;
}) {
  const meta = trackMeta(seg.track);
  const tsLabel = formatMsTimestamp(seg.start_ms);
  const startSec = Math.floor(seg.start_ms / 1000);

  return (
    <div
      className={`flex items-start gap-2 rounded-lg px-2 py-1.5 text-[12.5px] leading-relaxed transition-colors ${
        isActive
          ? "bg-[var(--mote-accent-soft)]/60 ring-1 ring-[var(--mote-accent)]/40"
          : meta.bubbleClass
      }`}
    >
      {onSeek ? (
        <button
          type="button"
          onClick={() => onSeek(startSec)}
          title={translate("voice.jumpToTime", { time: tsLabel })}
          className={`mt-0.5 shrink-0 rounded px-1.5 py-0.5 font-mono text-[10.5px] tabular-nums transition-colors ${
            isActive
              ? "bg-[var(--mote-accent)] text-white"
              : "bg-[var(--mote-card-fresh)]/80 text-[var(--mote-accent)] ring-1 ring-[var(--mote-border)] hover:bg-[var(--mote-accent)] hover:text-white"
          }`}
        >
          {tsLabel}
        </button>
      ) : (
        <span className="mt-0.5 shrink-0 font-mono text-[10.5px] tabular-nums text-[var(--mote-text-muted)]">
          [{tsLabel}]
        </span>
      )}
      <span
        className={`mt-0.5 shrink-0 rounded px-1.5 py-0.2 text-[10.5px] font-medium ${meta.badgeClass}`}
      >
        {meta.label}
      </span>
      <span className="min-w-0 flex-1 break-words text-[var(--mote-text)]">
        {seg.text}
      </span>
    </div>
  );
});
