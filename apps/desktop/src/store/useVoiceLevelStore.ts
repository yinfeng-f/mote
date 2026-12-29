import { create } from "zustand";

export interface VoiceLevelSnapshot {
  recordingId: string | null;
  mic_level: number;
  system_level: number;
  elapsed_secs: number;
}

interface VoiceLevelStoreState extends VoiceLevelSnapshot {
  setLevels: (next: VoiceLevelSnapshot) => void;
  setElapsedSecs: (recordingId: string | null, elapsedSecs: number) => void;
  resetLevels: () => void;
}

const INITIAL_VOICE_LEVELS: VoiceLevelSnapshot = {
  recordingId: null,
  mic_level: 0,
  system_level: 0,
  elapsed_secs: 0,
};

/**
 * 独立的 10Hz 录音电平与计时 Store：
 * 与主 useMoteStore 彻底隔离，录音期间 10Hz recording-level 事件 0 次触碰主 Store，
 * 避免全应用订阅者被高频音频帧扇出重绘。
 */
export const useVoiceLevelStore = create<VoiceLevelStoreState>((set) => ({
  ...INITIAL_VOICE_LEVELS,

  setLevels(next) {
    set((prev) => {
      if (
        prev.recordingId === next.recordingId &&
        prev.mic_level === next.mic_level &&
        prev.system_level === next.system_level &&
        prev.elapsed_secs === next.elapsed_secs
      ) {
        return prev;
      }
      return next;
    });
  },

  setElapsedSecs(recordingId, elapsedSecs) {
    set((prev) => {
      if (prev.recordingId === recordingId && prev.elapsed_secs === elapsedSecs) {
        return prev;
      }
      return {
        ...prev,
        recordingId,
        elapsed_secs: elapsedSecs,
      };
    });
  },

  resetLevels() {
    set((prev) => {
      if (
        prev.recordingId === null &&
        prev.mic_level === 0 &&
        prev.system_level === 0 &&
        prev.elapsed_secs === 0
      ) {
        return prev;
      }
      return { ...INITIAL_VOICE_LEVELS };
    });
  },
}));
