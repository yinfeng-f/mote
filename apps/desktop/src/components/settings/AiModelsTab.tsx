import { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  ChevronDown,
  Download,
  Pencil,
  PlugZap,
  Plus,
  RotateCcw,
  Trash2,
  Wand2,
  X,
} from "lucide-react";
import { isImeComposing } from "@/lib/ime";
import {
  buildClearSlotFieldsPatch,
  buildSlotPatchForProfile,
  findActiveProfileId,
  getLegacySlotForRole,
  makeStableMigratedId,
  materializeLegacyProfiles,
  resolveEffectiveApiProfiles,
  sameProfileSlot,
  testApiProfileConnection,
  withPreservedLegacyProfiles,
} from "@/lib/modelProviders";
import { useMoteStore, type AutoSetupStep } from "@/store/useMoteStore";
import { useI18n, type TranslationKey } from "@/i18n";
import type {
  ApiProfile,
  ApiProfileRole,
  AsrPreset,
  EcosystemStatus,
  EmbeddingPreset,
  GlobalConfig,
  ModelHardwareCheck,
  ModelPresetsSnapshot,
  RerankerPreset,
} from "@/types/mote";
import { ApiProfileModal } from "./ApiProfileModal";
import {
  DisclosureRow,
  SegmentedControl,
  SettingListCard,
  SettingsSection,
  formatBytesMb,
  formatHardwareCheckTooltip,
  formatPeakMemoryShort,
  getHardwareTierDisplay,
  type CommitConfigPatch,
} from "./SettingsShared";
import type { SettingsExpandGroup } from "./settingsSearchIndex";

const LOCAL_EMBED_PRESETS: Array<{
  id: Exclude<EmbeddingPreset, "lexical-only">;
  name: string;
  meta: string;
  descKey: TranslationKey;
}> = [
  {
    id: "embedding-gemma300m-q4",
    name: "EmbeddingGemma-300M (Q4)",
    meta: "~220MB · 1024 ctx",
    descKey: "settings.ai.embedGemmaDesc",
  },
  {
    id: "bge-small-zh-v15-int8",
    name: "bge-small-zh-v1.5 (INT8)",
    meta: "~25MB · 512 ctx",
    descKey: "settings.ai.embedBgeDesc",
  },
  {
    id: "qwen3-embedding06b-q4",
    name: "Qwen3-Embedding-0.6B (Q4)",
    meta: "~380MB · 32K ctx",
    descKey: "settings.ai.embedQwenDesc",
  },
];

const LOCAL_RERANK_PRESETS: Array<{
  id: Exclude<RerankerPreset, "disabled" | "remote-api">;
  nameKey: TranslationKey;
  meta: string;
  descKey: TranslationKey;
}> = [
  {
    id: "jina-reranker-v2-base-int8",
    nameKey: "settings.ai.rerankJinaName",
    meta: "~280MB · 1024 ctx",
    descKey: "settings.ai.rerankJinaDesc",
  },
  {
    id: "bge-reranker-v2-m3-int8",
    nameKey: "settings.ai.rerankBgeName",
    meta: "~570MB · 8192 ctx",
    descKey: "settings.ai.rerankBgeDesc",
  },
];

const LOCAL_ASR_PRESETS: Array<{
  id: Extract<AsrPreset, "sense-voice-small-int8" | "fun-asr-nano-2512-int8">;
  fallbackName: string;
  fallbackSizeMb: number;
  descKey: TranslationKey;
}> = [
  {
    id: "sense-voice-small-int8",
    fallbackName: "SenseVoice-Small (INT8)",
    fallbackSizeMb: 230,
    descKey: "settings.voice.lightDescFallback",
  },
  {
    id: "fun-asr-nano-2512-int8",
    fallbackName: "Fun-ASR-Nano-2512 (INT8)",
    fallbackSizeMb: 1020,
    descKey: "settings.voice.highDescFallback",
  },
];

const ASR_LANGUAGE_OPTIONS: Array<{ value: string; labelKey: TranslationKey }> = [
  { value: "auto", labelKey: "settings.voice.langAuto" },
  { value: "zh", labelKey: "settings.voice.langZh" },
  { value: "en", labelKey: "settings.voice.langEn" },
  { value: "yue", labelKey: "settings.voice.langYue" },
  { value: "ja", labelKey: "settings.voice.langJa" },
  { value: "ko", labelKey: "settings.voice.langKo" },
];

const ROLE_BADGE_KEY: Record<ApiProfileRole, TranslationKey> = {
  llm: "settings.models.roleLlm",
  embedding: "settings.models.roleEmbedding",
  rerank: "settings.models.roleRerank",
  asr: "settings.models.roleAsr",
};

function isHardwareAllowed(check?: ModelHardwareCheck | null): boolean {
  if (!check) return true;
  return check.level !== "blocked" && check.can_download !== false;
}

interface AiModelsTabProps {
  config: GlobalConfig;
  eco: EcosystemStatus | null;
  modelSnapshot: ModelPresetsSnapshot | null;
  onModelSnapshotChange: (snap: ModelPresetsSnapshot | null) => void;
  commitPatch: CommitConfigPatch;
  onModalOpenChange?: (open: boolean) => void;
  expandRequest?: { expandGroup?: SettingsExpandGroup; token: number } | null;
}

export function AiModelsTab({
  config,
  eco,
  modelSnapshot,
  onModelSnapshotChange,
  commitPatch,
  onModalOpenChange,
  expandRequest,
}: AiModelsTabProps) {
  const { t } = useI18n();
  const showNotice = useMoteStore((s) => s.showNotice);

  // ASR store 状态与动作
  const asrPresetsSnapshot = useMoteStore((s) => s.asrPresetsSnapshot);
  const asrDownloading = useMoteStore((s) => s.asrDownloading);
  const asrDownloadingPreset = useMoteStore((s) => s.asrDownloadingPreset);
  const asrDownloadProgress = useMoteStore((s) => s.asrDownloadProgress);
  const asrSmokeTestByPreset = useMoteStore((s) => s.asrSmokeTestByPreset);
  const downloadAsrPreset = useMoteStore((s) => s.downloadAsrPreset);
  const deleteAsrPreset = useMoteStore((s) => s.deleteAsrPreset);
  const smokeTestAsrPreset = useMoteStore((s) => s.smokeTestAsrPreset);

  // Embedding / Rerank / 一键推荐部署跨 Tab 持久化 store 状态与动作
  const storeEmbedSnapshot = useMoteStore((s) => s.embedPresetsSnapshot);
  const setEmbedPresetsSnapshot = useMoteStore((s) => s.setEmbedPresetsSnapshot);
  const rerankerSnapshot = useMoteStore((s) => s.rerankerPresetsSnapshot);
  const refreshRerankerPresets = useMoteStore(
    (s) => s.refreshRerankerPresetsSnapshot,
  );
  const downloadingEmbed = useMoteStore((s) => s.downloadingEmbed);
  const embedProgress = useMoteStore((s) => s.embedProgress);
  const downloadEmbedPreset = useMoteStore((s) => s.downloadEmbedPreset);
  const deleteEmbedPreset = useMoteStore((s) => s.deleteEmbedPreset);
  const downloadingRerank = useMoteStore((s) => s.downloadingRerank);
  const rerankProgress = useMoteStore((s) => s.rerankProgress);
  const downloadRerankerPreset = useMoteStore((s) => s.downloadRerankerPreset);
  const deleteRerankerPreset = useMoteStore((s) => s.deleteRerankerPreset);
  const autoSetup = useMoteStore((s) => s.autoSetup);
  const setAutoSetup = useMoteStore((s) => s.setAutoSetup);

  const [deletingEmbed, setDeletingEmbed] = useState<EmbeddingPreset | null>(
    null,
  );
  const [deletingRerank, setDeletingRerank] = useState<RerankerPreset | null>(
    null,
  );
  const [deletingAsr, setDeletingAsr] = useState<AsrPreset | null>(null);
  const [smokeTestingAsr, setSmokeTestingAsr] = useState<AsrPreset | null>(null);

  const [cautionConfirmKey, setCautionConfirmKey] = useState<string | null>(
    null,
  );
  const [advancedEnginesOpen, setAdvancedEnginesOpen] = useState(false);

  useEffect(() => {
    if (expandRequest?.expandGroup === "advancedEngines") {
      setAdvancedEnginesOpen(true);
    }
  }, [expandRequest]);

  useEffect(() => {
    if (downloadingEmbed || downloadingRerank) {
      setAdvancedEnginesOpen(true);
    }
  }, [downloadingEmbed, downloadingRerank]);

  // API 弹窗与单行快速测速状态
  const [modalState, setModalState] = useState<{
    open: boolean;
    editing: ApiProfile | null;
    defaultRole: ApiProfileRole;
  }>({ open: false, editing: null, defaultRole: "llm" });
  const [testingProfileId, setTestingProfileId] = useState<string | null>(null);
  const [profileHealth, setProfileHealth] = useState<
    Record<string, { ok: boolean; latencyMs?: number | null }>
  >({});

  // 下载源 & ASR 热词本地草稿
  const trimmedMirror = (config.hf_endpoint ?? "").trim();
  const mirrorMode: "cn" | "official" | "custom" = !trimmedMirror
    ? "official"
    : trimmedMirror === "https://hf-mirror.com"
      ? "cn"
      : "custom";
  const [customMirrorOpen, setCustomMirrorOpen] = useState(
    mirrorMode === "custom",
  );
  const [hfDraft, setHfDraft] = useState(trimmedMirror);
  const [hotwords, setHotwords] = useState(config.asr_api_prompt ?? "");

  const skipHfBlurRef = useRef(false);
  const skipHotwordsBlurRef = useRef(false);

  const mountedRef = useRef(true);
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  // 双向同步 SettingsView 的 modelSnapshot 与 store 持久化快照（支持切 Tab 后后台下载完成回传）
  const lastPropModelSnapshotRef = useRef<ModelPresetsSnapshot | null>(
    modelSnapshot,
  );
  useEffect(() => {
    if (modelSnapshot && modelSnapshot !== lastPropModelSnapshotRef.current) {
      lastPropModelSnapshotRef.current = modelSnapshot;
      setEmbedPresetsSnapshot(modelSnapshot);
    } else if (modelSnapshot && !storeEmbedSnapshot) {
      lastPropModelSnapshotRef.current = modelSnapshot;
      setEmbedPresetsSnapshot(modelSnapshot);
    }
  }, [modelSnapshot, storeEmbedSnapshot, setEmbedPresetsSnapshot]);

  useEffect(() => {
    if (storeEmbedSnapshot && storeEmbedSnapshot !== lastPropModelSnapshotRef.current) {
      lastPropModelSnapshotRef.current = storeEmbedSnapshot;
      onModelSnapshotChange(storeEmbedSnapshot);
    }
  }, [storeEmbedSnapshot, onModelSnapshotChange]);

  const effectiveModelSnapshot = storeEmbedSnapshot ?? modelSnapshot;

  useEffect(() => {
    onModalOpenChange?.(modalState.open);
    return () => onModalOpenChange?.(false);
  }, [modalState.open, onModalOpenChange]);

  useEffect(() => {
    setHfDraft((config.hf_endpoint ?? "").trim());
    if (
      (config.hf_endpoint ?? "").trim() &&
      (config.hf_endpoint ?? "").trim() !== "https://hf-mirror.com"
    ) {
      setCustomMirrorOpen(true);
    }
  }, [config.hf_endpoint]);

  useEffect(() => {
    setHotwords(config.asr_api_prompt ?? "");
  }, [config.asr_api_prompt]);

  useEffect(() => {
    void refreshRerankerPresets();
  }, [
    refreshRerankerPresets,
    config.reranker_preset,
    config.reranker_api_base_url,
    config.reranker_api_model,
    config.hf_endpoint,
  ]);

  // 合并后的有效 API 凭据池
  const profiles = useMemo(
    () => resolveEffectiveApiProfiles(config),
    [config],
  );
  const llmProfiles = useMemo(
    () => profiles.filter((p) => p.role === "llm"),
    [profiles],
  );
  const embedProfiles = useMemo(
    () => profiles.filter((p) => p.role === "embedding"),
    [profiles],
  );
  const rerankProfiles = useMemo(
    () => profiles.filter((p) => p.role === "rerank"),
    [profiles],
  );
  const asrProfiles = useMemo(
    () => profiles.filter((p) => p.role === "asr"),
    [profiles],
  );

  const activeLlmProfileId = findActiveProfileId(profiles, "llm", config);
  const activeEmbedProfileId = findActiveProfileId(
    profiles,
    "embedding",
    config,
  );
  const activeRerankProfileId = findActiveProfileId(profiles, "rerank", config);
  const activeAsrProfileId = findActiveProfileId(profiles, "asr", config);

  const snapshotsReady = Boolean(
    effectiveModelSnapshot && rerankerSnapshot && asrPresetsSnapshot,
  );

  const hardware =
    effectiveModelSnapshot?.hardware ??
    rerankerSnapshot?.hardware ??
    asrPresetsSnapshot?.hardware ??
    null;

  const hardwareLabel = useMemo(() => {
    if (!hardware) return "";
    const mem =
      hardware.total_memory_gb > 0
        ? `${
            hardware.total_memory_gb % 1 === 0
              ? hardware.total_memory_gb.toFixed(0)
              : hardware.total_memory_gb.toFixed(1)
          }GB`
        : "";
    const cpu = hardware.cpu_brand || hardware.arch || "";
    return [cpu, mem].filter(Boolean).join(" · ");
  }, [hardware]);

  // 当前各槽位下拉框的值
  const llmSelectValue = activeLlmProfileId ?? "none";
  const embedSelectValue = activeEmbedProfileId
    ? `api::${activeEmbedProfileId}`
    : config.embedding_preset === "lexical-only"
      ? "lexical"
      : `local::${config.embedding_preset}`;
  const rerankSelectValue =
    config.reranker_preset === "remote-api" && activeRerankProfileId
      ? `api::${activeRerankProfileId}`
      : !config.reranker_preset || config.reranker_preset === "disabled"
        ? "disabled"
        : config.reranker_preset === "remote-api"
          ? "disabled"
          : `local::${config.reranker_preset}`;
  const asrPreset = config.asr_preset ?? "sense-voice-small-int8";
  const asrSelectValue =
    asrPreset === "remote-api" && activeAsrProfileId
      ? `api::${activeAsrProfileId}`
      : asrPreset === "disabled"
        ? "disabled"
        : asrPreset === "remote-api"
          ? "remote-unconfigured"
          : `local::${asrPreset}`;

  const currentLocalEmbed = embedSelectValue.startsWith("local::")
    ? LOCAL_EMBED_PRESETS.find((p) => p.id === embedSelectValue.slice(7)) ?? null
    : null;
  const currentLocalRerank = rerankSelectValue.startsWith("local::")
    ? LOCAL_RERANK_PRESETS.find((p) => p.id === rerankSelectValue.slice(7)) ??
      null
    : null;
  const currentLocalAsr = asrSelectValue.startsWith("local::")
    ? LOCAL_ASR_PRESETS.find((p) => p.id === asrSelectValue.slice(7)) ?? null
    : null;

  // ========== API 凭据池 CRUD 与单行测速 ==========

  const openModal = (
    editing: ApiProfile | null,
    defaultRole: ApiProfileRole = "llm",
  ) => {
    setModalState({ open: true, editing, defaultRole });
  };

  const handleSaveProfile = async (
    nextProfile: ApiProfile,
    opts: { isNew: boolean; latencyMs?: number | null },
  ): Promise<boolean> => {
    const existingList = resolveEffectiveApiProfiles(config);
    const prev = existingList.find((p) => p.id === nextProfile.id);

    // 将所有 legacy-*（含正在编辑的项）归一化为正式稳定 ID，绝不把 legacy-* 持久化进 api_profiles
    const usedIds = new Set(
      existingList
        .filter((p) => !p.id.startsWith("legacy-"))
        .map((p) => p.id),
    );
    const legacyIdMap: Record<string, string> = {};
    const finalId = nextProfile.id.startsWith("legacy-")
      ? makeStableMigratedId(nextProfile.role, usedIds)
      : nextProfile.id;
    if (prev && prev.id !== finalId) {
      legacyIdMap[prev.id] = finalId;
    }
    usedIds.add(finalId);
    const finalProfile: ApiProfile = { ...nextProfile, id: finalId };

    const normalizedExisting = existingList.map((p) => {
      if (prev && p.id === prev.id) return finalProfile;
      if (p.id.startsWith("legacy-")) {
        const migratedId = makeStableMigratedId(p.role, usedIds);
        legacyIdMap[p.id] = migratedId;
        return { ...p, id: migratedId };
      }
      return p;
    });
    const updatedList = prev
      ? normalizedExisting
      : [...normalizedExisting, finalProfile];

    const patch: Partial<GlobalConfig> = { api_profiles: updatedList };

    const wasActivePrev =
      Boolean(prev) &&
      ((prev!.role === "llm" && activeLlmProfileId === prev!.id) ||
        (prev!.role === "embedding" && activeEmbedProfileId === prev!.id) ||
        (prev!.role === "rerank" && activeRerankProfileId === prev!.id) ||
        (prev!.role === "asr" && activeAsrProfileId === prev!.id));

    // 新建接口直接激活至对应槽位；编辑正在使用的接口同步更新生效字段
    if (opts.isNew || wasActivePrev) {
      if (prev && prev.role !== finalProfile.role && wasActivePrev) {
        Object.assign(
          patch,
          buildClearSlotFieldsPatch(prev.role, { resetPreset: true }),
        );
      }
      Object.assign(patch, buildSlotPatchForProfile(finalProfile));
    }

    // 编辑 legacy-* 或旧单槽映射项但原单槽未被新 Profile 覆盖时，清空旧单槽残留防幽灵分裂
    const prevSlotOverwrittenByNext =
      (opts.isNew || wasActivePrev) && prev?.role === finalProfile.role;
    if (prev && !prevSlotOverwrittenByNext) {
      const prevSlot = getLegacySlotForRole(config, prev.role);
      const prevMatchedSlot =
        Boolean(prevSlot.base_url?.trim() && prevSlot.model?.trim()) &&
        sameProfileSlot(prev, prevSlot);
      const updatedHasSameSlot = updatedList.some(
        (p) => p.role === prev.role && sameProfileSlot(p, prevSlot),
      );
      if (
        prev.id.startsWith("legacy-") ||
        (prevMatchedSlot && !updatedHasSameSlot)
      ) {
        Object.assign(
          patch,
          buildClearSlotFieldsPatch(prev.role, {
            resetPreset: wasActivePrev && prev.role !== finalProfile.role,
          }),
        );
      }
    }

    // 同步未改动槽位若原本指向被顺带迁移的其他 legacy-*
    const roleActivePairs: Array<{
      role: ApiProfileRole;
      activeId: string | null;
      key:
        | "active_llm_profile_id"
        | "active_embedding_profile_id"
        | "active_rerank_profile_id"
        | "active_asr_profile_id";
    }> = [
      { role: "llm", activeId: activeLlmProfileId, key: "active_llm_profile_id" },
      {
        role: "embedding",
        activeId: activeEmbedProfileId,
        key: "active_embedding_profile_id",
      },
      {
        role: "rerank",
        activeId: activeRerankProfileId,
        key: "active_rerank_profile_id",
      },
      { role: "asr", activeId: activeAsrProfileId, key: "active_asr_profile_id" },
    ];
    for (const item of roleActivePairs) {
      if (patch[item.key] !== undefined) continue;
      if (item.activeId && legacyIdMap[item.activeId]) {
        patch[item.key] = legacyIdMap[item.activeId];
      }
    }

    const connectionChanged =
      Boolean(prev) &&
      (prev!.role !== finalProfile.role ||
        prev!.base_url.trim() !== finalProfile.base_url.trim() ||
        (prev!.api_key ?? "").trim() !== (finalProfile.api_key ?? "").trim() ||
        prev!.model.trim() !== finalProfile.model.trim());

    const ok = await commitPatch(patch, {
      refreshModels:
        finalProfile.role === "embedding" || prev?.role === "embedding",
    });
    if (ok) {
      setProfileHealth((h) => {
        const next = { ...h };
        const prevHealth = prev ? next[prev.id] : undefined;
        if (prev && prev.id !== finalProfile.id) {
          delete next[prev.id];
        }
        if (opts.latencyMs !== null && opts.latencyMs !== undefined) {
          next[finalProfile.id] = { ok: true, latencyMs: opts.latencyMs };
        } else if (connectionChanged) {
          delete next[finalProfile.id];
        } else if (prev && prev.id !== finalProfile.id && prevHealth) {
          next[finalProfile.id] = prevHealth;
        }
        return next;
      });
      if (finalProfile.role === "rerank" || prev?.role === "rerank") {
        await refreshRerankerPresets();
      }
    }
    return ok;
  };

  const handleDeleteProfile = async (id: string): Promise<boolean> => {
    const existingList = resolveEffectiveApiProfiles(config);
    const target = existingList.find((p) => p.id === id);
    const remainingRaw = existingList.filter((p) => p.id !== id);

    // 剩余池中如有其他尚未落盘的 legacy-*，一并归一化为稳定 ID
    const usedIds = new Set(
      remainingRaw
        .filter((p) => !p.id.startsWith("legacy-"))
        .map((p) => p.id),
    );
    const legacyIdMap: Record<string, string> = {};
    const updatedList = remainingRaw.map((p) => {
      if (!p.id.startsWith("legacy-")) return p;
      const migratedId = makeStableMigratedId(p.role, usedIds);
      legacyIdMap[p.id] = migratedId;
      return { ...p, id: migratedId };
    });

    const patch: Partial<GlobalConfig> = { api_profiles: updatedList };

    if (target) {
      const isActive =
        (target.role === "llm" && activeLlmProfileId === id) ||
        (target.role === "embedding" && activeEmbedProfileId === id) ||
        (target.role === "rerank" && activeRerankProfileId === id) ||
        (target.role === "asr" && activeAsrProfileId === id);

      if (isActive) {
        if (target.role === "llm") {
          const nextLlm = updatedList.find((p) => p.role === "llm");
          if (nextLlm) {
            Object.assign(patch, buildSlotPatchForProfile(nextLlm));
          } else {
            Object.assign(patch, buildClearSlotFieldsPatch("llm"));
          }
        } else if (target.role === "embedding") {
          Object.assign(patch, buildClearSlotFieldsPatch("embedding"));
        } else if (target.role === "rerank") {
          Object.assign(
            patch,
            buildClearSlotFieldsPatch("rerank", { resetPreset: true }),
          );
        } else {
          Object.assign(
            patch,
            buildClearSlotFieldsPatch("asr", { resetPreset: true }),
          );
        }
      } else {
        // 即使未激活，只要删的是 legacy-* 或匹配旧单槽字段且剩余池中无同款，必须清空旧单槽防止幽灵复活
        const slot = getLegacySlotForRole(config, target.role);
        const matchesLegacySlot =
          Boolean(slot.base_url?.trim() && slot.model?.trim()) &&
          sameProfileSlot(target, slot);
        const remainingHasSameSlot = updatedList.some(
          (p) => p.role === target.role && sameProfileSlot(p, slot),
        );
        if (
          id.startsWith("legacy-") ||
          (matchesLegacySlot && !remainingHasSameSlot)
        ) {
          Object.assign(
            patch,
            buildClearSlotFieldsPatch(target.role, { resetPreset: false }),
          );
        }
      }
    }

    // 同步未改动槽位若原本指向被顺带迁移的其他 legacy-*
    const roleActivePairs: Array<{
      activeId: string | null;
      key:
        | "active_llm_profile_id"
        | "active_embedding_profile_id"
        | "active_rerank_profile_id"
        | "active_asr_profile_id";
    }> = [
      { activeId: activeLlmProfileId, key: "active_llm_profile_id" },
      { activeId: activeEmbedProfileId, key: "active_embedding_profile_id" },
      { activeId: activeRerankProfileId, key: "active_rerank_profile_id" },
      { activeId: activeAsrProfileId, key: "active_asr_profile_id" },
    ];
    for (const item of roleActivePairs) {
      if (patch[item.key] !== undefined) continue;
      if (item.activeId && legacyIdMap[item.activeId]) {
        patch[item.key] = legacyIdMap[item.activeId];
      }
    }

    const ok = await commitPatch(patch, {
      refreshModels: target?.role === "embedding",
    });
    if (ok) {
      setProfileHealth((h) => {
        if (!(id in h)) return h;
        const next = { ...h };
        delete next[id];
        return next;
      });
      if (target?.role === "rerank") {
        await refreshRerankerPresets();
      }
    }
    return ok;
  };

  const handleQuickTestProfile = async (p: ApiProfile) => {
    if (testingProfileId) return;
    setTestingProfileId(p.id);
    try {
      const res = await testApiProfileConnection(p);
      setProfileHealth((h) => ({
        ...h,
        [p.id]: { ok: res.ok, latencyMs: res.latency_ms },
      }));
      showNotice(
        res.ok
          ? p.role === "asr"
            ? `${p.name}: ${res.message || t("settings.ai.connSuccessShort")} · ${res.latency_ms}ms`
            : `${p.name}: ${res.message || t("settings.ai.connSuccess", { ms: res.latency_ms })}`
          : res.message || t("settings.ai.connFailed"),
      );
    } catch (err) {
      setProfileHealth((h) => ({ ...h, [p.id]: { ok: false } }));
      showNotice(err instanceof Error ? err.message : String(err));
    } finally {
      if (mountedRef.current) setTestingProfileId(null);
    }
  };

  // ========== 四行模型分配下拉切换 ==========

  const resolveProfileAfterMigration = (target: ApiProfile): ApiProfile => {
    const migrated = materializeLegacyProfiles(config);
    if (!migrated.changed) return target;
    const mappedId = migrated.idMap[target.id] ?? target.id;
    return migrated.profiles.find((p) => p.id === mappedId) ?? target;
  };

  const handleSelectLlm = async (val: string) => {
    if (val === "__new_llm__") {
      openModal(null, "llm");
      return;
    }
    if (val === "none") {
      await commitPatch(
        withPreservedLegacyProfiles(config, {
          llm_base_url: null,
          llm_api_key: null,
          llm_model: null,
          active_llm_profile_id: null,
        }),
      );
      return;
    }
    const target = llmProfiles.find((p) => p.id === val);
    if (!target) return;
    const resolved = resolveProfileAfterMigration(target);
    await commitPatch(
      withPreservedLegacyProfiles(config, buildSlotPatchForProfile(resolved)),
    );
  };

  const handleSelectEmbed = async (val: string) => {
    if (val === "__new_embedding__") {
      openModal(null, "embedding");
      return;
    }
    setCautionConfirmKey(null);
    if (val === "lexical") {
      await commitPatch(
        withPreservedLegacyProfiles(config, {
          embedding_preset: "lexical-only",
          embedding_base_url: null,
          embedding_api_key: null,
          embedding_api_model: null,
          active_embedding_profile_id: null,
        }),
        { refreshModels: true },
      );
      return;
    }
    if (val.startsWith("local::")) {
      const preset = val.slice(7) as EmbeddingPreset;
      await commitPatch(
        withPreservedLegacyProfiles(config, {
          embedding_preset: preset,
          embedding_base_url: null,
          embedding_api_key: null,
          embedding_api_model: null,
          active_embedding_profile_id: null,
        }),
        { refreshModels: true },
      );
      return;
    }
    if (val.startsWith("api::")) {
      const target = embedProfiles.find((p) => p.id === val.slice(5));
      if (!target) return;
      const resolved = resolveProfileAfterMigration(target);
      await commitPatch(
        withPreservedLegacyProfiles(config, buildSlotPatchForProfile(resolved)),
        { refreshModels: true },
      );
    }
  };

  const handleSelectRerank = async (val: string) => {
    if (val === "__new_rerank__") {
      openModal(null, "rerank");
      return;
    }
    setCautionConfirmKey(null);
    if (val === "disabled") {
      await commitPatch(
        withPreservedLegacyProfiles(config, {
          reranker_preset: "disabled",
          active_rerank_profile_id: null,
        }),
      );
      await refreshRerankerPresets();
      return;
    }
    if (val.startsWith("local::")) {
      const preset = val.slice(7) as RerankerPreset;
      await commitPatch(
        withPreservedLegacyProfiles(config, {
          reranker_preset: preset,
          active_rerank_profile_id: null,
        }),
      );
      await refreshRerankerPresets();
      return;
    }
    if (val.startsWith("api::")) {
      const target = rerankProfiles.find((p) => p.id === val.slice(5));
      if (!target) return;
      const resolved = resolveProfileAfterMigration(target);
      await commitPatch(
        withPreservedLegacyProfiles(config, buildSlotPatchForProfile(resolved)),
      );
      await refreshRerankerPresets();
    }
  };

  const handleSelectAsr = async (val: string) => {
    if (val === "__new_asr__") {
      openModal(null, "asr");
      return;
    }
    setCautionConfirmKey(null);
    if (val === "disabled") {
      await commitPatch(
        withPreservedLegacyProfiles(config, {
          asr_preset: "disabled",
          active_asr_profile_id: null,
        }),
      );
      return;
    }
    if (val.startsWith("local::")) {
      const preset = val.slice(7) as AsrPreset;
      await commitPatch(
        withPreservedLegacyProfiles(config, {
          asr_preset: preset,
          active_asr_profile_id: null,
        }),
      );
      return;
    }
    if (val.startsWith("api::")) {
      const target = asrProfiles.find((p) => p.id === val.slice(5));
      if (!target) return;
      const resolved = resolveProfileAfterMigration(target);
      await commitPatch(
        withPreservedLegacyProfiles(config, buildSlotPatchForProfile(resolved)),
      );
    }
  };

  // ========== 本地模型下载、清理与自检 ==========

  const handleDownloadEmbed = async (
    preset: EmbeddingPreset,
    check?: ModelHardwareCheck,
    force = false,
  ): Promise<boolean> => {
    if (useMoteStore.getState().downloadingEmbed) return false;
    if (check?.level === "blocked" || check?.can_download === false) {
      showNotice(check.headline || t("settings.model.hwBlockedNotice"));
      return false;
    }
    if (!force && (check?.level === "caution" || check?.requires_confirmation)) {
      setCautionConfirmKey(`embed:${preset}`);
      return false;
    }
    setCautionConfirmKey(null);
    const updated = await downloadEmbedPreset(preset, { force });
    if (updated && mountedRef.current) {
      lastPropModelSnapshotRef.current = updated;
      onModelSnapshotChange(updated);
    }
    return Boolean(updated);
  };

  const handleDeleteEmbed = async (preset: EmbeddingPreset) => {
    if (deletingEmbed || downloadingEmbed) return;
    setDeletingEmbed(preset);
    try {
      const updated = await deleteEmbedPreset(preset);
      if (updated && mountedRef.current) {
        lastPropModelSnapshotRef.current = updated;
        onModelSnapshotChange(updated);
      }
    } finally {
      if (mountedRef.current) setDeletingEmbed(null);
    }
  };

  const handleDownloadRerank = async (
    preset: RerankerPreset,
    check?: ModelHardwareCheck,
    force = false,
  ): Promise<boolean> => {
    if (useMoteStore.getState().downloadingRerank) return false;
    if (check?.level === "blocked" || check?.can_download === false) {
      showNotice(check.headline || t("settings.model.hwBlockedNotice"));
      return false;
    }
    if (!force && (check?.level === "caution" || check?.requires_confirmation)) {
      setCautionConfirmKey(`rerank:${preset}`);
      return false;
    }
    setCautionConfirmKey(null);
    const updated = await downloadRerankerPreset(preset, { force });
    return Boolean(updated);
  };

  const handleDeleteRerank = async (preset: RerankerPreset) => {
    if (deletingRerank || downloadingRerank) return;
    setDeletingRerank(preset);
    try {
      await deleteRerankerPreset(preset);
    } finally {
      if (mountedRef.current) setDeletingRerank(null);
    }
  };

  const handleDownloadAsr = async (
    preset: AsrPreset,
    check?: ModelHardwareCheck,
    force = false,
  ): Promise<boolean> => {
    if (useMoteStore.getState().asrDownloading) return false;
    if (check?.level === "blocked" || check?.can_download === false) {
      showNotice(check.headline || t("settings.voice.hwUnsupportedNotice"));
      return false;
    }
    if (!force && (check?.level === "caution" || check?.requires_confirmation)) {
      setCautionConfirmKey(`asr:${preset}`);
      return false;
    }
    setCautionConfirmKey(null);
    const res = await downloadAsrPreset(preset, { force });
    return Boolean(res);
  };

  const handleDeleteAsr = async (preset: AsrPreset) => {
    if (deletingAsr || asrDownloading) return;
    setDeletingAsr(preset);
    try {
      await deleteAsrPreset(preset);
    } finally {
      if (mountedRef.current) setDeletingAsr(null);
    }
  };

  const handleSmokeTestAsr = async (preset: AsrPreset) => {
    if (smokeTestingAsr || asrDownloading) return;
    setSmokeTestingAsr(preset);
    try {
      await smokeTestAsrPreset(preset);
    } finally {
      if (mountedRef.current) setSmokeTestingAsr(null);
    }
  };

  // ========== 一键「推荐配置」与「恢复默认」 ==========

  const pickRecommendedPresets = () => {
    const embedCandidates = (effectiveModelSnapshot?.presets ?? []).filter(
      (p) => p.preset !== "lexical-only" && isHardwareAllowed(p.hardware_check),
    );
    const recEmbedInfo =
      embedCandidates.find((p) => p.hardware_check?.is_default_pick) ??
      embedCandidates.find((p) => p.hardware_check?.level === "recommended") ??
      embedCandidates.find((p) => p.preset === "bge-small-zh-v15-int8") ??
      embedCandidates[0] ??
      null;
    const embedPreset: EmbeddingPreset = recEmbedInfo?.preset ?? "lexical-only";

    const rerankCandidates = (rerankerSnapshot?.presets ?? []).filter(
      (p) =>
        p.preset !== "disabled" &&
        p.preset !== "remote-api" &&
        isHardwareAllowed(p.hardware_check),
    );
    const recRerankInfo =
      rerankCandidates.find((p) => p.hardware_check?.is_default_pick) ??
      rerankCandidates.find((p) => p.hardware_check?.level === "recommended") ??
      null;
    const rerankPreset: RerankerPreset = recRerankInfo?.preset ?? "disabled";

    const asrCandidates = (asrPresetsSnapshot?.presets ?? []).filter(
      (p) =>
        p.preset !== "disabled" &&
        p.preset !== "remote-api" &&
        isHardwareAllowed(p.hardware_check),
    );
    const recAsrInfo =
      asrCandidates.find((p) => p.hardware_check?.is_default_pick) ??
      asrCandidates.find((p) => p.hardware_check?.level === "recommended") ??
      asrCandidates.find((p) => p.preset === "sense-voice-small-int8") ??
      asrCandidates[0] ??
      null;
    const recAsrPreset: AsrPreset = recAsrInfo?.preset ?? "disabled";

    return { embedPreset, rerankPreset, recAsrPreset };
  };

  const handleRecommendedSetup = async () => {
    const storeNow = useMoteStore.getState();
    if (
      !snapshotsReady ||
      storeNow.autoSetup?.running ||
      storeNow.downloadingEmbed ||
      storeNow.downloadingRerank ||
      storeNow.asrDownloading
    ) {
      return;
    }

    const initialConfig = config;
    const { embedPreset, rerankPreset, recAsrPreset } =
      pickRecommendedPresets();

    const embedInfo = effectiveModelSnapshot?.presets.find(
      (p) => p.preset === embedPreset,
    );
    const rerankInfo = rerankerSnapshot?.presets.find(
      (p) => p.preset === rerankPreset,
    );
    const asrInfo = asrPresetsSnapshot?.presets.find(
      (p) => p.preset === recAsrPreset,
    );

    const embedMeta = LOCAL_EMBED_PRESETS.find((p) => p.id === embedPreset);
    const rerankMeta = LOCAL_RERANK_PRESETS.find((p) => p.id === rerankPreset);
    const asrMeta = LOCAL_ASR_PRESETS.find((p) => p.id === recAsrPreset);

    const needEmbedDownload =
      embedPreset !== "lexical-only" &&
      !embedInfo?.downloaded &&
      isHardwareAllowed(embedInfo?.hardware_check);
    const needRerankDownload =
      rerankPreset !== "disabled" &&
      !rerankInfo?.downloaded &&
      isHardwareAllowed(rerankInfo?.hardware_check);
    const needAsrDownload =
      recAsrPreset !== "disabled" &&
      !asrInfo?.downloaded &&
      isHardwareAllowed(asrInfo?.hardware_check);

    const steps: AutoSetupStep[] = [
      ...(embedPreset !== "lexical-only"
        ? [
            {
              key: "embed" as const,
              label: t("settings.models.stepEmbedPrefix", {
                name: embedMeta?.name ?? embedPreset,
              }),
              status: embedInfo?.downloaded
                ? ("done" as const)
                : ("pending" as const),
              pct: embedInfo?.downloaded ? 100 : 0,
            },
          ]
        : []),
      ...(rerankPreset !== "disabled"
        ? [
            {
              key: "rerank" as const,
              label: t("settings.models.stepRerankPrefix", {
                name: rerankMeta ? t(rerankMeta.nameKey) : rerankPreset,
              }),
              status: rerankInfo?.downloaded
                ? ("done" as const)
                : ("pending" as const),
              pct: rerankInfo?.downloaded ? 100 : 0,
            },
          ]
        : []),
      ...(recAsrPreset !== "disabled"
        ? [
            {
              key: "asr" as const,
              label: t("settings.models.stepAsrPrefix", {
                name:
                  asrInfo?.display_name ?? asrMeta?.fallbackName ?? recAsrPreset,
              }),
              status: asrInfo?.downloaded
                ? ("done" as const)
                : ("pending" as const),
              pct: asrInfo?.downloaded ? 100 : 0,
            },
          ]
        : []),
    ];

    const updateStep = (
      key: AutoSetupStep["key"],
      patch: Partial<AutoSetupStep>,
    ) => {
      useMoteStore.getState().setAutoSetup((prev) =>
        prev
          ? {
              ...prev,
              steps: prev.steps.map((s) =>
                s.key === key ? { ...s, ...patch } : s,
              ),
            }
          : prev,
      );
    };

    let embedReady =
      embedPreset === "lexical-only" || Boolean(embedInfo?.downloaded);
    let rerankReady =
      rerankPreset === "disabled" || Boolean(rerankInfo?.downloaded);
    let asrReady =
      recAsrPreset === "disabled" || Boolean(asrInfo?.downloaded);

    const hasDownloads =
      needEmbedDownload || needRerankDownload || needAsrDownload;
    if (hasDownloads) {
      setAutoSetup({ running: true, done: false, steps });

      // 1. 先下载缺失的语义向量模型（下载失败时不破坏用户现有可用配置）
      if (needEmbedDownload) {
        updateStep("embed", { status: "downloading", pct: 0 });
        const ok = await handleDownloadEmbed(
          embedPreset,
          embedInfo?.hardware_check,
          true,
        );
        if (ok) embedReady = true;
        updateStep("embed", {
          status: ok ? "done" : "failed",
          pct: ok ? 100 : 0,
        });
      }

      // 2. 问答重排（仅当硬件推荐开启本地重排时下载）
      if (needRerankDownload) {
        updateStep("rerank", { status: "downloading", pct: 0 });
        const ok = await handleDownloadRerank(
          rerankPreset,
          rerankInfo?.hardware_check,
          true,
        );
        if (ok) rerankReady = true;
        updateStep("rerank", {
          status: ok ? "done" : "failed",
          pct: ok ? 100 : 0,
        });
      }

      // 3. 语音转写 ASR
      if (needAsrDownload) {
        updateStep("asr", { status: "downloading", pct: 0 });
        const ok = await handleDownloadAsr(
          recAsrPreset,
          asrInfo?.hardware_check,
          true,
        );
        if (ok) asrReady = true;
        updateStep("asr", {
          status: ok ? "done" : "failed",
          pct: ok ? 100 : 0,
        });
      }
    }

    // 统一切换已就绪的推荐档位，并保留老单槽凭据进 api_profiles
    const slotPatch: Partial<GlobalConfig> = {};
    if (embedReady) {
      slotPatch.embedding_preset = embedPreset;
      slotPatch.embedding_base_url = null;
      slotPatch.embedding_api_key = null;
      slotPatch.embedding_api_model = null;
      slotPatch.active_embedding_profile_id = null;
    }
    if (rerankReady) {
      slotPatch.reranker_preset = rerankPreset;
      slotPatch.active_rerank_profile_id = null;
    }
    if (asrReady) {
      slotPatch.asr_preset = recAsrPreset;
      slotPatch.active_asr_profile_id = null;
    }

    if (Object.keys(slotPatch).length > 0) {
      const latestCfg = useMoteStore.getState().config ?? initialConfig;
      const initialMigrated = materializeLegacyProfiles(initialConfig);
      const latestMigrated = materializeLegacyProfiles(latestCfg);
      let finalPatch = withPreservedLegacyProfiles(latestCfg, slotPatch);

      if (initialMigrated.changed) {
        const mergedProfiles: ApiProfile[] = [
          ...(finalPatch.api_profiles ?? latestMigrated.profiles),
        ];
        const usedIds = new Set(mergedProfiles.map((p) => p.id));
        for (const p of initialMigrated.profiles) {
          const exists = mergedProfiles.some(
            (existing) =>
              existing.role === p.role && sameProfileSlot(existing, p),
          );
          if (!exists) {
            const safeId = usedIds.has(p.id)
              ? makeStableMigratedId(p.role, usedIds)
              : p.id;
            usedIds.add(safeId);
            mergedProfiles.push({ ...p, id: safeId });
          }
        }
        finalPatch = { ...finalPatch, api_profiles: mergedProfiles };
      }

      if (mountedRef.current) {
        await commitPatch(finalPatch, { refreshModels: embedReady });
      } else {
        try {
          await useMoteStore.getState().patchConfig(finalPatch);
        } catch (err) {
          useMoteStore
            .getState()
            .showNotice(
              err instanceof Error
                ? err.message
                : t("settings.saveFailed"),
            );
        }
      }
      if (rerankReady) {
        await useMoteStore.getState().refreshRerankerPresetsSnapshot();
      }
    }

    if (hasDownloads) {
      useMoteStore
        .getState()
        .setAutoSetup((prev) =>
          prev ? { ...prev, running: false, done: true } : prev,
        );
    } else if (steps.length > 0) {
      setAutoSetup({ running: false, done: true, steps });
    } else {
      showNotice(t("settings.models.autoSetupDone"));
    }
  };

  const handleResetDefaults = async () => {
    const storeNow = useMoteStore.getState();
    if (
      !snapshotsReady ||
      storeNow.autoSetup?.running ||
      storeNow.downloadingEmbed ||
      storeNow.downloadingRerank ||
      storeNow.asrDownloading
    ) {
      return;
    }
    const { embedPreset, recAsrPreset } = pickRecommendedPresets();
    setAutoSetup(null);
    setCautionConfirmKey(null);
    setCustomMirrorOpen(false);
    const patch = withPreservedLegacyProfiles(config, {
      embedding_preset: embedPreset,
      embedding_base_url: null,
      embedding_api_key: null,
      embedding_api_model: null,
      active_embedding_profile_id: null,
      reranker_preset: "disabled",
      active_rerank_profile_id: null,
      asr_preset: recAsrPreset,
      active_asr_profile_id: null,
      asr_language: "auto",
      hf_endpoint: null,
    });
    const ok = await commitPatch(patch, { refreshModels: true });
    if (ok) {
      await refreshRerankerPresets();
      showNotice(t("settings.models.resetDefaultsDone"));
    }
  };

  const handleMirrorModeChange = async (mode: "cn" | "official" | "custom") => {
    if (mode === "cn") {
      setCustomMirrorOpen(false);
      await commitPatch({ hf_endpoint: "https://hf-mirror.com" });
    } else if (mode === "official") {
      setCustomMirrorOpen(false);
      await commitPatch({ hf_endpoint: null });
    } else {
      setCustomMirrorOpen(true);
    }
  };

  const commitCustomMirror = async () => {
    const next = hfDraft.trim() || null;
    if (next === ((config.hf_endpoint ?? "").trim() || null)) return;
    await commitPatch({ hf_endpoint: next });
  };

  const commitHotwords = async () => {
    const next = hotwords.trim() || null;
    if (next === ((config.asr_api_prompt ?? "").trim() || null)) return;
    await commitPatch({ asr_api_prompt: next });
  };

  // ========== 渲染统一本地模型状态条 ==========

  const renderLocalStatusBar = (opts: {
    kind: "embed" | "rerank" | "asr";
    id: string;
    meta: string;
    desc: string;
    downloaded: boolean;
    localSizeBytes?: number | null;
    check?: ModelHardwareCheck;
    isDownloading: boolean;
    downloadPct: number;
    downloadMessage?: string | null;
    isDeleting: boolean;
    onDownload: (force?: boolean) => void;
    onDelete: () => void;
  }) => {
    const tier = getHardwareTierDisplay(opts.check, t);
    const blocked = tier.level === "blocked";
    const confirmKey = `${opts.kind}:${opts.id}`;
    const confirming = cautionConfirmKey === confirmKey;
    const tooltip = opts.check
      ? formatHardwareCheckTooltip(opts.check, hardware, t)
      : undefined;
    const peakText =
      opts.check && opts.check.estimated_peak_mb > 0
        ? t("settings.models.hwPeakShort", {
            peak: formatPeakMemoryShort(opts.check.estimated_peak_mb),
          })
        : null;
    const smoke =
      opts.kind === "asr" ? asrSmokeTestByPreset[opts.id as AsrPreset] : null;
    const smokeBusy = opts.kind === "asr" && smokeTestingAsr === opts.id;

    if (opts.isDownloading) {
      const pct = Math.max(3, Math.min(100, opts.downloadPct));
      return (
        <div className="mt-2.5 space-y-1.5 rounded-lg border border-[var(--mote-border)] bg-[var(--mote-paper)] px-3 py-2">
          <div className="flex items-center justify-between gap-2 text-[11.5px]">
            <span className="truncate text-[var(--mote-text-muted)]">
              {opts.downloadMessage || t("settings.ai.downloading")}
            </span>
            <span className="shrink-0 font-mono tabular-nums text-[var(--mote-text)]">
              {pct.toFixed(0)}%
            </span>
          </div>
          <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--mote-border)]">
            <div
              className="h-full origin-left rounded-full bg-[var(--mote-accent)] transition-transform duration-150"
              style={{ transform: `scaleX(${pct / 100})` }}
            />
          </div>
        </div>
      );
    }

    if (confirming) {
      return (
        <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-500/35 bg-amber-500/[0.09] px-3 py-2 text-[11.5px]">
          <span className="text-amber-800 dark:text-amber-200">
            {opts.check?.estimated_peak_mb
              ? t("settings.model.cautionConfirmPrompt", {
                  peak: formatPeakMemoryShort(opts.check.estimated_peak_mb),
                })
              : t("settings.voice.highCautionConfirm")}
          </span>
          <div className="flex shrink-0 items-center gap-1.5">
            <button
              type="button"
              onClick={() => setCautionConfirmKey(null)}
              className="rounded-md px-2 py-0.5 text-[11px] text-[var(--mote-text-secondary)] hover:bg-[var(--mote-hover)]"
            >
              {t("common.cancel")}
            </button>
            <button
              type="button"
              onClick={() => opts.onDownload(true)}
              className="rounded-md bg-amber-600 px-2.5 py-0.5 text-[11px] font-medium text-white hover:bg-amber-700"
            >
              {t("settings.voice.confirmContinueDownload")}
            </button>
          </div>
        </div>
      );
    }

    if (opts.downloaded) {
      return (
        <div className="mt-2 space-y-1.5">
          <div className="flex items-center justify-between gap-2 text-[11.5px] text-[var(--mote-text-muted)]">
            <div className="flex min-w-0 items-center gap-2" title={tooltip}>
              <span
                className={`h-1.5 w-1.5 shrink-0 rounded-full ${tier.dotClass}`}
              />
              <span className="truncate">
                <span className={`font-medium ${tier.textClass}`}>
                  {tier.label}
                </span>
                {" · "}
                {t("settings.ai.readySize", {
                  size: formatBytesMb(opts.localSizeBytes),
                })}
                {" · "}
                {opts.desc}
              </span>
            </div>
            <div className="flex shrink-0 items-center gap-0.5">
              {opts.kind === "asr" && (
                <button
                  type="button"
                  disabled={smokeBusy || asrDownloading}
                  onClick={() => void handleSmokeTestAsr(opts.id as AsrPreset)}
                  title={t("settings.voice.smokeTestTooltip")}
                  aria-label={t("settings.voice.smokeTest")}
                  className="rounded-md p-1 text-[var(--mote-text-muted)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)] disabled:opacity-50"
                >
                  <Activity
                    className={`h-3.5 w-3.5 ${smokeBusy ? "animate-pulse text-[var(--mote-accent)]" : ""}`}
                  />
                </button>
              )}
              <button
                type="button"
                disabled={opts.isDeleting}
                onClick={opts.onDelete}
                title={t("settings.ai.clearCacheTooltip")}
                aria-label={t("settings.ai.clearCache")}
                className="rounded-md p-1 text-[var(--mote-text-muted)] transition-colors hover:bg-[var(--mote-danger-soft)] hover:text-[var(--mote-danger)] disabled:opacity-50"
              >
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          {smoke && (
            <div
              className={`rounded-lg border px-2.5 py-1 text-[11px] ${
                smoke.ok
                  ? "border-emerald-500/25 bg-emerald-500/[0.06] text-emerald-700 dark:text-emerald-300"
                  : "border-red-500/30 bg-red-500/[0.07] text-red-600 dark:text-red-400"
              }`}
            >
              {smoke.ok
                ? t("settings.voice.smokePass", {
                    load: smoke.load_ms,
                    infer: smoke.infer_ms,
                    rtf: smoke.rtf.toFixed(3),
                  })
                : t("settings.voice.smokeFail", {
                    msg: smoke.message || t("settings.voice.modelLoadFailed"),
                  })}
            </div>
          )}
        </div>
      );
    }

    return (
      <div
        className={`mt-2.5 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-dashed px-3 py-2 text-[11.5px] ${
          blocked
            ? "border-red-500/35 bg-red-500/[0.04]"
            : "border-[var(--mote-border)] bg-[var(--mote-paper)]/65"
        }`}
      >
        <div className="min-w-0 flex-1" title={tooltip}>
          <div className="flex flex-wrap items-center gap-1.5">
            <span
              className={`h-1.5 w-1.5 shrink-0 rounded-full ${tier.dotClass}`}
            />
            <span className={`font-medium ${tier.textClass}`}>{tier.label}</span>
            <span className="text-[var(--mote-text-muted)]">
              · {opts.meta}
              {peakText ? ` · ${peakText}` : ""}
            </span>
          </div>
          <p
            className={`mt-0.5 truncate ${
              blocked
                ? "text-red-600 dark:text-red-400"
                : "text-[var(--mote-text-muted)]"
            }`}
          >
            {blocked && opts.check?.headline ? opts.check.headline : opts.desc}
          </p>
        </div>
        {!blocked && (
          <button
            type="button"
            disabled={
              Boolean(downloadingEmbed) ||
              Boolean(downloadingRerank) ||
              asrDownloading
            }
            onClick={() => opts.onDownload(false)}
            className="inline-flex shrink-0 items-center gap-1.5 rounded-lg bg-[var(--mote-accent)] px-2.5 py-1 text-[11.5px] font-medium text-white transition-opacity hover:opacity-90 disabled:opacity-45"
          >
            <Download className="h-3 w-3" />
            <span>{t("settings.voice.downloadOneClick")}</span>
          </button>
        )}
      </div>
    );
  };

  return (
    <div className="space-y-6">
      {/* 1. API 接口配置（单行极简，点击整行或图标编辑，统一承载 LLM / 向量 / 重排 / 语音） */}
      <SettingsSection
        settingId="ai.apiProfiles"
        title={t("settings.models.apiSection")}
        action={
          <button
            type="button"
            onClick={() => openModal(null, "llm")}
            title={t("settings.models.addApi")}
            aria-label={t("settings.models.addApi")}
            className="flex h-7 w-7 items-center justify-center rounded-lg border border-[var(--mote-border)] bg-[var(--mote-surface)] text-[var(--mote-text)] transition-colors hover:bg-[var(--mote-hover)]"
          >
            <Plus className="h-3.5 w-3.5" />
          </button>
        }
      >
        <SettingListCard>
          {profiles.length === 0 ? (
            <div className="px-4 py-4 text-center text-[12px] text-[var(--mote-text-muted)]">
              {t("settings.models.emptyApi")}
            </div>
          ) : (
            profiles.map((p) => {
              const isActive =
                (p.role === "llm" && activeLlmProfileId === p.id) ||
                (p.role === "embedding" && activeEmbedProfileId === p.id) ||
                (p.role === "rerank" && activeRerankProfileId === p.id) ||
                (p.role === "asr" && activeAsrProfileId === p.id);
              const health = profileHealth[p.id];
              const testing = testingProfileId === p.id;
              return (
                <div
                  key={p.id}
                  className="flex items-center justify-between gap-3 px-4 py-2.5 transition-colors hover:bg-[var(--mote-hover)]/45"
                >
                  <button
                    type="button"
                    onClick={() => openModal(p)}
                    className="flex min-w-0 flex-1 items-center gap-2 text-left"
                  >
                    <span
                      className={`h-2 w-2 shrink-0 rounded-full ${
                        health?.ok
                          ? "bg-emerald-500"
                          : health?.ok === false
                            ? "bg-red-500"
                            : "bg-[var(--mote-text-muted)]/35"
                      }`}
                    />
                    <span className="truncate text-[13px] font-medium text-[var(--mote-text)]">
                      {p.name}
                    </span>
                    <span className="shrink-0 rounded border border-[var(--mote-border)] bg-[var(--mote-paper)] px-1.5 py-0.5 text-[10.5px] text-[var(--mote-text-muted)]">
                      {t(ROLE_BADGE_KEY[p.role])}
                    </span>
                    {isActive && (
                      <span className="shrink-0 rounded bg-[var(--mote-accent-soft)] px-1.5 py-0.5 text-[10.5px] font-medium text-[var(--mote-accent)]">
                        {t("settings.models.inUse")}
                      </span>
                    )}
                  </button>

                  <div className="flex shrink-0 items-center gap-1">
                    <button
                      type="button"
                      disabled={testing}
                      onClick={() => void handleQuickTestProfile(p)}
                      title={
                        health?.ok && health.latencyMs
                          ? t("settings.models.retestTooltip", {
                              ms: health.latencyMs,
                            })
                          : t("settings.models.testModel")
                      }
                      aria-label={t("settings.models.testModel")}
                      className="rounded-md p-1.5 text-[var(--mote-text-muted)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)] disabled:opacity-50"
                    >
                      <PlugZap
                        className={`h-3.5 w-3.5 ${testing ? "animate-pulse text-[var(--mote-accent)]" : ""}`}
                      />
                    </button>
                    <button
                      type="button"
                      onClick={() => openModal(p)}
                      title={t("common.edit")}
                      aria-label={t("common.edit")}
                      className="rounded-md p-1.5 text-[var(--mote-text-muted)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
                    >
                      <Pencil className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>
              );
            })
          )}
        </SettingListCard>
      </SettingsSection>

      {/* 2. 模型分配（LLM / Embedding / Rerank / ASR 四行同构 + 一键推荐配置与恢复默认） */}
      <SettingsSection
        settingId="ai.modelAssignment"
        title={t("settings.models.assignmentSection")}
        description={t("settings.models.assignmentDesc")}
        action={
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={
                !snapshotsReady ||
                Boolean(autoSetup?.running) ||
                Boolean(downloadingEmbed) ||
                Boolean(downloadingRerank) ||
                asrDownloading
              }
              onClick={() => void handleRecommendedSetup()}
              title={t("settings.models.recommendedSetupTooltip")}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--mote-border)] bg-[var(--mote-surface)] px-2.5 py-1 text-[11.5px] font-medium text-[var(--mote-text)] transition-colors hover:bg-[var(--mote-hover)] disabled:opacity-50"
            >
              <Wand2 className="h-3.5 w-3.5" />
              <span>
                {autoSetup?.running
                  ? t("settings.models.recommendedSetupBusy")
                  : t("settings.models.recommendedSetup")}
              </span>
            </button>
            <button
              type="button"
              disabled={
                !snapshotsReady ||
                Boolean(autoSetup?.running) ||
                Boolean(downloadingEmbed) ||
                Boolean(downloadingRerank) ||
                asrDownloading
              }
              onClick={() => void handleResetDefaults()}
              title={t("settings.models.resetDefaultsTooltip")}
              aria-label={t("settings.models.resetDefaultsTooltip")}
              className="flex h-[28px] w-[28px] items-center justify-center rounded-lg border border-[var(--mote-border)] bg-[var(--mote-surface)] text-[var(--mote-text-muted)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)] disabled:opacity-50"
            >
              <RotateCcw className="h-3.5 w-3.5" />
            </button>
          </div>
        }
      >
        {autoSetup && (
          <div className="space-y-2 rounded-xl border border-[var(--mote-border)] bg-[var(--mote-surface)] px-4 py-3 text-[12px]">
            <div className="flex items-center justify-between gap-2">
              <span className="font-medium text-[var(--mote-text)]">
                {autoSetup.running
                  ? t("settings.models.autoSetupRunning", {
                      hw: hardwareLabel || "macOS",
                    })
                  : t("settings.models.autoSetupDone")}
              </span>
              {!autoSetup.running && (
                <button
                  type="button"
                  onClick={() => setAutoSetup(null)}
                  className="rounded p-0.5 text-[var(--mote-text-muted)] hover:text-[var(--mote-text)]"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              )}
            </div>
            <div className="space-y-1.5">
              {autoSetup.steps.map((s) => (
                <div
                  key={s.key}
                  className="flex items-center justify-between gap-3 text-[11.5px]"
                >
                  <div className="flex min-w-0 items-center gap-2">
                    <span
                      className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                        s.status === "done"
                          ? "bg-emerald-500"
                          : s.status === "downloading"
                            ? "animate-pulse bg-[var(--mote-accent)]"
                            : s.status === "failed"
                              ? "bg-red-500"
                              : "bg-[var(--mote-text-muted)]/35"
                      }`}
                    />
                    <span className="truncate text-[var(--mote-text-secondary)]">
                      {s.label}
                    </span>
                  </div>
                  <span
                    className={`shrink-0 font-mono text-[11px] ${
                      s.status === "done"
                        ? "text-emerald-600 dark:text-emerald-400"
                        : s.status === "failed"
                          ? "text-red-500"
                          : "text-[var(--mote-text-muted)]"
                    }`}
                  >
                    {s.status === "done"
                      ? t("settings.models.stepDone")
                      : s.status === "failed"
                        ? t("settings.models.stepFailed")
                        : s.status === "downloading"
                          ? `${(s.key === "embed"
                              ? embedProgress?.percent ?? s.pct
                              : s.key === "rerank"
                                ? rerankProgress?.percent ?? s.pct
                                : asrDownloadProgress?.percent ?? s.pct
                            ).toFixed(0)}%`
                          : t("settings.models.stepPending")}
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}

        <SettingListCard>
          {/* 2.1 对话与整理 LLM */}
          <div data-setting-id="ai.chatSlot" className="scroll-mt-16 flex flex-col gap-2.5 px-4 py-3 sm:flex-row sm:items-center sm:justify-between">
            <div className="min-w-0 flex-1 pr-2">
              <div className="text-[13px] font-medium text-[var(--mote-text)]">
                {t("settings.models.chatSlotLabel")}
              </div>
              <p className="mt-0.5 text-[11.5px] leading-relaxed text-[var(--mote-text-muted)]">
                {t("settings.models.chatSlotHint")}
              </p>
            </div>
            <div className="relative w-full shrink-0 sm:w-[270px]">
              <select
                aria-label={t("settings.models.chatSlotLabel")}
                value={llmSelectValue}
                onChange={(e) => void handleSelectLlm(e.target.value)}
                className="w-full appearance-none rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] py-1.5 pl-3 pr-8 text-[12px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
              >
                <option value="none">{t("settings.models.notEnabled")}</option>
                {llmProfiles.length > 0 && (
                  <optgroup label={t("settings.models.configuredApisGroup")}>
                    {llmProfiles.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.name} · {p.model}
                      </option>
                    ))}
                  </optgroup>
                )}
                <option value="__new_llm__">
                  {t("settings.models.addChatApiOption")}
                </option>
              </select>
              <ChevronDown className="pointer-events-none absolute right-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--mote-text-muted)]" />
            </div>
          </div>

          {/* 2.2 语音转写 ASR（首屏直达，openSettings("voice") 精准定位高亮） */}
          <div data-setting-id="ai.asrSlot" className="scroll-mt-16 px-4 py-3">
            <div className="flex flex-col gap-2.5 sm:flex-row sm:items-center sm:justify-between">
              <div className="min-w-0 flex-1 pr-2">
                <div className="text-[13px] font-medium text-[var(--mote-text)]">
                  {t("settings.models.asrSlotLabel")}
                </div>
                <p className="mt-0.5 text-[11.5px] leading-relaxed text-[var(--mote-text-muted)]">
                  {t("settings.models.asrSlotHint")}
                </p>
              </div>
              <div className="relative w-full shrink-0 sm:w-[270px]">
                <select
                  aria-label={t("settings.models.asrSlotLabel")}
                  value={asrSelectValue}
                  onChange={(e) => void handleSelectAsr(e.target.value)}
                  className="w-full appearance-none rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] py-1.5 pl-3 pr-8 text-[12px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
                >
                  {asrSelectValue === "remote-unconfigured" && (
                    <option value="remote-unconfigured" disabled>
                      {t("settings.models.notEnabled")}
                    </option>
                  )}
                  <optgroup label={t("settings.models.localModelsGroup")}>
                    {LOCAL_ASR_PRESETS.map((preset) => {
                      const info = asrPresetsSnapshot?.presets.find(
                        (p) => p.preset === preset.id,
                      );
                      const tier = getHardwareTierDisplay(
                        info?.hardware_check,
                        t,
                      );
                      const readyTag = info?.downloaded
                        ? ` · ${t("settings.models.hwReadyTag")}`
                        : "";
                      return (
                        <option key={preset.id} value={`local::${preset.id}`}>
                          {info?.display_name || preset.fallbackName} ·{" "}
                          {tier.label}
                          {readyTag}
                        </option>
                      );
                    })}
                  </optgroup>
                  <optgroup label={t("settings.models.remoteApisGroup")}>
                    {asrProfiles.map((p) => (
                      <option key={p.id} value={`api::${p.id}`}>
                        {p.name} · {p.model}
                      </option>
                    ))}
                    <option value="__new_asr__">
                      {t("settings.models.addAsrApiOption")}
                    </option>
                  </optgroup>
                  <option value="disabled">
                    {t("settings.models.asrDisabledOption")}
                  </option>
                </select>
                <ChevronDown className="pointer-events-none absolute right-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--mote-text-muted)]" />
              </div>
            </div>

            {currentLocalAsr &&
              (() => {
                const info = asrPresetsSnapshot?.presets.find(
                  (p) => p.preset === currentLocalAsr.id,
                );
                const isDl =
                  asrDownloading && asrDownloadingPreset === currentLocalAsr.id;
                return renderLocalStatusBar({
                  kind: "asr",
                  id: currentLocalAsr.id,
                  meta: `~${info?.approx_size_mb ?? currentLocalAsr.fallbackSizeMb}MB`,
                  desc: info?.description || t(currentLocalAsr.descKey),
                  downloaded: Boolean(info?.downloaded),
                  localSizeBytes: info?.local_size_bytes,
                  check: info?.hardware_check,
                  isDownloading: isDl,
                  downloadPct:
                    asrDownloadProgress?.preset === currentLocalAsr.id
                      ? asrDownloadProgress.percent
                      : 0,
                  downloadMessage:
                    asrDownloadProgress?.preset === currentLocalAsr.id
                      ? asrDownloadProgress.message
                      : undefined,
                  isDeleting: deletingAsr === currentLocalAsr.id,
                  onDownload: (force) =>
                    void handleDownloadAsr(
                      currentLocalAsr.id,
                      info?.hardware_check,
                      force,
                    ),
                  onDelete: () => void handleDeleteAsr(currentLocalAsr.id),
                });
              })()}

            {asrSelectValue === "disabled" ||
            asrSelectValue === "remote-unconfigured" ? (
              <p className="mt-2 text-[11.5px] text-[var(--mote-text-muted)]">
                {t("settings.models.asrDisabledDesc")}
              </p>
            ) : (
              <div className="mt-2.5 flex flex-col gap-2 border-t border-[var(--mote-border)]/70 pt-2.5 sm:flex-row sm:items-center">
                <div className="relative w-full shrink-0 sm:w-[146px]">
                  <select
                    aria-label={t("settings.voice.asrLangLabel")}
                    value={config.asr_language ?? "auto"}
                    onChange={(e) =>
                      void commitPatch({ asr_language: e.target.value })
                    }
                    className="w-full appearance-none rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] py-1.5 pl-2.5 pr-7 text-[12px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
                  >
                    {ASR_LANGUAGE_OPTIONS.map((opt) => (
                      <option key={opt.value} value={opt.value}>
                        {t("settings.models.asrLangPrefix", {
                          lang: t(opt.labelKey),
                        })}
                      </option>
                    ))}
                  </select>
                  <ChevronDown className="pointer-events-none absolute right-2 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--mote-text-muted)]" />
                </div>
                <input
                  type="text"
                  value={hotwords}
                  onChange={(e) => setHotwords(e.target.value)}
                  onBlur={() => {
                    if (skipHotwordsBlurRef.current) {
                      skipHotwordsBlurRef.current = false;
                      return;
                    }
                    void commitHotwords();
                  }}
                  onKeyDown={(e) => {
                    if (isImeComposing(e)) return;
                    if (e.key === "Enter") {
                      e.currentTarget.blur();
                    } else if (e.key === "Escape") {
                      skipHotwordsBlurRef.current = true;
                      setHotwords(config.asr_api_prompt ?? "");
                      e.currentTarget.blur();
                      queueMicrotask(() => {
                        skipHotwordsBlurRef.current = false;
                      });
                    }
                  }}
                  placeholder={t("settings.voice.hotwordsPlaceholder")}
                  className="min-w-0 flex-1 rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] px-3 py-1.5 text-[12px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
                />
              </div>
            )}
          </div>
        </SettingListCard>
      </SettingsSection>

      {/* 3. 高级模型引擎与缓存（默认折叠：Embedding / Rerank / HF 镜像 / 模型缓存） */}
      <SettingListCard>
        <DisclosureRow
          settingId="ai.advancedEngines"
          title={t("settings.models.advancedEnginesTitle")}
          summary={t("settings.models.advancedEnginesSummary")}
          open={advancedEnginesOpen}
          onToggle={() => setAdvancedEnginesOpen((v) => !v)}
        >
          <div className="-mx-4 -my-3.5 divide-y divide-[var(--mote-border)]">
            {/* 3.1 语义向量 Embedding */}
            <div data-setting-id="ai.embedSlot" className="scroll-mt-16 px-4 py-3">
              <div className="flex flex-col gap-2.5 sm:flex-row sm:items-center sm:justify-between">
                <div className="min-w-0 flex-1 pr-2">
                  <div className="text-[13px] font-medium text-[var(--mote-text)]">
                    {t("settings.models.embedSlotLabel")}
                  </div>
                  <p className="mt-0.5 text-[11.5px] leading-relaxed text-[var(--mote-text-muted)]">
                    {t("settings.models.embedSlotHint")}
                  </p>
                </div>
                <div className="relative w-full shrink-0 sm:w-[270px]">
                  <select
                    aria-label={t("settings.models.embedSlotLabel")}
                    value={embedSelectValue}
                    onChange={(e) => void handleSelectEmbed(e.target.value)}
                    className="w-full appearance-none rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] py-1.5 pl-3 pr-8 text-[12px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
                  >
                    <optgroup label={t("settings.models.localModelsGroup")}>
                      {LOCAL_EMBED_PRESETS.map((preset) => {
                        const info = effectiveModelSnapshot?.presets.find(
                          (p) => p.preset === preset.id,
                        );
                        const tier = getHardwareTierDisplay(
                          info?.hardware_check,
                          t,
                        );
                        const readyTag = info?.downloaded
                          ? ` · ${t("settings.models.hwReadyTag")}`
                          : "";
                        return (
                          <option key={preset.id} value={`local::${preset.id}`}>
                            {preset.name} · {tier.label}
                            {readyTag}
                          </option>
                        );
                      })}
                    </optgroup>
                    <optgroup label={t("settings.models.remoteApisGroup")}>
                      {embedProfiles.map((p) => (
                        <option key={p.id} value={`api::${p.id}`}>
                          {p.name} · {p.model}
                        </option>
                      ))}
                      <option value="__new_embedding__">
                        {t("settings.models.addEmbedApiOption")}
                      </option>
                    </optgroup>
                    <optgroup label={t("settings.models.lexicalGroup")}>
                      <option value="lexical">
                        {t("settings.models.lexicalCloseOption")}
                      </option>
                    </optgroup>
                  </select>
                  <ChevronDown className="pointer-events-none absolute right-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--mote-text-muted)]" />
                </div>
              </div>

              {currentLocalEmbed &&
                (() => {
                  const info = effectiveModelSnapshot?.presets.find(
                    (p) => p.preset === currentLocalEmbed.id,
                  );
                  const isDl = downloadingEmbed === currentLocalEmbed.id;
                  return renderLocalStatusBar({
                    kind: "embed",
                    id: currentLocalEmbed.id,
                    meta: currentLocalEmbed.meta,
                    desc: t(currentLocalEmbed.descKey),
                    downloaded: Boolean(info?.downloaded),
                    localSizeBytes: info?.local_size_bytes,
                    check: info?.hardware_check,
                    isDownloading: isDl,
                    downloadPct:
                      embedProgress?.preset === currentLocalEmbed.id
                        ? embedProgress.percent
                        : 0,
                    downloadMessage:
                      embedProgress?.preset === currentLocalEmbed.id
                        ? embedProgress.stage === "reindexing"
                          ? t("settings.ai.rebuildingVectors")
                          : embedProgress.message
                        : undefined,
                    isDeleting: deletingEmbed === currentLocalEmbed.id,
                    onDownload: (force) =>
                      void handleDownloadEmbed(
                        currentLocalEmbed.id,
                        info?.hardware_check,
                        force,
                      ),
                    onDelete: () => void handleDeleteEmbed(currentLocalEmbed.id),
                  });
                })()}

              {embedSelectValue === "lexical" && (
                <p className="mt-2 text-[11.5px] text-[var(--mote-text-muted)]">
                  {t("settings.ai.lexicalDesc")}
                </p>
              )}
            </div>

            {/* 3.2 问答重排 Rerank */}
            <div data-setting-id="ai.rerankSlot" className="scroll-mt-16 px-4 py-3">
              <div className="flex flex-col gap-2.5 sm:flex-row sm:items-center sm:justify-between">
                <div className="min-w-0 flex-1 pr-2">
                  <div className="text-[13px] font-medium text-[var(--mote-text)]">
                    {t("settings.models.rerankSlotLabel")}
                  </div>
                  <p className="mt-0.5 text-[11.5px] leading-relaxed text-[var(--mote-text-muted)]">
                    {t("settings.models.rerankSlotHint")}
                  </p>
                </div>
                <div className="relative w-full shrink-0 sm:w-[270px]">
                  <select
                    aria-label={t("settings.models.rerankSlotLabel")}
                    value={rerankSelectValue}
                    onChange={(e) => void handleSelectRerank(e.target.value)}
                    className="w-full appearance-none rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] py-1.5 pl-3 pr-8 text-[12px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
                  >
                    <option value="disabled">
                      {t("settings.models.rerankBuiltinOption")}
                    </option>
                    <optgroup label={t("settings.models.localModelsGroup")}>
                      {LOCAL_RERANK_PRESETS.map((preset) => {
                        const info = rerankerSnapshot?.presets.find(
                          (p) => p.preset === preset.id,
                        );
                        const tier = getHardwareTierDisplay(
                          info?.hardware_check,
                          t,
                        );
                        const readyTag = info?.downloaded
                          ? ` · ${t("settings.models.hwReadyTag")}`
                          : "";
                        return (
                          <option key={preset.id} value={`local::${preset.id}`}>
                            {t(preset.nameKey)} · {tier.label}
                            {readyTag}
                          </option>
                        );
                      })}
                    </optgroup>
                    <optgroup label={t("settings.models.remoteApisGroup")}>
                      {rerankProfiles.map((p) => (
                        <option key={p.id} value={`api::${p.id}`}>
                          {p.name} · {p.model}
                        </option>
                      ))}
                      <option value="__new_rerank__">
                        {t("settings.models.addRerankApiOption")}
                      </option>
                    </optgroup>
                  </select>
                  <ChevronDown className="pointer-events-none absolute right-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--mote-text-muted)]" />
                </div>
              </div>

              {currentLocalRerank &&
                (() => {
                  const info = rerankerSnapshot?.presets.find(
                    (p) => p.preset === currentLocalRerank.id,
                  );
                  const isDl = downloadingRerank === currentLocalRerank.id;
                  return renderLocalStatusBar({
                    kind: "rerank",
                    id: currentLocalRerank.id,
                    meta: currentLocalRerank.meta,
                    desc: t(currentLocalRerank.descKey),
                    downloaded: Boolean(info?.downloaded),
                    localSizeBytes: info?.local_size_bytes,
                    check: info?.hardware_check,
                    isDownloading: isDl,
                    downloadPct:
                      rerankProgress?.preset === currentLocalRerank.id
                        ? rerankProgress.percent
                        : 0,
                    downloadMessage:
                      rerankProgress?.preset === currentLocalRerank.id
                        ? rerankProgress.message
                        : undefined,
                    isDeleting: deletingRerank === currentLocalRerank.id,
                    onDownload: (force) =>
                      void handleDownloadRerank(
                        currentLocalRerank.id,
                        info?.hardware_check,
                        force,
                      ),
                    onDelete: () =>
                      void handleDeleteRerank(currentLocalRerank.id),
                  });
                })()}

              {rerankSelectValue === "disabled" && (
                <p className="mt-2 text-[11.5px] text-[var(--mote-text-muted)]">
                  {t("settings.ai.rerankHeuristicDesc")}
                </p>
              )}
            </div>

            {/* 3.3 下载镜像源 */}
            <div data-setting-id="ai.hfMirror" className="scroll-mt-16 px-4 py-3">
              <div className="flex flex-col gap-2.5 sm:flex-row sm:items-center sm:justify-between">
                <div className="min-w-0 flex-1 pr-2">
                  <div className="text-[13px] font-medium text-[var(--mote-text)]">
                    {t("settings.ai.hfMirrorLabel")}
                  </div>
                  <p className="mt-0.5 text-[11.5px] leading-relaxed text-[var(--mote-text-muted)]">
                    {t("settings.ai.hfMirrorHint")}
                  </p>
                </div>
                <SegmentedControl<"cn" | "official" | "custom">
                  value={customMirrorOpen ? "custom" : mirrorMode}
                  onChange={(val) => void handleMirrorModeChange(val)}
                  options={[
                    { id: "cn", label: t("settings.ai.cnMirror") },
                    { id: "official", label: t("settings.ai.officialMirror") },
                    { id: "custom", label: t("settings.models.mirrorCustom") },
                  ]}
                />
              </div>

              {customMirrorOpen && (
                <div className="mt-2.5">
                  <input
                    type="text"
                    value={hfDraft}
                    onChange={(e) => setHfDraft(e.target.value)}
                    onBlur={() => {
                      if (skipHfBlurRef.current) {
                        skipHfBlurRef.current = false;
                        return;
                      }
                      void commitCustomMirror();
                    }}
                    onKeyDown={(e) => {
                      if (isImeComposing(e)) return;
                      if (e.key === "Enter") {
                        e.currentTarget.blur();
                      } else if (e.key === "Escape") {
                        skipHfBlurRef.current = true;
                        setHfDraft((config.hf_endpoint ?? "").trim());
                        e.currentTarget.blur();
                        queueMicrotask(() => {
                          skipHfBlurRef.current = false;
                        });
                      }
                    }}
                    placeholder={t("settings.ai.hfMirrorPlaceholder")}
                    className="w-full rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] px-3 py-1.5 font-mono text-[12px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
                  />
                </div>
              )}
            </div>

            {/* 3.4 模型缓存目录 */}
            <div data-setting-id="ai.modelCache" className="scroll-mt-16 flex items-center justify-between gap-4 px-4 py-3">
              <span className="shrink-0 text-[13px] font-medium text-[var(--mote-text)]">
                {t("settings.eco.modelCacheTitle")}
              </span>
              <button
                type="button"
                title={eco?.models_dir ?? "~/.config/mote/models"}
                onClick={() => {
                  const dir = eco?.models_dir ?? "~/.config/mote/models";
                  void navigator.clipboard
                    .writeText(dir)
                    .then(() => showNotice(t("common.copied")))
                    .catch(() => showNotice(t("ctx.copyFailed")));
                }}
                className="min-w-0 truncate font-mono text-[12px] text-[var(--mote-text-secondary)] transition-colors hover:text-[var(--mote-text)]"
              >
                {eco?.models_dir ?? "~/.config/mote/models"}
              </button>
            </div>
          </div>
        </DisclosureRow>
      </SettingListCard>

      <ApiProfileModal
        open={modalState.open}
        editing={modalState.editing}
        defaultRole={modalState.defaultRole}
        onClose={() =>
          setModalState((prev) => ({ ...prev, open: false, editing: null }))
        }
        onSave={handleSaveProfile}
        onDelete={handleDeleteProfile}
      />
    </div>
  );
}
