import { useCallback, useEffect, useRef, useState } from "react";
import { Check, PanelLeft } from "lucide-react";
import { hasUnignoredUpdate, useMoteStore } from "@/store/useMoteStore";
import { moteApi } from "@/lib/moteApi";
import { isImeComposing } from "@/lib/ime";
import { useI18n } from "@/i18n";
import type {
  EcosystemStatus,
  GlobalConfig,
  ModelPresetsSnapshot,
} from "@/types/mote";
import {
  SETTINGS_NAV_ITEMS,
  type CommitConfigPatch,
} from "./SettingsShared";
import { SettingsSearch } from "./SettingsSearch";
import type {
  SettingsExpandGroup,
  SettingsSearchItem,
  TemplatesSubTabTarget,
} from "./settingsSearchIndex";
import { GeneralTab } from "./GeneralTab";
import { VaultTab } from "./VaultTab";
import { AiModelsTab } from "./AiModelsTab";
import { TemplatesTab } from "./TemplatesTab";
import { EcosystemTab } from "./EcosystemTab";
import { AboutTab } from "./AboutTab";

interface SettingsViewProps {
  sidebarVisible: boolean;
  canToggleSidebar: boolean;
}

export function SettingsView({
  sidebarVisible,
  canToggleSidebar,
}: SettingsViewProps) {
  const { t } = useI18n();
  const rawTab = useMoteStore((s) => s.settingsInitialTab);
  const tab = rawTab === "voice" ? "ai" : rawTab;
  const settingsFocusSettingId = useMoteStore((s) => s.settingsFocusSettingId);
  const settingsFocusNonce = useMoteStore((s) => s.settingsFocusNonce);
  const setTab = useMoteStore((s) => s.setSettingsTab);
  const config = useMoteStore((s) => s.config);
  const updateState = useMoteStore((s) => s.updateState);
  const closeSettings = useMoteStore((s) => s.closeSettings);
  const patchConfig = useMoteStore((s) => s.patchConfig);
  const setSidebarOpen = useMoteStore((s) => s.setSidebarOpen);
  const refreshAsrPresetsSnapshot = useMoteStore(
    (s) => s.refreshAsrPresetsSnapshot,
  );
  const refreshTemplates = useMoteStore((s) => s.refreshTemplates);
  const showNotice = useMoteStore((s) => s.showNotice);

  const [eco, setEco] = useState<EcosystemStatus | null>(null);
  const [modelSnapshot, setModelSnapshot] =
    useState<ModelPresetsSnapshot | null>(null);
  const [saveState, setSaveState] = useState<"idle" | "saving" | "saved">(
    "idle",
  );
  const [modalActive, setModalActive] = useState(false);
  const [searchOpen, setSearchOpen] = useState(false);
  const [searchFocusTrigger, setSearchFocusTrigger] = useState(0);
  const [focusRequest, setFocusRequest] = useState<{
    id: string;
    tab: typeof tab;
    token: number;
    expandGroup?: SettingsExpandGroup;
    templatesSubTab?: TemplatesSubTabTarget;
  } | null>(null);

  const savedTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const highlightTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const highlightedElRef = useRef<HTMLElement | null>(null);
  const focusTokenRef = useRef(0);
  const lastHandledExternalFocusNonceRef = useRef(0);
  const skipNextScrollTopTabRef = useRef<typeof tab | null>(null);
  const contentScrollRef = useRef<HTMLDivElement | null>(null);
  const loadedRef = useRef({
    eco: false,
    modelStatus: false,
    asrPresets: false,
    templates: false,
  });
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  // 响应外部深链聚焦（如 CardVoiceBar 调用 openSettings("voice") 自动定位并高亮 ai.asrSlot）
  useEffect(() => {
    const targetId =
      settingsFocusSettingId ?? (rawTab === "voice" ? "ai.asrSlot" : null);
    if (!targetId) return;
    if (
      settingsFocusNonce > 0 &&
      settingsFocusNonce === lastHandledExternalFocusNonceRef.current
    ) {
      return;
    }
    if (settingsFocusNonce > 0) {
      lastHandledExternalFocusNonceRef.current = settingsFocusNonce;
    }
    focusTokenRef.current += 1;
    const nextToken = focusTokenRef.current;
    skipNextScrollTopTabRef.current = tab;
    setFocusRequest({
      id: targetId,
      tab,
      token: nextToken,
    });
  }, [rawTab, settingsFocusSettingId, settingsFocusNonce, tab]);

  // 切换分类时回到内容顶部（若来自搜索跳转，则交给滚动定位逻辑接管）
  useEffect(() => {
    if (skipNextScrollTopTabRef.current === tab) {
      skipNextScrollTopTabRef.current = null;
      return;
    }
    contentScrollRef.current?.scrollTo({ top: 0 });
  }, [tab]);

  // 搜索选中目标后：等待 Tab 与折叠区渲染完毕，再滚动定位并触发柔和脉冲高亮
  useEffect(() => {
    if (!focusRequest || focusRequest.tab !== tab) return;
    let cancelled = false;
    let raf1 = 0;
    let raf2 = 0;
    let retryTimer: ReturnType<typeof setTimeout> | null = null;

    const applyHighlight = (el: HTMLElement) => {
      if (highlightedElRef.current) {
        highlightedElRef.current.classList.remove("mote-setting-highlight");
      }
      if (highlightTimerRef.current) {
        clearTimeout(highlightTimerRef.current);
      }
      el.scrollIntoView({ behavior: "smooth", block: "center" });
      el.classList.remove("mote-setting-highlight");
      // 强制回流以确保连续跳转到同一设置项也能重新播放高亮动画
      void el.offsetWidth;
      el.classList.add("mote-setting-highlight");
      highlightedElRef.current = el;
      highlightTimerRef.current = setTimeout(() => {
        el.classList.remove("mote-setting-highlight");
        if (highlightedElRef.current === el) {
          highlightedElRef.current = null;
        }
        highlightTimerRef.current = null;
      }, 1900);
    };

    const locate = (attemptsLeft: number) => {
      if (cancelled) return;
      const root = contentScrollRef.current;
      const selector = `[data-setting-id="${CSS.escape(focusRequest.id)}"]`;
      const target = root?.querySelector<HTMLElement>(selector) ?? null;
      if (target) {
        applyHighlight(target);
        setFocusRequest((prev) =>
          prev && prev.token === focusRequest.token ? null : prev,
        );
        return;
      }
      if (attemptsLeft > 0) {
        retryTimer = setTimeout(() => locate(attemptsLeft - 1), 60);
      }
    };

    raf1 = requestAnimationFrame(() => {
      raf2 = requestAnimationFrame(() => locate(8));
    });

    return () => {
      cancelled = true;
      cancelAnimationFrame(raf1);
      cancelAnimationFrame(raf2);
      if (retryTimer) clearTimeout(retryTimer);
    };
  }, [focusRequest, tab]);

  const handleSelectSearchItem = useCallback(
    (item: SettingsSearchItem) => {
      focusTokenRef.current += 1;
      const nextToken = focusTokenRef.current;
      if (item.tab !== tab) {
        skipNextScrollTopTabRef.current = item.tab;
        setTab(item.tab);
      }
      setFocusRequest({
        id: item.id,
        tab: item.tab,
        token: nextToken,
        expandGroup: item.expandGroup,
        templatesSubTab: item.templatesSubTab,
      });
    },
    [setTab, tab],
  );

  const refreshModelStatus = useCallback(async (): Promise<boolean> => {
    try {
      const snap = await moteApi.getModelStatus();
      if (mountedRef.current) setModelSnapshot(snap);
      return true;
    } catch {
      if (mountedRef.current) setModelSnapshot(null);
      return false;
    }
  }, []);

  // 按 Tab 按需拉取数据，避免打开「通用 / 关于」时发起 4 路并发请求；失败时复位以允许切回重试
  useEffect(() => {
    const needsEco = tab === "vault" || tab === "ai" || tab === "ecosystem";
    if (needsEco && !loadedRef.current.eco) {
      loadedRef.current.eco = true;
      void moteApi
        .getEcosystemStatus()
        .then((res) => {
          if (mountedRef.current) setEco(res);
        })
        .catch(() => {
          loadedRef.current.eco = false;
          if (mountedRef.current) setEco(null);
        });
    }
    if (tab === "ai") {
      if (!loadedRef.current.modelStatus) {
        loadedRef.current.modelStatus = true;
        void refreshModelStatus()
          .then((ok) => {
            if (!ok) loadedRef.current.modelStatus = false;
          })
          .catch(() => {
            loadedRef.current.modelStatus = false;
          });
      }
      if (!loadedRef.current.asrPresets) {
        loadedRef.current.asrPresets = true;
        void refreshAsrPresetsSnapshot()
          .then((snap) => {
            if (!snap) loadedRef.current.asrPresets = false;
          })
          .catch(() => {
            loadedRef.current.asrPresets = false;
          });
      }
    }
    if (tab === "templates" && !loadedRef.current.templates) {
      loadedRef.current.templates = true;
      void refreshTemplates()
        .then(() => {
          if (useMoteStore.getState().templates.length === 0) {
            loadedRef.current.templates = false;
          }
        })
        .catch(() => {
          loadedRef.current.templates = false;
        });
    }
  }, [tab, refreshModelStatus, refreshAsrPresetsSnapshot, refreshTemplates]);

  useEffect(() => {
    return () => {
      if (savedTimerRef.current) clearTimeout(savedTimerRef.current);
      if (highlightTimerRef.current) clearTimeout(highlightTimerRef.current);
    };
  }, []);

  // 快捷键：⌘F / Ctrl+F 聚焦设置搜索；Esc 优先收起搜索，再关闭设置
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (isImeComposing(e)) return;
      if (modalActive) return;

      if (
        (e.metaKey || e.ctrlKey) &&
        !e.shiftKey &&
        !e.altKey &&
        e.key.toLowerCase() === "f"
      ) {
        if (document.querySelector('[role="dialog"]')) return;
        e.preventDefault();
        setSearchOpen(true);
        setSearchFocusTrigger((n) => n + 1);
        return;
      }

      if (e.key !== "Escape") return;
      const target = e.target as HTMLElement | null;
      const inField =
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable);
      if (inField) return;
      if (searchOpen) {
        e.preventDefault();
        setSearchOpen(false);
        return;
      }
      e.preventDefault();
      closeSettings();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [closeSettings, modalActive, searchOpen]);

  const commitPatch: CommitConfigPatch = useCallback(
    async (patch: Partial<GlobalConfig>, opts?: { refreshModels?: boolean }) => {
      if (savedTimerRef.current) {
        clearTimeout(savedTimerRef.current);
        savedTimerRef.current = null;
      }
      setSaveState("saving");
      try {
        await patchConfig(patch);
        if (opts?.refreshModels) {
          await refreshModelStatus();
        }
        setSaveState("saved");
        savedTimerRef.current = setTimeout(() => {
          setSaveState("idle");
        }, 1600);
        return true;
      } catch (err) {
        setSaveState("idle");
        const msg =
          err instanceof Error
            ? err.message
            : typeof err === "string"
              ? err
              : t("settings.saveFailed");
        showNotice(msg);
        return false;
      }
    },
    [patchConfig, refreshModelStatus, showNotice, t],
  );

  if (!config) return null;

  const hasUpdateBadge = hasUnignoredUpdate(updateState, config);
  const activeNav =
    SETTINGS_NAV_ITEMS.find((item) => item.id === tab) ?? SETTINGS_NAV_ITEMS[0];

  return (
    <div
      className="flex min-h-0 flex-1 flex-col overflow-hidden bg-[var(--mote-paper)]"
      role="region"
      aria-label={t("settings.aria")}
    >
      {/* 顶栏（与 TitleBar 等高 42px，空闲态右侧留白、仅在保存中/已保存时轻浮现） */}
      <header
        data-tauri-drag-region
        className="relative z-30 flex h-[42px] shrink-0 select-none items-center justify-between gap-2 bg-[var(--mote-paper)] px-3"
      >
        <div
          className={`flex min-w-0 items-center gap-1.5 ${
            sidebarVisible ? "pl-0.5" : "pl-[72px]"
          }`}
          data-tauri-drag-region
        >
          {!sidebarVisible && canToggleSidebar && (
            <button
              type="button"
              onClick={() => setSidebarOpen(true)}
              title={t("sidebar.expand")}
              aria-label={t("sidebar.expand")}
              className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg text-[var(--mote-text-secondary)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
            >
              <PanelLeft className="h-4 w-4" strokeWidth={1.7} />
            </button>
          )}

          <div
            className="flex min-w-0 items-center gap-1.5 text-[13px]"
            data-tauri-drag-region
          >
            <span className="truncate text-[var(--mote-text-muted)]">
              {t("common.settings")}
            </span>
            <span className="text-[var(--mote-text-muted)]/60">/</span>
            <span className="truncate font-medium text-[var(--mote-text)]">
              {t(activeNav.labelKey)}
            </span>
          </div>
        </div>

        {/* 右侧：克制的自动保存反馈 + 顶栏搜索入口（展开时隐藏保存提示避免拥挤） */}
        <div className="flex shrink-0 items-center gap-2 pr-1 text-[11.5px]">
          {!searchOpen &&
            (saveState === "saving" ? (
              <span className="text-[var(--mote-text-muted)]">
                {t("settings.autoSaving")}
              </span>
            ) : saveState === "saved" ? (
              <span className="inline-flex items-center gap-1 font-medium text-emerald-600 dark:text-emerald-400">
                <Check className="h-3 w-3" strokeWidth={2.2} />
                <span>{t("settings.autoSaved")}</span>
              </span>
            ) : null)}
          <SettingsSearch
            open={searchOpen}
            onOpenChange={setSearchOpen}
            onSelect={handleSelectSearchItem}
            focusTrigger={searchFocusTrigger}
          />
        </div>
      </header>

      {/* 无侧边栏兜底切换条（仅在侧边栏收起或窄屏隐藏时显示） */}
      {!sidebarVisible && (
        <div className="mote-scroll flex shrink-0 items-center gap-1 overflow-x-auto border-b border-[var(--mote-border)] bg-[var(--mote-list)]/45 px-3 py-2">
          {SETTINGS_NAV_ITEMS.map(({ id, labelKey, icon: Icon }) => {
            const active = tab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => setTab(id)}
                className={`flex shrink-0 items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-[12px] transition-colors ${
                  active
                    ? "bg-[var(--mote-active)] font-medium text-[var(--mote-accent)]"
                    : "text-[var(--mote-text-secondary)] hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
                }`}
              >
                <Icon className="h-3.5 w-3.5 shrink-0" />
                <span>{t(labelKey)}</span>
                {id === "about" && hasUpdateBadge && (
                  <span
                    className="h-1.5 w-1.5 shrink-0 rounded-full bg-[var(--mote-accent)]"
                    aria-hidden="true"
                  />
                )}
              </button>
            );
          })}
        </div>
      )}

      {/* 纯净全宽内容区 */}
      <div
        ref={contentScrollRef}
        className="mote-scroll min-h-0 flex-1 overflow-y-auto"
      >
        <div className="mx-auto w-full max-w-[740px] px-7 py-6 pb-20 text-[13px]">
          {tab === "general" && (
            <GeneralTab
              config={config}
              commitPatch={commitPatch}
              expandRequest={
                focusRequest?.tab === "general" ? focusRequest : null
              }
            />
          )}

          {tab === "vault" && (
            <VaultTab
              config={config}
              eco={eco}
              commitPatch={commitPatch}
              expandRequest={
                focusRequest?.tab === "vault" ? focusRequest : null
              }
            />
          )}

          {tab === "ai" && (
            <AiModelsTab
              config={config}
              eco={eco}
              modelSnapshot={modelSnapshot}
              onModelSnapshotChange={setModelSnapshot}
              commitPatch={commitPatch}
              onModalOpenChange={setModalActive}
              expandRequest={focusRequest?.tab === "ai" ? focusRequest : null}
            />
          )}

          {tab === "templates" && (
            <TemplatesTab
              config={config}
              commitPatch={commitPatch}
              onNavigateTab={setTab}
              onEditingChange={setModalActive}
              focusRequest={
                focusRequest?.tab === "templates" ? focusRequest : null
              }
            />
          )}

          {tab === "ecosystem" && (
            <EcosystemTab eco={eco} onEcoChange={setEco} />
          )}

          {tab === "about" && (
            <AboutTab config={config} commitPatch={commitPatch} />
          )}
        </div>
      </div>
    </div>
  );
}
