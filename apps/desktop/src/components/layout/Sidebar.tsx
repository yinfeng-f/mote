import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Layers,
  Plus,
  Pin,
  Pencil,
  Trash2,
  Settings,
  PanelLeft,
  ChevronUp,
  ChevronLeft,
  ChevronRight,
  Hash,
  Compass,
  Search,
} from "lucide-react";
import {
  EMPTY_LENS,
  SIDEBAR_DEFAULT_WIDTH,
  SIDEBAR_MAX_WIDTH,
  SIDEBAR_MIN_WIDTH,
  clampSidebarWidth,
  hasUnignoredUpdate,
  isLensActive,
  useMoteStore,
} from "@/store/useMoteStore";
import { openContextMenu } from "@/components/overlays/ContextMenu";
import { SidebarRecentSection } from "@/components/layout/SidebarRecentSection";
import { SETTINGS_NAV_ITEMS } from "@/components/settings/SettingsShared";
import { useI18n } from "@/i18n";
import { isImeComposing } from "@/lib/ime";
import { getViewTopics } from "@/types/mote";

interface TopicRowItem {
  name: string;
  count: number;
  pinned: boolean;
  archived: boolean;
}

const EMPTY_STREAMS: string[] = [];

const SIDEBAR_STREAMS_OPEN_KEY = "mote.sidebarStreamsOpen";
const SIDEBAR_RECENT_OPEN_KEY = "mote.sidebarRecentOpen";

function readSidebarSectionOpen(key: string): boolean {
  try {
    const raw = window.localStorage.getItem(key);
    if (raw === "false") return false;
    if (raw === "true") return true;
  } catch {
    // 忽略无存储权限场景
  }
  return true;
}

export const Sidebar = React.memo(function Sidebar() {
  const { t } = useI18n();

  const view = useMoteStore((s) => s.view);
  const lens = useMoteStore((s) => s.lens);
  const config = useMoteStore((s) => s.config);
  const updateState = useMoteStore((s) => s.updateState);
  const taxonomy = useMoteStore((s) => s.taxonomy);
  const hasUpdateBadge = hasUnignoredUpdate(updateState, config);

  const setView = useMoteStore((s) => s.setView);
  const clearLens = useMoteStore((s) => s.clearLens);
  const pinStream = useMoteStore((s) => s.pinStream);
  const unpinStream = useMoteStore((s) => s.unpinStream);
  const deleteStream = useMoteStore((s) => s.deleteStream);
  const renameStream = useMoteStore((s) => s.renameStream);
  const focusComposer = useMoteStore((s) => s.focusComposer);
  const setQuickSearchOpen = useMoteStore((s) => s.setQuickSearchOpen);
  const settingsOpen = useMoteStore((s) => s.settingsOpen);
  const settingsTab = useMoteStore((s) => s.settingsInitialTab);
  const openSettings = useMoteStore((s) => s.openSettings);
  const setSettingsTab = useMoteStore((s) => s.setSettingsTab);
  const closeSettings = useMoteStore((s) => s.closeSettings);
  const setSidebarOpen = useMoteStore((s) => s.setSidebarOpen);
  const canGoBack = useMoteStore((s) => s.navHistoryIndex > 0);
  const canGoForward = useMoteStore(
    (s) => s.navHistoryIndex < s.navHistory.length - 1,
  );
  const goBack = useMoteStore((s) => s.goBack);
  const goForward = useMoteStore((s) => s.goForward);
  const sidebarWidth = useMoteStore((s) => s.sidebarWidth);
  const setSidebarWidth = useMoteStore((s) => s.setSidebarWidth);

  const [creatingStream, setCreatingStream] = useState(false);
  const [newStreamName, setNewStreamName] = useState("");
  const [renamingStream, setRenamingStream] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState("");
  const [streamsSectionOpen, setStreamsSectionOpen] = useState<boolean>(() =>
    readSidebarSectionOpen(SIDEBAR_STREAMS_OPEN_KEY),
  );
  const [recentSectionOpen, setRecentSectionOpen] = useState<boolean>(() =>
    readSidebarSectionOpen(SIDEBAR_RECENT_OPEN_KEY),
  );
  const [resizing, setResizing] = useState(false);

  const persistSidebarSectionOpen = (key: string, open: boolean) => {
    try {
      window.localStorage.setItem(key, open ? "true" : "false");
    } catch {
      // 忽略无存储权限场景
    }
  };

  const handleToggleStreamsOpen = () => {
    setStreamsSectionOpen((prev) => {
      const next = !prev;
      persistSidebarSectionOpen(SIDEBAR_STREAMS_OPEN_KEY, next);
      if (!next) {
        setCreatingStream(false);
        setRenamingStream(null);
      }
      return next;
    });
  };

  const handleToggleRecentOpen = () => {
    setRecentSectionOpen((prev) => {
      const next = !prev;
      persistSidebarSectionOpen(SIDEBAR_RECENT_OPEN_KEY, next);
      return next;
    });
  };

  const asideRef = useRef<HTMLElement | null>(null);
  const newInputRef = useRef<HTMLInputElement | null>(null);
  const renameCommitGuardRef = useRef(false);
  const resizeCleanupRef = useRef<(() => void) | null>(null);
  const pinnedStreams = config?.pinned_streams ?? EMPTY_STREAMS;
  // 侧边栏保持极简清爽：默认展示 8 个，合法上限 1..=20，完整清单由「全部瀑布流」全景台承载
  const sidebarStreamLimit = Math.min(20, Math.max(1, config?.sidebar_stream_limit ?? 8));
  const viewTopics = useMemo(() => getViewTopics(view), [view]);

  // 卸载时清理可能残留的拖拽监听并恢复 body 样式，防止窄屏切换导致鼠标卡死 col-resize
  useEffect(() => {
    return () => {
      resizeCleanupRef.current?.();
      resizeCleanupRef.current = null;
    };
  }, []);

  // 窗口变窄时自动夹紧侧栏宽度，保证主瀑布流始终保有舒适空间
  useEffect(() => {
    const onResize = () => {
      const current = useMoteStore.getState().sidebarWidth;
      const clamped = clampSidebarWidth(current);
      if (clamped !== current) {
        setSidebarWidth(clamped, false);
      }
    };
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, [setSidebarWidth]);

  const handleResizePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    e.preventDefault();
    // 先清理可能残留的旧拖拽监听与 body 光标样式，再记录干净初始态
    resizeCleanupRef.current?.();

    const startX = e.clientX;
    const startWidth = useMoteStore.getState().sidebarWidth;
    let latestWidth = startWidth;
    let rafId: number | null = null;

    setResizing(true);
    const prevCursor = document.body.style.cursor;
    const prevUserSelect = document.body.style.userSelect;
    document.body.style.cursor = "col-resize";
    document.body.style.userSelect = "none";

    const flushWidth = () => {
      rafId = null;
      if (asideRef.current) {
        asideRef.current.style.width = `${latestWidth}px`;
      }
    };

    const onPointerMove = (ev: PointerEvent) => {
      latestWidth = clampSidebarWidth(startWidth + (ev.clientX - startX));
      if (rafId === null) {
        rafId = window.requestAnimationFrame(flushWidth);
      }
    };

    const finish = (persist = true) => {
      if (rafId !== null) {
        window.cancelAnimationFrame(rafId);
        rafId = null;
      }
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", onPointerUp);
      window.removeEventListener("pointercancel", onPointerUp);
      document.body.style.cursor = prevCursor;
      document.body.style.userSelect = prevUserSelect;
      resizeCleanupRef.current = null;
      if (persist) {
        if (asideRef.current) {
          asideRef.current.style.width = `${latestWidth}px`;
        }
        setResizing(false);
        setSidebarWidth(latestWidth, true);
      } else if (asideRef.current) {
        asideRef.current.style.width = `${useMoteStore.getState().sidebarWidth}px`;
      }
    };

    const onPointerUp = () => finish(true);

    resizeCleanupRef.current = () => finish(false);

    window.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", onPointerUp);
    window.addEventListener("pointercancel", onPointerUp);
  };

  const mainTopics = useMemo(() => {
    const countMap = new Map<string, number>();
    const archivedSet = new Set<string>();

    for (const item of taxonomy?.active_topics ?? []) {
      countMap.set(item.name, item.note_count);
    }
    for (const item of taxonomy?.archived_topics ?? []) {
      countMap.set(item.name, item.note_count);
      archivedSet.add(item.name);
    }

    const main: TopicRowItem[] = [];
    const seen = new Set<string>();

    // 1. 置顶流优先展示
    for (const name of pinnedStreams) {
      if (seen.has(name)) continue;
      seen.add(name);
      main.push({
        name,
        count: countMap.get(name) ?? 0,
        pinned: true,
        archived: archivedSet.has(name),
      });
    }

    // 2. 非置顶流按四梯队优先级依次填满 sidebarStreamLimit：
    //    置顶流（上方） > 活跃成熟/手动流 > 活跃单篇流 > 过往非活跃流（archived_topics）；
    //    这样大库下优先展示置顶与活跃成熟流，小库/流总数 <= 上限时则完整展示所有已有瀑布流，不再出现「上限 5、库里 4 个却只显示 2 个」的割裂
    const sortByRecentThenCount = <
      T extends { last_updated?: string | null; note_count: number },
    >(
      a: T,
      b: T,
    ) => {
      const cmp = (b.last_updated ?? "").localeCompare(a.last_updated ?? "");
      return cmp !== 0 ? cmp : b.note_count - a.note_count;
    };

    const activeAll = [...(taxonomy?.active_topics ?? [])];
    const eligibleActive = activeAll
      .filter((item) => item.has_manual_or_imported || item.note_count >= 2)
      .sort(sortByRecentThenCount);
    const singleActive = activeAll
      .filter((item) => !item.has_manual_or_imported && item.note_count < 2)
      .sort(sortByRecentThenCount);
    const archivedAll = [...(taxonomy?.archived_topics ?? [])].sort(
      sortByRecentThenCount,
    );

    const candidates: Array<{ name: string; count: number; archived: boolean }> = [
      ...eligibleActive.map((item) => ({
        name: item.name,
        count: item.note_count,
        archived: false,
      })),
      ...singleActive.map((item) => ({
        name: item.name,
        count: item.note_count,
        archived: false,
      })),
      ...archivedAll.map((item) => ({
        name: item.name,
        count: item.note_count,
        archived: true,
      })),
    ];

    for (const item of candidates) {
      if (seen.has(item.name)) continue;
      if (main.length >= sidebarStreamLimit) break;
      seen.add(item.name);
      main.push({
        name: item.name,
        count: item.count,
        pinned: false,
        archived: item.archived,
      });
    }

    // 3. 若当前正在看某个未在列表中的单流，临时展示以保持定位可见
    if (viewTopics.length === 1 && !seen.has(viewTopics[0])) {
      const currentName = viewTopics[0];
      seen.add(currentName);
      main.push({
        name: currentName,
        count: countMap.get(currentName) ?? 0,
        pinned: false,
        archived: archivedSet.has(currentName),
      });
    }

    return main;
  }, [pinnedStreams, sidebarStreamLimit, taxonomy, viewTopics]);

  const handleCreateStream = async () => {
    const trimmed = newStreamName.trim();
    if (!trimmed) {
      setCreatingStream(false);
      return;
    }
    setNewStreamName("");
    setCreatingStream(false);
    await pinStream(trimmed);
  };

  const startRenameStream = (name: string) => {
    renameCommitGuardRef.current = false;
    setRenamingStream(name);
    setRenameDraft(name);
  };

  const cancelRenameStream = () => {
    renameCommitGuardRef.current = true;
    setRenamingStream(null);
    setRenameDraft("");
  };

  const commitRenameStream = async (fromName: string) => {
    if (renameCommitGuardRef.current) return;
    renameCommitGuardRef.current = true;
    const next = renameDraft.trim();
    setRenamingStream(null);
    setRenameDraft("");
    if (!next || next === fromName) return;
    await renameStream(fromName, next);
  };

  const handleTopicContextMenu = (
    e: React.MouseEvent<HTMLDivElement>,
    item: TopicRowItem,
  ) => {
    openContextMenu(e, [
      {
        type: "item",
        id: "new-note-in-topic",
        label: t("ctx.newNoteInStream"),
        icon: <Plus className="h-3.5 w-3.5" />,
        onSelect: async () => {
          await setView({ kind: "topic", topic: item.name });
          requestAnimationFrame(() => focusComposer());
        },
      },
      {
        type: "item",
        id: "search-in-topic",
        label: t("ctx.searchInStream"),
        icon: <Search className="h-3.5 w-3.5" />,
        onSelect: () => {
          setQuickSearchOpen(true, [item.name]);
        },
      },
      { type: "separator", id: "sep-topic-1" },
      {
        type: "item",
        id: "toggle-pin",
        label: item.pinned ? t("sidebar.unpin") : t("sidebar.pin"),
        icon: <Pin className="h-3.5 w-3.5" />,
        onSelect: () => (item.pinned ? unpinStream(item.name) : pinStream(item.name)),
      },
      {
        type: "item",
        id: "rename-stream",
        label: t("ctx.renameStream"),
        icon: <Pencil className="h-3.5 w-3.5" />,
        onSelect: () => startRenameStream(item.name),
      },
      { type: "separator", id: "sep-topic-2" },
      {
        type: "item",
        id: "delete-stream",
        label: t("ctx.deleteStream"),
        confirmLabel: item.count > 0 ? t("ctx.confirmDeleteStream") : undefined,
        danger: true,
        icon: <Trash2 className="h-3.5 w-3.5" />,
        onSelect: () => deleteStream(item.name),
      },
    ]);
  };

  const lensActive = isLensActive(lens);
  const isAllClean = view.kind === "all" && !lensActive;
  const isExplorerActive = !settingsOpen && view.kind === "explorer";

  return (
    <aside
      ref={asideRef}
      aria-label={t("sidebar.aria")}
      style={{ width: `${sidebarWidth}px` }}
      className="relative flex h-full shrink-0 select-none flex-col border-r border-[var(--mote-border)] bg-[var(--mote-sidebar)]"
    >
      {/* 顶部 macOS 红绿灯留白 + 后退/前进导航 + 窗口拖拽区 + 收起边栏按钮 */}
      <div
        data-tauri-drag-region
        className="flex h-[42px] shrink-0 items-center justify-between pl-[74px] pr-2.5"
      >
        <div className="flex items-center gap-0.5">
          <button
            type="button"
            disabled={!canGoBack}
            onClick={() => void goBack()}
            title={t("nav.back")}
            aria-label={t("nav.back")}
            className="flex h-7 w-7 items-center justify-center rounded-lg text-[var(--mote-text-muted)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)] disabled:pointer-events-none disabled:opacity-30"
          >
            <ChevronLeft className="h-4 w-4" strokeWidth={1.8} />
          </button>
          <button
            type="button"
            disabled={!canGoForward}
            onClick={() => void goForward()}
            title={t("nav.forward")}
            aria-label={t("nav.forward")}
            className="flex h-7 w-7 items-center justify-center rounded-lg text-[var(--mote-text-muted)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)] disabled:pointer-events-none disabled:opacity-30"
          >
            <ChevronRight className="h-4 w-4" strokeWidth={1.8} />
          </button>
        </div>

        <button
          type="button"
          onClick={() => setSidebarOpen(false)}
          title={t("sidebar.collapse")}
          aria-label={t("sidebar.collapse")}
          className="flex h-7 w-7 items-center justify-center rounded-lg text-[var(--mote-text-muted)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
        >
          <PanelLeft className="h-4 w-4" strokeWidth={1.7} />
        </button>
      </div>

      {/* 中间双分区导航：上半区（全部 + 精选瀑布流 + 全部瀑布流入口）与中间区（最近）各自独立滚动 */}
      <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
        <nav
          aria-label={t("sidebar.streams")}
          className="mote-scroll flex max-h-[62%] shrink-0 flex-col overflow-y-auto px-2 pb-2 pt-1"
        >
          {/* 全部视图 */}
          <button
            type="button"
            onClick={() => {
              if (view.kind === "all") {
                if (settingsOpen) {
                  closeSettings();
                }
                if (lensActive) {
                  void clearLens();
                }
              } else {
                void setView({ kind: "all" }, { ...EMPTY_LENS });
              }
            }}
            className={`flex h-8 w-full shrink-0 items-center justify-between rounded-lg px-2.5 text-[13px] transition-colors ${
              !settingsOpen && isAllClean
                ? "bg-[var(--mote-active)] font-medium text-[var(--mote-accent)]"
                : !settingsOpen && view.kind === "all"
                  ? "bg-[var(--mote-hover)] font-medium text-[var(--mote-text)]"
                  : "text-[var(--mote-text)] hover:bg-[var(--mote-hover)]"
            }`}
          >
            <span className="flex items-center gap-2 truncate">
              <Layers
                className={`h-3.5 w-3.5 shrink-0 ${
                  !settingsOpen && isAllClean
                    ? "text-[var(--mote-accent)]"
                    : "text-[var(--mote-text-secondary)]"
                }`}
                strokeWidth={1.8}
              />
              <span className="truncate">{t("common.all")}</span>
            </span>
          </button>

          {/* 瀑布流小节（置顶流 + 最近最活跃流，默认最多 8 个，外加「全部瀑布流」全景台入口；支持点击标题折叠/展开） */}
          <div className="mt-3.5 flex shrink-0 flex-col">
            <div className="mb-1 flex shrink-0 items-center justify-between gap-1 px-1">
              <button
                type="button"
                aria-expanded={streamsSectionOpen}
                onClick={handleToggleStreamsOpen}
                title={streamsSectionOpen ? t("common.collapse") : t("common.expand")}
                className="flex min-w-0 items-center gap-1 rounded-md px-1 py-0.5 text-[11px] font-medium tracking-wide text-[var(--mote-text-muted)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text-secondary)]"
              >
                <ChevronRight
                  className={`h-3 w-3 shrink-0 transition-transform duration-150 ${
                    streamsSectionOpen ? "rotate-90" : ""
                  }`}
                />
                <span className="truncate">{t("sidebar.streams")}</span>
              </button>
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  if (!streamsSectionOpen) {
                    setStreamsSectionOpen(true);
                    persistSidebarSectionOpen(SIDEBAR_STREAMS_OPEN_KEY, true);
                  }
                  setCreatingStream(true);
                  requestAnimationFrame(() => newInputRef.current?.focus());
                }}
                title={t("sidebar.newStream")}
                className="flex h-5 w-5 shrink-0 items-center justify-center rounded-md text-[var(--mote-text-muted)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
              >
                <Plus className="h-3.5 w-3.5" strokeWidth={1.8} />
              </button>
            </div>

            <div
              className={`grid transition-[grid-template-rows,opacity] duration-150 ease-out ${
                streamsSectionOpen
                  ? "grid-rows-[1fr] opacity-100"
                  : "grid-rows-[0fr] opacity-0"
              }`}
            >
              <div
                ref={(el) => {
                  if (el) el.inert = !streamsSectionOpen;
                }}
                aria-hidden={!streamsSectionOpen || undefined}
                className="overflow-hidden"
              >
                {creatingStream && (
                  <form
                    onSubmit={(e) => {
                      e.preventDefault();
                      void handleCreateStream();
                    }}
                    className="mb-1 shrink-0 px-1 pt-0.5"
                  >
                    <input
                      ref={newInputRef}
                      value={newStreamName}
                      onChange={(e) => setNewStreamName(e.target.value)}
                      onBlur={() => {
                        if (!newStreamName.trim()) setCreatingStream(false);
                      }}
                      onKeyDown={(e) => {
                        if (isImeComposing(e)) {
                          if (e.key === "Enter") e.preventDefault();
                          return;
                        }
                        if (e.key === "Escape") {
                          setNewStreamName("");
                          setCreatingStream(false);
                        }
                      }}
                      placeholder={t("sidebar.newStreamPlaceholder")}
                      className="h-7 w-full rounded-lg border border-[var(--mote-accent)]/50 bg-[var(--mote-card-fresh)] px-2.5 text-[12px] text-[var(--mote-text)] outline-none placeholder:text-[var(--mote-text-muted)]"
                    />
                  </form>
                )}

                {mainTopics.length === 0 ? (
                  <p className="px-2.5 py-2 text-[11.5px] leading-relaxed text-[var(--mote-text-muted)]">
                    {t("sidebar.emptyStreams")}
                  </p>
                ) : (
                  <div className="space-y-0.5">
                    {mainTopics.map((item) => (
                      <TopicSidebarRow
                        key={item.name}
                        item={item}
                        selected={!settingsOpen && viewTopics.includes(item.name)}
                        renaming={renamingStream === item.name}
                        renameDraft={renameDraft}
                        renamePlaceholder={t("sidebar.renameStreamPlaceholder")}
                        onSelect={() => {
                          void setView({ kind: "topic", topic: item.name });
                        }}
                        onStartRename={() => startRenameStream(item.name)}
                        onRenameDraftChange={setRenameDraft}
                        onCommitRename={() => void commitRenameStream(item.name)}
                        onCancelRename={cancelRenameStream}
                        onContextMenu={(e) => handleTopicContextMenu(e, item)}
                      />
                    ))}
                  </div>
                )}

                {/* 全部瀑布流（动态全景台与时光回放入口） */}
                <div className="mt-1 shrink-0">
                  <button
                    type="button"
                    onClick={() => {
                      if (settingsOpen) closeSettings();
                      void setView({ kind: "explorer" });
                    }}
                    title={t("sidebar.allStreamsTooltip")}
                    className={`flex h-8 w-full items-center gap-2 rounded-lg px-2 text-[12.5px] transition-colors ${
                      isExplorerActive
                        ? "bg-[var(--mote-active)] font-medium text-[var(--mote-accent)]"
                        : "text-[var(--mote-text-secondary)] hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
                    }`}
                  >
                    <Compass
                      className={`h-3.5 w-3.5 shrink-0 ${
                        isExplorerActive
                          ? "text-[var(--mote-accent)]"
                          : "text-[var(--mote-text-muted)]"
                      }`}
                      strokeWidth={1.8}
                    />
                    <span className="min-w-0 flex-1 truncate text-left">
                      {t("sidebar.allStreams")}
                    </span>
                  </button>
                </div>
              </div>
            </div>
          </div>
        </nav>

        {/* 中间独立滚动区：最近编辑 */}
        <SidebarRecentSection
          open={recentSectionOpen}
          onToggleOpen={handleToggleRecentOpen}
        />
      </div>

      {/* 底部固定区：设置（点击设置后在按钮上方以原版竖线子目录样式向上覆盖展开，不挤压上方列表） */}
      <div className="relative shrink-0 px-2 py-2">
        {settingsOpen && (
          <div className="absolute bottom-full left-0 right-0 z-20 bg-[var(--mote-paper)]">
            <div className="mote-scroll max-h-[calc(100vh-96px)] overflow-y-auto bg-[var(--mote-sidebar)] px-2 pb-1 pt-2">
              <div
                role="navigation"
                aria-label={t("settings.title")}
                className="ml-[13px] space-y-0.5 border-l border-[var(--mote-border-strong)]/70 pb-1 pl-2 pt-1"
              >
                {SETTINGS_NAV_ITEMS.map((item, idx) => {
                  const Icon = item.icon;
                  const active = settingsTab === item.id;
                  const prevGroup = idx > 0 ? SETTINGS_NAV_ITEMS[idx - 1].group : item.group;
                  const showDivider = idx > 0 && item.group !== prevGroup;
                  return (
                    <div key={item.id}>
                      {showDivider && (
                        <div className="my-1 h-px bg-[var(--mote-border)]/75" />
                      )}
                      <button
                        type="button"
                        onClick={() => setSettingsTab(item.id)}
                        className={`flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-left text-[12px] transition-colors ${
                          active
                            ? "bg-[var(--mote-active)] font-medium text-[var(--mote-text)]"
                            : "text-[var(--mote-text-secondary)] hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
                        }`}
                      >
                        <Icon
                          className={`h-3.5 w-3.5 shrink-0 ${
                            active ? "text-[var(--mote-accent)]" : "opacity-75"
                          }`}
                          strokeWidth={1.75}
                        />
                        <span className="min-w-0 flex-1 truncate">{t(item.labelKey)}</span>
                        {item.id === "about" && hasUpdateBadge && (
                          <span className="shrink-0 rounded-full bg-[var(--mote-accent-soft)] px-1.5 py-0.5 text-[10px] font-medium leading-none text-[var(--mote-accent)]">
                            {t("settings.about.newBadge")}
                          </span>
                        )}
                      </button>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        )}

        <button
          type="button"
          aria-expanded={settingsOpen}
          onClick={() => {
            if (settingsOpen) closeSettings();
            else openSettings(settingsTab);
          }}
          title={`${t("common.settings")} (⌘,)`}
          className={`flex w-full items-center justify-between gap-2 rounded-lg border px-2.5 py-1.5 text-[12.5px] transition-colors ${
            settingsOpen
              ? "border-[var(--mote-border-strong)] bg-[var(--mote-surface)] font-medium text-[var(--mote-text)] shadow-[0_1px_2px_rgba(0,0,0,0.04)]"
              : "border-transparent text-[var(--mote-text-secondary)] hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
          }`}
        >
          <span className="flex min-w-0 items-center gap-2">
            <Settings
              className={`h-3.5 w-3.5 shrink-0 ${settingsOpen ? "text-[var(--mote-accent)]" : ""}`}
              strokeWidth={1.7}
            />
            <span className="truncate">{t("common.settings")}</span>
            {hasUpdateBadge && !settingsOpen && (
              <span
                className="h-1.5 w-1.5 shrink-0 rounded-full bg-[var(--mote-accent)]"
                aria-hidden="true"
              />
            )}
          </span>
          <ChevronUp
            className={`h-3.5 w-3.5 shrink-0 text-[var(--mote-text-muted)] transition-transform duration-150 ${
              settingsOpen ? "rotate-180 text-[var(--mote-text-secondary)]" : "opacity-60"
            }`}
            strokeWidth={1.8}
          />
        </button>
      </div>

      {/* 右侧边缘拖拽调宽热区（双击恢复默认宽度） */}
      <div
        role="separator"
        aria-orientation="vertical"
        aria-label={t("sidebar.resizeAria")}
        aria-valuemin={SIDEBAR_MIN_WIDTH}
        aria-valuemax={SIDEBAR_MAX_WIDTH}
        aria-valuenow={sidebarWidth}
        title={t("sidebar.resizeTooltip")}
        onPointerDown={handleResizePointerDown}
        onDoubleClick={() => setSidebarWidth(SIDEBAR_DEFAULT_WIDTH, true)}
        className="group absolute -right-1 top-0 z-30 flex h-full w-2 cursor-col-resize justify-center"
      >
        <div
          className={`h-full w-[2px] transition-colors duration-150 ${
            resizing
              ? "bg-[var(--mote-accent)]/70"
              : "bg-transparent group-hover:bg-[var(--mote-accent)]/45"
          }`}
        />
      </div>
    </aside>
  );
});

function TopicSidebarRow({
  item,
  selected,
  renaming,
  renameDraft,
  renamePlaceholder,
  onSelect,
  onStartRename,
  onRenameDraftChange,
  onCommitRename,
  onCancelRename,
  onContextMenu,
}: {
  item: TopicRowItem;
  selected: boolean;
  renaming: boolean;
  renameDraft: string;
  renamePlaceholder: string;
  onSelect: () => void;
  onStartRename: () => void;
  onRenameDraftChange: (val: string) => void;
  onCommitRename: () => void;
  onCancelRename: () => void;
  onContextMenu: (e: React.MouseEvent<HTMLDivElement>) => void;
}) {
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (renaming) {
      requestAnimationFrame(() => {
        inputRef.current?.focus();
        inputRef.current?.select();
      });
    }
  }, [renaming]);

  if (renaming) {
    return (
      <div className="flex h-8 items-center gap-1.5 rounded-lg bg-[var(--mote-card-fresh)] px-2 ring-1 ring-[var(--mote-accent)]/60">
        <Hash className="h-3.5 w-3.5 shrink-0 text-[var(--mote-accent)]" strokeWidth={1.7} />
        <input
          ref={inputRef}
          type="text"
          value={renameDraft}
          placeholder={renamePlaceholder}
          onChange={(e) => onRenameDraftChange(e.target.value)}
          onBlur={onCommitRename}
          onKeyDown={(e) => {
            if (isImeComposing(e)) return;
            if (e.key === "Enter") {
              e.preventDefault();
              onCommitRename();
            } else if (e.key === "Escape") {
              e.preventDefault();
              onCancelRename();
            }
          }}
          className="h-5 min-w-0 flex-1 bg-transparent text-[12.5px] text-[var(--mote-text)] outline-none placeholder:text-[var(--mote-text-muted)]"
        />
      </div>
    );
  }

  return (
    <div
      onContextMenu={onContextMenu}
      className={`flex h-8 items-center justify-between gap-1.5 rounded-lg px-2 text-[12.5px] transition-colors ${
        selected
          ? "bg-[var(--mote-active)] text-[var(--mote-accent)]"
          : "text-[var(--mote-text)] hover:bg-[var(--mote-hover)]"
      }`}
    >
      <button
        type="button"
        onClick={onSelect}
        onDoubleClick={(e) => {
          e.stopPropagation();
          onStartRename();
        }}
        title={item.name}
        className="flex min-w-0 flex-1 items-center gap-2 text-left"
      >
        <Hash
          className={`h-3.5 w-3.5 shrink-0 ${
            selected
              ? "text-[var(--mote-accent)]"
              : item.archived
                ? "text-[var(--mote-text-muted)]/60"
                : "text-[var(--mote-text-muted)]"
          }`}
          strokeWidth={1.7}
        />
        <span
          className={`truncate ${
            selected
              ? "font-medium text-[var(--mote-accent)]"
              : item.archived
                ? "text-[var(--mote-text-muted)]"
                : ""
          }`}
        >
          {item.name}
        </span>
      </button>

      {item.pinned && (
        <Pin
          aria-hidden="true"
          className={`h-3 w-3 shrink-0 ${
            selected ? "text-[var(--mote-accent)]/70" : "text-[var(--mote-text-muted)]/55"
          }`}
          strokeWidth={1.7}
        />
      )}
    </div>
  );
}
