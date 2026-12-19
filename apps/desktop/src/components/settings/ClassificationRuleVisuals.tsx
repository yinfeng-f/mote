import { useEffect, useState } from "react";
import {
  ArrowRight,
  Folder,
  Layers,
  Lock,
  Plus,
  Shield,
  Sparkles,
  Tag,
  Unlock,
  Zap,
} from "lucide-react";
import { useI18n } from "@/i18n";

type GuideSceneId = "one_stream" | "manual_lock" | "short_upgrade" | "direct_rule";

const GUIDE_SCENES: GuideSceneId[] = [
  "one_stream",
  "manual_lock",
  "short_upgrade",
  "direct_rule",
];

const SCENE_AUTOPLAY_MS = 4600;

export type RuleToggleVisualKind =
  | "allowModifyManual"
  | "treatImportedAsManual"
  | "autoCreateStream"
  | "splitMixed"
  | "shortFallback";

/**
 * 顶部分类工作原理互动小剧场（4 个轻快循环微场景替代大段文字列表）。
 * 鼠标悬停时自动暂停轮播，点击任意标签立即重播对应场景。
 */
export function ClassificationHowItWorksStage() {
  const { t } = useI18n();
  const [sceneIndex, setSceneIndex] = useState(0);
  const [playNonce, setPlayNonce] = useState(0);
  const [paused, setPaused] = useState(false);

  useEffect(() => {
    if (paused) return;
    const timer = window.setInterval(() => {
      setSceneIndex((prev) => (prev + 1) % GUIDE_SCENES.length);
      setPlayNonce((n) => n + 1);
    }, SCENE_AUTOPLAY_MS);
    return () => window.clearInterval(timer);
  }, [paused]);

  const activeScene = GUIDE_SCENES[sceneIndex];

  const handleSelectScene = (idx: number) => {
    setSceneIndex(idx);
    setPlayNonce((n) => n + 1);
  };

  const sceneLabels: Record<GuideSceneId, string> = {
    one_stream: t("rules.scene.oneStreamTab"),
    manual_lock: t("rules.scene.manualLockTab"),
    short_upgrade: t("rules.scene.shortUpgradeTab"),
    direct_rule: t("rules.scene.directRuleTab"),
  };

  const sceneCaptions: Record<GuideSceneId, string> = {
    one_stream: t("rules.scene.oneStreamCaption"),
    manual_lock: t("rules.scene.manualLockCaption"),
    short_upgrade: t("rules.scene.shortUpgradeCaption"),
    direct_rule: t("rules.scene.directRuleCaption"),
  };

  return (
    <div
      onMouseEnter={() => setPaused(true)}
      onMouseLeave={() => setPaused(false)}
      className="overflow-hidden rounded-xl border border-[var(--mote-border)] bg-[var(--mote-paper)]/75"
    >
      {/* 顶部极简场景切换胶囊 */}
      <div className="flex items-center gap-1 overflow-x-auto border-b border-[var(--mote-border)]/70 px-3 py-2 no-scrollbar">
        {GUIDE_SCENES.map((scene, idx) => {
          const active = idx === sceneIndex;
          return (
            <button
              key={scene}
              type="button"
              onClick={() => handleSelectScene(idx)}
              className={`relative shrink-0 overflow-hidden rounded-md px-2.5 py-1 text-[11.5px] transition-colors ${
                active
                  ? "bg-[var(--mote-active)] font-medium text-[var(--mote-text)]"
                  : "text-[var(--mote-text-muted)] hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text-secondary)]"
              }`}
            >
              <span>{sceneLabels[scene]}</span>
              {active && !paused && (
                <span
                  key={`${scene}-${playNonce}`}
                  aria-hidden="true"
                  className="anim-rule-progress absolute bottom-0 left-0 right-0 h-[1.5px] bg-[var(--mote-accent)]/60"
                />
              )}
            </button>
          );
        })}
      </div>

      {/* 中部紧凑动画舞台 */}
      <div
        key={`${activeScene}-${playNonce}`}
        aria-hidden="true"
        className="relative flex h-[92px] items-center justify-center overflow-hidden px-4"
      >
        {activeScene === "one_stream" && (
          <div className="flex w-full max-w-[340px] items-center justify-between gap-3">
            {/* 左侧起始虚线位 + 滑入卡片 */}
            <div className="relative flex h-[54px] w-[78px] shrink-0 items-center justify-center rounded-lg border border-dashed border-[var(--mote-border-strong)]/70 bg-[var(--mote-surface)]/40">
              <div className="h-2 w-10 rounded-full bg-[var(--mote-border-strong)]/40" />
            </div>

            <ArrowRight className="h-3.5 w-3.5 shrink-0 text-[var(--mote-text-muted)]/60" />

            {/* 右侧唯一高亮主瀑布流槽位 */}
            <div className="relative flex w-[186px] flex-col gap-1.5 rounded-xl border border-[var(--mote-accent)]/30 bg-[var(--mote-surface)] px-3 py-2 shadow-[0_2px_10px_-4px_rgba(0,0,0,0.08)]">
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-1 rounded-full bg-[var(--mote-accent-soft)] px-2 py-0.5 text-[10px] font-medium text-[var(--mote-accent)]">
                  {t("rules.scene.tagProduct")}
                </span>
                <span className="text-[9.5px] font-medium text-[var(--mote-text-muted)]">
                  1/1
                </span>
              </div>

              {/* 飞入落位的微型笔记卡 */}
              <div className="anim-rule-slide-assign flex items-center gap-2 rounded-md border border-[var(--mote-border)] bg-[var(--mote-paper)] px-2 py-1">
                <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--mote-accent)]/80" />
                <div className="flex-1 space-y-1">
                  <div className="h-1.5 w-16 rounded-full bg-[var(--mote-text)]/55" />
                  <div className="h-1 w-10 rounded-full bg-[var(--mote-text-muted)]/40" />
                </div>
              </div>

              {/* 底部延迟浮现的关键词线索标签 */}
              <div className="anim-rule-tags-pop flex items-center gap-1">
                <Tag className="h-2.5 w-2.5 text-[var(--mote-text-muted)]" />
                <span className="rounded bg-[var(--mote-hover)] px-1.5 py-0.5 text-[9px] text-[var(--mote-text-secondary)]">
                  {t("rules.scene.kwRoadmap")}
                </span>
                <span className="rounded bg-[var(--mote-hover)] px-1.5 py-0.5 text-[9px] text-[var(--mote-text-secondary)]">
                  {t("rules.scene.kwSearch")}
                </span>
              </div>
            </div>
          </div>
        )}

        {activeScene === "manual_lock" && (
          <div className="relative flex w-full max-w-[300px] items-center justify-center">
            <div className="relative flex w-[230px] items-center gap-3 overflow-hidden rounded-xl border border-[var(--mote-border-strong)] bg-[var(--mote-surface)] px-3.5 py-3 shadow-[0_2px_10px_-4px_rgba(0,0,0,0.08)]">
              {/* 掠过的柔和 AI 扫描光束 */}
              <span className="anim-rule-scan-beam pointer-events-none absolute inset-y-0 left-0 w-10 bg-gradient-to-r from-transparent via-[var(--mote-accent-glow)] to-transparent" />

              {/* 左侧锁定盾牌徽章 */}
              <div className="relative flex h-9 w-9 shrink-0 items-center justify-center">
                <span className="anim-rule-ripple absolute inset-0 rounded-full border border-emerald-500/45" />
                <div className="anim-rule-shield-bounce relative flex h-8 w-8 items-center justify-center rounded-full bg-emerald-500/12 text-emerald-600 dark:text-emerald-400">
                  <Lock className="h-3.5 w-3.5" strokeWidth={2} />
                </div>
              </div>

              {/* 右侧保持原流不动，仅补全标题与摘要线 */}
              <div className="min-w-0 flex-1 space-y-1.5">
                <div className="flex items-center gap-1.5">
                  <span className="rounded-full bg-emerald-500/12 px-2 py-0.5 text-[10px] font-medium text-emerald-700 dark:text-emerald-300">
                    {t("rules.scene.tagManual")}
                  </span>
                  <Sparkles className="h-2.5 w-2.5 text-[var(--mote-text-muted)]" />
                </div>
                <div className="anim-rule-lines-grow h-1.5 w-28 rounded-full bg-[var(--mote-text)]/55" />
                <div className="anim-rule-lines-grow h-1.5 w-20 rounded-full bg-[var(--mote-text-muted)]/45" />
              </div>
            </div>
          </div>
        )}

        {activeScene === "short_upgrade" && (
          <div className="relative flex w-full max-w-[320px] items-center justify-between gap-4">
            {/* 左槽：随手记 */}
            <div className="flex h-[58px] w-[108px] flex-col items-center justify-center gap-1.5 rounded-xl border border-dashed border-[var(--mote-border-strong)] bg-[var(--mote-surface)]/55">
              <span className="rounded-full bg-[var(--mote-hover)] px-2 py-0.5 text-[9.5px] font-medium text-[var(--mote-text-secondary)]">
                {t("rules.scene.tagQuick")}
              </span>
              <div className="h-1.5 w-10 rounded-full bg-[var(--mote-text-muted)]/35" />
            </div>

            <ArrowRight className="h-3.5 w-3.5 shrink-0 text-[var(--mote-text-muted)]/60" />

            {/* 右槽：精准流（短便签跃迁落位） */}
            <div className="relative flex h-[58px] w-[132px] flex-col items-center justify-center gap-1.5 rounded-xl border border-[var(--mote-accent)]/30 bg-[var(--mote-surface)] px-2.5 shadow-[0_2px_10px_-4px_rgba(0,0,0,0.08)]">
              <span className="rounded-full bg-[var(--mote-accent-soft)] px-2 py-0.5 text-[9.5px] font-medium text-[var(--mote-accent)]">
                {t("rules.scene.tagTravel")}
              </span>
              <div className="anim-rule-upgrade-hop flex w-[84px] flex-col gap-1 rounded-md border border-[var(--mote-border)] bg-[var(--mote-paper)] px-2 py-1.5 shadow-xs">
                <div className="h-1 w-10 rounded-full bg-[var(--mote-text)]/60" />
                <div className="anim-rule-lines-grow h-1 w-14 rounded-full bg-[var(--mote-text-muted)]/45" />
                <div className="anim-rule-lines-grow h-1 w-11 rounded-full bg-[var(--mote-text-muted)]/35" />
              </div>
            </div>
          </div>
        )}

        {activeScene === "direct_rule" && (
          <div className="relative flex h-[68px] w-full max-w-[340px] items-center justify-between px-2">
            {/* 上方直达弧线虚轨 */}
            <svg
              viewBox="0 0 260 56"
              className="pointer-events-none absolute left-1/2 top-0 h-[56px] w-[260px] -translate-x-1/2"
              fill="none"
            >
              <path
                d="M 28 38 Q 130 -6 232 38"
                stroke="currentColor"
                strokeWidth="1.5"
                strokeDasharray="4 4"
                className="text-emerald-500/45"
              />
            </svg>

            {/* 左侧起点 */}
            <div className="relative z-10 flex h-10 w-16 items-center justify-center rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-surface)]">
              <span className="font-mono text-[9.5px] font-medium text-[var(--mote-text)]">
                PRJ-A
              </span>
            </div>

            {/* 飞越中间 AI 节点的直达小卡片 */}
            <div className="anim-rule-direct-zip pointer-events-none absolute left-5 top-[25px] z-20 flex items-center gap-1 rounded-md border border-emerald-500/45 bg-[var(--mote-surface)] px-1.5 py-0.5 shadow-sm">
              <Zap className="h-2.5 w-2.5 text-emerald-500" />
              <span className="text-[9px] font-medium text-emerald-700 dark:text-emerald-300">
                {t("rules.scene.directBadge")}
              </span>
            </div>

            {/* 中间被绕过的淡化 AI 徽标 */}
            <div className="relative z-10 mt-5 flex items-center gap-1 rounded-full border border-dashed border-[var(--mote-border)] bg-[var(--mote-paper)] px-2 py-0.5 text-[9.5px] text-[var(--mote-text-muted)]/60 opacity-65">
              <Sparkles className="h-2.5 w-2.5" />
              <span>AI</span>
            </div>

            {/* 右侧命中流 */}
            <div className="relative z-10 flex h-10 items-center justify-center rounded-lg border border-emerald-500/35 bg-emerald-500/10 px-2.5">
              <span className="text-[10px] font-medium text-emerald-700 dark:text-emerald-300">
                {t("rules.scene.tagProjA")}
              </span>
            </div>
          </div>
        )}
      </div>

      {/* 底部单行短字幕 */}
      <div className="border-t border-[var(--mote-border)]/60 bg-[var(--mote-surface)]/45 px-3.5 py-2 text-center text-[11.5px] text-[var(--mote-text-secondary)]">
        {sceneCaptions[activeScene]}
      </div>
    </div>
  );
}

/**
 * 开关左侧 60×38px 实时状态联动缩略微动画盒。
 * 拨动开关时通过 key 重置动画，直观呈现开启/关闭后的实际行为变化。
 */
export function RuleToggleVisual({
  kind,
  active,
}: {
  kind: RuleToggleVisualKind;
  active: boolean;
}) {
  const { t } = useI18n();

  return (
    <div
      key={`${kind}-${active ? "on" : "off"}`}
      aria-hidden="true"
      className="relative flex h-[38px] w-[60px] shrink-0 items-center justify-center overflow-hidden rounded-lg border border-[var(--mote-border)] bg-[var(--mote-paper)]"
    >
      {kind === "allowModifyManual" &&
        (active ? (
          <div className="relative flex h-full w-full items-center px-1.5">
            <div className="anim-mini-suggest relative z-10 flex h-6 w-6 items-center justify-center rounded-md border border-amber-500/45 bg-amber-500/12 text-amber-600 dark:text-amber-400">
              <Unlock className="h-3 w-3" strokeWidth={2} />
            </div>
            <div className="absolute right-2 h-6 w-6 rounded-md border border-dashed border-[var(--mote-border-strong)]" />
          </div>
        ) : (
          <div className="relative flex h-full w-full items-center justify-center">
            <span className="anim-mini-scan pointer-events-none absolute inset-y-0 left-0 w-3 bg-gradient-to-r from-transparent via-[var(--mote-accent-glow)] to-transparent" />
            <div className="anim-mini-guard flex h-6 w-8 items-center justify-center rounded-md border border-emerald-500/40 bg-emerald-500/12 text-emerald-600 dark:text-emerald-400">
              <Lock className="h-3 w-3" strokeWidth={2} />
            </div>
          </div>
        ))}

      {kind === "treatImportedAsManual" &&
        (active ? (
          <div className="relative flex items-center justify-center">
            <span className="anim-mini-scan pointer-events-none absolute inset-y-0 -left-5 w-3 bg-gradient-to-r from-transparent via-[var(--mote-accent-glow)] to-transparent" />
            <div className="flex items-center gap-0.5 rounded-md border border-emerald-500/40 bg-emerald-500/12 px-1.5 py-1 text-emerald-600 dark:text-emerald-400">
              <Folder className="h-2.5 w-2.5" strokeWidth={2} />
              <Shield className="h-2.5 w-2.5" strokeWidth={2} />
            </div>
          </div>
        ) : (
          <div className="relative flex h-full w-full items-center justify-between px-2">
            <div className="flex h-5 w-6 items-center justify-center rounded border border-[var(--mote-border-strong)] bg-[var(--mote-surface)] text-[var(--mote-text-secondary)]">
              <Folder className="h-2.5 w-2.5" />
            </div>
            <div className="anim-mini-suggest absolute left-2 h-2 w-2 rounded-full bg-amber-500/85" />
            <div className="h-5 w-5 rounded border border-dashed border-amber-500/45" />
          </div>
        ))}

      {kind === "autoCreateStream" &&
        (active ? (
          <div className="relative flex h-full w-full items-center justify-center">
            <div className="anim-mini-pill-pop absolute flex h-6 w-12 items-center justify-end rounded-full border border-[var(--mote-accent)]/35 bg-[var(--mote-accent-soft)] pr-1">
              <Plus className="h-2.5 w-2.5 text-[var(--mote-accent)]" strokeWidth={2.4} />
            </div>
            <span className="anim-mini-cluster-a h-2 w-2 rounded-sm bg-[var(--mote-accent)]/80" />
            <span className="anim-mini-cluster-b ml-1 h-2 w-2 rounded-sm bg-[var(--mote-accent)]/55" />
          </div>
        ) : (
          <div className="relative flex h-full w-full items-center justify-between px-2">
            <span className="anim-mini-cluster-merge absolute right-4 h-2 w-2 rounded-sm bg-[var(--mote-text-secondary)]/70" />
            <div className="ml-auto flex h-6 w-7 items-center justify-center rounded-full border border-[var(--mote-border-strong)] bg-[var(--mote-hover)]">
              <Layers className="h-3 w-3 text-[var(--mote-text-muted)]" />
            </div>
          </div>
        ))}

      {kind === "splitMixed" &&
        (active ? (
          <div className="relative flex h-full w-full items-center justify-between px-2">
            <div className="anim-mini-split-left flex h-6 w-5 items-center justify-center rounded-md border border-[var(--mote-accent)]/35 bg-[var(--mote-accent-soft)]">
              <span className="h-1.5 w-1.5 rounded-full bg-[var(--mote-accent)]" />
            </div>
            <div className="anim-mini-split-right flex h-6 w-5 items-center justify-center rounded-md border border-emerald-500/35 bg-emerald-500/12">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
            </div>
          </div>
        ) : (
          <div className="flex h-6 w-10 items-center justify-center gap-1 rounded-md border border-[var(--mote-border-strong)] bg-[var(--mote-hover)]/70">
            <span className="h-1.5 w-1.5 rounded-full bg-[var(--mote-accent)]/80" />
            <span className="h-1.5 w-1.5 rounded-full bg-emerald-500/80" />
            <span className="h-1.5 w-1.5 rounded-full bg-amber-500/80" />
          </div>
        ))}

      {kind === "shortFallback" &&
        (active ? (
          <div className="relative flex h-full w-full items-center justify-center">
            <div className="anim-mini-short-drop flex items-center gap-1 rounded-full border border-[var(--mote-accent)]/35 bg-[var(--mote-accent-soft)] px-1.5 py-0.5">
              <span className="h-1 w-2.5 rounded-full bg-[var(--mote-accent)]" />
            </div>
          </div>
        ) : (
          <div className="relative flex h-full w-full items-center justify-center">
            <span className="anim-mini-short-drop rounded border border-dashed border-[var(--mote-border-strong)] px-1.5 py-0.5 text-[8.5px] font-medium text-[var(--mote-text-muted)]">
              {t("rules.scene.allBadge")}
            </span>
          </div>
        ))}
    </div>
  );
}
