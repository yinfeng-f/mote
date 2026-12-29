import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowUpRight,
  BookOpen,
  Check,
  ChevronDown,
  ChevronRight,
  HelpCircle,
  Loader2,
  RefreshCw,
  X,
} from "lucide-react";
import { moteApi } from "@/lib/moteApi";
import { useMoteStore } from "@/store/useMoteStore";
import { useI18n } from "@/i18n";
import type {
  DocumentQuestionInsights,
  InsightCitation,
  QuestionInsightItem,
} from "@/types/mote";

interface QuestionInsightsModalProps {
  noteId: string;
  onClose: () => void;
  onOpenSourceNote: (sourceNoteId: string) => void;
}

function formatDateShort(iso: string): string {
  if (!iso) return "";
  return iso.length >= 10 ? iso.slice(0, 10) : iso;
}

export const QuestionInsightsModal: React.FC<QuestionInsightsModalProps> = ({
  noteId,
  onClose,
  onOpenSourceNote,
}) => {
  const { t } = useI18n();
  const adoptQuestionInsights = useMoteStore((s) => s.adoptQuestionInsights);
  const showNotice = useMoteStore((s) => s.showNotice);

  const [loading, setLoading] = useState(true);
  const [stage, setStage] = useState<string>("extracting");
  const [stageCount, setStageCount] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [insights, setInsights] = useState<DocumentQuestionInsights | null>(null);
  const [isStale, setIsStale] = useState(false);

  const [adoptingIds, setAdoptingIds] = useState<Record<string, boolean>>({});
  const [adoptingAll, setAdoptingAll] = useState(false);
  const [dismissingIds, setDismissingIds] = useState<Record<string, boolean>>({});
  const [unansweredOpen, setUnansweredOpen] = useState(false);
  const [collapsedEvidence, setCollapsedEvidence] = useState<Record<string, boolean>>({});
  const [expandedCitations, setExpandedCitations] = useState<Record<string, boolean>>({});

  const mountedRef = useRef(true);
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  // 订阅后端实时进度事件
  useEffect(() => {
    const unsub = moteApi.onQuestionInsightsProgress((ev) => {
      if (!mountedRef.current || ev.note_id !== noteId) return;
      setStage(ev.stage);
      if (typeof ev.total_questions === "number") {
        setStageCount(ev.total_questions);
      }
    });
    return unsub;
  }, [noteId]);

  const runAnalysis = useCallback(
    async (force: boolean) => {
      setLoading(true);
      setError(null);
      setStage("extracting");
      setStageCount(null);
      try {
        const res = await moteApi.analyzeNoteQuestionInsights(noteId, force);
        if (!mountedRef.current) return;
        setInsights(res);
        setIsStale(false);
      } catch (err) {
        if (!mountedRef.current) return;
        setError(err instanceof Error ? err.message : String(err));
      } finally {
        if (mountedRef.current) {
          setLoading(false);
        }
      }
    },
    [noteId],
  );

  // 打开弹窗时：优先秒开未过期缓存，否则直接执行分析
  useEffect(() => {
    let active = true;
    void (async () => {
      try {
        const snap = await moteApi.getNoteQuestionInsights(noteId);
        if (!active) return;
        if (snap.insights && !snap.is_stale) {
          setInsights(snap.insights);
          setIsStale(false);
          setLoading(false);
          return;
        }
        if (snap.insights) {
          setInsights(snap.insights);
          setIsStale(true);
        }
        await runAnalysis(true);
      } catch {
        if (!active) return;
        await runAnalysis(false);
      }
    })();
    return () => {
      active = false;
    };
  }, [noteId, runAnalysis]);

  // Esc 快捷键关闭（阻止冒泡到 FocusEditorModal）
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.stopPropagation();
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [onClose]);

  const answeredItems = useMemo(
    () =>
      (insights?.items ?? []).filter(
        (it) => it.status !== "not_found" && it.answer.trim().length > 0,
      ),
    [insights],
  );

  const unansweredItems = useMemo(
    () =>
      (insights?.items ?? []).filter(
        (it) => it.status === "not_found" || it.answer.trim().length === 0,
      ),
    [insights],
  );

  const pendingAnsweredIds = useMemo(
    () =>
      answeredItems
        .filter((it) => it.decision === "pending")
        .map((it) => it.id),
    [answeredItems],
  );

  const handleAdoptSingle = async (item: QuestionInsightItem) => {
    if (adoptingIds[item.id] || adoptingAll) return;
    setAdoptingIds((prev) => ({ ...prev, [item.id]: true }));
    try {
      const res = await adoptQuestionInsights(
        noteId,
        [item.id],
        t("insights.answerPrefix"),
      );
      if (res && mountedRef.current) {
        setInsights(res.insights);
        setIsStale(false);
      }
    } finally {
      if (mountedRef.current) {
        setAdoptingIds((prev) => ({ ...prev, [item.id]: false }));
      }
    }
  };

  const handleAdoptAll = async () => {
    if (pendingAnsweredIds.length === 0 || adoptingAll) return;
    setAdoptingAll(true);
    try {
      const res = await adoptQuestionInsights(
        noteId,
        pendingAnsweredIds,
        t("insights.answerPrefix"),
      );
      if (res && mountedRef.current) {
        setInsights(res.insights);
        setIsStale(false);
      }
    } finally {
      if (mountedRef.current) {
        setAdoptingAll(false);
      }
    }
  };

  const handleDismiss = async (item: QuestionInsightItem) => {
    if (dismissingIds[item.id]) return;
    setDismissingIds((prev) => ({ ...prev, [item.id]: true }));
    try {
      const next = await moteApi.dismissNoteQuestionInsight(noteId, item.id);
      if (mountedRef.current) {
        setInsights(next);
      }
    } catch (err) {
      showNotice(err instanceof Error ? err.message : String(err));
    } finally {
      if (mountedRef.current) {
        setDismissingIds((prev) => ({ ...prev, [item.id]: false }));
      }
    }
  };

  const stageLabel = useMemo(() => {
    if (stage === "searching") {
      return stageCount && stageCount > 0
        ? t("insights.stageSearching", { count: stageCount })
        : t("insights.stageSearchingSimple");
    }
    if (stage === "synthesizing") {
      return t("insights.stageSynthesizing");
    }
    return t("insights.stageExtracting");
  }, [stage, stageCount, t]);

  const summaryText = useMemo(() => {
    if (!insights) return "";
    if (insights.total_questions === 0) {
      return t("insights.summaryEmpty");
    }
    if (insights.answered_count === 0) {
      return t("insights.summaryNoneAnswered", {
        total: insights.total_questions,
      });
    }
    return t("insights.summaryFound", {
      total: insights.total_questions,
      answered: insights.answered_count,
    });
  }, [insights, t]);

  return (
    <div className="pointer-events-none fixed inset-y-0 right-0 z-50 flex justify-end">
      <aside
        role="dialog"
        aria-modal="false"
        aria-label={t("insights.title")}
        className="anim-qc-enter pointer-events-auto flex h-full w-[420px] min-w-[320px] max-w-[46vw] flex-col overflow-hidden border-l border-[var(--mote-border-strong)] bg-[var(--mote-surface-elevated)] shadow-[var(--mote-shadow-float)]"
      >
        {/* 顶栏 */}
        <header className="flex shrink-0 items-center justify-between border-b border-[var(--mote-border)] px-4 py-3">
          <div className="flex items-center gap-2">
            <HelpCircle className="h-4 w-4 text-[var(--mote-accent)]" />
            <h2 className="text-[14px] font-semibold text-[var(--mote-text)]">
              {t("insights.title")}
            </h2>
          </div>

          <div className="flex items-center gap-1">
            <button
              type="button"
              disabled={loading}
              title={t("insights.reanalyzeTooltip")}
              aria-label={t("insights.reanalyzeTooltip")}
              onClick={() => void runAnalysis(true)}
              className="flex h-7 w-7 items-center justify-center rounded-md text-[var(--mote-text-secondary)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-accent)] disabled:pointer-events-none disabled:opacity-40"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            </button>
            <button
              type="button"
              title={t("insights.closeTooltip")}
              aria-label={t("insights.closeTooltip")}
              onClick={onClose}
              className="flex h-7 w-7 items-center justify-center rounded-md text-[var(--mote-text-secondary)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </header>

        {/* 内容主区 */}
        <div className="mote-scroll min-h-0 flex-1 overflow-y-auto px-4 py-3.5">
          {loading ? (
            <div className="flex flex-col items-center justify-center gap-3 py-14 text-center">
              <Loader2 className="h-5 w-5 animate-spin text-[var(--mote-accent)]" />
              <p className="text-[13px] text-[var(--mote-text-secondary)]">
                {stageLabel}
              </p>
            </div>
          ) : error ? (
            <div className="flex flex-col items-center justify-center gap-3 py-12 text-center">
              <p className="max-w-md text-[13px] leading-relaxed text-[var(--mote-danger)]">
                {error}
              </p>
              <button
                type="button"
                onClick={() => void runAnalysis(true)}
                className="rounded-lg border border-[var(--mote-border-strong)] px-3 py-1.5 text-[12px] font-medium text-[var(--mote-text)] transition-colors hover:bg-[var(--mote-hover)]"
              >
                {t("insights.retry")}
              </button>
            </div>
          ) : insights ? (
            <div className="space-y-4">
              {/* 顶部结果摘要 */}
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl bg-[var(--mote-surface)] px-3.5 py-2.5 text-[12.5px] text-[var(--mote-text-secondary)]">
                <span>{summaryText}</span>
                {isStale && (
                  <span className="text-[11.5px] text-[var(--mote-accent)]">
                    {t("insights.staleBanner")}
                  </span>
                )}
              </div>

              {/* 已找到历史解答的卡片列表 */}
              {answeredItems.length > 0 && (
                <div className="space-y-3">
                  {answeredItems.map((item) => {
                    const isAccepted = item.decision === "accepted";
                    const isIgnored = item.decision === "ignored";
                    const isBusy = Boolean(adoptingIds[item.id] || adoptingAll);
                    const isEvidenceHidden = Boolean(collapsedEvidence[item.id]);

                    return (
                      <div
                        key={item.id}
                        className={`rounded-xl border transition-colors ${
                          isIgnored
                            ? "border-[var(--mote-border)] bg-[var(--mote-surface)]/50 opacity-55"
                            : "border-[var(--mote-border-strong)] bg-[var(--mote-surface)]"
                        }`}
                      >
                        <div className="space-y-2.5 p-4">
                          {/* 问题标题与状态标签 */}
                          <div className="flex items-start justify-between gap-3">
                            <div className="min-w-0 flex-1 space-y-1">
                              <div className="text-[13.5px] font-medium leading-snug text-[var(--mote-text)]">
                                {item.question}
                              </div>
                              {item.original_excerpt &&
                                item.original_excerpt !== item.question && (
                                  <div className="truncate text-[11.5px] text-[var(--mote-text-muted)]">
                                    “{item.original_excerpt}”
                                  </div>
                                )}
                            </div>

                            <span
                              className={`shrink-0 rounded-full px-2 py-0.5 text-[10.5px] font-medium ${
                                item.status === "answered"
                                  ? "bg-emerald-500/12 text-emerald-700 dark:text-emerald-300"
                                  : "bg-amber-500/12 text-amber-700 dark:text-amber-300"
                              }`}
                            >
                              {item.status === "answered"
                                ? t("insights.statusAnswered")
                                : t("insights.statusReference")}
                            </span>
                          </div>

                          {/* 建议回填的参考答复 */}
                          {!isIgnored && (
                            <div className="rounded-lg border border-[var(--mote-accent)]/20 bg-[var(--mote-accent-soft)]/30 px-3 py-2.5 text-[12.5px] leading-relaxed text-[var(--mote-text)]">
                              <span className="font-semibold text-[var(--mote-accent)]">
                                {t("insights.answerPrefix")}：
                              </span>
                              <span>{item.answer}</span>
                            </div>
                          )}

                          {/* 证据链 */}
                          {!isIgnored && item.citations.length > 0 && (
                            <div className="pt-0.5">
                              <button
                                type="button"
                                onClick={() =>
                                  setCollapsedEvidence((prev) => ({
                                    ...prev,
                                    [item.id]: !prev[item.id],
                                  }))
                                }
                                className="flex items-center gap-1 text-[11.5px] font-medium text-[var(--mote-text-muted)] transition-colors hover:text-[var(--mote-text-secondary)]"
                              >
                                {isEvidenceHidden ? (
                                  <ChevronRight className="h-3.5 w-3.5" />
                                ) : (
                                  <ChevronDown className="h-3.5 w-3.5" />
                                )}
                                <BookOpen className="h-3 w-3" />
                                <span>
                                  {t("insights.evidenceTitle", {
                                    count: item.citations.length,
                                  })}
                                </span>
                              </button>

                              {!isEvidenceHidden && (
                                <div className="mt-1.5 space-y-1.5">
                                  {item.citations.map((c: InsightCitation, idx: number) => {
                                    const citeKey = `${item.id}::${c.note_id}::${idx}`;
                                    const isExpanded = Boolean(expandedCitations[citeKey]);
                                    return (
                                      <div
                                        key={`${c.note_id}-${idx}`}
                                        className={`rounded-lg border bg-[var(--mote-surface-elevated)] transition-colors ${
                                          isExpanded
                                            ? "border-[var(--mote-accent)]/45"
                                            : "border-[var(--mote-border)] hover:border-[var(--mote-accent)]/35 hover:bg-[var(--mote-hover)]/50"
                                        }`}
                                      >
                                        <button
                                          type="button"
                                          aria-expanded={isExpanded}
                                          onClick={() =>
                                            setExpandedCitations((prev) => ({
                                              ...prev,
                                              [citeKey]: !prev[citeKey],
                                            }))
                                          }
                                          className="block w-full px-3 py-2 text-left"
                                        >
                                          <div className="flex items-center justify-between gap-2">
                                            <div className="flex min-w-0 items-center gap-1.5 text-[11.5px] font-medium text-[var(--mote-text)]">
                                              {isExpanded ? (
                                                <ChevronDown className="h-3 w-3 shrink-0 text-[var(--mote-accent)]" />
                                              ) : (
                                                <ChevronRight className="h-3 w-3 shrink-0 text-[var(--mote-text-muted)]" />
                                              )}
                                              <span className="truncate">{c.title}</span>
                                              {c.topics[0] && (
                                                <span className="shrink-0 rounded bg-[var(--mote-surface)] px-1.5 py-0.5 text-[10px] font-normal text-[var(--mote-text-muted)]">
                                                  #{c.topics[0]}
                                                </span>
                                              )}
                                              {c.source_kind === "transcript" && (
                                                <span className="shrink-0 rounded bg-[var(--mote-surface)] px-1.5 py-0.5 text-[10px] font-normal text-[var(--mote-text-muted)]">
                                                  {t("insights.evidenceTranscript")}
                                                </span>
                                              )}
                                            </div>
                                            <span className="shrink-0 text-[10.5px] tabular-nums text-[var(--mote-text-muted)]">
                                              {formatDateShort(c.updated_at)}
                                            </span>
                                          </div>
                                          {c.snippet && (
                                            <p
                                              className={`mt-1 text-[11.5px] leading-relaxed text-[var(--mote-text-secondary)] ${
                                                isExpanded
                                                  ? "whitespace-pre-wrap break-words"
                                                  : "line-clamp-2"
                                              }`}
                                            >
                                              {c.snippet}
                                            </p>
                                          )}
                                        </button>

                                        {isExpanded && (
                                          <div className="flex items-center justify-end border-t border-[var(--mote-border)]/70 px-3 py-1.5">
                                            <button
                                              type="button"
                                              onClick={() => onOpenSourceNote(c.note_id)}
                                              className="inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11.5px] font-medium text-[var(--mote-accent)] transition-colors hover:bg-[var(--mote-accent-soft)]"
                                            >
                                              <span>{t("insights.openSourceTooltip")}</span>
                                              <ArrowUpRight className="h-3 w-3" />
                                            </button>
                                          </div>
                                        )}
                                      </div>
                                    );
                                  })}
                                </div>
                              )}
                            </div>
                          )}

                          {/* 采纳 / 忽略操作行 */}
                          <div className="flex items-center justify-end gap-2 pt-1">
                            {isAccepted ? (
                              <span className="inline-flex items-center gap-1 rounded-lg bg-emerald-500/10 px-2.5 py-1 text-[11.5px] font-medium text-emerald-700 dark:text-emerald-300">
                                <Check className="h-3.5 w-3.5" />
                                {t("insights.adopted")}
                              </span>
                            ) : isIgnored ? (
                              <span className="text-[11.5px] text-[var(--mote-text-muted)]">
                                {t("insights.ignored")}
                              </span>
                            ) : (
                              <>
                                <button
                                  type="button"
                                  disabled={isBusy || Boolean(dismissingIds[item.id])}
                                  onClick={() => void handleDismiss(item)}
                                  className="rounded-lg px-2.5 py-1 text-[12px] text-[var(--mote-text-secondary)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)] disabled:opacity-40"
                                >
                                  {t("insights.ignore")}
                                </button>
                                <button
                                  type="button"
                                  disabled={isBusy}
                                  onClick={() => void handleAdoptSingle(item)}
                                  className="inline-flex items-center gap-1 rounded-lg bg-[var(--mote-accent)] px-3 py-1 text-[12px] font-medium text-white transition-opacity hover:opacity-90 disabled:opacity-50"
                                >
                                  {isBusy ? (
                                    <Loader2 className="h-3 w-3 animate-spin" />
                                  ) : (
                                    <Check className="h-3.5 w-3.5" />
                                  )}
                                  <span>
                                    {isBusy
                                      ? t("insights.adopting")
                                      : t("insights.adopt")}
                                  </span>
                                </button>
                              </>
                            )}
                          </div>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}

              {/* 暂未在历史笔记中找到解答的问题（折叠） */}
              {unansweredItems.length > 0 && (
                <div className="rounded-xl border border-[var(--mote-border)] bg-[var(--mote-surface)]/60">
                  <button
                    type="button"
                    onClick={() => setUnansweredOpen((o) => !o)}
                    className="flex w-full items-center gap-1.5 px-3.5 py-2.5 text-left text-[12px] text-[var(--mote-text-muted)] transition-colors hover:text-[var(--mote-text-secondary)]"
                  >
                    {unansweredOpen ? (
                      <ChevronDown className="h-3.5 w-3.5 shrink-0" />
                    ) : (
                      <ChevronRight className="h-3.5 w-3.5 shrink-0" />
                    )}
                    <span>
                      {t("insights.unansweredToggle", {
                        count: unansweredItems.length,
                      })}
                    </span>
                  </button>
                  {unansweredOpen && (
                    <ul className="space-y-1.5 border-t border-[var(--mote-border)] px-4 py-2.5 text-[12px] text-[var(--mote-text-secondary)]">
                      {unansweredItems.map((it) => (
                        <li key={it.id} className="flex items-start gap-2">
                          <span className="mt-1.5 h-1 w-1 shrink-0 rounded-full bg-[var(--mote-text-muted)]/60" />
                          <span>{it.question}</span>
                        </li>
                      ))}
                    </ul>
                  )}
                </div>
              )}
            </div>
          ) : null}
        </div>

        {/* 底部一键采纳全部待处理（仅 ≥ 2 条待采纳时展示） */}
        {!loading && !error && pendingAnsweredIds.length >= 2 && (
          <footer className="flex shrink-0 items-center justify-end border-t border-[var(--mote-border)] px-4 py-3">
            <button
              type="button"
              disabled={adoptingAll}
              onClick={() => void handleAdoptAll()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--mote-accent)] px-3.5 py-1.5 text-[12.5px] font-medium text-white transition-opacity hover:opacity-90 disabled:opacity-50"
            >
              {adoptingAll ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Check className="h-3.5 w-3.5" />
              )}
              <span>
                {t("insights.adoptAll", { count: pendingAnsweredIds.length })}
              </span>
            </button>
          </footer>
        )}
      </aside>
    </div>
  );
};
