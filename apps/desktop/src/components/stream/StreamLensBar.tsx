import { useEffect, useMemo, useRef, useState } from "react";
import {
  Search,
  X,
  CheckSquare,
  Image as ImageIcon,
  Code2,
  Inbox,
  Mic,
  Link2,
} from "lucide-react";
import { isLensActive, useMoteStore } from "@/store/useMoteStore";
import { useI18n } from "@/i18n";
import { isImeComposing } from "@/lib/ime";
import { getViewTopics } from "@/types/mote";

/**
 * 极简单行条件胶囊条：
 * - 有筛选条件时清爽呈现已激活的过滤项胶囊，支持单点 × 移除与一键清空；
 * - 仅当主动呼出筛选输入（⌘F）或点击关键词胶囊时，原地展开轻输入框。
 */
export function StreamLensBar() {
  const { t, locale } = useI18n();
  const view = useMoteStore((s) => s.view);
  const lens = useMoteStore((s) => s.lens);
  const lensOpen = useMoteStore((s) => s.lensOpen);
  const totalMatched = useMoteStore((s) => s.totalMatched);
  const setLens = useMoteStore((s) => s.setLens);
  const clearLens = useMoteStore((s) => s.clearLens);
  const setLensOpen = useMoteStore((s) => s.setLensOpen);

  const [queryDraft, setQueryDraft] = useState(lens.query);
  const [editingQuery, setEditingQuery] = useState(false);
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const composingRef = useRef(false);

  const currentTopic = useMemo(() => getViewTopics(view)[0] ?? null, [view]);
  const active = isLensActive(lens);
  const visible = lensOpen || active;
  const showInlineInput = editingQuery || (lensOpen && !active);

  useEffect(() => {
    setQueryDraft(lens.query);
  }, [lens.query]);

  useEffect(() => {
    if (showInlineInput) {
      requestAnimationFrame(() => inputRef.current?.focus());
    }
  }, [showInlineInput]);

  useEffect(() => {
    if (!lensOpen && !active) {
      setEditingQuery(false);
    }
  }, [lensOpen, active]);

  useEffect(() => {
    return () => {
      if (timerRef.current) clearTimeout(timerRef.current);
    };
  }, []);

  if (!visible || view.kind === "explorer") return null;

  const scheduleLensQuery = (val: string) => {
    if (timerRef.current) clearTimeout(timerRef.current);
    timerRef.current = setTimeout(() => {
      void setLens({ query: val });
    }, 180);
  };

  const handleQueryChange = (val: string) => {
    setQueryDraft(val);
    if (composingRef.current) return;
    scheduleLensQuery(val);
  };

  const commitQueryImmediately = () => {
    if (timerRef.current) {
      clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    if (queryDraft !== lens.query) {
      void setLens({ query: queryDraft });
    }
    setEditingQuery(false);
    if (!queryDraft.trim() && !active) {
      setLensOpen(false);
    }
  };

  const trimmedQuery = lens.query.trim();
  const noteKindLabel =
    lens.noteKind === "meeting"
      ? t("filter.meeting")
      : lens.noteKind === "todo"
        ? t("noteKind.todo")
        : lens.noteKind === "idea"
          ? t("noteKind.idea")
          : lens.noteKind === "reference"
            ? t("noteKind.reference")
            : lens.noteKind === "note"
              ? t("noteKind.note")
              : null;

  return (
    <div className="sticky top-0 z-10 border-b border-[var(--mote-border)] bg-[var(--mote-paper)]">
      <div className="mx-auto flex w-full max-w-[760px] items-center gap-1.5 overflow-x-auto px-6 py-1.5">
        {showInlineInput ? (
          <div className="relative flex min-w-[180px] flex-1 items-center">
            <Search
              className="pointer-events-none absolute left-2.5 h-3.5 w-3.5 text-[var(--mote-text-muted)]"
              strokeWidth={1.8}
            />
            <input
              ref={inputRef}
              type="text"
              value={queryDraft}
              onCompositionStart={() => {
                composingRef.current = true;
              }}
              onCompositionEnd={(e) => {
                composingRef.current = false;
                scheduleLensQuery(e.currentTarget.value);
              }}
              onChange={(e) => handleQueryChange(e.target.value)}
              onBlur={commitQueryImmediately}
              onKeyDown={(e) => {
                if (isImeComposing(e)) return;
                if (e.key === "Enter") {
                  e.preventDefault();
                  commitQueryImmediately();
                } else if (e.key === "Escape") {
                  e.preventDefault();
                  if (queryDraft) {
                    handleQueryChange("");
                  } else {
                    setEditingQuery(false);
                    setLensOpen(false);
                  }
                }
              }}
              placeholder={
                currentTopic
                  ? t("lens.placeholderTopic", { topic: currentTopic })
                  : view.kind === "trash"
                    ? t("lens.placeholderTrash")
                    : t("lens.placeholderAll")
              }
              className="h-7 w-full rounded-lg border border-[var(--mote-border)] bg-[var(--mote-card-fresh)] pl-8 pr-7 text-[12.5px] text-[var(--mote-text)] outline-none transition-colors placeholder:text-[var(--mote-text-muted)] focus:border-[var(--mote-accent)]"
            />
            {queryDraft && (
              <button
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => handleQueryChange("")}
                className="absolute right-2 rounded p-0.5 text-[var(--mote-text-muted)] hover:text-[var(--mote-text)]"
              >
                <X className="h-3 w-3" />
              </button>
            )}
          </div>
        ) : (
          <div className="flex min-w-0 flex-1 items-center gap-1.5 overflow-x-auto">
            {trimmedQuery && (
              <ActiveLensPill
                icon={<Search className="h-3 w-3" strokeWidth={1.8} />}
                label={`“${trimmedQuery}”`}
                onClickLabel={() => setEditingQuery(true)}
                onRemove={() => void setLens({ query: "" })}
                removeAria={t("main.clearFilter")}
              />
            )}
            {noteKindLabel && (
              <ActiveLensPill
                icon={<Mic className="h-3 w-3" strokeWidth={1.8} />}
                label={noteKindLabel}
                onRemove={() => void setLens({ noteKind: null })}
                removeAria={t("main.clearFilter")}
              />
            )}
            {lens.hasTodo && (
              <ActiveLensPill
                icon={<CheckSquare className="h-3 w-3" strokeWidth={1.8} />}
                label={t("filter.todo")}
                onRemove={() => void setLens({ hasTodo: false })}
                removeAria={t("main.clearFilter")}
              />
            )}
            {lens.hasImage && (
              <ActiveLensPill
                icon={<ImageIcon className="h-3 w-3" strokeWidth={1.8} />}
                label={t("filter.image")}
                onRemove={() => void setLens({ hasImage: false })}
                removeAria={t("main.clearFilter")}
              />
            )}
            {lens.hasCode && (
              <ActiveLensPill
                icon={<Code2 className="h-3 w-3" strokeWidth={1.8} />}
                label={t("filter.code")}
                onRemove={() => void setLens({ hasCode: false })}
                removeAria={t("main.clearFilter")}
              />
            )}
            {lens.hasLink && (
              <ActiveLensPill
                icon={<Link2 className="h-3 w-3" strokeWidth={1.8} />}
                label={locale === "en" ? "Link" : "链接"}
                onRemove={() => void setLens({ hasLink: false })}
                removeAria={t("main.clearFilter")}
              />
            )}
            {view.kind === "all" && lens.uncategorizedOnly && (
              <ActiveLensPill
                icon={<Inbox className="h-3 w-3" strokeWidth={1.8} />}
                label={t("filter.uncategorized")}
                onRemove={() => void setLens({ uncategorizedOnly: false })}
                removeAria={t("main.clearFilter")}
              />
            )}
          </div>
        )}

        <div className="ml-auto flex shrink-0 items-center gap-1">
          {active && (
            <span className="px-1 text-[11.5px] tabular-nums text-[var(--mote-accent)]">
              {t("lens.matchedCount", { count: totalMatched })}
            </span>
          )}
          <button
            type="button"
            onClick={() => {
              setEditingQuery(false);
              if (active) void clearLens();
              else setLensOpen(false);
            }}
            title={active ? t("lens.clearAndClose") : t("lens.close")}
            aria-label={active ? t("lens.clearAndClose") : t("lens.close")}
            className="flex h-6 w-6 items-center justify-center rounded-md text-[var(--mote-text-muted)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
    </div>
  );
}

function ActiveLensPill({
  icon,
  label,
  onClickLabel,
  onRemove,
  removeAria,
}: {
  icon: React.ReactNode;
  label: string;
  onClickLabel?: () => void;
  onRemove: () => void;
  removeAria: string;
}) {
  return (
    <span className="inline-flex h-6 shrink-0 items-center gap-1 rounded-full border border-[var(--mote-accent)]/35 bg-[var(--mote-accent-soft)]/75 pl-2 pr-1 text-[11.5px] font-medium text-[var(--mote-accent)]">
      {onClickLabel ? (
        <button
          type="button"
          onClick={onClickLabel}
          className="inline-flex items-center gap-1 transition-opacity hover:opacity-80"
        >
          {icon}
          <span className="max-w-[180px] truncate">{label}</span>
        </button>
      ) : (
        <span className="inline-flex items-center gap-1">
          {icon}
          <span className="max-w-[160px] truncate">{label}</span>
        </span>
      )}
      <button
        type="button"
        onClick={onRemove}
        aria-label={removeAria}
        className="flex h-4 w-4 items-center justify-center rounded-full text-[var(--mote-accent)]/75 transition-colors hover:bg-[var(--mote-accent)]/15 hover:text-[var(--mote-accent)]"
      >
        <X className="h-2.5 w-2.5" strokeWidth={2.2} />
      </button>
    </span>
  );
}
