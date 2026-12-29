import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Maximize2,
  CornerDownLeft,
  Mic,
  FileAudio,
  CheckSquare,
  Trash2,
  Sparkles,
  X,
} from "lucide-react";
import { useMoteStore } from "@/store/useMoteStore";
import { useI18n } from "@/i18n";
import { fileToBase64, isImeComposing } from "@/lib/ime";
import { moteApi } from "@/lib/moteApi";
import { getViewTopics, type SearchHit } from "@/types/mote";

interface PendingComposerImage {
  id: string;
  filename: string;
  previewUrl: string;
  base64Data: string;
}

const COMPOSER_DRAFT_STORAGE_KEY = "mote.streamComposerDraft";

// 模块级草稿缓存：切换至回收站等视图导致卸载时保留文本与粘贴图片，返回零丢稿
let cachedComposerDraftText: string | null = null;
let cachedComposerDraftImages: PendingComposerImage[] = [];

function readInitialComposerText(): string {
  if (cachedComposerDraftText !== null) {
    return cachedComposerDraftText;
  }
  try {
    const saved = window.sessionStorage.getItem(COMPOSER_DRAFT_STORAGE_KEY) ?? "";
    cachedComposerDraftText = saved;
    return saved;
  } catch {
    return "";
  }
}

function persistComposerText(text: string): void {
  cachedComposerDraftText = text;
  try {
    if (text) {
      window.sessionStorage.setItem(COMPOSER_DRAFT_STORAGE_KEY, text);
    } else {
      window.sessionStorage.removeItem(COMPOSER_DRAFT_STORAGE_KEY);
    }
  } catch {
    // 忽略 sessionStorage 异常
  }
}

function persistComposerImages(images: PendingComposerImage[]): void {
  cachedComposerDraftImages = images;
}

export const StreamComposer = React.memo(function StreamComposer() {
  const { t } = useI18n();
  const view = useMoteStore((s) => s.view);
  // 仅在回收站视角订阅轻量的布尔状态，普通视图 0 次无关卡片重绘
  const hasTrashCards = useMoteStore(
    (s) => s.view.kind === "trash" && s.streamOrderIds.length > 0,
  );
  const allTrashSelected = useMoteStore(
    (s) =>
      s.view.kind === "trash" &&
      s.streamOrderIds.length > 0 &&
      s.selectedTrashCount >= s.streamOrderIds.length &&
      s.streamOrderIds.every((id) => Boolean(s.selectedTrashIds[id])),
  );
  const trashSelectMode = useMoteStore((s) => s.view.kind === "trash" && s.trashSelectMode);
  const composerFocusNonce = useMoteStore((s) => s.composerFocusNonce);
  const hasActiveRecording = useMoteStore((s) => Boolean(s.activeRecording));
  const createNewNote = useMoteStore((s) => s.createNewNote);
  const openFocusDraft = useMoteStore((s) => s.openFocusDraft);
  const openFocusModal = useMoteStore((s) => s.openFocusModal);
  const createAndStartRecording = useMoteStore((s) => s.createAndStartRecording);
  const createAndImportAudioFile = useMoteStore((s) => s.createAndImportAudioFile);
  const enterTrashSelectMode = useMoteStore((s) => s.enterTrashSelectMode);
  const exitTrashSelectMode = useMoteStore((s) => s.exitTrashSelectMode);
  const toggleSelectAllTrash = useMoteStore((s) => s.toggleSelectAllTrash);
  const emptyTrashAll = useMoteStore((s) => s.emptyTrashAll);

  const [draft, setDraft] = useState<string>(() => readInitialComposerText());
  const [committedDraft, setCommittedDraft] = useState<string>(() => readInitialComposerText());
  const [images, setImages] = useState<PendingComposerImage[]>(() => cachedComposerDraftImages);
  const [focused, setFocused] = useState(false);
  const [draggingOver, setDraggingOver] = useState(false);
  const [voiceBusy, setVoiceBusy] = useState(false);
  const [confirmEmptyTrash, setConfirmEmptyTrash] = useState(false);
  const [emptyingTrash, setEmptyingTrash] = useState(false);
  const [relatedSuggestions, setRelatedSuggestions] = useState<SearchHit[]>([]);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const draftRef = useRef(draft);
  const imagesRef = useRef<PendingComposerImage[]>(images);
  const composingRef = useRef(false);
  const suggestSeqRef = useRef(0);
  const suggestTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  draftRef.current = draft;
  imagesRef.current = images;

  useEffect(() => {
    if (view.kind !== "trash" || !hasTrashCards) {
      setConfirmEmptyTrash(false);
    }
  }, [view.kind, hasTrashCards]);

  useEffect(() => {
    if (composerFocusNonce > 0) {
      textareaRef.current?.focus();
    }
  }, [composerFocusNonce]);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(260, Math.max(46, el.scrollHeight))}px`;
  }, [draft, view.kind]);

  // 卸载或切视图前将最新草稿回写模块级缓存，返回时不丢稿
  useEffect(() => {
    return () => {
      persistComposerText(draftRef.current);
      persistComposerImages(imagesRef.current);
    };
  }, []);

  // P3 写作中主动推送：停顿 600ms 静默召回 1~3 条高度相关的旧卡片，严格遵守 IME 与竞态守卫
  useEffect(() => {
    if (suggestTimerRef.current) {
      clearTimeout(suggestTimerRef.current);
      suggestTimerRef.current = null;
    }
    const q = committedDraft.trim();
    if (view.kind === "trash" || !focused || q.length < 8) {
      suggestSeqRef.current += 1;
      if (q.length < 8 || view.kind === "trash") {
        setRelatedSuggestions([]);
      }
      return;
    }

    const seq = ++suggestSeqRef.current;
    suggestTimerRef.current = setTimeout(() => {
      void moteApi
        .searchNotes({ query: q, limit: 3, mode: "hybrid" })
        .then((hits) => {
          if (seq !== suggestSeqRef.current) return;
          setRelatedSuggestions(hits.slice(0, 3));
        })
        .catch(() => {
          // 写作中联想偶发失败静默忽略，绝不打断输入
        });
    }, 600);

    return () => {
      if (suggestTimerRef.current) {
        clearTimeout(suggestTimerRef.current);
        suggestTimerRef.current = null;
      }
    };
  }, [committedDraft, focused, view.kind]);

  const updateDraft = useCallback((next: string, commit: boolean) => {
    draftRef.current = next;
    setDraft(next);
    persistComposerText(next);
    if (commit) {
      setCommittedDraft(next);
    }
  }, []);

  const updateImages = useCallback((updater: (prev: PendingComposerImage[]) => PendingComposerImage[]) => {
    setImages((prev) => {
      const next = updater(prev);
      imagesRef.current = next;
      persistComposerImages(next);
      return next;
    });
  }, []);

  const appendImageFiles = useCallback(
    async (files: File[]) => {
      const imageFiles = files.filter((f) => f.type.startsWith("image/"));
      if (imageFiles.length === 0) return;

      const results = await Promise.all(
        imageFiles.map(async (file): Promise<PendingComposerImage | null> => {
          try {
            const base64Data = await fileToBase64(file);
            const previewUrl = URL.createObjectURL(file);
            return {
              id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
              filename: file.name || `paste-${Date.now()}.png`,
              previewUrl,
              base64Data,
            };
          } catch {
            return null;
          }
        }),
      );

      const added = results.filter((item): item is PendingComposerImage => item !== null);
      if (added.length > 0) {
        updateImages((prev) => [...prev, ...added]);
      } else {
        useMoteStore.getState().showNotice(t("card.pasteImageFailed"));
      }
    },
    [t, updateImages],
  );

  const removeImage = useCallback(
    (id: string) => {
      updateImages((prev) => {
        const target = prev.find((img) => img.id === id);
        if (target) URL.revokeObjectURL(target.previewUrl);
        return prev.filter((img) => img.id !== id);
      });
    },
    [updateImages],
  );

  if (view.kind === "trash") {
    const hasCards = hasTrashCards;
    const allSelected = allTrashSelected;

    return (
      <div className="mt-5 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[var(--mote-border)] bg-[var(--mote-card-fresh)]/85 px-4 py-2.5 text-[12.5px]">
        <span className="min-w-0 flex-1 text-[var(--mote-text-secondary)]">
          {trashSelectMode ? t("trash.selectHint") : t("composer.trashNotice")}
        </span>

        {hasCards && (
          <div className="flex shrink-0 items-center gap-1.5">
            {trashSelectMode ? (
              <>
                <button
                  type="button"
                  onClick={toggleSelectAllTrash}
                  className="rounded-lg px-2.5 py-1 text-[12px] text-[var(--mote-text-secondary)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
                >
                  {allSelected ? t("trash.deselectAll") : t("trash.selectAll")}
                </button>
                <button
                  type="button"
                  onClick={exitTrashSelectMode}
                  className="rounded-lg bg-[var(--mote-hover)] px-2.5 py-1 text-[12px] font-medium text-[var(--mote-text)] transition-colors hover:opacity-85"
                >
                  {t("trash.doneSelecting")}
                </button>
              </>
            ) : confirmEmptyTrash ? (
              <>
                <button
                  type="button"
                  disabled={emptyingTrash}
                  onClick={async () => {
                    setEmptyingTrash(true);
                    try {
                      await emptyTrashAll();
                      setConfirmEmptyTrash(false);
                    } finally {
                      setEmptyingTrash(false);
                    }
                  }}
                  className="rounded-lg bg-[var(--mote-danger)] px-2.5 py-1 text-[12px] font-medium text-white transition-opacity hover:opacity-90 disabled:opacity-50"
                >
                  {emptyingTrash ? t("common.deleting") : t("trash.confirmEmpty")}
                </button>
                <button
                  type="button"
                  disabled={emptyingTrash}
                  onClick={() => setConfirmEmptyTrash(false)}
                  className="rounded-lg px-2 py-1 text-[12px] text-[var(--mote-text-secondary)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
                >
                  {t("common.cancel")}
                </button>
              </>
            ) : (
              <>
                <button
                  type="button"
                  onClick={enterTrashSelectMode}
                  className="flex items-center gap-1 rounded-lg px-2.5 py-1 text-[12px] text-[var(--mote-text-secondary)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
                >
                  <CheckSquare className="h-3.5 w-3.5" strokeWidth={1.7} />
                  <span>{t("trash.select")}</span>
                </button>
                <button
                  type="button"
                  onClick={() => setConfirmEmptyTrash(true)}
                  className="flex items-center gap-1 rounded-lg px-2.5 py-1 text-[12px] text-[var(--mote-danger)] transition-colors hover:bg-[var(--mote-danger-soft)]"
                >
                  <Trash2 className="h-3.5 w-3.5" strokeWidth={1.7} />
                  <span>{t("trash.empty")}</span>
                </button>
              </>
            )}
          </div>
        )}
      </div>
    );
  }

  const clearDraftState = (revokeImages = true) => {
    draftRef.current = "";
    setDraft("");
    setCommittedDraft("");
    persistComposerText("");
    if (revokeImages) {
      for (const img of imagesRef.current) {
        URL.revokeObjectURL(img.previewUrl);
      }
    }
    imagesRef.current = [];
    setImages([]);
    persistComposerImages([]);
    suggestSeqRef.current += 1;
    setRelatedSuggestions([]);
  };

  // 零摩擦连续输入：立刻捕获当前快照并清空输入框，后台创建笔记与并行上传附件，绝不锁死输入框
  const handleSubmit = (openFocus = false) => {
    const rawText = draftRef.current;
    const text = rawText.trim();
    const pendingImages = [...imagesRef.current];
    if (!text && pendingImages.length === 0) {
      if (openFocus) {
        clearDraftState();
        openFocusDraft();
      }
      return;
    }

    // 暂不 revoke pendingImages 的 URL，待上传完成再释放，失败时可无损恢复
    clearDraftState(false);

    void (async () => {
      let createdId: string | null = null;
      try {
        // 若携带图片且用户点了「放大编辑」，先落盘图片再开全屏，杜绝后台上传完成覆写用户在全屏里的新输入
        const deferOpenFocus = openFocus && pendingImages.length > 0;
        const created = await createNewNote(
          text || t("quickCapture.imageNoteFallback"),
          { openFocus: openFocus && !deferOpenFocus },
        );
        createdId = created.meta.id;
        if (pendingImages.length > 0) {
          const savedAttachments = await Promise.all(
            pendingImages.map((img) =>
              moteApi.saveAttachment({
                noteId: created.meta.id,
                filename: img.filename,
                base64Data: img.base64Data,
              }),
            ),
          );
          const mdImages = pendingImages.map(
            (img, idx) =>
              `![${img.filename.replace(/\.[^.]+$/, "")}](${savedAttachments[idx].relative_path})`,
          );
          const combined = text ? `${text}\n\n${mdImages.join("\n")}` : mdImages.join("\n");
          await useMoteStore.getState().saveCardContent(created.meta.id, combined);
          if (deferOpenFocus) {
            void useMoteStore.getState().openFocusModal(created.meta.id);
          }
        }
        for (const img of pendingImages) {
          URL.revokeObjectURL(img.previewUrl);
        }
      } catch (err) {
        console.error("创建笔记失败", err);
        useMoteStore
          .getState()
          .showNotice(err instanceof Error && err.message ? err.message : t("toast.saveConflict"));
        // 若首步笔记已落盘仅附件失败，避免再次恢复纯文本造成重复孤儿笔记，直接打开已建笔记提示用户重贴图片
        if (createdId) {
          for (const img of pendingImages) {
            URL.revokeObjectURL(img.previewUrl);
          }
          if (openFocus) {
            void useMoteStore.getState().openFocusModal(createdId);
          }
        } else if (!draftRef.current.trim() && imagesRef.current.length === 0) {
          updateDraft(rawText, true);
          if (pendingImages.length > 0) {
            updateImages(() => pendingImages);
          }
        } else {
          for (const img of pendingImages) {
            URL.revokeObjectURL(img.previewUrl);
          }
        }
      }
    })();
  };

  const handleQuickRecord = async () => {
    if (voiceBusy) return;
    setVoiceBusy(true);
    try {
      const created = await createAndStartRecording({
        initialBody: draftRef.current.trim(),
        openFocus: false,
      });
      if (created) {
        clearDraftState();
      }
    } finally {
      setVoiceBusy(false);
    }
  };

  const handleQuickImportAudio = async () => {
    if (voiceBusy) return;
    setVoiceBusy(true);
    try {
      const created = await createAndImportAudioFile({
        initialBody: draftRef.current.trim(),
        openFocus: true,
      });
      if (created) {
        clearDraftState();
      }
    } finally {
      setVoiceBusy(false);
    }
  };

  const handlePaste = async (e: React.ClipboardEvent<HTMLTextAreaElement>) => {
    const items = e.clipboardData?.items;
    if (!items) return;
    const imageFiles: File[] = [];
    for (const item of Array.from(items)) {
      if (item.kind === "file" && item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) imageFiles.push(file);
      }
    }
    if (imageFiles.length === 0) return;
    e.preventDefault();
    await appendImageFiles(imageFiles);
  };

  const handleDragOver = (e: React.DragEvent<HTMLDivElement>) => {
    const types = Array.from(e.dataTransfer?.types ?? []);
    if (types.includes("Files")) {
      e.preventDefault();
      e.dataTransfer.dropEffect = "copy";
      if (!draggingOver) setDraggingOver(true);
    }
  };

  const handleDragLeave = (e: React.DragEvent<HTMLDivElement>) => {
    if (e.currentTarget.contains(e.relatedTarget as Node | null)) return;
    setDraggingOver(false);
  };

  const handleDrop = async (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDraggingOver(false);
    const files = Array.from(e.dataTransfer?.files ?? []);
    if (files.length === 0) return;
    await appendImageFiles(files);
    textareaRef.current?.focus();
  };

  const currentTopic = getViewTopics(view)[0] ?? null;
  const placeholderText = currentTopic
    ? t("composer.placeholderTopic", { topic: currentTopic })
    : t("composer.placeholderAll");
  const canSubmit = Boolean(draft.trim() || images.length > 0);

  return (
    <div
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={(e) => void handleDrop(e)}
      onMouseDown={(e) => {
        if (e.button !== 0) return;
        const target = e.target as HTMLElement | null;
        if (target && !target.closest("textarea, button, a")) {
          e.preventDefault();
          textareaRef.current?.focus();
        }
      }}
      className={`relative z-20 mt-5 rounded-[14px] bg-[var(--mote-card-fresh)] px-5 py-3.5 transition-shadow duration-150 ${
        draggingOver
          ? "ring-2 ring-[var(--mote-accent)]/60 shadow-[var(--mote-card-shadow-focus)]"
          : focused
            ? "shadow-[var(--mote-card-shadow-focus)]"
            : "shadow-[var(--mote-card-shadow)] hover:shadow-[var(--mote-card-shadow-hover)]"
      }`}
    >
      <textarea
        ref={textareaRef}
        value={draft}
        onFocus={() => setFocused(true)}
        onBlur={() => setFocused(false)}
        onCompositionStart={() => {
          composingRef.current = true;
        }}
        onCompositionEnd={(e) => {
          composingRef.current = false;
          updateDraft(e.currentTarget.value, true);
        }}
        onChange={(e) => {
          updateDraft(e.target.value, !composingRef.current);
        }}
        onPaste={(e) => void handlePaste(e)}
        onKeyDown={(e) => {
          if (isImeComposing(e)) return;
          if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
            e.preventDefault();
            handleSubmit(false);
          } else if (
            (e.metaKey || e.ctrlKey) &&
            e.shiftKey &&
            e.key.toLowerCase() === "f"
          ) {
            e.preventDefault();
            handleSubmit(true);
          }
        }}
        placeholder={placeholderText}
        rows={2}
        className="w-full resize-none bg-transparent text-[15px] leading-[1.72] text-[var(--mote-text)] caret-[var(--mote-accent)] outline-none placeholder:text-[var(--mote-text-muted)]/65"
      />

      {images.length > 0 && (
        <div className="mt-2 flex flex-wrap gap-2">
          {images.map((img) => (
            <div
              key={img.id}
              className="anim-image-reveal group relative h-14 w-16 overflow-hidden rounded-lg border border-[var(--mote-border)] bg-[var(--mote-code-bg)]"
            >
              <img
                src={img.previewUrl}
                alt={img.filename}
                className="h-full w-full object-cover"
              />
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  removeImage(img.id);
                }}
                className="absolute right-1 top-1 flex h-4 w-4 items-center justify-center rounded-full bg-black/60 text-white opacity-0 transition-opacity group-hover:opacity-100"
                title={t("quickCapture.removeImage")}
              >
                <X className="h-2.5 w-2.5" />
              </button>
            </div>
          ))}
        </div>
      )}

      <div className="mt-1.5 flex items-center justify-between">
        <div className="flex flex-wrap items-center gap-1.5">
          {currentTopic && (
            <span className="rounded-md bg-[var(--mote-active)] px-2 py-0.5 text-[11px] text-[var(--mote-accent)]">
              {currentTopic}
            </span>
          )}
        </div>

        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => void handleQuickRecord()}
            disabled={voiceBusy}
            title={
              hasActiveRecording
                ? t("composer.recordingTooltip")
                : t("composer.quickRecordTooltip")
            }
            aria-label={
              hasActiveRecording
                ? t("composer.recordingTooltip")
                : t("composer.quickRecordTooltip")
            }
            className={`flex h-7 items-center justify-center rounded-lg transition-colors ${
              hasActiveRecording
                ? "gap-1 bg-[var(--mote-danger-soft)] px-2 text-[11.5px] text-[var(--mote-danger)]"
                : "w-7 text-[var(--mote-text-muted)] hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
            }`}
          >
            {hasActiveRecording ? (
              <>
                <span className="anim-breathe h-1.5 w-1.5 rounded-full bg-[var(--mote-danger)]" />
                <span>{t("composer.recording")}</span>
              </>
            ) : (
              <Mic className="h-3.5 w-3.5" />
            )}
          </button>

          <button
            type="button"
            onClick={() => void handleQuickImportAudio()}
            disabled={voiceBusy}
            title={t("composer.importAudioTooltip")}
            aria-label={t("composer.importAudioTooltip")}
            className="flex h-7 w-7 items-center justify-center rounded-lg text-[var(--mote-text-muted)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)] disabled:opacity-40"
          >
            <FileAudio className="h-3.5 w-3.5" />
          </button>

          <button
            type="button"
            onClick={() => handleSubmit(true)}
            title={t("composer.focusTooltip")}
            className="flex h-7 w-7 items-center justify-center rounded-lg text-[var(--mote-text-muted)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
          >
            <Maximize2 className="h-3.5 w-3.5" />
          </button>

          <button
            type="button"
            onClick={() => handleSubmit(false)}
            disabled={!canSubmit}
            title={t("composer.saveTooltip")}
            className="flex h-7 w-7 items-center justify-center rounded-lg bg-[var(--mote-accent)] text-white transition-opacity hover:opacity-90 disabled:opacity-25"
          >
            <CornerDownLeft className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* 绝对定位悬浮联想条：不改变 StreamComposer 自身占位高度，消除浮现/收起顶跳下方瀑布流的抖动 */}
      {focused && relatedSuggestions.length > 0 && (
        <div className="anim-qc-enter absolute left-0 right-0 top-full z-30 mt-1.5 flex flex-wrap items-center gap-1.5 rounded-xl border border-[var(--mote-border-strong)] bg-[var(--mote-surface-elevated)]/95 px-3 py-2 shadow-[var(--mote-shadow-float)] backdrop-blur-md">
          <span className="inline-flex shrink-0 items-center gap-1 text-[11px] text-[var(--mote-text-muted)]">
            <Sparkles className="h-3 w-3 text-[var(--mote-accent)]/80" strokeWidth={1.8} />
            <span>{t("composer.relatedHint")}</span>
          </span>
          {relatedSuggestions.map((hit) => {
            const firstTopic = hit.note.topics?.[0] ?? null;
            return (
              <button
                key={hit.note.id}
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => void openFocusModal(hit.note.id)}
                title={hit.note.title}
                className="inline-flex max-w-[220px] items-center gap-1 rounded-md border border-[var(--mote-border)] bg-[var(--mote-paper)]/90 px-2 py-0.5 text-[11.5px] text-[var(--mote-text-secondary)] transition-colors hover:border-[var(--mote-accent)]/40 hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
              >
                <span className="truncate">{hit.note.title}</span>
                {firstTopic && (
                  <span className="shrink-0 text-[10.5px] text-[var(--mote-accent)]/85">
                    #{firstTopic}
                  </span>
                )}
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
});
