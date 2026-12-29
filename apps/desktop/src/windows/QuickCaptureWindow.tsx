import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { Check, Image as ImageIcon, X, CornerDownLeft, RotateCcw } from "lucide-react";
import { getCurrentWindow, LogicalSize } from "@tauri-apps/api/window";
import { fileToBase64, isImeComposing } from "@/lib/ime";
import { isTauriEnv, moteApi, subscribeEvent } from "@/lib/moteApi";
import { useI18n } from "@/i18n";
import { ContextMenuHost } from "@/components/overlays/ContextMenu";

interface PendingImage {
  id: string;
  filename: string;
  previewUrl: string;
  base64Data: string;
  savedRelativePath?: string;
}

interface StashedTextDraft {
  text: string;
  savedAt: number;
}

const QC_DRAFT_STORAGE_KEY = "mote.quickCaptureDraft";
const QC_DRAFT_TTL_MS = 5 * 60 * 1000;
const QC_WINDOW_WIDTH = 580;
const QC_MIN_HEIGHT = 260;
const QC_MAX_HEIGHT = 520;

function readSessionTextDraft(): string {
  try {
    const raw = window.sessionStorage.getItem(QC_DRAFT_STORAGE_KEY);
    if (!raw) return "";
    const parsed = JSON.parse(raw) as Partial<StashedTextDraft>;
    if (
      typeof parsed.text !== "string" ||
      typeof parsed.savedAt !== "number" ||
      Date.now() - parsed.savedAt > QC_DRAFT_TTL_MS
    ) {
      window.sessionStorage.removeItem(QC_DRAFT_STORAGE_KEY);
      return "";
    }
    return parsed.text;
  } catch {
    return "";
  }
}

function writeSessionTextDraft(text: string): void {
  try {
    if (!text.trim()) {
      window.sessionStorage.removeItem(QC_DRAFT_STORAGE_KEY);
      return;
    }
    const payload: StashedTextDraft = { text, savedAt: Date.now() };
    window.sessionStorage.setItem(QC_DRAFT_STORAGE_KEY, JSON.stringify(payload));
  } catch {
    // 忽略 sessionStorage 不可用场景
  }
}

function clearSessionTextDraft(): void {
  try {
    window.sessionStorage.removeItem(QC_DRAFT_STORAGE_KEY);
  } catch {
    // 忽略 sessionStorage 不可用场景
  }
}

export function QuickCaptureWindow() {
  const { t } = useI18n();
  const [text, setText] = useState(() => readSessionTextDraft());
  const [images, setImages] = useState<PendingImage[]>([]);
  const [restoredFromDraft, setRestoredFromDraft] = useState(() =>
    Boolean(readSessionTextDraft().trim()),
  );
  const [draggingOver, setDraggingOver] = useState(false);
  const [previewDoneBanner, setPreviewDoneBanner] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);

  const cardRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const textRef = useRef(text);
  const imagesRef = useRef<PendingImage[]>(images);
  const stashedImagesRef = useRef<{ items: PendingImage[]; savedAt: number } | null>(null);
  const lastWindowHeightRef = useRef<number>(0);
  // 若首步 createNote 成功但后续图片保存失败，重试时复用同一笔记 ID 避免产生孤儿笔记
  const inProgressNoteRef = useRef<{ id: string; version: number } | null>(null);

  textRef.current = text;
  imagesRef.current = images;

  // 有未提交草稿/图片/错误态时锁定防失焦自动隐藏，避免从 Finder 拖图或看报错时窗口闪退
  useEffect(() => {
    const shouldLock = Boolean(text.trim() || images.length > 0 || saveError);
    void moteApi.setQuickCaptureBlurLocked(shouldLock);
  }, [text, images.length, saveError]);

  const focusInput = useCallback(() => {
    requestAnimationFrame(() => {
      const el = textareaRef.current;
      if (!el) return;
      el.focus();
      const len = el.value.length;
      el.setSelectionRange(len, len);
    });
  }, []);

  const revokeImageUrls = useCallback((list: PendingImage[]) => {
    for (const img of list) {
      URL.revokeObjectURL(img.previewUrl);
    }
  }, []);

  const clearStashedImages = useCallback(() => {
    if (stashedImagesRef.current) {
      revokeImageUrls(stashedImagesRef.current.items);
      stashedImagesRef.current = null;
    }
  }, [revokeImageUrls]);

  const clearAllDraftAndInputs = useCallback(() => {
    clearSessionTextDraft();
    clearStashedImages();
    revokeImageUrls(imagesRef.current);
    imagesRef.current = [];
    setImages([]);
    setText("");
    textRef.current = "";
    setRestoredFromDraft(false);
    setSaveError(null);
    inProgressNoteRef.current = null;
  }, [clearStashedImages, revokeImageUrls]);

  const restoreStashedDraftIfFresh = useCallback(() => {
    if (textRef.current.trim() || imagesRef.current.length > 0) {
      return;
    }
    const savedText = readSessionTextDraft();
    let savedImages: PendingImage[] = [];
    if (stashedImagesRef.current) {
      if (Date.now() - stashedImagesRef.current.savedAt <= QC_DRAFT_TTL_MS) {
        savedImages = stashedImagesRef.current.items;
        stashedImagesRef.current = null;
      } else {
        clearStashedImages();
      }
    }
    if (savedText.trim() || savedImages.length > 0) {
      setText(savedText);
      textRef.current = savedText;
      if (savedImages.length > 0) {
        imagesRef.current = savedImages;
        setImages(savedImages);
      }
      setRestoredFromDraft(true);
    }
  }, [clearStashedImages]);

  // 动态同步 Tauri 窗口高度，彻底解决 280px 裁切底部保存按钮问题
  const syncWindowHeight = useCallback(() => {
    if (!isTauriEnv()) return;
    const cardEl = cardRef.current;
    if (!cardEl) return;
    const cardHeight = Math.ceil(cardEl.getBoundingClientRect().height);
    if (cardHeight <= 0) return;
    // 外层 p-3 = 上下共 24px，留 4px 阴影余量
    const targetHeight = Math.max(
      QC_MIN_HEIGHT,
      Math.min(QC_MAX_HEIGHT, cardHeight + 28),
    );
    if (Math.abs(targetHeight - lastWindowHeightRef.current) < 2) return;
    lastWindowHeightRef.current = targetHeight;
    void getCurrentWindow()
      .setSize(new LogicalSize(QC_WINDOW_WIDTH, targetHeight))
      .catch(() => {
        // 忽略非 Tauri 或窗口瞬态调整错误
      });
  }, []);

  // 打开自动聚焦 & 监听 Tauri 预热唤起事件（5 分钟内重开自动恢复暂存草稿）
  useEffect(() => {
    document.body.classList.add("mode-quick-capture");
    focusInput();

    const unsub = subscribeEvent("focus-quick-capture", () => {
      setPreviewDoneBanner(false);
      setSaveError(null);
      restoreStashedDraftIfFresh();
      focusInput();
      requestAnimationFrame(() => syncWindowHeight());
    });

    return () => {
      document.body.classList.remove("mode-quick-capture");
      unsub();
      revokeImageUrls(imagesRef.current);
      imagesRef.current = [];
      clearStashedImages();
    };
  }, [focusInput, restoreStashedDraftIfFresh, revokeImageUrls, clearStashedImages, syncWindowHeight]);

  // 自动弹性撑高 textarea（上限 310px，保证图片区 + 底栏永远完整可见）
  useLayoutEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(Math.max(el.scrollHeight, 108), 310)}px`;
    syncWindowHeight();
  }, [text, images.length, saveError, previewDoneBanner, restoredFromDraft, syncWindowHeight]);

  useEffect(() => {
    const cardEl = cardRef.current;
    if (!cardEl || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(() => {
      syncWindowHeight();
    });
    observer.observe(cardEl);
    return () => observer.disconnect();
  }, [syncWindowHeight]);

  const appendImageFiles = useCallback(async (files: File[]) => {
    const imageFiles = files.filter((f) => f.type.startsWith("image/"));
    if (imageFiles.length === 0) return;

    const results = await Promise.all(
      imageFiles.map(async (file): Promise<PendingImage | null> => {
        try {
          const base64Data = await fileToBase64(file);
          const previewUrl = URL.createObjectURL(file);
          return {
            id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
            filename: file.name || `capture-${Date.now()}.png`,
            previewUrl,
            base64Data,
          };
        } catch (err) {
          console.error("读取图片失败", err);
          return null;
        }
      }),
    );

    const added = results.filter((item): item is PendingImage => item !== null);
    if (added.length > 0) {
      setImages((prev) => [...prev, ...added]);
      setRestoredFromDraft(false);
      setPreviewDoneBanner(false);
      setSaveError(null);
    }
  }, []);

  const handlePaste = async (e: React.ClipboardEvent<HTMLTextAreaElement>) => {
    const items = e.clipboardData?.items;
    if (!items) return;
    const imageFiles: File[] = [];
    for (const item of Array.from(items)) {
      if (item.type.startsWith("image/")) {
        const f = item.getAsFile();
        if (f) imageFiles.push(f);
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
    focusInput();
  };

  const removeImage = (id: string) => {
    setImages((prev) => {
      const target = prev.find((i) => i.id === id);
      if (target) URL.revokeObjectURL(target.previewUrl);
      return prev.filter((i) => i.id !== id);
    });
    setRestoredFromDraft(false);
  };

  // Esc 关闭不再永久销毁草稿：首次按 Esc 暂存至 sessionStorage（5 分钟内重开自动恢复），再按一次 Esc 清空
  const handleCancel = useCallback(() => {
    const hasContent = Boolean(textRef.current.trim() || imagesRef.current.length > 0);
    setSaveError(null);

    if (!hasContent) {
      clearAllDraftAndInputs();
      if (isTauriEnv()) {
        void moteApi.hideQuickCapture();
      }
      return;
    }

    if (restoredFromDraft) {
      clearAllDraftAndInputs();
      if (isTauriEnv()) {
        void moteApi.hideQuickCapture();
      }
      return;
    }

    // 暂存当前草稿（文本进 sessionStorage，图片保留在常驻窗口内存 5 分钟），不销毁
    writeSessionTextDraft(textRef.current);
    inProgressNoteRef.current = null;
    if (imagesRef.current.length > 0) {
      if (stashedImagesRef.current) {
        revokeImageUrls(stashedImagesRef.current.items);
      }
      stashedImagesRef.current = {
        items: [...imagesRef.current],
        savedAt: Date.now(),
      };
    } else {
      clearStashedImages();
    }

    if (isTauriEnv()) {
      // 清空当前视图但保留暂存，重开时自动恢复
      imagesRef.current = [];
      setImages([]);
      setText("");
      textRef.current = "";
      setRestoredFromDraft(false);
      void moteApi.hideQuickCapture();
    } else {
      setRestoredFromDraft(true);
    }
  }, [clearAllDraftAndInputs, clearStashedImages, restoredFromDraft, revokeImageUrls]);

  // 0ms 秒记：按下 ⌘Enter 立即隐藏窗口，后台异步创建笔记 + Promise.all 并行上传附件，出错才恢复显示
  const handleSave = useCallback(() => {
    const rawText = textRef.current;
    const trimmed = rawText.trim();
    const currentImages = [...imagesRef.current];
    if (!trimmed && currentImages.length === 0) {
      handleCancel();
      return;
    }

    const reuseNote = inProgressNoteRef.current;
    inProgressNoteRef.current = null;

    // 保留 sessionStorage 中的待落盘快照直到后台成功写入后再清理，避免落盘前重载丢稿
    writeSessionTextDraft(rawText);
    clearStashedImages();
    setSaveError(null);
    setRestoredFromDraft(false);
    setText("");
    textRef.current = "";
    imagesRef.current = [];
    setImages([]);

    if (isTauriEnv()) {
      void moteApi.hideQuickCapture();
    } else {
      setPreviewDoneBanner(true);
      focusInput();
    }

    void (async () => {
      let targetNote = reuseNote;
      try {
        if (!targetNote) {
          const created = await moteApi.createNote({
            body: trimmed || t("quickCapture.imageNoteFallback"),
          });
          targetNote = { id: created.meta.id, version: created.meta.version };
        }

        if (currentImages.length > 0) {
          const noteId = targetNote.id;
          const relPaths = await Promise.all(
            currentImages.map(async (img) => {
              if (img.savedRelativePath) return img.savedRelativePath;
              const saved = await moteApi.saveAttachment({
                noteId,
                filename: img.filename,
                base64Data: img.base64Data,
              });
              img.savedRelativePath = saved.relative_path;
              return saved.relative_path;
            }),
          );
          const mdImages = currentImages.map(
            (img, idx) => `![${img.filename.replace(/\.[^.]+$/, "")}](${relPaths[idx]})`,
          );
          const combined = trimmed
            ? `${trimmed}\n\n${mdImages.join("\n")}`
            : mdImages.join("\n");
          await moteApi.updateNoteContent({
            id: targetNote.id,
            body: combined,
            expectedVersion: targetNote.version,
          });
        } else if (reuseNote) {
          // 复用既有笔记重试时即使已移除全部图片，仍需把可能修改过的正文写盘
          await moteApi.updateNoteContent({
            id: targetNote.id,
            body: trimmed || t("quickCapture.imageNoteFallback"),
            expectedVersion: targetNote.version,
          });
        }

        // 全部落盘成功后，仅当 sessionStorage 中的快照仍对应本条内容时清理，避免误清用户新开草稿
        if (readSessionTextDraft() === rawText) {
          clearSessionTextDraft();
        }

        // 同步主窗自动归类触发规则（后台无阻塞）：
        const savedNoteId = targetNote.id;
        if (trimmed.length >= 2) {
          void moteApi
            .getConfig()
            .then((cfg) => {
              const autoOrg = cfg.auto_organize_enabled ?? true;
              if (!autoOrg) return;
              if (trimmed.length < 12) {
                const allowQuickNotes =
                  (cfg.short_note_fallback_mode ?? "quick_notes") !== "uncategorized";
                if (!allowQuickNotes) return;
              }
              return moteApi.aiOrganizeNote(savedNoteId);
            })
            .catch(() => {
              // 后台归类偶发网络异常静默忽略，正文已安全落盘
            });
        }

        // 全部落盘成功后统一回收 Blob URL
        revokeImageUrls(currentImages);
      } catch (err) {
        console.error("速记保存失败", err);
        const msg =
          err instanceof Error && err.message
            ? err.message
            : typeof err === "string" && err
              ? err
              : t("toast.saveConflict");

        // 保留已创建的笔记 ID 与未释放预览图，恢复窗口让用户无损重试
        if (targetNote) {
          inProgressNoteRef.current = targetNote;
        }
        setPreviewDoneBanner(false);
        setSaveError(msg);
        if (!textRef.current.trim() && imagesRef.current.length === 0) {
          setText(rawText);
          textRef.current = rawText;
          imagesRef.current = currentImages;
          setImages(currentImages);
        } else {
          // 极端情况：后台失败前用户已重开并输入了新内容，则把失败内容拼到下方防丢稿
          const merged = `${textRef.current}\n\n${rawText}`.trim();
          setText(merged);
          textRef.current = merged;
          if (currentImages.length > 0) {
            const nextImgs = [...imagesRef.current, ...currentImages];
            imagesRef.current = nextImgs;
            setImages(nextImgs);
          }
        }
        if (isTauriEnv()) {
          void moteApi.setQuickCaptureBlurLocked(true);
          void moteApi.showQuickCapture().catch(() => {
            const win = getCurrentWindow();
            void win
              .show()
              .then(() => win.setFocus())
              .catch(() => {});
          });
        }
        focusInput();
      }
    })();
  }, [clearStashedImages, focusInput, handleCancel, revokeImageUrls, t]);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (isImeComposing(e)) return;
    if (e.key === "Escape") {
      e.preventDefault();
      handleCancel();
    } else if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      handleSave();
    }
  };

  const draftRestoredHint = t("quickCapture.draftRestoredHint");
  const clearDraftLabel = t("quickCapture.clearDraft");

  return (
    <div
      className={`flex h-full w-full items-start justify-center p-3 ${
        isTauriEnv() ? "bg-transparent" : "min-h-screen bg-[var(--mote-list)] pt-16"
      }`}
    >
      <div
        ref={cardRef}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={(e) => void handleDrop(e)}
        className={`anim-qc-enter relative w-full max-w-[560px] overflow-hidden rounded-2xl border bg-[var(--mote-surface)] shadow-[var(--mote-shadow-float)] backdrop-blur-2xl transition-colors ${
          draggingOver
            ? "border-[var(--mote-accent)] ring-2 ring-[var(--mote-accent-soft)]"
            : "border-[var(--mote-border-strong)]"
        }`}
      >
        <div className="mote-scroll max-h-[440px] overflow-y-auto px-5 pb-3 pt-4" data-tauri-drag-region>
          <textarea
            ref={textareaRef}
            value={text}
            onChange={(e) => {
              const val = e.target.value;
              setText(val);
              textRef.current = val;
              if (restoredFromDraft) setRestoredFromDraft(false);
              if (previewDoneBanner) setPreviewDoneBanner(false);
              if (saveError) setSaveError(null);
            }}
            onKeyDown={handleKeyDown}
            onPaste={(e) => void handlePaste(e)}
            placeholder={t("quickCapture.placeholder")}
            aria-label={t("quickCapture.aria")}
            rows={4}
            className="mote-scroll w-full resize-none bg-transparent text-[15px] leading-[1.75] text-[var(--mote-text)] placeholder:text-[var(--mote-text-muted)] focus:outline-none"
          />

          {images.length > 0 && (
            <div className="mt-2 flex flex-wrap gap-2">
              {images.map((img) => (
                <div
                  key={img.id}
                  className="anim-image-reveal group relative h-16 w-20 overflow-hidden rounded-lg border border-[var(--mote-border)] bg-[var(--mote-code-bg)]"
                >
                  <img
                    src={img.previewUrl}
                    alt={img.filename}
                    className="h-full w-full object-cover"
                  />
                  <button
                    type="button"
                    onClick={() => removeImage(img.id)}
                    className="absolute right-1 top-1 flex h-4 w-4 items-center justify-center rounded-full bg-black/60 text-white opacity-0 transition-opacity group-hover:opacity-100"
                    title={t("quickCapture.removeImage")}
                  >
                    <X className="h-2.5 w-2.5" />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="flex items-center justify-between gap-2 border-t border-[var(--mote-border)]/75 bg-[var(--mote-paper)]/60 px-4 py-2 text-[11.5px] text-[var(--mote-text-muted)]">
          <div className="flex min-w-0 items-center gap-2">
            {saveError ? (
              <span
                title={saveError}
                className="truncate text-[var(--mote-danger)]"
              >
                {saveError}
              </span>
            ) : previewDoneBanner ? (
              <span className="flex items-center gap-1 text-[var(--mote-accent)]">
                <Check className="h-3.5 w-3.5" />
                <span>{t("quickCapture.savedBanner")}</span>
              </span>
            ) : restoredFromDraft ? (
              <span className="flex min-w-0 items-center gap-1.5 text-[var(--mote-accent)]">
                <RotateCcw className="h-3 w-3 shrink-0" />
                <span className="truncate">{draftRestoredHint}</span>
                <button
                  type="button"
                  onClick={clearAllDraftAndInputs}
                  className="shrink-0 rounded px-1.5 py-0.5 text-[11px] text-[var(--mote-text-muted)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
                >
                  {clearDraftLabel}
                </button>
              </span>
            ) : (
              <span className="flex items-center gap-1.5">
                <ImageIcon className="h-3.5 w-3.5 opacity-65" />
                <span className="truncate">{t("quickCapture.hint")}</span>
              </span>
            )}
          </div>

          <div className="flex shrink-0 items-center gap-2">
            <button
              type="button"
              onClick={handleCancel}
              className="rounded-md px-2 py-1 text-[11.5px] text-[var(--mote-text-muted)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
            >
              {t("quickCapture.cancel")}
            </button>
            <button
              type="button"
              onClick={handleSave}
              className="flex items-center gap-1 rounded-lg bg-[var(--mote-accent)] px-2.5 py-1 text-[11.5px] font-medium text-white transition-opacity hover:opacity-90"
            >
              <span>{t("common.save")}</span>
              <span className="flex items-center text-[10.5px] opacity-85">
                ⌘<CornerDownLeft className="ml-0.5 h-2.5 w-2.5" />
              </span>
            </button>
          </div>
        </div>
      </div>
      <ContextMenuHost />
    </div>
  );
}
