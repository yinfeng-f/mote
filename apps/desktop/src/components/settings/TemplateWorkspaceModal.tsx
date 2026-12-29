import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  BookOpen,
  ChevronDown,
  FileSpreadsheet,
  FileText,
  FileUp,
  Loader2,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  Undo2,
  Upload,
  Wand2,
  X,
} from "lucide-react";
import { DocxLayoutPreview } from "./DocxLayoutPreview";
import { SafeMarkdownPreview } from "@/components/stream/SafeMarkdownPreview";
import { translate, useI18n } from "@/i18n";
import { fileToBase64, isImeComposing } from "@/lib/ime";
import { moteApi } from "@/lib/moteApi";
import { parseNoteSections } from "@/lib/noteSections";
import { useMoteStore } from "@/store/useMoteStore";
import type {
  DocxTemplateLayout,
  MeetingTemplate,
  SaveTemplateInput,
  WritingStyleItem,
} from "@/types/mote";

export type TemplateWorkspaceMode = "create" | "edit" | "distill";

export interface TemplateWorkspaceModalProps {
  open: boolean;
  mode: TemplateWorkspaceMode;
  initialTemplate?:
    | (SaveTemplateInput & {
        builtin?: boolean;
        has_docx_template?: boolean;
      })
    | null;
  writingStyles: WritingStyleItem[];
  hasLlmConfigured: boolean;
  onClose: () => void;
  onSaved?: (saved: MeetingTemplate) => void;
}

interface WorkspaceDraft {
  id: string | null;
  name: string;
  category: string;
  description: string;
  default_style: string | null;
  header_text: string | null;
  footer_text: string | null;
  system_prompt: string;
  output_structure: string;
  builtin: boolean;
}

const ACCEPTED_SAMPLE_EXTENSIONS = ".docx,.pdf,.md,.markdown,.txt";
const ALLOWED_SAMPLE_EXTS = new Set([
  ".docx",
  ".pdf",
  ".md",
  ".markdown",
  ".txt",
]);
const BINARY_SAMPLE_MAX_BYTES = 15 * 1024 * 1024;
const TEXT_SAMPLE_MAX_BYTES = 5 * 1024 * 1024;

function validateSampleFile(
  file: File,
  t: (
    key:
      | "settings.distill.unsupportedExt"
      | "settings.distill.binaryTooLarge"
      | "settings.distill.textTooLarge",
  ) => string,
  docxOnly = false,
): string | null {
  const lower = file.name.toLowerCase();
  const dotIdx = lower.lastIndexOf(".");
  const ext = dotIdx >= 0 ? lower.slice(dotIdx) : "";
  if (docxOnly ? ext !== ".docx" : !ALLOWED_SAMPLE_EXTS.has(ext)) {
    return t("settings.distill.unsupportedExt");
  }
  const isBinaryDoc = ext === ".docx" || ext === ".pdf";
  const maxBytes = isBinaryDoc ? BINARY_SAMPLE_MAX_BYTES : TEXT_SAMPLE_MAX_BYTES;
  if (file.size > maxBytes) {
    return isBinaryDoc
      ? t("settings.distill.binaryTooLarge")
      : t("settings.distill.textTooLarge");
  }
  return null;
}

/**
 * 构造一个最小合法无表格 .docx（仅含 word/document.xml），
 * 用于编辑态用户显式点击「解绑母版」时，触发后端 save_template 清理磁盘上的 .docx 与 .layout.json。
 */
function buildEmptyNoTableDocxBase64(): string {
  const enc = new TextEncoder();
  const nameBytes = enc.encode("word/document.xml");
  const dataBytes = enc.encode(
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p/></w:body></w:document>',
  );

  let crc = 0xffffffff;
  for (let i = 0; i < dataBytes.length; i++) {
    crc ^= dataBytes[i];
    for (let b = 0; b < 8; b++) {
      crc = (crc >>> 1) ^ (crc & 1 ? 0xedb88320 : 0);
    }
  }
  crc = (crc ^ 0xffffffff) >>> 0;

  const localHeaderLen = 30 + nameBytes.length;
  const cdHeaderLen = 46 + nameBytes.length;
  const cdOffset = localHeaderLen + dataBytes.length;
  const totalLen = cdOffset + cdHeaderLen + 22;

  const buf = new Uint8Array(totalLen);
  const view = new DataView(buf.buffer);

  // Local File Header
  view.setUint32(0, 0x04034b50, true);
  view.setUint16(4, 20, true);
  view.setUint16(6, 0x0800, true);
  view.setUint16(8, 0, true); // stored
  view.setUint16(10, 0, true);
  view.setUint16(12, 0, true);
  view.setUint32(14, crc, true);
  view.setUint32(18, dataBytes.length, true);
  view.setUint32(22, dataBytes.length, true);
  view.setUint16(26, nameBytes.length, true);
  view.setUint16(28, 0, true);
  buf.set(nameBytes, 30);
  buf.set(dataBytes, localHeaderLen);

  // Central Directory Header
  view.setUint32(cdOffset, 0x02014b50, true);
  view.setUint16(cdOffset + 4, 20, true);
  view.setUint16(cdOffset + 6, 20, true);
  view.setUint16(cdOffset + 8, 0x0800, true);
  view.setUint16(cdOffset + 10, 0, true);
  view.setUint16(cdOffset + 12, 0, true);
  view.setUint16(cdOffset + 14, 0, true);
  view.setUint32(cdOffset + 16, crc, true);
  view.setUint32(cdOffset + 20, dataBytes.length, true);
  view.setUint32(cdOffset + 24, dataBytes.length, true);
  view.setUint16(cdOffset + 28, nameBytes.length, true);
  view.setUint16(cdOffset + 30, 0, true);
  view.setUint16(cdOffset + 32, 0, true);
  view.setUint16(cdOffset + 34, 0, true);
  view.setUint16(cdOffset + 36, 0, true);
  view.setUint32(cdOffset + 38, 0, true);
  view.setUint32(cdOffset + 42, 0, true);
  buf.set(nameBytes, cdOffset + 46);

  // End of Central Directory
  const eocdOffset = cdOffset + cdHeaderLen;
  view.setUint32(eocdOffset, 0x06054b50, true);
  view.setUint16(eocdOffset + 4, 0, true);
  view.setUint16(eocdOffset + 6, 0, true);
  view.setUint16(eocdOffset + 8, 1, true);
  view.setUint16(eocdOffset + 10, 1, true);
  view.setUint32(eocdOffset + 12, cdHeaderLen, true);
  view.setUint32(eocdOffset + 16, cdOffset, true);
  view.setUint16(eocdOffset + 20, 0, true);

  let binary = "";
  for (let i = 0; i < buf.length; i++) {
    binary += String.fromCharCode(buf[i]);
  }
  return btoa(binary);
}

function makeDraftSignature(
  d: WorkspaceDraft,
  hasMaster: boolean,
  docxBase64Changed: boolean,
  sampleText: string,
): string {
  return JSON.stringify({
    name: d.name,
    category: d.category,
    description: d.description,
    default_style: d.default_style ?? "",
    header_text: d.header_text ?? "",
    footer_text: d.footer_text ?? "",
    system_prompt: d.system_prompt,
    output_structure: d.output_structure,
    hasMaster,
    docxBase64Changed,
    sampleText,
  });
}

function getCursorLineNumber(value: string, selectionStart: number): number {
  const safePos = Math.max(0, Math.min(selectionStart, value.length));
  let line = 1;
  for (let i = 0; i < safePos; i++) {
    if (value.charCodeAt(i) === 10) line += 1;
  }
  return line;
}

export function TemplateWorkspaceModal({
  open,
  mode,
  initialTemplate,
  writingStyles,
  hasLlmConfigured,
  onClose,
  onSaved,
}: TemplateWorkspaceModalProps) {
  const { t } = useI18n();
  const vaultPath = useMoteStore((s) => s.vaultPath);
  const saveMeetingTemplate = useMoteStore((s) => s.saveMeetingTemplate);
  const showNotice = useMoteStore((s) => s.showNotice);
  const cardsById = useMoteStore((s) => s.cardsById);
  const streamOrderIds = useMoteStore((s) => s.streamOrderIds);
  const recentNotes = useMoteStore((s) => s.recentNotes);

  const sampleInputRef = useRef<HTMLInputElement | null>(null);
  const masterInputRef = useRef<HTMLInputElement | null>(null);
  const skeletonTextareaRef = useRef<HTMLTextAreaElement | null>(null);
  const lineGutterRef = useRef<HTMLDivElement | null>(null);
  const advancedPopoverRef = useRef<HTMLDivElement | null>(null);
  const masterPopoverRef = useRef<HTMLDivElement | null>(null);

  const parseSeqRef = useRef(0);
  const masterParseSeqRef = useRef(0);
  const distillSeqRef = useRef(0);
  const refineSeqRef = useRef(0);
  const savingLockRef = useRef(false);
  const trialCacheRef = useRef<Record<string, { title: string; body: string }>>(
    {},
  );
  const trialLoadSeqRef = useRef(0);

  const [draft, setDraft] = useState<WorkspaceDraft>({
    id: null,
    name: "",
    category: "",
    description: "",
    default_style: null,
    header_text: null,
    footer_text: null,
    system_prompt: "",
    output_structure: "",
    builtin: false,
  });

  // 母版状态
  const [hadInitialMaster, setHadInitialMaster] = useState(false);
  const [docxLayout, setDocxLayout] = useState<DocxTemplateLayout | null>(null);
  const [docxBase64, setDocxBase64] = useState<string | null>(null);
  const [masterDetached, setMasterDetached] = useState(false);
  const [parsingMaster, setParsingMaster] = useState(false);
  const [masterMenuOpen, setMasterMenuOpen] = useState(false);

  // 蒸馏样例状态
  const [sampleFileName, setSampleFileName] = useState<string | null>(null);
  const [sampleFileFormat, setSampleFileFormat] = useState<string | null>(null);
  const [sampleText, setSampleText] = useState("");
  const [sampleHeader, setSampleHeader] = useState<string | null>(null);
  const [sampleFooter, setSampleFooter] = useState<string | null>(null);
  const [parsingFile, setParsingFile] = useState(false);
  const [draggingSample, setDraggingSample] = useState(false);
  const [distilling, setDistilling] = useState(false);
  const [hasDistilled, setHasDistilled] = useState(false);
  const [distillUsedLlm, setDistillUsedLlm] = useState<boolean | null>(null);

  // AI 一句话微调状态
  const [refineInstruction, setRefineInstruction] = useState("");
  const [refining, setRefining] = useState(false);
  const [refineSummary, setRefineSummary] = useState<string | null>(null);
  const [previousRefineSnapshot, setPreviousRefineSnapshot] = useState<{
    output_structure: string;
    system_prompt: string;
  } | null>(null);

  // 界面面板与预览状态
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [previewTab, setPreviewTab] = useState<"docx" | "note" | "sample">(
    "note",
  );
  const [mobilePane, setMobilePane] = useState<"edit" | "preview">("edit");
  const [activeSourceLine, setActiveSourceLine] = useState<number | null>(1);
  const [saving, setSaving] = useState(false);
  const [confirmDiscardOpen, setConfirmDiscardOpen] = useState(false);

  // 真实笔记试套版状态
  const [trialNoteId, setTrialNoteId] = useState<string>("");
  const [trialNoteData, setTrialNoteData] = useState<{
    title: string;
    body: string;
  } | null>(null);
  const [loadingTrialNote, setLoadingTrialNote] = useState(false);

  const [initialSignature, setInitialSignature] = useState<string>("");

  // 汇总当前已加载的非回收站最近笔记（0 Token，不污染原笔记）
  const trialNoteOptions = useMemo(() => {
    const seen = new Set<string>();
    const list: { id: string; title: string }[] = [];
    for (const item of recentNotes) {
      if (item.deleted_at || seen.has(item.id)) continue;
      seen.add(item.id);
      list.push({ id: item.id, title: item.title });
      if (list.length >= 20) return list;
    }
    for (const id of streamOrderIds) {
      const card = cardsById[id];
      if (!card || card.note.deleted_at || seen.has(id)) continue;
      seen.add(id);
      list.push({ id, title: card.note.title });
      if (list.length >= 20) return list;
    }
    return list;
  }, [recentNotes, streamOrderIds, cardsById]);

  // 初始化或关闭重置
  useEffect(() => {
    if (!open) {
      parseSeqRef.current += 1;
      masterParseSeqRef.current += 1;
      distillSeqRef.current += 1;
      refineSeqRef.current += 1;
      trialLoadSeqRef.current += 1;
      savingLockRef.current = false;
      setDocxBase64(null);
      setDocxLayout(null);
      setParsingFile(false);
      setParsingMaster(false);
      setDistilling(false);
      setRefining(false);
      setSaving(false);
      setAdvancedOpen(false);
      setMasterMenuOpen(false);
      setConfirmDiscardOpen(false);
      return;
    }

    const baseDraft: WorkspaceDraft =
      mode === "distill"
        ? {
            id: null,
            name: "",
            category: translate("settings.voice.categoryCustom"),
            description: "",
            default_style: null,
            header_text: null,
            footer_text: null,
            system_prompt: "",
            output_structure: "",
            builtin: false,
          }
        : initialTemplate
          ? {
              id: initialTemplate.id ?? null,
              name: initialTemplate.name ?? "",
              category:
                initialTemplate.category ||
                translate("settings.voice.categoryCustom"),
              description: initialTemplate.description ?? "",
              default_style: initialTemplate.default_style ?? null,
              header_text: initialTemplate.header_text ?? null,
              footer_text: initialTemplate.footer_text ?? null,
              system_prompt: initialTemplate.system_prompt ?? "",
              output_structure: initialTemplate.output_structure ?? "",
              builtin: Boolean(initialTemplate.builtin),
            }
          : {
              id: null,
              name: "",
              category: translate("settings.voice.categoryCustom"),
              description: "",
              default_style: null,
              header_text: null,
              footer_text: null,
              system_prompt: translate("settings.voice.defaultTemplatePrompt"),
              output_structure: translate(
                "settings.voice.defaultTemplateStructure",
              ),
              builtin: false,
            };

    const initLayout =
      mode !== "distill" && initialTemplate?.docx_layout?.has_tables
        ? initialTemplate.docx_layout
        : null;
    const initHasMaster = Boolean(
      initLayout && (initialTemplate?.id ? initialTemplate.has_docx_template !== false : false),
    );

    setDraft(baseDraft);
    setHadInitialMaster(initHasMaster);
    setDocxLayout(initLayout);
    setDocxBase64(null);
    setMasterDetached(false);
    setMasterMenuOpen(false);

    setSampleFileName(null);
    setSampleFileFormat(null);
    setSampleText("");
    setSampleHeader(null);
    setSampleFooter(null);
    setDraggingSample(false);
    setHasDistilled(false);
    setDistillUsedLlm(null);

    setRefineInstruction("");
    setRefineSummary(null);
    setPreviousRefineSnapshot(null);

    setAdvancedOpen(false);
    setConfirmDiscardOpen(false);
    setMobilePane("edit");
    setActiveSourceLine(1);
    setTrialNoteId("");
    setTrialNoteData(null);
    setLoadingTrialNote(false);
    setPreviewTab(initLayout ? "docx" : "note");

    setInitialSignature(
      makeDraftSignature(baseDraft, Boolean(initLayout), false, ""),
    );
  }, [open, mode, initialTemplate]);

  const hasDocxMaster = Boolean(docxLayout?.has_tables);
  const isBusy =
    saving || distilling || refining || parsingFile || parsingMaster;

  const isDirty = useMemo(() => {
    if (!open || !initialSignature) return false;
    const currentSig = makeDraftSignature(
      draft,
      hasDocxMaster,
      Boolean(docxBase64) || masterDetached,
      sampleText,
    );
    return currentSig !== initialSignature;
  }, [
    open,
    initialSignature,
    draft,
    hasDocxMaster,
    docxBase64,
    masterDetached,
    sampleText,
  ]);

  const requestClose = useCallback(() => {
    if (isBusy) return;
    if (isDirty) {
      setConfirmDiscardOpen(true);
      return;
    }
    onClose();
  }, [isBusy, isDirty, onClose]);

  // 监听 Esc 与点击外部收起弹出面板
  useEffect(() => {
    if (!open) {
      trialCacheRef.current = {};
      return;
    }
    const onKeyDown = (e: KeyboardEvent) => {
      if (isImeComposing(e)) return;
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        if (confirmDiscardOpen) {
          setConfirmDiscardOpen(false);
          return;
        }
        if (advancedOpen) {
          setAdvancedOpen(false);
          return;
        }
        if (masterMenuOpen) {
          setMasterMenuOpen(false);
          return;
        }
        requestClose();
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [open, confirmDiscardOpen, advancedOpen, masterMenuOpen, requestClose]);

  useEffect(() => {
    if (!advancedOpen && !masterMenuOpen) return;
    const onPointerDown = (e: MouseEvent) => {
      const target = e.target as Node;
      if (
        advancedOpen &&
        advancedPopoverRef.current &&
        !advancedPopoverRef.current.contains(target)
      ) {
        setAdvancedOpen(false);
      }
      if (
        masterMenuOpen &&
        masterPopoverRef.current &&
        !masterPopoverRef.current.contains(target)
      ) {
        setMasterMenuOpen(false);
      }
    };
    window.addEventListener("mousedown", onPointerDown);
    return () => window.removeEventListener("mousedown", onPointerDown);
  }, [advancedOpen, masterMenuOpen]);

  // 选择真实笔记试套版时读取正文（优先走内存 cardsById，否则纯本地只读拉取，0 Token）
  const handleSelectTrialNote = async (nextId: string) => {
    setTrialNoteId(nextId);
    trialLoadSeqRef.current += 1;
    if (!nextId) {
      setTrialNoteData(null);
      setLoadingTrialNote(false);
      return;
    }
    const inMemory = cardsById[nextId];
    if (inMemory) {
      const sections = parseNoteSections(inMemory.body);
      const previewBody = sections.hasGeneratedContent
        ? sections.generatedDoc
        : inMemory.body;
      setTrialNoteData({
        title: inMemory.note.title,
        body: previewBody,
      });
      setLoadingTrialNote(false);
      return;
    }
    const cached = trialCacheRef.current[nextId];
    if (cached) {
      setTrialNoteData(cached);
      setLoadingTrialNote(false);
      return;
    }
    const seq = trialLoadSeqRef.current;
    setTrialNoteData(null);
    setLoadingTrialNote(true);
    try {
      const fullNote = await moteApi.getNote(nextId);
      if (trialLoadSeqRef.current !== seq) return;
      const sections = parseNoteSections(fullNote.body);
      const previewBody = sections.hasGeneratedContent
        ? sections.generatedDoc
        : fullNote.body;
      const entry = { title: fullNote.meta.title, body: previewBody };
      trialCacheRef.current[nextId] = entry;
      setTrialNoteData(entry);
    } catch (err) {
      if (trialLoadSeqRef.current === seq) {
        showNotice(err instanceof Error ? err.message : String(err));
        setTrialNoteId("");
        setTrialNoteData(null);
      }
    } finally {
      if (trialLoadSeqRef.current === seq) {
        setLoadingTrialNote(false);
      }
    }
  };

  // 上传/替换 Word 母版（编辑态与新建态均可直接绑定）
  const handleMasterFileSelected = async (file: File) => {
    if (parsingMaster) return;
    const validationErr = validateSampleFile(file, t, true);
    if (validationErr) {
      showNotice(validationErr);
      if (masterInputRef.current) masterInputRef.current.value = "";
      return;
    }
    const seq = ++masterParseSeqRef.current;
    setParsingMaster(true);
    setMasterMenuOpen(false);
    try {
      const base64Data = await fileToBase64(file);
      if (masterParseSeqRef.current !== seq) return;
      const res = await moteApi.extractSampleDocumentText({
        filename: file.name,
        base64Data,
      });
      if (masterParseSeqRef.current !== seq) return;
      if (!res.docx_layout?.has_tables) {
        showNotice(t("settings.templates.workspace.noTableInDocx"), "warning");
        return;
      }
      setDocxBase64(base64Data);
      setDocxLayout(res.docx_layout);
      setMasterDetached(false);
      setDraft((prev) => ({
        ...prev,
        header_text: prev.header_text || res.header_text || null,
        footer_text: prev.footer_text || res.footer_text || null,
      }));
      setPreviewTab("docx");
    } catch (err) {
      if (masterParseSeqRef.current === seq) {
        showNotice(err instanceof Error ? err.message : String(err));
      }
    } finally {
      if (masterParseSeqRef.current === seq) {
        setParsingMaster(false);
      }
      if (masterInputRef.current) masterInputRef.current.value = "";
    }
  };

  const handleDetachMaster = () => {
    setMasterMenuOpen(false);
    setDocxBase64(null);
    setDocxLayout(null);
    setMasterDetached(hadInitialMaster);
    if (previewTab === "docx") {
      setPreviewTab("note");
    }
  };

  // 蒸馏态上传样例文档
  const handleSampleFileSelected = async (file: File) => {
    if (parsingFile) return;
    const validationErr = validateSampleFile(file, t, false);
    if (validationErr) {
      showNotice(validationErr);
      if (sampleInputRef.current) sampleInputRef.current.value = "";
      return;
    }
    const seq = ++parseSeqRef.current;
    setParsingFile(true);
    try {
      const base64Data = await fileToBase64(file);
      if (parseSeqRef.current !== seq) return;
      const res = await moteApi.extractSampleDocumentText({
        filename: file.name,
        base64Data,
      });
      if (parseSeqRef.current !== seq) return;
      setSampleFileName(res.file_name);
      setSampleFileFormat(res.format);
      setSampleText(res.text);
      setSampleHeader(res.header_text ?? null);
      setSampleFooter(res.footer_text ?? null);
      const hasTables = Boolean(
        res.format.toLowerCase() === "docx" && res.docx_layout?.has_tables,
      );
      setDocxBase64(hasTables ? base64Data : null);
      setDocxLayout(hasTables ? res.docx_layout ?? null : null);
      setMasterDetached(false);
      setPreviewTab(hasTables ? "docx" : "note");
    } catch (err) {
      if (parseSeqRef.current === seq) {
        showNotice(err instanceof Error ? err.message : String(err));
      }
    } finally {
      if (parseSeqRef.current === seq) {
        setParsingFile(false);
      }
      if (sampleInputRef.current) sampleInputRef.current.value = "";
    }
  };

  // 运行蒸馏
  const handleRunDistill = async () => {
    if (distilling || parsingFile) return;
    const trimmed = sampleText.trim();
    if (!trimmed) {
      showNotice(t("settings.distill.needSample"));
      return;
    }
    const seq = ++distillSeqRef.current;
    setDistilling(true);
    try {
      const result = await moteApi.distillTemplateFromSample({
        sampleText: trimmed,
        filenameHint: sampleFileName,
        headerText: sampleHeader,
        footerText: sampleFooter,
        docxLayout,
      });
      if (distillSeqRef.current !== seq) return;
      const nextLayout = result.docx_layout?.has_tables
        ? result.docx_layout
        : docxLayout?.has_tables
          ? docxLayout
          : null;
      setDocxLayout(nextLayout);
      setDraft((prev) => ({
        ...prev,
        name: result.name || prev.name,
        category: result.category || prev.category,
        description: result.description || prev.description,
        default_style: result.default_style ?? prev.default_style,
        header_text: result.header_text ?? sampleHeader ?? prev.header_text,
        footer_text: result.footer_text ?? sampleFooter ?? prev.footer_text,
        system_prompt: result.system_prompt,
        output_structure: result.output_structure,
      }));
      setHasDistilled(true);
      setDistillUsedLlm(result.used_llm);
      setRefineSummary(null);
      setPreviousRefineSnapshot(null);
      setPreviewTab(nextLayout ? "docx" : "note");
      setActiveSourceLine(1);
      requestAnimationFrame(() => {
        skeletonTextareaRef.current?.focus();
      });
    } catch (err) {
      if (distillSeqRef.current === seq) {
        showNotice(err instanceof Error ? err.message : String(err));
      }
    } finally {
      if (distillSeqRef.current === seq) {
        setDistilling(false);
      }
    }
  };

  // 一句话 AI 微调骨架与 System Prompt
  const handleRunRefine = async () => {
    if (refining || distilling || saving) return;
    const instruction = refineInstruction.trim();
    if (!instruction) return;
    if (!hasLlmConfigured) {
      showNotice(t("settings.templates.needLlmBanner"));
      return;
    }
    const seq = ++refineSeqRef.current;
    const snapshot = {
      output_structure: draft.output_structure,
      system_prompt: draft.system_prompt,
    };
    setRefining(true);
    try {
      const res = await moteApi.refineMeetingTemplate({
        name: draft.name.trim() || t("settings.voice.categoryCustom"),
        category: draft.category.trim() || t("settings.voice.categoryCustom"),
        instruction,
        outputStructure: draft.output_structure,
        systemPrompt: draft.system_prompt,
        docxLayout: hasDocxMaster ? docxLayout : null,
      });
      if (refineSeqRef.current !== seq) return;
      setPreviousRefineSnapshot(snapshot);
      setDraft((prev) => ({
        ...prev,
        output_structure: res.output_structure || prev.output_structure,
        system_prompt: res.system_prompt || prev.system_prompt,
      }));
      setRefineSummary(res.summary?.trim() || null);
      setRefineInstruction("");
    } catch (err) {
      if (refineSeqRef.current === seq) {
        showNotice(err instanceof Error ? err.message : String(err));
      }
    } finally {
      if (refineSeqRef.current === seq) {
        setRefining(false);
      }
    }
  };

  const handleUndoRefine = () => {
    if (!previousRefineSnapshot || refining) return;
    setDraft((prev) => ({
      ...prev,
      output_structure: previousRefineSnapshot.output_structure,
      system_prompt: previousRefineSnapshot.system_prompt,
    }));
    setPreviousRefineSnapshot(null);
    setRefineSummary(null);
  };

  // 点击右侧未匹配母版字段胶囊，一键补插到左侧骨架合适位置（避免未聚焦劈断第 1 行 Markdown 表格，且无 updater 副作用）
  const handleInsertMissingField = useCallback(
    (fieldKey: string) => {
      if (refining || distilling) return;
      const placeholderToken = t("settings.templates.workspace.fieldPlaceholderToken");
      const snippet = `- **${fieldKey}**：${placeholderToken}`;
      const textarea = skeletonTextareaRef.current;
      const text = draft.output_structure;

      let insertPos = text.length;
      if (textarea && document.activeElement === textarea) {
        const cursor = textarea.selectionStart ?? text.length;
        const lineEndIdx = text.indexOf("\n", cursor);
        insertPos = lineEndIdx === -1 ? text.length : lineEndIdx;
        // 若光标正处于 Markdown 表格行内部，顺延至表格块末尾，防止把字段插进表头与分隔行之间
        const lines = text.split("\n");
        let acc = 0;
        let lineIdx = 0;
        for (let i = 0; i < lines.length; i += 1) {
          const end = acc + lines[i].length;
          if (insertPos <= end) {
            lineIdx = i;
            break;
          }
          acc = end + 1;
        }
        if (lines[lineIdx]?.trim().startsWith("|")) {
          let endIdx = lineIdx;
          while (endIdx + 1 < lines.length && lines[endIdx + 1].trim().startsWith("|")) {
            endIdx += 1;
          }
          let newPos = 0;
          for (let i = 0; i <= endIdx; i += 1) {
            newPos += lines[i].length + (i < endIdx ? 1 : 0);
          }
          insertPos = newPos;
        }
      }

      const before = text.slice(0, insertPos);
      const after = text.slice(insertPos);
      const needLeadingNewline = before.length > 0 && !before.endsWith("\n");
      const insertedBlock = `${needLeadingNewline ? "\n" : ""}${snippet}`;
      const nextText = `${before}${insertedBlock}${after}`;
      const nextCursorPos = before.length + insertedBlock.length;
      const nextLine = getCursorLineNumber(nextText, nextCursorPos);

      setPreviousRefineSnapshot(null);
      setRefineSummary(null);
      setDraft((prev) => ({ ...prev, output_structure: nextText }));
      setMobilePane("edit");
      setActiveSourceLine(nextLine);
      requestAnimationFrame(() => {
        if (skeletonTextareaRef.current) {
          skeletonTextareaRef.current.focus();
          skeletonTextareaRef.current.setSelectionRange(
            nextCursorPos,
            nextCursorPos,
          );
        }
      });
    },
    [draft.output_structure, distilling, refining, t],
  );

  // 保存模板（统一防重入锁 + 单一 Toast，不再重复 showNotice）
  const handleSave = async () => {
    if (savingLockRef.current || isBusy) return;
    const name = draft.name.trim();
    const systemPrompt = draft.system_prompt.trim();
    const outputStructure = draft.output_structure.trim();

    if (!name) {
      showNotice(t("settings.voice.templateNameRequired"));
      return;
    }
    if (!outputStructure) {
      showNotice(t("settings.voice.templateStructureRequired"));
      return;
    }
    if (!systemPrompt) {
      showNotice(t("settings.voice.templatePromptRequired"));
      setAdvancedOpen(true);
      return;
    }

    savingLockRef.current = true;
    setSaving(true);
    try {
      const shouldDetachExisting =
        Boolean(draft.id) && hadInitialMaster && masterDetached && !docxBase64;
      const effectiveLayout = hasDocxMaster ? docxLayout : null;

      const payload: SaveTemplateInput = {
        id: draft.id ?? null,
        name,
        description: draft.description.trim(),
        category: draft.category.trim() || t("settings.voice.categoryCustom"),
        default_style: draft.default_style?.trim() || null,
        header_text: draft.header_text?.trim() || null,
        footer_text: draft.footer_text?.trim() || null,
        docx_template_base64: shouldDetachExisting
          ? buildEmptyNoTableDocxBase64()
          : effectiveLayout && docxBase64
            ? docxBase64
            : null,
        docx_layout: shouldDetachExisting ? null : effectiveLayout,
        system_prompt: systemPrompt,
        output_structure: outputStructure,
      };
      const saved = await saveMeetingTemplate(payload);
      onSaved?.(saved);
      onClose();
    } catch (err) {
      showNotice(err instanceof Error ? err.message : String(err));
    } finally {
      savingLockRef.current = false;
      setSaving(false);
    }
  };

  if (!open) return null;

  const showDistillInputCanvas =
    mode === "distill" && !hasDistilled && !draft.output_structure.trim();
  const isTrialNote = Boolean(trialNoteId && trialNoteData);
  const previewMarkdown = isTrialNote
    ? trialNoteData!.body
    : draft.output_structure;
  const previewTitle = isTrialNote ? trialNoteData!.title : draft.name;

  const lineCount = Math.max(
    1,
    draft.output_structure.split("\n").length,
  );
  const effectivePreviewTab: "docx" | "note" | "sample" =
    previewTab === "docx" && !hasDocxMaster
      ? "note"
      : previewTab === "sample" && mode !== "distill"
        ? hasDocxMaster
          ? "docx"
          : "note"
        : previewTab;

  const hasAdvancedValues = Boolean(
    draft.header_text?.trim() ||
      draft.footer_text?.trim() ||
      draft.description.trim(),
  );

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={draft.name || t("settings.distill.modalTitle")}
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) {
          requestClose();
        }
      }}
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-3 sm:p-4 backdrop-blur-[2px]"
    >
      <div className="anim-qc-enter relative flex h-[86vh] w-full max-w-[1240px] flex-col overflow-hidden rounded-2xl border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] shadow-[var(--mote-shadow-float)]">
        {/* 隐藏文件选择器：母版绑定/替换 & 蒸馏样例上传 */}
        <input
          ref={masterInputRef}
          type="file"
          accept=".docx"
          disabled={parsingMaster}
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) void handleMasterFileSelected(f);
          }}
        />
        <input
          ref={sampleInputRef}
          type="file"
          accept={ACCEPTED_SAMPLE_EXTENSIONS}
          disabled={parsingFile}
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) void handleSampleFileSelected(f);
          }}
        />

        {/* 1. 顶部固定 52px 紧凑工具栏 */}
        <header className="relative z-20 flex min-h-[52px] shrink-0 flex-wrap items-center justify-between gap-2 border-b border-[var(--mote-border)] bg-[var(--mote-surface)] px-3.5 py-1.5">
          {/* 左侧：行内模板名 + 分类 + 专属文风 */}
          <div className="flex min-w-0 flex-1 items-center gap-2">
            {mode === "distill" ? (
              <Wand2 className="h-4 w-4 shrink-0 text-[var(--mote-accent)]" />
            ) : (
              <FileText className="h-4 w-4 shrink-0 text-[var(--mote-accent)]" />
            )}

            <input
              type="text"
              value={draft.name}
              onChange={(e) =>
                setDraft((prev) => ({ ...prev, name: e.target.value }))
              }
              placeholder={t("settings.voice.templateNamePlaceholder")}
              aria-label={t("settings.voice.templateNameLabel")}
              className="min-w-[130px] max-w-[260px] flex-1 rounded-lg border border-transparent bg-transparent px-2 py-1 text-[13.5px] font-semibold text-[var(--mote-text)] transition-colors placeholder:font-normal placeholder:text-[var(--mote-text-muted)]/60 hover:border-[var(--mote-border)] hover:bg-[var(--mote-paper)] focus:border-[var(--mote-accent)] focus:bg-[var(--mote-paper)] focus:outline-none"
            />

            <input
              type="text"
              value={draft.category}
              onChange={(e) =>
                setDraft((prev) => ({ ...prev, category: e.target.value }))
              }
              placeholder={t("settings.voice.templateCategoryPlaceholder")}
              aria-label={t("settings.voice.templateCategoryLabel")}
              className="hidden w-[92px] shrink-0 rounded-lg border border-[var(--mote-border)] bg-[var(--mote-paper)] px-2 py-1 text-[11.5px] text-[var(--mote-text-secondary)] focus:border-[var(--mote-accent)] focus:text-[var(--mote-text)] focus:outline-none sm:block"
            />

            <div className="relative hidden shrink-0 md:block">
              <select
                aria-label={t("settings.voice.templateStyleLabel")}
                value={draft.default_style ?? ""}
                onChange={(e) =>
                  setDraft((prev) => ({
                    ...prev,
                    default_style: e.target.value || null,
                  }))
                }
                className="max-w-[136px] appearance-none rounded-lg border border-[var(--mote-border)] bg-[var(--mote-paper)] py-1 pl-2.5 pr-6 text-[11.5px] text-[var(--mote-text-secondary)] focus:border-[var(--mote-accent)] focus:outline-none"
              >
                <option value="">
                  {t("settings.voice.templateStyleFollowGlobal")}
                </option>
                {writingStyles.map((st) => (
                  <option key={st.id} value={st.id}>
                    {st.name}
                  </option>
                ))}
              </select>
              <ChevronDown className="pointer-events-none absolute right-1.5 top-1/2 h-3 w-3 -translate-y-1/2 text-[var(--mote-text-muted)]" />
            </div>
          </div>

          {/* 右侧：Word 母版状态胶囊 + 高级配置抽屉开关 + 取消/保存 */}
          <div className="flex shrink-0 items-center gap-1.5">
            {/* Word 母版状态胶囊 */}
            <div ref={masterPopoverRef} className="relative">
              {hasDocxMaster ? (
                <button
                  type="button"
                  disabled={parsingMaster || saving}
                  onClick={() => {
                    setAdvancedOpen(false);
                    setMasterMenuOpen((prev) => !prev);
                  }}
                  title={t("settings.templates.workspace.masterAttached")}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-sky-500/35 bg-sky-500/10 px-2.5 py-1 text-[11.5px] font-medium text-sky-700 transition-colors hover:bg-sky-500/15 disabled:opacity-50 dark:text-sky-300"
                >
                  {parsingMaster ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <FileSpreadsheet className="h-3.5 w-3.5 shrink-0" />
                  )}
                  <span className="hidden xl:inline">
                    {t("settings.templates.workspace.masterAttached")}
                  </span>
                  <ChevronDown className="h-3 w-3 opacity-75" />
                </button>
              ) : (
                <button
                  type="button"
                  disabled={parsingMaster || saving}
                  onClick={() => masterInputRef.current?.click()}
                  title={t("settings.templates.workspace.masterUpload")}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--mote-border)] bg-[var(--mote-paper)] px-2.5 py-1 text-[11.5px] text-[var(--mote-text-secondary)] transition-colors hover:border-[var(--mote-border-strong)] hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)] disabled:opacity-50"
                >
                  {parsingMaster ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <FileSpreadsheet className="h-3.5 w-3.5 shrink-0" />
                  )}
                  <span className="hidden xl:inline">
                    {t("settings.templates.workspace.masterUpload")}
                  </span>
                </button>
              )}

              {masterMenuOpen && hasDocxMaster && (
                <div className="absolute right-0 top-[calc(100%+6px)] z-30 w-44 overflow-hidden rounded-xl border border-[var(--mote-border-strong)] bg-[var(--mote-surface-elevated)] p-1 shadow-[var(--mote-shadow-float)]">
                  <button
                    type="button"
                    onClick={() => {
                      setMasterMenuOpen(false);
                      masterInputRef.current?.click();
                    }}
                    className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-[12px] text-[var(--mote-text)] transition-colors hover:bg-[var(--mote-hover)]"
                  >
                    <Upload className="h-3.5 w-3.5 text-[var(--mote-text-muted)]" />
                    <span>{t("settings.templates.workspace.masterReplace")}</span>
                  </button>
                  <button
                    type="button"
                    onClick={handleDetachMaster}
                    className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-[12px] text-[var(--mote-danger)] transition-colors hover:bg-[var(--mote-danger-soft)]"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                    <span>{t("settings.templates.workspace.masterDetach")}</span>
                  </button>
                </div>
              )}
            </div>

            {/* AI 指令与页眉页脚覆盖弹出面板开关 */}
            <div ref={advancedPopoverRef} className="relative">
              <button
                type="button"
                onClick={() => {
                  setMasterMenuOpen(false);
                  setAdvancedOpen((prev) => !prev);
                }}
                title={t("settings.templates.workspace.advancedToggle")}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[11.5px] transition-colors ${
                  advancedOpen
                    ? "border-[var(--mote-accent)] bg-[var(--mote-accent-soft)] font-medium text-[var(--mote-accent)]"
                    : "border-[var(--mote-border)] bg-[var(--mote-paper)] text-[var(--mote-text-secondary)] hover:border-[var(--mote-border-strong)] hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
                }`}
              >
                <SlidersHorizontal className="h-3.5 w-3.5 shrink-0" />
                <span className="hidden lg:inline">
                  {t("settings.templates.workspace.advancedToggle")}
                </span>
                {hasAdvancedValues && !advancedOpen && (
                  <span className="h-1.5 w-1.5 rounded-full bg-[var(--mote-accent)]" />
                )}
              </button>

              {advancedOpen && (
                <div className="mote-scroll absolute right-0 top-[calc(100%+8px)] z-30 max-h-[calc(86vh-72px)] w-[min(520px,calc(100vw-2.5rem))] overflow-y-auto rounded-2xl border border-[var(--mote-border-strong)] bg-[var(--mote-surface-elevated)] p-4 shadow-[var(--mote-shadow-float)]">
                  <div className="mb-3 flex items-center justify-between">
                    <span className="text-[12.5px] font-semibold text-[var(--mote-text)]">
                      {t("settings.templates.workspace.advancedToggle")}
                    </span>
                    <button
                      type="button"
                      onClick={() => setAdvancedOpen(false)}
                      aria-label={t("common.close")}
                      className="flex h-6 w-6 items-center justify-center rounded-md text-[var(--mote-text-muted)] hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  </div>

                  <div className="space-y-3">
                    {/* 小屏补充分类与专属文风 */}
                    <div className="grid grid-cols-2 gap-2.5 md:hidden">
                      <div className="space-y-1">
                        <label className="text-[11px] text-[var(--mote-text-muted)]">
                          {t("settings.voice.templateCategoryLabel")}
                        </label>
                        <input
                          type="text"
                          value={draft.category}
                          onChange={(e) =>
                            setDraft((prev) => ({
                              ...prev,
                              category: e.target.value,
                            }))
                          }
                          placeholder={t("settings.voice.templateCategoryPlaceholder")}
                          className="w-full rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] px-2.5 py-1.5 text-[12px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
                        />
                      </div>
                      <div className="space-y-1">
                        <label className="text-[11px] text-[var(--mote-text-muted)]">
                          {t("settings.voice.templateStyleLabel")}
                        </label>
                        <select
                          value={draft.default_style ?? ""}
                          onChange={(e) =>
                            setDraft((prev) => ({
                              ...prev,
                              default_style: e.target.value || null,
                            }))
                          }
                          className="w-full rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] px-2 py-1.5 text-[12px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
                        >
                          <option value="">
                            {t("settings.voice.templateStyleFollowGlobal")}
                          </option>
                          {writingStyles.map((st) => (
                            <option key={st.id} value={st.id}>
                              {st.name}
                            </option>
                          ))}
                        </select>
                      </div>
                    </div>

                    <div className="space-y-1">
                      <label className="text-[11px] text-[var(--mote-text-muted)]">
                        {t("settings.voice.templateDescLabel")}
                      </label>
                      <input
                        type="text"
                        value={draft.description}
                        onChange={(e) =>
                          setDraft((prev) => ({
                            ...prev,
                            description: e.target.value,
                          }))
                        }
                        placeholder={t("settings.voice.templateDescPlaceholder")}
                        className="w-full rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] px-2.5 py-1.5 text-[12px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
                      />
                    </div>

                    <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                      <div className="space-y-1">
                        <label className="text-[11px] text-[var(--mote-text-muted)]">
                          {t("settings.distill.headerLabel")}
                        </label>
                        <input
                          type="text"
                          value={draft.header_text ?? ""}
                          onChange={(e) =>
                            setDraft((prev) => ({
                              ...prev,
                              header_text: e.target.value || null,
                            }))
                          }
                          placeholder={t("settings.distill.headerPlaceholder")}
                          className="w-full rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] px-2.5 py-1.5 text-[12px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
                        />
                      </div>
                      <div className="space-y-1">
                        <label className="text-[11px] text-[var(--mote-text-muted)]">
                          {t("settings.distill.footerLabel")}
                        </label>
                        <input
                          type="text"
                          value={draft.footer_text ?? ""}
                          onChange={(e) =>
                            setDraft((prev) => ({
                              ...prev,
                              footer_text: e.target.value || null,
                            }))
                          }
                          placeholder={t("settings.distill.footerPlaceholder")}
                          className="w-full rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] px-2.5 py-1.5 text-[12px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
                        />
                      </div>
                    </div>

                    <div className="space-y-1">
                      <label className="text-[11px] text-[var(--mote-text-muted)]">
                        {t("settings.voice.templatePromptLabel")}
                      </label>
                      <textarea
                        rows={6}
                        value={draft.system_prompt}
                        disabled={refining || distilling}
                        onChange={(e) => {
                          setPreviousRefineSnapshot(null);
                          setRefineSummary(null);
                          setDraft((prev) => ({
                            ...prev,
                            system_prompt: e.target.value,
                          }));
                        }}
                        className="mote-scroll w-full resize-y rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] px-2.5 py-2 text-[12px] leading-relaxed text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none disabled:opacity-60"
                      />
                    </div>
                  </div>
                </div>
              )}
            </div>

            <button
              type="button"
              disabled={isBusy}
              onClick={requestClose}
              className="rounded-lg px-2.5 py-1 text-[12px] text-[var(--mote-text-secondary)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)] disabled:opacity-45"
            >
              {t("common.cancel")}
            </button>

            <button
              type="button"
              disabled={
                isBusy ||
                (mode === "distill" && !draft.output_structure.trim())
              }
              onClick={() => void handleSave()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--mote-accent)] px-3.5 py-1 text-[12px] font-medium text-white transition-opacity hover:opacity-90 disabled:opacity-45"
            >
              {saving && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
              <span>
                {saving
                  ? t("common.saving")
                  : mode === "distill"
                    ? t("settings.distill.saveAsTemplate")
                    : t("settings.voice.saveTemplate")}
              </span>
            </button>
          </div>
        </header>

        {/* 窄屏 (< lg) 顶部编辑/预览切换 Tab，绝不上下挤扁 */}
        <div className="flex shrink-0 items-center justify-center border-b border-[var(--mote-border)] bg-[var(--mote-list)]/45 px-3 py-1.5 lg:hidden">
          <div className="inline-flex rounded-lg bg-[var(--mote-hover)]/85 p-0.5 text-[12px]">
            <button
              type="button"
              onClick={() => setMobilePane("edit")}
              className={`rounded-md px-3 py-1 transition-colors ${
                mobilePane === "edit"
                  ? "bg-[var(--mote-surface-elevated)] font-medium text-[var(--mote-text)] shadow-xs"
                  : "text-[var(--mote-text-secondary)]"
              }`}
            >
              {t("settings.templates.workspace.viewEdit")}
            </button>
            <button
              type="button"
              onClick={() => setMobilePane("preview")}
              className={`rounded-md px-3 py-1 transition-colors ${
                mobilePane === "preview"
                  ? "bg-[var(--mote-surface-elevated)] font-medium text-[var(--mote-text)] shadow-xs"
                  : "text-[var(--mote-text-secondary)]"
              }`}
            >
              {t("settings.templates.workspace.viewPreview")}
            </button>
          </div>
        </div>

        {/* 2. 主体 50% / 50% 左右对照工作区（占 85%+ 视口面积） */}
        <div className="grid min-h-0 flex-1 grid-cols-1 lg:grid-cols-2 lg:divide-x lg:divide-[var(--mote-border)]">
          {/* 左栏：蒸馏样例条（仅蒸馏态）+ 全高 Markdown 骨架编辑器 + 底部一句话 AI 微调条 */}
          <section
            className={`min-h-0 flex-col bg-[var(--mote-paper)] ${
              mobilePane === "edit" ? "flex" : "hidden lg:flex"
            }`}
          >
            {/* 蒸馏态顶部紧凑样例条 */}
            {mode === "distill" && (
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  if (!parsingFile) setDraggingSample(true);
                }}
                onDragLeave={() => setDraggingSample(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDraggingSample(false);
                  if (parsingFile) return;
                  const f = e.dataTransfer.files?.[0];
                  if (f) void handleSampleFileSelected(f);
                }}
                className={`flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-[var(--mote-border)] px-3.5 py-2 transition-colors ${
                  draggingSample
                    ? "bg-[var(--mote-accent-soft)]/60"
                    : "bg-[var(--mote-list)]/45"
                }`}
              >
                <div
                  onClick={() => {
                    if (!parsingFile) sampleInputRef.current?.click();
                  }}
                  role="button"
                  tabIndex={parsingFile ? -1 : 0}
                  onKeyDown={(e) => {
                    if (parsingFile) return;
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      sampleInputRef.current?.click();
                    }
                  }}
                  className="flex min-w-0 flex-1 cursor-pointer items-center gap-2"
                >
                  {parsingFile ? (
                    <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-[var(--mote-accent)]" />
                  ) : sampleFileName ? (
                    <FileText className="h-3.5 w-3.5 shrink-0 text-[var(--mote-accent)]" />
                  ) : (
                    <FileUp className="h-3.5 w-3.5 shrink-0 text-[var(--mote-text-muted)]" />
                  )}
                  <div className="min-w-0">
                    <div className="truncate text-[12px] font-medium text-[var(--mote-text)]">
                      {parsingFile
                        ? t("settings.distill.parsingFile")
                        : sampleFileName || t("settings.distill.dropHint")}
                    </div>
                    <div className="truncate text-[10.5px] text-[var(--mote-text-muted)]">
                      {sampleText.trim().length > 0
                        ? `${sampleFileFormat ? `${sampleFileFormat.toUpperCase()} · ` : ""}${t("settings.distill.charCount", { count: String(sampleText.trim().length) })}`
                        : t("settings.distill.supportedFormats")}
                    </div>
                  </div>
                </div>

                <div className="flex shrink-0 items-center gap-1.5">
                  <button
                    type="button"
                    disabled={parsingFile || distilling}
                    onClick={() => sampleInputRef.current?.click()}
                    className="inline-flex items-center gap-1 rounded-md border border-[var(--mote-border)] bg-[var(--mote-paper)] px-2 py-1 text-[11px] text-[var(--mote-text-secondary)] hover:bg-[var(--mote-hover)] disabled:opacity-45"
                  >
                    <Upload className="h-3 w-3" />
                    <span>
                      {sampleFileName
                        ? t("settings.distill.replaceFile")
                        : t("settings.distill.openButton")}
                    </span>
                  </button>

                  {sampleText.trim().length > 0 && (
                    <button
                      type="button"
                      disabled={parsingFile || distilling}
                      onClick={() => {
                        parseSeqRef.current += 1;
                        distillSeqRef.current += 1;
                        setSampleFileName(null);
                        setSampleFileFormat(null);
                        setSampleText("");
                        setSampleHeader(null);
                        setSampleFooter(null);
                        if (!hasDistilled) {
                          setDocxBase64(null);
                          setDocxLayout(null);
                        }
                      }}
                      className="rounded-md px-1.5 py-1 text-[11px] text-[var(--mote-text-muted)] hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)] disabled:opacity-45"
                    >
                      {t("settings.distill.clearSample")}
                    </button>
                  )}

                  <button
                    type="button"
                    disabled={distilling || parsingFile || !sampleText.trim()}
                    onClick={() => void handleRunDistill()}
                    className="inline-flex items-center gap-1 rounded-md bg-[var(--mote-accent)] px-2.5 py-1 text-[11.5px] font-medium text-white transition-opacity hover:opacity-90 disabled:opacity-45"
                  >
                    {distilling ? (
                      <Loader2 className="h-3 w-3 animate-spin" />
                    ) : (
                      <Sparkles className="h-3 w-3" />
                    )}
                    <span>
                      {distilling
                        ? t("settings.distill.running")
                        : hasDistilled
                          ? t("settings.distill.rerunButton")
                          : t("settings.distill.runButton")}
                    </span>
                  </button>
                </div>
              </div>
            )}

            {showDistillInputCanvas ? (
              /* 蒸馏态初始态：直接粘贴或查看已解析样例文本，一键蒸馏后自动切入全高骨架编辑器 */
              <div className="flex min-h-0 flex-1 flex-col p-3.5">
                <textarea
                  value={sampleText}
                  onChange={(e) => setSampleText(e.target.value)}
                  placeholder={t("settings.distill.sampleTextareaPlaceholder")}
                  className="mote-scroll min-h-0 flex-1 resize-none rounded-xl border border-[var(--mote-border)] bg-[var(--mote-card-fresh)] p-3.5 text-[12.5px] leading-relaxed text-[var(--mote-text)] outline-none placeholder:text-[var(--mote-text-muted)]/60 focus:border-[var(--mote-accent)]"
                />
                {!hasLlmConfigured && (
                  <p className="mt-2 text-[11px] leading-snug text-amber-700 dark:text-amber-300">
                    {t("settings.distill.heuristicNotice")}
                  </p>
                )}
              </div>
            ) : (
              <>
                {/* 骨架编辑器顶栏 */}
                <div className="flex h-[40px] shrink-0 items-center justify-between gap-2 border-b border-[var(--mote-border)] bg-[var(--mote-list)]/35 px-3.5">
                  <div className="flex items-center gap-2">
                    <span className="text-[11.5px] font-semibold text-[var(--mote-text-secondary)]">
                      {t("settings.templates.workspace.skeletonLabel")}
                    </span>
                    {mode === "distill" && distillUsedLlm !== null && (
                      <span
                        className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                          distillUsedLlm
                            ? "bg-[var(--mote-accent-soft)] text-[var(--mote-accent)]"
                            : "bg-amber-500/12 text-amber-700 dark:text-amber-300"
                        }`}
                      >
                        {distillUsedLlm
                          ? t("settings.distill.llmDoneBadge")
                          : t("settings.distill.ruleDoneBadge")}
                      </span>
                    )}
                  </div>
                  <span className="font-mono text-[10.5px] text-[var(--mote-text-muted)]">
                    Ln {activeSourceLine ?? 1} / {lineCount}
                  </span>
                </div>

                {/* 全高 Markdown 骨架编辑器（统一 20px 行高 + 禁用软换行，保证行号槽 1:1 严格对齐与光标行追踪） */}
                <div className="flex min-h-0 flex-1 overflow-hidden bg-[var(--mote-card-fresh)]">
                  <div
                    ref={lineGutterRef}
                    aria-hidden="true"
                    className="w-10 shrink-0 select-none overflow-hidden border-r border-[var(--mote-border)]/75 bg-[var(--mote-list)]/45 py-3 pr-2 text-right font-mono text-[11px] leading-[20px] text-[var(--mote-text-muted)]/70"
                  >
                    {Array.from({ length: lineCount }, (_, idx) => {
                      const ln = idx + 1;
                      const isCur = activeSourceLine === ln;
                      return (
                        <div
                          key={ln}
                          className={`h-[20px] leading-[20px] ${
                            isCur
                              ? "font-semibold text-[var(--mote-accent)]"
                              : ""
                          }`}
                        >
                          {ln}
                        </div>
                      );
                    })}
                  </div>

                  <textarea
                    ref={skeletonTextareaRef}
                    value={draft.output_structure}
                    readOnly={refining || distilling}
                    wrap="off"
                    onChange={(e) => {
                      const nextVal = e.target.value;
                      setPreviousRefineSnapshot(null);
                      setRefineSummary(null);
                      setDraft((prev) => ({
                        ...prev,
                        output_structure: nextVal,
                      }));
                      setActiveSourceLine(
                        getCursorLineNumber(nextVal, e.target.selectionStart),
                      );
                    }}
                    onSelect={(e) => {
                      const target = e.currentTarget;
                      setActiveSourceLine(
                        getCursorLineNumber(target.value, target.selectionStart),
                      );
                    }}
                    onKeyUp={(e) => {
                      const target = e.currentTarget;
                      setActiveSourceLine(
                        getCursorLineNumber(target.value, target.selectionStart),
                      );
                    }}
                    onClick={(e) => {
                      const target = e.currentTarget;
                      setActiveSourceLine(
                        getCursorLineNumber(target.value, target.selectionStart),
                      );
                    }}
                    onScroll={(e) => {
                      if (lineGutterRef.current) {
                        lineGutterRef.current.scrollTop =
                          e.currentTarget.scrollTop;
                      }
                    }}
                    spellCheck={false}
                    className="mote-scroll min-h-0 flex-1 resize-none overflow-x-auto whitespace-pre bg-transparent px-3.5 py-3 font-mono text-[12.5px] leading-[20px] text-[var(--mote-text)] outline-none placeholder:text-[var(--mote-text-muted)]/55 read-only:opacity-65"
                  />
                </div>

                {/* 底部：一行极简「一句话 AI 微调」指令输入条 + 一步撤销 */}
                <div className="shrink-0 border-t border-[var(--mote-border)] bg-[var(--mote-surface)] px-3 py-2">
                  {(refineSummary || previousRefineSnapshot) && (
                    <div className="mb-1.5 flex items-center justify-between gap-2 rounded-lg bg-[var(--mote-accent-soft)]/60 px-2.5 py-1 text-[11px] text-[var(--mote-text-secondary)]">
                      <span className="truncate">
                        {refineSummary || t("settings.templates.workspace.aiRefineRun")}
                      </span>
                      {previousRefineSnapshot && (
                        <button
                          type="button"
                          disabled={refining}
                          onClick={handleUndoRefine}
                          className="inline-flex shrink-0 items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-medium text-[var(--mote-accent)] hover:bg-[var(--mote-accent-soft)] disabled:opacity-45"
                        >
                          <Undo2 className="h-3 w-3" />
                          <span>
                            {t("settings.templates.workspace.aiRefineUndo")}
                          </span>
                        </button>
                      )}
                    </div>
                  )}

                  <div className="flex items-center gap-2">
                    <input
                      type="text"
                      value={refineInstruction}
                      disabled={refining}
                      onChange={(e) => setRefineInstruction(e.target.value)}
                      onKeyDown={(e) => {
                        if (isImeComposing(e)) return;
                        if (e.key === "Enter") {
                          e.preventDefault();
                          void handleRunRefine();
                        }
                      }}
                      placeholder={t(
                        "settings.templates.workspace.aiRefinePlaceholder",
                      )}
                      className="min-w-0 flex-1 rounded-lg border border-[var(--mote-border)] bg-[var(--mote-paper)] px-2.5 py-1.5 text-[12px] text-[var(--mote-text)] placeholder:text-[var(--mote-text-muted)]/65 focus:border-[var(--mote-accent)] focus:outline-none disabled:opacity-55"
                    />
                    <button
                      type="button"
                      disabled={
                        refining ||
                        distilling ||
                        saving ||
                        !refineInstruction.trim()
                      }
                      onClick={() => void handleRunRefine()}
                      className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] px-3 py-1.5 text-[12px] font-medium text-[var(--mote-text)] transition-colors hover:border-[var(--mote-accent)] hover:text-[var(--mote-accent)] disabled:opacity-45"
                    >
                      {refining ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin text-[var(--mote-accent)]" />
                      ) : (
                        <Sparkles className="h-3.5 w-3.5 text-[var(--mote-accent)]" />
                      )}
                      <span>
                        {refining
                          ? t("settings.templates.workspace.aiRefineRunning")
                          : t("settings.templates.workspace.aiRefineRun")}
                      </span>
                    </button>
                  </div>
                </div>
              </>
            )}
          </section>

          {/* 右栏：分段预览切换（Word 原表｜笔记排版｜原样例对照）+ 真实笔记试套版 */}
          <section
            className={`min-h-0 flex-col bg-[var(--mote-list)]/25 ${
              mobilePane === "preview" ? "flex" : "hidden lg:flex"
            }`}
          >
            {/* 右栏顶部控制条 */}
            <div className="flex h-[40px] shrink-0 items-center justify-between gap-2 border-b border-[var(--mote-border)] bg-[var(--mote-list)]/45 px-3.5">
              {/* 分段切换按钮 */}
              <div className="inline-flex shrink-0 items-center rounded-lg bg-[var(--mote-hover)]/85 p-0.5 text-[11.5px]">
                {hasDocxMaster && (
                  <button
                    type="button"
                    onClick={() => setPreviewTab("docx")}
                    className={`rounded-md px-2.5 py-0.5 transition-colors ${
                      effectivePreviewTab === "docx"
                        ? "bg-[var(--mote-surface-elevated)] font-medium text-[var(--mote-accent)] shadow-xs"
                        : "text-[var(--mote-text-secondary)] hover:text-[var(--mote-text)]"
                    }`}
                  >
                    {t("settings.templates.workspace.previewDocx")}
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => setPreviewTab("note")}
                  className={`rounded-md px-2.5 py-0.5 transition-colors ${
                    effectivePreviewTab === "note"
                      ? "bg-[var(--mote-surface-elevated)] font-medium text-[var(--mote-text)] shadow-xs"
                      : "text-[var(--mote-text-secondary)] hover:text-[var(--mote-text)]"
                  }`}
                >
                  {t("settings.templates.workspace.previewNote")}
                </button>
                {mode === "distill" && (
                  <button
                    type="button"
                    onClick={() => setPreviewTab("sample")}
                    className={`rounded-md px-2.5 py-0.5 transition-colors ${
                      effectivePreviewTab === "sample"
                        ? "bg-[var(--mote-surface-elevated)] font-medium text-[var(--mote-text)] shadow-xs"
                        : "text-[var(--mote-text-secondary)] hover:text-[var(--mote-text)]"
                    }`}
                  >
                    {t("settings.templates.workspace.previewSample")}
                  </button>
                )}
              </div>

              {/* 右侧极简「真实笔记试套版」下拉选择器 */}
              {effectivePreviewTab !== "sample" && (
                <div className="relative flex min-w-0 items-center gap-1.5">
                  {loadingTrialNote ? (
                    <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-[var(--mote-accent)]" />
                  ) : (
                    <BookOpen className="h-3.5 w-3.5 shrink-0 text-[var(--mote-text-muted)]" />
                  )}
                  <select
                    aria-label={t("settings.templates.workspace.trialSelect")}
                    title={t("settings.templates.workspace.trialSelect")}
                    value={trialNoteId}
                    onChange={(e) => void handleSelectTrialNote(e.target.value)}
                    className="max-w-[190px] appearance-none truncate rounded-md border border-[var(--mote-border)] bg-[var(--mote-paper)] py-0.5 pl-2 pr-6 text-[11px] text-[var(--mote-text-secondary)] focus:border-[var(--mote-accent)] focus:outline-none"
                  >
                    <option value="">
                      {t("settings.templates.workspace.trialSkeleton")}
                    </option>
                    {trialNoteOptions.length === 0 ? (
                      <option value="__empty__" disabled>
                        {t("settings.templates.workspace.trialEmpty")}
                      </option>
                    ) : (
                      trialNoteOptions.map((item) => (
                        <option key={item.id} value={item.id}>
                          {item.title || t("common.untitled")}
                        </option>
                      ))
                    )}
                  </select>
                  <ChevronDown className="pointer-events-none absolute right-1.5 top-1/2 h-3 w-3 -translate-y-1/2 text-[var(--mote-text-muted)]" />
                </div>
              )}
            </div>

            {/* 右栏预览画布 */}
            <div className="mote-scroll min-h-0 flex-1 overflow-y-auto p-4">
              {effectivePreviewTab === "sample" ? (
                <div className="flex h-full flex-col gap-2.5">
                  <textarea
                    value={sampleText}
                    onChange={(e) => setSampleText(e.target.value)}
                    placeholder={t(
                      "settings.distill.sampleTextareaPlaceholder",
                    )}
                    className="mote-scroll min-h-[260px] flex-1 resize-none rounded-xl border border-[var(--mote-border)] bg-[var(--mote-card-fresh)] p-3.5 text-[12px] leading-relaxed text-[var(--mote-text)] outline-none focus:border-[var(--mote-accent)]"
                  />
                </div>
              ) : showDistillInputCanvas && !isTrialNote ? (
                <div className="flex h-full flex-col items-center justify-center rounded-xl border border-dashed border-[var(--mote-border)] bg-[var(--mote-card-fresh)]/65 px-8 text-center">
                  {distilling ? (
                    <>
                      <Loader2 className="mb-3 h-7 w-7 animate-spin text-[var(--mote-accent)]" />
                      <div className="text-[13px] font-medium text-[var(--mote-text)]">
                        {t("settings.distill.running")}
                      </div>
                    </>
                  ) : (
                    <>
                      <Wand2 className="mb-3 h-7 w-7 text-[var(--mote-text-muted)]/60" />
                      <div className="text-[13px] font-medium text-[var(--mote-text)]">
                        {t("settings.distill.emptyRightTitle")}
                      </div>
                      <p className="mt-1.5 max-w-sm text-[11.5px] leading-relaxed text-[var(--mote-text-muted)]">
                        {t("settings.distill.emptyRightDesc")}
                      </p>
                    </>
                  )}
                </div>
              ) : effectivePreviewTab === "docx" && docxLayout ? (
                <DocxLayoutPreview
                  layout={docxLayout}
                  markdownBody={previewMarkdown}
                  documentTitle={previewTitle}
                  vaultPath={vaultPath}
                  headerOverride={draft.header_text}
                  footerOverride={draft.footer_text}
                  activeSourceLine={isTrialNote ? null : activeSourceLine}
                  onInsertMissingField={
                    isTrialNote ? undefined : handleInsertMissingField
                  }
                  templatePreview={!isTrialNote}
                />
              ) : (
                <div className="space-y-2">
                  {!isTrialNote && (
                    <div className="text-[11px] text-[var(--mote-text-muted)]">
                      {t("settings.distill.previewPaperBadge")}
                    </div>
                  )}
                  <div className="overflow-hidden rounded-xl border border-[var(--mote-border-strong)]/80 bg-[var(--mote-paper)] shadow-[0_2px_10px_rgba(0,0,0,0.04)]">
                    {/* 模拟页眉 */}
                    {draft.header_text?.trim() && (
                      <div className="border-b border-[var(--mote-border)]/70 bg-[var(--mote-list)]/45 px-5 py-2 text-right text-[11px] text-[var(--mote-text-muted)]">
                        {draft.header_text.trim()}
                      </div>
                    )}

                    {/* 纸张正文 */}
                    <div className="px-5 py-4">
                      {previewTitle.trim() &&
                        !previewMarkdown.trimStart().startsWith("# ") && (
                          <div className="mb-3 border-b border-[var(--mote-border)] pb-2 text-[17px] font-semibold tracking-tight text-[var(--mote-text)]">
                            {previewTitle}
                          </div>
                        )}
                      <SafeMarkdownPreview
                        body={previewMarkdown}
                        vaultPath={vaultPath}
                        readOnly
                        templatePreview={!isTrialNote}
                      />
                    </div>

                    {/* 模拟页脚 */}
                    {draft.footer_text?.trim() && (
                      <div className="border-t border-[var(--mote-border)]/70 bg-[var(--mote-list)]/45 px-5 py-2 text-center text-[11px] text-[var(--mote-text-muted)]">
                        {draft.footer_text.trim()}
                      </div>
                    )}
                  </div>
                </div>
              )}
            </div>
          </section>
        </div>

        {/* 未保存改动关闭确认弹层（防辛苦编辑的骨架误点蒸发） */}
        {confirmDiscardOpen && (
          <div
            onMouseDown={(e) => {
              if (e.target === e.currentTarget) setConfirmDiscardOpen(false);
            }}
            className="absolute inset-0 z-40 flex items-center justify-center bg-black/35 p-4 backdrop-blur-[1px]"
          >
            <div className="w-full max-w-[380px] rounded-2xl border border-[var(--mote-border-strong)] bg-[var(--mote-surface-elevated)] p-5 shadow-[var(--mote-shadow-float)]">
              <div className="flex items-start gap-2.5">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-500" />
                <p className="text-[13px] leading-relaxed text-[var(--mote-text)]">
                  {t("settings.templates.workspace.unsavedConfirm")}
                </p>
              </div>
              <div className="mt-4 flex items-center justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setConfirmDiscardOpen(false)}
                  className="rounded-lg px-3 py-1.5 text-[12px] text-[var(--mote-text-secondary)] hover:bg-[var(--mote-hover)]"
                >
                  {t("common.cancel")}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setConfirmDiscardOpen(false);
                    onClose();
                  }}
                  className="rounded-lg bg-[var(--mote-danger)] px-3.5 py-1.5 text-[12px] font-medium text-white transition-opacity hover:opacity-90"
                >
                  {t("common.close")}
                </button>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
