import { useEffect, useState } from "react";
import {
  Check,
  ChevronDown,
  FileSpreadsheet,
  Pencil,
  Plus,
  RotateCcw,
  Sparkles,
  Trash2,
  Wand2,
} from "lucide-react";
import { DocxLayoutPreview } from "./DocxLayoutPreview";
import { TemplateDistillModal } from "./TemplateDistillModal";
import type { TemplatesSubTabTarget } from "./settingsSearchIndex";
import { useMoteStore, type SettingsTabId } from "@/store/useMoteStore";
import { useI18n } from "@/i18n";
import type {
  GlobalConfig,
  MeetingTemplate,
  SaveTemplateInput,
  SaveWritingStyleInput,
  WritingStyleItem,
} from "@/types/mote";
import {
  SegmentedControl,
  SettingListCard,
  SettingRow,
  SettingsModal,
  SettingsSection,
  type CommitConfigPatch,
} from "./SettingsShared";

type TemplatesSubTab = "templates" | "styles" | "memory";

interface TemplatesTabProps {
  config: GlobalConfig;
  commitPatch: CommitConfigPatch;
  onNavigateTab: (tab: SettingsTabId) => void;
  onEditingChange?: (editing: boolean) => void;
  focusRequest?: {
    id: string;
    templatesSubTab?: TemplatesSubTabTarget;
    token: number;
  } | null;
}

export function TemplatesTab({
  config,
  commitPatch,
  onNavigateTab,
  onEditingChange,
  focusRequest,
}: TemplatesTabProps) {
  const { t } = useI18n();
  const vaultPath = useMoteStore((s) => s.vaultPath);
  const templates = useMoteStore((s) => s.templates);
  const writingStyles = useMoteStore((s) => s.writingStyles);
  const refreshWritingStyles = useMoteStore((s) => s.refreshWritingStyles);
  const saveWritingStyle = useMoteStore((s) => s.saveWritingStyle);
  const deleteWritingStyle = useMoteStore((s) => s.deleteWritingStyle);
  const resetBuiltinWritingStyle = useMoteStore(
    (s) => s.resetBuiltinWritingStyle,
  );
  const learnedPreferences = useMoteStore((s) => s.learnedPreferences);
  const refreshLearnedPreferences = useMoteStore(
    (s) => s.refreshLearnedPreferences,
  );
  const confirmLearnedPreference = useMoteStore(
    (s) => s.confirmLearnedPreference,
  );
  const deleteLearnedPreference = useMoteStore(
    (s) => s.deleteLearnedPreference,
  );
  const clearLearnedPreferences = useMoteStore(
    (s) => s.clearLearnedPreferences,
  );
  const saveMeetingTemplate = useMoteStore((s) => s.saveMeetingTemplate);
  const deleteMeetingTemplate = useMoteStore((s) => s.deleteMeetingTemplate);
  const resetBuiltinTemplate = useMoteStore((s) => s.resetBuiltinTemplate);
  const showNotice = useMoteStore((s) => s.showNotice);

  const [subTab, setSubTab] = useState<TemplatesSubTab>("templates");

  const [editingTemplate, setEditingTemplate] = useState<
    (SaveTemplateInput & { builtin?: boolean }) | null
  >(null);
  const [distillOpen, setDistillOpen] = useState(false);
  const [savingTemplate, setSavingTemplate] = useState(false);
  const [confirmDeleteTplId, setConfirmDeleteTplId] = useState<string | null>(
    null,
  );
  const [resettingTplId, setResettingTplId] = useState<string | null>(null);
  const [updatingTplStyleIds, setUpdatingTplStyleIds] = useState<
    Record<string, boolean>
  >({});

  const [editingStyle, setEditingStyle] = useState<
    (SaveWritingStyleInput & { builtin?: boolean }) | null
  >(null);
  const [savingStyle, setSavingStyle] = useState(false);
  const [confirmDeleteStyleId, setConfirmDeleteStyleId] = useState<
    string | null
  >(null);
  const [resettingStyleId, setResettingStyleId] = useState<string | null>(null);

  const [confirmClearPrefs, setConfirmClearPrefs] = useState(false);
  const [busyPrefIds, setBusyPrefIds] = useState<Record<string, boolean>>({});

  useEffect(() => {
    void refreshWritingStyles();
    void refreshLearnedPreferences();
  }, [refreshWritingStyles, refreshLearnedPreferences]);

  useEffect(() => {
    if (focusRequest?.templatesSubTab) {
      setSubTab(focusRequest.templatesSubTab);
      setConfirmClearPrefs(false);
    }
  }, [focusRequest]);

  useEffect(() => {
    onEditingChange?.(Boolean(editingTemplate || editingStyle || distillOpen));
    return () => onEditingChange?.(false);
  }, [editingTemplate, editingStyle, distillOpen, onEditingChange]);

  const hasLlmConfigured = Boolean(
    config.llm_base_url?.trim() && config.llm_model?.trim(),
  );

  const handleOpenNewStyle = () => {
    setConfirmDeleteStyleId(null);
    setEditingStyle({
      id: null,
      name: "",
      description: "",
      prompt: "",
      builtin: false,
    });
  };

  const handleEditStyle = (style: WritingStyleItem) => {
    setConfirmDeleteStyleId(null);
    setEditingStyle({
      id: style.id,
      name: style.name,
      description: style.description,
      prompt: style.prompt,
      builtin: style.builtin,
    });
  };

  const handleSaveStyleForm = async () => {
    if (!editingStyle || savingStyle) return;
    if (!editingStyle.name.trim()) {
      showNotice(t("settings.voice.styleNameRequired"));
      return;
    }
    if (!editingStyle.prompt.trim()) {
      showNotice(t("settings.voice.stylePromptRequired"));
      return;
    }
    setSavingStyle(true);
    try {
      await saveWritingStyle({
        id: editingStyle.id ?? null,
        name: editingStyle.name.trim(),
        description: editingStyle.description.trim(),
        prompt: editingStyle.prompt.trim(),
      });
      setEditingStyle(null);
    } catch (err) {
      showNotice(err instanceof Error ? err.message : String(err));
    } finally {
      setSavingStyle(false);
    }
  };

  const handleResetStyle = async (id: string) => {
    if (resettingStyleId) return;
    setResettingStyleId(id);
    try {
      await resetBuiltinWritingStyle(id);
    } catch (err) {
      showNotice(err instanceof Error ? err.message : String(err));
    } finally {
      setResettingStyleId(null);
    }
  };

  const handleDeleteStyle = async (id: string) => {
    try {
      await deleteWritingStyle(id);
      setConfirmDeleteStyleId(null);
    } catch (err) {
      showNotice(err instanceof Error ? err.message : String(err));
    }
  };

  const handleQuickChangeTemplateStyle = async (
    tpl: MeetingTemplate,
    nextStyleId: string,
  ) => {
    if (updatingTplStyleIds[tpl.id]) return;
    setUpdatingTplStyleIds((prev) => ({ ...prev, [tpl.id]: true }));
    try {
      await saveMeetingTemplate({
        id: tpl.id,
        name: tpl.name,
        description: tpl.description,
        category: tpl.category,
        default_style: nextStyleId || null,
        header_text: tpl.header_text ?? null,
        footer_text: tpl.footer_text ?? null,
        system_prompt: tpl.system_prompt,
        output_structure: tpl.output_structure,
      });
    } catch (err) {
      showNotice(err instanceof Error ? err.message : String(err));
    } finally {
      setUpdatingTplStyleIds((prev) => {
        const next = { ...prev };
        delete next[tpl.id];
        return next;
      });
    }
  };

  const handleOpenNewTemplate = () => {
    setConfirmDeleteTplId(null);
    setEditingTemplate({
      id: null,
      name: "",
      category: t("settings.voice.categoryCustom"),
      description: "",
      default_style: null,
      header_text: null,
      footer_text: null,
      system_prompt: t("settings.voice.defaultTemplatePrompt"),
      output_structure: t("settings.voice.defaultTemplateStructure"),
      builtin: false,
    });
  };

  const handleEditTemplate = (tpl: MeetingTemplate) => {
    setConfirmDeleteTplId(null);
    setEditingTemplate({
      id: tpl.id,
      name: tpl.name,
      category: tpl.category,
      description: tpl.description,
      default_style: tpl.default_style ?? null,
      header_text: tpl.header_text ?? null,
      footer_text: tpl.footer_text ?? null,
      docx_layout: tpl.docx_layout ?? null,
      system_prompt: tpl.system_prompt,
      output_structure: tpl.output_structure,
      builtin: tpl.builtin,
    });
  };

  const handleSaveTemplateForm = async () => {
    if (!editingTemplate || savingTemplate) return;
    if (!editingTemplate.name.trim()) {
      showNotice(t("settings.voice.templateNameRequired"));
      return;
    }
    if (!editingTemplate.system_prompt.trim()) {
      showNotice(t("settings.voice.templatePromptRequired"));
      return;
    }
    if (!editingTemplate.output_structure.trim()) {
      showNotice(t("settings.voice.templateStructureRequired"));
      return;
    }
    setSavingTemplate(true);
    try {
      await saveMeetingTemplate({
        id: editingTemplate.id ?? null,
        name: editingTemplate.name.trim(),
        description: editingTemplate.description.trim(),
        category:
          editingTemplate.category.trim() ||
          t("settings.voice.categoryCustom"),
        default_style: editingTemplate.default_style?.trim() || null,
        header_text: editingTemplate.header_text?.trim() || null,
        footer_text: editingTemplate.footer_text?.trim() || null,
        system_prompt: editingTemplate.system_prompt.trim(),
        output_structure: editingTemplate.output_structure.trim(),
      });
      setEditingTemplate(null);
    } catch (err) {
      showNotice(err instanceof Error ? err.message : String(err));
    } finally {
      setSavingTemplate(false);
    }
  };

  const handleResetTemplate = async (id: string) => {
    if (resettingTplId) return;
    setResettingTplId(id);
    try {
      await resetBuiltinTemplate(id);
    } catch (err) {
      showNotice(err instanceof Error ? err.message : String(err));
    } finally {
      setResettingTplId(null);
    }
  };

  const handleDeleteTemplate = async (id: string) => {
    try {
      await deleteMeetingTemplate(id);
      setConfirmDeleteTplId(null);
    } catch (err) {
      showNotice(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <div className="space-y-6">
      {/* 未配置 LLM 时的轻量引导条 */}
      {!hasLlmConfigured && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-500/30 bg-amber-500/[0.07] px-4 py-3 text-[12px]">
          <div className="flex items-center gap-2 text-amber-800 dark:text-amber-200">
            <Sparkles className="h-3.5 w-3.5 shrink-0" />
            <span>{t("settings.templates.needLlmBanner")}</span>
          </div>
          <button
            type="button"
            onClick={() => onNavigateTab("ai")}
            className="shrink-0 rounded-lg border border-amber-500/35 bg-[var(--mote-paper)] px-2.5 py-1 text-[11.5px] font-medium text-amber-800 transition-colors hover:bg-amber-500/10 dark:text-amber-200"
          >
            {t("settings.templates.goConfigLlm")}
          </button>
        </div>
      )}

      {/* 1. 顶部紧凑双行默认配置卡：默认模板 + 默认文风 */}
      <SettingsSection title={t("settings.templates.defaultsSection")}>
        <SettingListCard>
          <SettingRow
            settingId="templates.defaultTemplate"
            label={t("settings.voice.defaultTemplateLabel")}
            hint={t("settings.voice.defaultTemplateHint")}
            stackOnSmall
          >
            <div className="relative w-full sm:w-[220px]">
              <select
                aria-label={t("settings.voice.defaultTemplateLabel")}
                value={config.recording_default_template ?? "meeting-standard"}
                onChange={(e) =>
                  void commitPatch({
                    recording_default_template: e.target.value,
                  })
                }
                className="w-full appearance-none rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] py-1.5 pl-3 pr-8 text-[12px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
              >
                {templates.length > 0 ? (
                  templates.map((tpl) => (
                    <option key={tpl.id} value={tpl.id}>
                      {tpl.name}
                    </option>
                  ))
                ) : (
                  <option value="meeting-standard">
                    {t("settings.voice.standardMeetingTemplate")}
                  </option>
                )}
              </select>
              <ChevronDown className="pointer-events-none absolute right-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--mote-text-muted)]" />
            </div>
          </SettingRow>

          <SettingRow
            settingId="templates.writingStyle"
            label={t("settings.voice.writingStyleLabel")}
            hint={t("settings.voice.writingStyleHint")}
            stackOnSmall
          >
            <div className="relative w-full sm:w-[220px]">
              <select
                aria-label={t("settings.voice.writingStyleLabel")}
                value={config.document_writing_style ?? "balanced"}
                onChange={(e) =>
                  void commitPatch({ document_writing_style: e.target.value })
                }
                className="w-full appearance-none rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] py-1.5 pl-3 pr-8 text-[12px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
              >
                {writingStyles.map((st) => (
                  <option key={st.id} value={st.id}>
                    {st.name}
                  </option>
                ))}
              </select>
              <ChevronDown className="pointer-events-none absolute right-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--mote-text-muted)]" />
            </div>
          </SettingRow>
        </SettingListCard>
      </SettingsSection>

      {/* 2. 页内分段切换管理：模板库 / 文风库 / AI 记忆 */}
      <SettingsSection
        title={t("settings.templates.manageSection")}
        action={
          subTab === "templates" ? (
            <div className="flex shrink-0 items-center gap-1.5">
              <button
                type="button"
                onClick={() => setDistillOpen(true)}
                title={t("settings.distill.openButton")}
                className="flex shrink-0 items-center gap-1 rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-surface)] px-2.5 py-1 text-[11.5px] font-medium text-[var(--mote-text)] transition-colors hover:bg-[var(--mote-hover)]"
              >
                <Wand2 className="h-3.5 w-3.5" />
                <span>{t("settings.distill.openButton")}</span>
              </button>
              <button
                type="button"
                onClick={handleOpenNewTemplate}
                title={t("settings.voice.newTemplate")}
                aria-label={t("settings.voice.newTemplate")}
                className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-[var(--mote-accent)] text-white transition-opacity hover:opacity-90"
              >
                <Plus className="h-3.5 w-3.5" />
              </button>
            </div>
          ) : subTab === "styles" ? (
            <button
              type="button"
              onClick={handleOpenNewStyle}
              title={t("settings.voice.newStyle")}
              aria-label={t("settings.voice.newStyle")}
              className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-[var(--mote-accent)] text-white transition-opacity hover:opacity-90"
            >
              <Plus className="h-3.5 w-3.5" />
            </button>
          ) : learnedPreferences.length > 0 ? (
            confirmClearPrefs ? (
              <button
                type="button"
                onClick={() => {
                  void clearLearnedPreferences()
                    .catch((err) =>
                      showNotice(
                        err instanceof Error ? err.message : String(err),
                      ),
                    )
                    .finally(() => setConfirmClearPrefs(false));
                }}
                className="shrink-0 rounded-lg bg-[var(--mote-danger)] px-2.5 py-1 text-[11px] font-medium text-white"
              >
                {t("settings.learning.confirmClearAll")}
              </button>
            ) : (
              <button
                type="button"
                onClick={() => setConfirmClearPrefs(true)}
                className="shrink-0 rounded-lg px-2 py-1 text-[11px] text-[var(--mote-text-muted)] transition-colors hover:bg-[var(--mote-danger-soft)] hover:text-[var(--mote-danger)]"
              >
                {t("settings.learning.clearAll")}
              </button>
            )
          ) : null
        }
      >
        <SegmentedControl<TemplatesSubTab>
          value={subTab}
          onChange={(next) => {
            setSubTab(next);
            setConfirmClearPrefs(false);
          }}
          size="sm"
          options={[
            { id: "templates", label: t("settings.templates.tabTemplates") },
            { id: "styles", label: t("settings.templates.tabStyles") },
            { id: "memory", label: t("settings.templates.tabMemory") },
          ]}
        />

        {/* 2.1 模板库列表 */}
        {subTab === "templates" && (
          <div data-setting-id="templates.library" className="scroll-mt-16 rounded-xl">
            <SettingListCard>
            {templates.map((tpl) => (
              <div
                key={tpl.id}
                className="flex items-start justify-between gap-3 px-4 py-3 transition-colors hover:bg-[var(--mote-hover)]/35"
              >
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="text-[13px] font-medium text-[var(--mote-text)]">
                      {tpl.name}
                    </span>
                    <span className="rounded bg-[var(--mote-hover)] px-1.5 py-0.5 text-[10px] text-[var(--mote-text-muted)]">
                      {tpl.category}
                    </span>
                    {tpl.has_docx_template && (
                      <span
                        title={t("settings.distill.docxMasterBadge")}
                        className="inline-flex items-center text-sky-600 dark:text-sky-400"
                      >
                        <FileSpreadsheet className="h-3.5 w-3.5" />
                      </span>
                    )}
                  </div>
                  {tpl.description && (
                    <p className="mt-0.5 line-clamp-2 text-[11.5px] leading-relaxed text-[var(--mote-text-muted)]">
                      {tpl.description}
                    </p>
                  )}
                </div>

                <div className="flex shrink-0 items-center gap-1">
                  <div className="relative">
                    <select
                      aria-label={`${tpl.name} ${t("settings.voice.templateStyleLabel")}`}
                      disabled={Boolean(updatingTplStyleIds[tpl.id])}
                      value={tpl.default_style ?? ""}
                      onChange={(e) =>
                        void handleQuickChangeTemplateStyle(tpl, e.target.value)
                      }
                      className="appearance-none rounded-md border border-[var(--mote-border)] bg-[var(--mote-paper)] py-1 pl-2 pr-6 text-[11px] text-[var(--mote-text-secondary)] transition-colors hover:border-[var(--mote-border-strong)] focus:border-[var(--mote-accent)] focus:outline-none disabled:opacity-50"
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

                  <button
                    type="button"
                    onClick={() => handleEditTemplate(tpl)}
                    title={t("settings.voice.editTemplateTooltip")}
                    aria-label={t("common.edit")}
                    className="rounded-md p-1.5 text-[var(--mote-text-muted)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
                  >
                    <Pencil className="h-3.5 w-3.5" />
                  </button>

                  {tpl.builtin ? (
                    <button
                      type="button"
                      disabled={resettingTplId === tpl.id}
                      onClick={() => void handleResetTemplate(tpl.id)}
                      title={t("settings.voice.resetDefaultTooltip")}
                      aria-label={t("settings.voice.resetDefault")}
                      className="rounded-md p-1.5 text-[var(--mote-text-muted)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)] disabled:opacity-45"
                    >
                      <RotateCcw className="h-3.5 w-3.5" />
                    </button>
                  ) : confirmDeleteTplId === tpl.id ? (
                    <button
                      type="button"
                      onClick={() => void handleDeleteTemplate(tpl.id)}
                      className="rounded-md bg-[var(--mote-danger)] px-2 py-1 text-[11px] text-white"
                    >
                      {t("common.confirmDelete")}
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={() => setConfirmDeleteTplId(tpl.id)}
                      title={t("settings.voice.deleteTemplateTooltip")}
                      aria-label={t("common.delete")}
                      className="rounded-md p-1.5 text-[var(--mote-text-muted)] transition-colors hover:bg-[var(--mote-danger-soft)] hover:text-[var(--mote-danger)]"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  )}
                </div>
              </div>
            ))}
          </SettingListCard>
          </div>
        )}

        {/* 2.2 文风库列表 */}
        {subTab === "styles" && (
          <div data-setting-id="templates.styles" className="scroll-mt-16 rounded-xl">
            <SettingListCard>
            {writingStyles.map((style) => {
              const isDefault =
                (config.document_writing_style ?? "balanced") === style.id;
              return (
                <div
                  key={style.id}
                  onClick={() =>
                    void commitPatch({ document_writing_style: style.id })
                  }
                  role="button"
                  tabIndex={0}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      void commitPatch({ document_writing_style: style.id });
                    }
                  }}
                  className="flex cursor-pointer items-start justify-between gap-3 px-4 py-3 text-left transition-colors hover:bg-[var(--mote-hover)]/40"
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span
                        className={`text-[13px] font-medium ${
                          isDefault
                            ? "text-[var(--mote-accent)]"
                            : "text-[var(--mote-text)]"
                        }`}
                      >
                        {style.name}
                      </span>
                      {isDefault && (
                        <span className="inline-flex items-center gap-0.5 rounded bg-[var(--mote-accent-soft)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--mote-accent)]">
                          <Check className="h-2.5 w-2.5" />
                          {t("settings.voice.defaultStyleBadge")}
                        </span>
                      )}
                    </div>
                    <p className="mt-0.5 line-clamp-2 text-[11.5px] leading-relaxed text-[var(--mote-text-muted)]">
                      {style.description || style.prompt}
                    </p>
                  </div>

                  <div
                    className="flex shrink-0 items-center gap-0.5"
                    onClick={(e) => e.stopPropagation()}
                  >
                    <button
                      type="button"
                      onClick={() => handleEditStyle(style)}
                      title={t("common.edit")}
                      aria-label={t("common.edit")}
                      className="rounded-md p-1.5 text-[var(--mote-text-muted)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
                    >
                      <Pencil className="h-3.5 w-3.5" />
                    </button>
                    {style.builtin ? (
                      <button
                        type="button"
                        disabled={resettingStyleId === style.id}
                        onClick={() => void handleResetStyle(style.id)}
                        title={t("settings.voice.resetDefault")}
                        aria-label={t("settings.voice.resetDefault")}
                        className="rounded-md p-1.5 text-[var(--mote-text-muted)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)] disabled:opacity-45"
                      >
                        <RotateCcw className="h-3.5 w-3.5" />
                      </button>
                    ) : confirmDeleteStyleId === style.id ? (
                      <button
                        type="button"
                        onClick={() => void handleDeleteStyle(style.id)}
                        className="rounded-md bg-[var(--mote-danger)] px-2 py-1 text-[11px] text-white"
                      >
                        {t("common.confirmDelete")}
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={() => setConfirmDeleteStyleId(style.id)}
                        title={t("common.delete")}
                        aria-label={t("common.delete")}
                        className="rounded-md p-1.5 text-[var(--mote-text-muted)] transition-colors hover:bg-[var(--mote-danger-soft)] hover:text-[var(--mote-danger)]"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </SettingListCard>
          </div>
        )}

        {/* 2.3 AI 习惯记忆 */}
        {subTab === "memory" && (
          <div data-setting-id="templates.memory" className="scroll-mt-16 rounded-xl">
            {learnedPreferences.length === 0 ? (
            <div className="rounded-xl border border-dashed border-[var(--mote-border)] bg-[var(--mote-list)]/25 px-4 py-5 text-[12px] leading-relaxed text-[var(--mote-text-muted)]">
              {t("settings.learning.empty")}
            </div>
          ) : (
            <SettingListCard>
              {learnedPreferences.map((pref) => {
                const isActive = pref.status === "active";
                const categoryLabel =
                  pref.category === "structure"
                    ? t("settings.learning.catStructure")
                    : pref.category === "tone"
                      ? t("settings.learning.catTone")
                      : t("settings.learning.catTerminology");
                const scopeLabel =
                  pref.scope === "global"
                    ? t("settings.learning.scopeGlobal")
                    : (templates.find((item) => item.id === pref.scope)?.name ??
                      pref.scope);
                return (
                  <div
                    key={pref.id}
                    className="flex items-start justify-between gap-3 px-4 py-3"
                  >
                    <div className="min-w-0 space-y-1">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span
                          className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                            isActive
                              ? "bg-emerald-500/12 text-emerald-700 dark:text-emerald-300"
                              : "bg-amber-500/12 text-amber-700 dark:text-amber-300"
                          }`}
                        >
                          {isActive
                            ? t("settings.learning.statusActive")
                            : t("settings.learning.statusCandidate", {
                                hits: String(pref.hits),
                              })}
                        </span>
                        <span className="rounded bg-[var(--mote-hover)] px-1.5 py-0.5 text-[10px] text-[var(--mote-text-secondary)]">
                          {categoryLabel}
                        </span>
                        <span className="rounded bg-[var(--mote-hover)]/70 px-1.5 py-0.5 text-[10px] text-[var(--mote-text-muted)]">
                          {scopeLabel}
                        </span>
                        {pref.synced_to_hotwords && (
                          <span className="rounded bg-[var(--mote-accent-soft)] px-1.5 py-0.5 text-[10px] text-[var(--mote-accent)]">
                            {t("settings.learning.hotwordSynced")}
                          </span>
                        )}
                      </div>
                      <p className="text-[12.5px] leading-relaxed text-[var(--mote-text)]">
                        {pref.category === "terminology" &&
                        pref.wrong_term &&
                        pref.correct_term
                          ? `「${pref.wrong_term}」→「${pref.correct_term}」`
                          : pref.rule}
                      </p>
                    </div>

                    <div className="flex shrink-0 items-center gap-1">
                      {!isActive && (
                        <button
                          type="button"
                          disabled={Boolean(busyPrefIds[pref.id])}
                          onClick={() => {
                            if (busyPrefIds[pref.id]) return;
                            setBusyPrefIds((prev) => ({
                              ...prev,
                              [pref.id]: true,
                            }));
                            void confirmLearnedPreference(pref.id)
                              .catch((err) =>
                                showNotice(
                                  err instanceof Error
                                    ? err.message
                                    : String(err),
                                ),
                              )
                              .finally(() =>
                                setBusyPrefIds((prev) => {
                                  const next = { ...prev };
                                  delete next[pref.id];
                                  return next;
                                }),
                              );
                          }}
                          title={t("settings.learning.confirmNow")}
                          aria-label={t("settings.learning.confirmNow")}
                          className="flex h-7 w-7 items-center justify-center rounded-md bg-[var(--mote-accent-soft)] text-[var(--mote-accent)] transition-opacity hover:opacity-85 disabled:opacity-45"
                        >
                          <Check className="h-3.5 w-3.5" />
                        </button>
                      )}
                      <button
                        type="button"
                        disabled={Boolean(busyPrefIds[pref.id])}
                        onClick={() => {
                          if (busyPrefIds[pref.id]) return;
                          setBusyPrefIds((prev) => ({
                            ...prev,
                            [pref.id]: true,
                          }));
                          void deleteLearnedPreference(pref.id)
                            .catch((err) =>
                              showNotice(
                                err instanceof Error
                                  ? err.message
                                  : String(err),
                              ),
                            )
                            .finally(() =>
                              setBusyPrefIds((prev) => {
                                const next = { ...prev };
                                delete next[pref.id];
                                return next;
                              }),
                            );
                        }}
                        title={t("common.delete")}
                        aria-label={t("common.delete")}
                        className="flex h-7 w-7 items-center justify-center rounded-md text-[var(--mote-text-muted)] transition-colors hover:bg-[var(--mote-danger-soft)] hover:text-[var(--mote-danger)] disabled:opacity-45"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                );
              })}
            </SettingListCard>
            )}
          </div>
        )}
      </SettingsSection>

      {/* 文风新建/编辑 Modal 弹层 */}
      <SettingsModal
        open={Boolean(editingStyle)}
        title={
          editingStyle?.id
            ? t("settings.voice.editStyleTitle", {
                name: editingStyle.name || editingStyle.id,
              })
            : t("settings.voice.newStyleTitle")
        }
        onClose={() => {
          if (!savingStyle) setEditingStyle(null);
        }}
        maxWidthClass="max-w-[500px]"
        footer={
          <>
            <div />
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={savingStyle}
                onClick={() => {
                  if (!savingStyle) setEditingStyle(null);
                }}
                className="rounded-lg px-3 py-1.5 text-[12px] text-[var(--mote-text-secondary)] hover:bg-[var(--mote-hover)] disabled:opacity-45"
              >
                {t("common.cancel")}
              </button>
              <button
                type="button"
                disabled={savingStyle}
                onClick={() => void handleSaveStyleForm()}
                className="rounded-lg bg-[var(--mote-accent)] px-3.5 py-1.5 text-[12px] font-medium text-white transition-opacity hover:opacity-90 disabled:opacity-55"
              >
                {savingStyle
                  ? t("common.saving")
                  : t("settings.voice.saveStyle")}
              </button>
            </div>
          </>
        }
      >
        {editingStyle && (
          <div className="space-y-3">
            <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
              <div className="space-y-1">
                <label className="text-[11px] text-[var(--mote-text-muted)]">
                  {t("settings.voice.styleNameLabel")}
                </label>
                <input
                  type="text"
                  value={editingStyle.name}
                  onChange={(e) =>
                    setEditingStyle((prev) =>
                      prev ? { ...prev, name: e.target.value } : prev,
                    )
                  }
                  placeholder={t("settings.voice.styleNamePlaceholder")}
                  className="w-full rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] px-2.5 py-1.5 text-[12.5px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
                />
              </div>
              <div className="space-y-1">
                <label className="text-[11px] text-[var(--mote-text-muted)]">
                  {t("settings.voice.styleDescLabel")}
                </label>
                <input
                  type="text"
                  value={editingStyle.description}
                  onChange={(e) =>
                    setEditingStyle((prev) =>
                      prev ? { ...prev, description: e.target.value } : prev,
                    )
                  }
                  placeholder={t("settings.voice.styleDescPlaceholder")}
                  className="w-full rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] px-2.5 py-1.5 text-[12.5px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
                />
              </div>
            </div>

            <div className="space-y-1">
              <label className="text-[11px] text-[var(--mote-text-muted)]">
                {t("settings.voice.stylePromptLabel")}
              </label>
              <textarea
                rows={4}
                value={editingStyle.prompt}
                onChange={(e) =>
                  setEditingStyle((prev) =>
                    prev ? { ...prev, prompt: e.target.value } : prev,
                  )
                }
                placeholder={t("settings.voice.stylePromptPlaceholder")}
                className="w-full resize-y rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] px-2.5 py-1.5 text-[12px] leading-relaxed text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
              />
            </div>
          </div>
        )}
      </SettingsModal>

      {/* 模板新建/编辑 Modal 弹层 */}
      <SettingsModal
        open={Boolean(editingTemplate)}
        title={
          editingTemplate?.id
            ? t("settings.voice.editTemplateTitle", {
                name: editingTemplate.name || editingTemplate.id,
              })
            : t("settings.voice.newTemplateTitle")
        }
        onClose={() => {
          if (!savingTemplate) setEditingTemplate(null);
        }}
        maxWidthClass="max-w-[600px]"
        footer={
          <>
            <div />
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={savingTemplate}
                onClick={() => {
                  if (!savingTemplate) setEditingTemplate(null);
                }}
                className="rounded-lg px-3 py-1.5 text-[12px] text-[var(--mote-text-secondary)] hover:bg-[var(--mote-hover)] disabled:opacity-45"
              >
                {t("common.cancel")}
              </button>
              <button
                type="button"
                disabled={savingTemplate}
                onClick={() => void handleSaveTemplateForm()}
                className="rounded-lg bg-[var(--mote-accent)] px-3.5 py-1.5 text-[12px] font-medium text-white transition-opacity hover:opacity-90 disabled:opacity-55"
              >
                {savingTemplate
                  ? t("common.saving")
                  : t("settings.voice.saveTemplate")}
              </button>
            </div>
          </>
        }
      >
        {editingTemplate && (
          <div className="space-y-3">
            <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
              <div className="space-y-1">
                <label className="text-[11px] text-[var(--mote-text-muted)]">
                  {t("settings.voice.templateNameLabel")}
                </label>
                <input
                  type="text"
                  value={editingTemplate.name}
                  onChange={(e) =>
                    setEditingTemplate((prev) =>
                      prev ? { ...prev, name: e.target.value } : prev,
                    )
                  }
                  placeholder={t("settings.voice.templateNamePlaceholder")}
                  className="w-full rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] px-2.5 py-1.5 text-[12.5px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
                />
              </div>
              <div className="space-y-1">
                <label className="text-[11px] text-[var(--mote-text-muted)]">
                  {t("settings.voice.templateCategoryLabel")}
                </label>
                <input
                  type="text"
                  value={editingTemplate.category}
                  onChange={(e) =>
                    setEditingTemplate((prev) =>
                      prev ? { ...prev, category: e.target.value } : prev,
                    )
                  }
                  placeholder={t("settings.voice.templateCategoryPlaceholder")}
                  className="w-full rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] px-2.5 py-1.5 text-[12.5px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
                />
              </div>
            </div>

            <div className="space-y-1">
              <label className="text-[11px] text-[var(--mote-text-muted)]">
                {t("settings.voice.templateDescLabel")}
              </label>
              <input
                type="text"
                value={editingTemplate.description}
                onChange={(e) =>
                  setEditingTemplate((prev) =>
                    prev ? { ...prev, description: e.target.value } : prev,
                  )
                }
                placeholder={t("settings.voice.templateDescPlaceholder")}
                className="w-full rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] px-2.5 py-1.5 text-[12.5px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
              />
            </div>

            <div className="space-y-1">
              <label className="text-[11px] text-[var(--mote-text-muted)]">
                {t("settings.voice.templateStyleLabel")}
              </label>
              <div className="relative max-w-[280px]">
                <select
                  aria-label={t("settings.voice.templateStyleLabel")}
                  value={editingTemplate.default_style ?? ""}
                  onChange={(e) =>
                    setEditingTemplate((prev) =>
                      prev
                        ? {
                            ...prev,
                            default_style: e.target.value || null,
                          }
                        : prev,
                    )
                  }
                  className="w-full appearance-none rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] py-1.5 pl-2.5 pr-8 text-[12px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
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
                <ChevronDown className="pointer-events-none absolute right-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--mote-text-muted)]" />
              </div>
              <p className="text-[10.5px] text-[var(--mote-text-muted)]">
                {t("settings.voice.templateStyleHint")}
              </p>
            </div>

            <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
              <div className="space-y-1">
                <label className="text-[11px] text-[var(--mote-text-muted)]">
                  {t("settings.distill.headerLabel")}
                </label>
                <input
                  type="text"
                  value={editingTemplate.header_text ?? ""}
                  onChange={(e) =>
                    setEditingTemplate((prev) =>
                      prev
                        ? { ...prev, header_text: e.target.value || null }
                        : prev,
                    )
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
                  value={editingTemplate.footer_text ?? ""}
                  onChange={(e) =>
                    setEditingTemplate((prev) =>
                      prev
                        ? { ...prev, footer_text: e.target.value || null }
                        : prev,
                    )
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
                rows={4}
                value={editingTemplate.system_prompt}
                onChange={(e) =>
                  setEditingTemplate((prev) =>
                    prev ? { ...prev, system_prompt: e.target.value } : prev,
                  )
                }
                className="w-full resize-y rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] px-2.5 py-1.5 text-[12px] leading-relaxed text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
              />
            </div>

            <div className="space-y-1">
              <label className="text-[11px] text-[var(--mote-text-muted)]">
                {t("settings.voice.templateStructureLabel")}
              </label>
              <textarea
                rows={6}
                value={editingTemplate.output_structure}
                onChange={(e) =>
                  setEditingTemplate((prev) =>
                    prev ? { ...prev, output_structure: e.target.value } : prev,
                  )
                }
                className="w-full resize-y rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] px-2.5 py-1.5 font-mono text-[11.5px] leading-relaxed text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
              />
            </div>

            {editingTemplate.docx_layout?.has_tables && (
              <div className="space-y-1.5">
                <div className="flex items-center gap-1.5 text-[11px] font-medium text-[var(--mote-accent)]">
                  <FileSpreadsheet className="h-3.5 w-3.5 shrink-0" />
                  <span>{t("settings.distill.docxMasterPreviewTitle")}</span>
                </div>
                <DocxLayoutPreview
                  layout={editingTemplate.docx_layout}
                  markdownBody={editingTemplate.output_structure}
                  vaultPath={vaultPath}
                  headerOverride={editingTemplate.header_text}
                  footerOverride={editingTemplate.footer_text}
                />
              </div>
            )}
          </div>
        )}
      </SettingsModal>

      <TemplateDistillModal
        open={distillOpen}
        writingStyles={writingStyles}
        hasLlmConfigured={hasLlmConfigured}
        onClose={() => setDistillOpen(false)}
        onSaved={(name) =>
          showNotice(t("settings.distill.savedToast", { name }))
        }
      />
    </div>
  );
}
