import { useEffect, useMemo, useRef, useState } from "react";
import { Plus, Shield, Trash2 } from "lucide-react";
import { useMoteStore } from "@/store/useMoteStore";
import { useI18n } from "@/i18n";
import { isImeComposing } from "@/lib/ime";
import { moteApi } from "@/lib/moteApi";
import type {
  ClassificationRules,
  GlobalConfig,
  KeywordRuleMode,
} from "@/types/mote";
import {
  DisclosureRow,
  SegmentedControl,
  SettingListCard,
  SettingRow,
  SettingsSection,
  ToggleSwitch,
  useFieldBlurCancel,
  type CommitConfigPatch,
} from "./SettingsShared";
import type { SettingsExpandGroup } from "./settingsSearchIndex";

interface ClassificationRulesSectionProps {
  config: GlobalConfig;
  commitPatch: CommitConfigPatch;
  expandRequest?: { expandGroup?: SettingsExpandGroup; token: number } | null;
}

export function ClassificationRulesSection({
  config,
  commitPatch,
  expandRequest,
}: ClassificationRulesSectionProps) {
  const { t } = useI18n();
  const { cancelAndBlur, handleBlur } = useFieldBlurCancel();
  const taxonomy = useMoteStore((s) => s.taxonomy);
  const refreshAll = useMoteStore((s) => s.refreshAll);
  const showNotice = useMoteStore((s) => s.showNotice);

  const [rules, setRules] = useState<ClassificationRules>({
    stream_descriptions: {},
    keyword_rules: [],
  });
  const [loadingRules, setLoadingRules] = useState(true);
  const [savingRules, setSavingRules] = useState(false);

  const [behaviorRulesOpen, setBehaviorRulesOpen] = useState(false);
  const [fineRulesOpen, setFineRulesOpen] = useState(false);

  useEffect(() => {
    if (expandRequest?.expandGroup === "behaviorRules") {
      setBehaviorRulesOpen(true);
    } else if (expandRequest?.expandGroup === "fineRules") {
      setFineRulesOpen(true);
    }
  }, [expandRequest]);

  const [selectedStream, setSelectedStream] = useState("");
  const [descDraft, setDescDraft] = useState("");
  const [markingManual, setMarkingManual] = useState(false);
  const descDirtyRef = useRef(false);
  const selectedStreamRef = useRef("");
  selectedStreamRef.current = selectedStream;

  const [kwInput, setKwInput] = useState("");
  const [kwMode, setKwMode] = useState<KeywordRuleMode>("include");
  const [kwTopic, setKwTopic] = useState("");

  const [customPrompt, setCustomPrompt] = useState(
    config.custom_classification_prompt ?? "",
  );

  useEffect(() => {
    setCustomPrompt(config.custom_classification_prompt ?? "");
  }, [config.custom_classification_prompt]);

  useEffect(() => {
    let active = true;
    moteApi
      .getClassificationRules()
      .then((res) => {
        if (active) {
          setRules(res);
          const curStream = selectedStreamRef.current;
          if (curStream && !descDirtyRef.current) {
            setDescDraft(res.stream_descriptions[curStream] ?? "");
          }
        }
      })
      .catch(() => {})
      .finally(() => {
        if (active) setLoadingRules(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const allStreamNames = useMemo(() => {
    const names = new Set<string>();
    for (const s of config.pinned_streams ?? []) {
      if (s.trim()) names.add(s.trim());
    }
    for (const item of taxonomy?.active_topics ?? []) {
      names.add(item.name);
    }
    for (const item of taxonomy?.archived_topics ?? []) {
      names.add(item.name);
    }
    for (const k of Object.keys(rules.stream_descriptions)) {
      names.add(k);
    }
    return Array.from(names);
  }, [config.pinned_streams, taxonomy, rules.stream_descriptions]);

  useEffect(() => {
    if (loadingRules) return;
    if (!selectedStream && allStreamNames.length > 0) {
      const first = allStreamNames[0];
      setSelectedStream(first);
      descDirtyRef.current = false;
      setDescDraft(rules.stream_descriptions[first] ?? "");
    }
  }, [loadingRules, allStreamNames, selectedStream, rules.stream_descriptions]);

  const handleSelectStream = (name: string) => {
    setSelectedStream(name);
    descDirtyRef.current = false;
    setDescDraft(rules.stream_descriptions[name] ?? "");
  };

  const persistRules = async (next: ClassificationRules) => {
    setSavingRules(true);
    try {
      const saved = await moteApi.saveClassificationRules(next);
      setRules(saved);
      showNotice(t("rules.savedToast"));
    } catch (err) {
      showNotice(String(err));
    } finally {
      setSavingRules(false);
    }
  };

  // 自动保存瀑布流说明（与全站失焦/回车自动保存心智一致，无显式保存按钮）
  const commitDesc = async () => {
    if (savingRules) return;
    const topic = selectedStream.trim();
    if (!topic) return;
    const cleanDesc = descDraft.trim();
    const prevDesc = (rules.stream_descriptions[topic] ?? "").trim();
    descDirtyRef.current = false;
    if (cleanDesc === prevDesc) {
      setDescDraft(prevDesc);
      return;
    }
    const nextDescs = { ...rules.stream_descriptions };
    if (cleanDesc) {
      nextDescs[topic] = cleanDesc;
    } else {
      delete nextDescs[topic];
    }
    await persistRules({ ...rules, stream_descriptions: nextDescs });
  };

  const handleRemoveDesc = async (topic: string) => {
    if (savingRules) return;
    const nextDescs = { ...rules.stream_descriptions };
    delete nextDescs[topic];
    if (topic === selectedStream) {
      descDirtyRef.current = false;
      setDescDraft("");
    }
    await persistRules({ ...rules, stream_descriptions: nextDescs });
  };

  const handleMarkStreamManual = async () => {
    const topic = selectedStream.trim();
    if (!topic || markingManual) return;
    setMarkingManual(true);
    try {
      const res = await moteApi.markStreamSource(topic, "manual");
      await refreshAll(true);
      if (res.updated_notes > 0) {
        showNotice(
          t("rules.markedManualToast", {
            topic: res.topic,
            count: res.updated_notes,
          }),
        );
      } else {
        showNotice(t("rules.markedManualNoneToast", { topic: res.topic }));
      }
    } catch (err) {
      showNotice(String(err));
    } finally {
      setMarkingManual(false);
    }
  };

  const handleAddKeywordRule = async () => {
    if (savingRules) return;
    const kw = kwInput.trim();
    const topic = kwTopic.trim().replace(/^#+/, "").trim();
    if (!kw || !topic) return;
    const kwLower = kw.toLowerCase();
    const topicLower = topic.toLowerCase();
    const exists = rules.keyword_rules.some(
      (r) =>
        r.mode === kwMode &&
        r.keyword.trim().toLowerCase() === kwLower &&
        r.topic.trim().toLowerCase() === topicLower,
    );
    if (exists) {
      setKwInput("");
      setKwTopic("");
      return;
    }
    const nextRules = [
      ...rules.keyword_rules,
      {
        id: `kr-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`,
        keyword: kw,
        topic,
        mode: kwMode,
      },
    ];
    setKwInput("");
    setKwTopic("");
    await persistRules({ ...rules, keyword_rules: nextRules });
  };

  const handleDeleteKeywordRule = async (id: string) => {
    if (savingRules) return;
    const nextRules = rules.keyword_rules.filter((r) => r.id !== id);
    await persistRules({ ...rules, keyword_rules: nextRules });
  };

  const commitCustomPrompt = async () => {
    const next = customPrompt.trim();
    if (next === (config.custom_classification_prompt ?? "").trim()) return;
    await commitPatch({ custom_classification_prompt: next });
  };

  const shortMode: "quick_notes" | "uncategorized" =
    config.short_note_fallback_mode === "uncategorized"
      ? "uncategorized"
      : "quick_notes";
  const descEntries = Object.entries(rules.stream_descriptions);

  return (
    <SettingsSection title={t("rules.sectionTitle")}>
      <SettingListCard>
        {/* 1. 归类与体检规则开关（默认收拢进折叠区，大幅减负首屏） */}
        <DisclosureRow
          settingId="rules.behaviorRules"
          title={t("rules.behaviorRulesTitle")}
          summary={t("rules.behaviorRulesSummary")}
          open={behaviorRulesOpen}
          onToggle={() => setBehaviorRulesOpen((v) => !v)}
        >
          <div className="-mx-4 -my-3.5 divide-y divide-[var(--mote-border)]">
            <SettingRow
              settingId="rules.allowModifyManual"
              label={t("rules.allowModifyManualTitle")}
              hint={
                config.audit_allow_modify_manual
                  ? t("rules.allowModifyManualOnDesc")
                  : t("rules.allowModifyManualOffDesc")
              }
            >
              <ToggleSwitch
                checked={Boolean(config.audit_allow_modify_manual)}
                onChange={() =>
                  void commitPatch({
                    audit_allow_modify_manual:
                      !config.audit_allow_modify_manual,
                  })
                }
              />
            </SettingRow>

            <SettingRow
              settingId="rules.treatImportedAsManual"
              label={t("rules.treatImportedAsManualTitle")}
              hint={
                config.audit_treat_imported_as_manual
                  ? t("rules.treatImportedAsManualOnDesc")
                  : t("rules.treatImportedAsManualOffDesc")
              }
            >
              <ToggleSwitch
                checked={Boolean(config.audit_treat_imported_as_manual)}
                onChange={() =>
                  void commitPatch({
                    audit_treat_imported_as_manual:
                      !config.audit_treat_imported_as_manual,
                  })
                }
              />
            </SettingRow>

            <SettingRow
              settingId="rules.autoCreateStream"
              label={t("rules.autoCreateStreamTitle")}
              hint={
                config.auto_create_stream_enabled ?? true
                  ? t("rules.autoCreateStreamOnDesc")
                  : t("rules.autoCreateStreamOffDesc")
              }
            >
              <ToggleSwitch
                checked={config.auto_create_stream_enabled ?? true}
                onChange={() =>
                  void commitPatch({
                    auto_create_stream_enabled: !(
                      config.auto_create_stream_enabled ?? true
                    ),
                  })
                }
              />
            </SettingRow>

            <SettingRow
              settingId="rules.splitMixed"
              label={t("rules.splitMixedTitle")}
              hint={
                config.audit_split_mixed_streams ?? true
                  ? t("rules.splitMixedOnDesc")
                  : t("rules.splitMixedOffDesc")
              }
            >
              <ToggleSwitch
                checked={config.audit_split_mixed_streams ?? true}
                onChange={() =>
                  void commitPatch({
                    audit_split_mixed_streams: !(
                      config.audit_split_mixed_streams ?? true
                    ),
                  })
                }
              />
            </SettingRow>

            <SettingRow
              settingId="rules.shortFallback"
              label={t("rules.shortFallbackTitle")}
              hint={
                shortMode !== "uncategorized"
                  ? t("rules.shortFallbackQuickDesc")
                  : t("rules.shortFallbackAllDesc")
              }
              stackOnSmall
            >
              <SegmentedControl<"quick_notes" | "uncategorized">
                value={shortMode}
                size="sm"
                onChange={(val) =>
                  void commitPatch({ short_note_fallback_mode: val })
                }
                options={[
                  {
                    id: "quick_notes",
                    label: t("rules.shortFallbackQuickNotes"),
                  },
                  {
                    id: "uncategorized",
                    label: t("rules.shortFallbackUncategorized"),
                  },
                ]}
              />
            </SettingRow>
          </div>
        </DisclosureRow>

        {/* 2. 可展开高级精细规则 */}
        <DisclosureRow
          settingId="rules.fineRules"
          title={t("rules.fineRulesTitle")}
          summary={t("rules.fineRulesSummary")}
          open={fineRulesOpen}
          onToggle={() => setFineRulesOpen((v) => !v)}
        >
            <div className="space-y-5">
              {/* 瀑布流说明 & 按流标记手动来源（失焦/回车自动保存，无显式保存按钮） */}
              <div data-setting-id="rules.streamDesc" className="scroll-mt-16 space-y-2.5 rounded-lg">
                <div>
                  <div className="text-[12.5px] font-medium text-[var(--mote-text)]">
                    {t("rules.streamDescTitle")}
                  </div>
                  <p className="mt-0.5 text-[11.5px] leading-relaxed text-[var(--mote-text-muted)]">
                    {t("rules.streamDescHint")}
                  </p>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <select
                    value={selectedStream}
                    onChange={(e) => handleSelectStream(e.target.value)}
                    disabled={loadingRules || allStreamNames.length === 0}
                    className="min-w-[160px] flex-1 rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] px-2.5 py-1.5 text-[12px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
                  >
                    {allStreamNames.length === 0 ? (
                      <option value="">
                        {t("rules.selectStreamPlaceholder")}
                      </option>
                    ) : (
                      allStreamNames.map((name) => (
                        <option key={name} value={name}>
                          #{name}
                        </option>
                      ))
                    )}
                  </select>

                  <button
                    type="button"
                    disabled={!selectedStream || markingManual}
                    onClick={() => void handleMarkStreamManual()}
                    className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] px-2.5 py-1.5 text-[11.5px] text-[var(--mote-text-secondary)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)] disabled:opacity-50"
                  >
                    <Shield className="h-3.5 w-3.5 text-[var(--mote-accent)]" />
                    <span>{t("rules.markAsManual")}</span>
                  </button>
                </div>

                <input
                  type="text"
                  value={descDraft}
                  onChange={(e) => {
                    descDirtyRef.current = true;
                    setDescDraft(e.target.value);
                  }}
                  onBlur={() =>
                    handleBlur("descDraft", () => void commitDesc())
                  }
                  placeholder={t("rules.streamDescPlaceholder")}
                  disabled={!selectedStream || savingRules}
                  onKeyDown={(e) => {
                    if (isImeComposing(e)) return;
                    if (e.key === "Enter") {
                      e.preventDefault();
                      e.currentTarget.blur();
                    } else if (e.key === "Escape") {
                      e.preventDefault();
                      cancelAndBlur("descDraft", e.currentTarget, () => {
                        descDirtyRef.current = false;
                        setDescDraft(
                          rules.stream_descriptions[selectedStream] ?? "",
                        );
                      });
                    }
                  }}
                  className="w-full rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] px-3 py-1.5 text-[12px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
                />

                {descEntries.length > 0 && (
                  <div className="space-y-1.5 pt-0.5">
                    {descEntries.map(([topic, desc]) => (
                      <div
                        key={topic}
                        className="flex items-start justify-between gap-2 rounded-lg border border-[var(--mote-border)] bg-[var(--mote-paper)] px-2.5 py-1.5 text-[11.5px]"
                      >
                        <div className="min-w-0">
                          <span className="font-medium text-[var(--mote-accent)]">
                            #{topic}
                          </span>
                          <span className="ml-2 text-[var(--mote-text-secondary)]">
                            {desc}
                          </span>
                        </div>
                        <button
                          type="button"
                          disabled={savingRules}
                          title={t("common.delete")}
                          aria-label={`${t("common.delete")} #${topic}`}
                          onClick={() => void handleRemoveDesc(topic)}
                          className="shrink-0 rounded p-0.5 text-[var(--mote-text-muted)] hover:bg-[var(--mote-hover)] hover:text-rose-500 disabled:opacity-45"
                        >
                          <Trash2 className="h-3 w-3" />
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* 确定性关键词规则 */}
              <div className="border-t border-[var(--mote-border)] pt-4">
              <div data-setting-id="rules.keywordRules" className="scroll-mt-16 space-y-2.5 rounded-lg">
                <div>
                  <div className="text-[12.5px] font-medium text-[var(--mote-text)]">
                    {t("rules.keywordRulesTitle")}
                  </div>
                  <p className="mt-0.5 text-[11.5px] leading-relaxed text-[var(--mote-text-muted)]">
                    {t("rules.keywordRulesHint")}
                  </p>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <input
                    type="text"
                    value={kwInput}
                    onChange={(e) => setKwInput(e.target.value)}
                    placeholder={t("rules.keywordPlaceholder")}
                    className="min-w-[130px] flex-1 rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] px-2.5 py-1.5 text-[12px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
                  />
                  <select
                    value={kwMode}
                    onChange={(e) =>
                      setKwMode(e.target.value as KeywordRuleMode)
                    }
                    className="rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] px-2 py-1.5 text-[12px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
                  >
                    <option value="include">{t("rules.modeInclude")}</option>
                    <option value="exclude">{t("rules.modeExclude")}</option>
                  </select>
                  <input
                    type="text"
                    list="mote-rule-stream-suggestions"
                    value={kwTopic}
                    onChange={(e) => setKwTopic(e.target.value)}
                    placeholder={t("rules.topicPlaceholder")}
                    onKeyDown={(e) => {
                      if (isImeComposing(e)) return;
                      if (e.key === "Enter") {
                        e.preventDefault();
                        void handleAddKeywordRule();
                      }
                    }}
                    className="min-w-[130px] flex-1 rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] px-2.5 py-1.5 text-[12px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
                  />
                  <datalist id="mote-rule-stream-suggestions">
                    {allStreamNames.map((n) => (
                      <option key={n} value={n} />
                    ))}
                  </datalist>
                  <button
                    type="button"
                    disabled={!kwInput.trim() || !kwTopic.trim() || savingRules}
                    onClick={() => void handleAddKeywordRule()}
                    title={t("rules.addRule")}
                    aria-label={t("rules.addRule")}
                    className="inline-flex h-[32px] w-[32px] shrink-0 items-center justify-center rounded-lg bg-[var(--mote-accent)] text-white transition-opacity hover:opacity-90 disabled:opacity-45"
                  >
                    <Plus className="h-3.5 w-3.5" />
                  </button>
                </div>

                {rules.keyword_rules.length > 0 && (
                  <div className="space-y-1.5 pt-0.5">
                    {rules.keyword_rules.map((r) => (
                      <div
                        key={r.id}
                        className="flex items-center justify-between gap-2 rounded-lg border border-[var(--mote-border)] bg-[var(--mote-paper)] px-2.5 py-1.5 text-[11.5px]"
                      >
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="rounded bg-[var(--mote-hover)] px-1.5 py-0.5 font-mono text-[11px] text-[var(--mote-text)]">
                            {r.keyword}
                          </span>
                          <span
                            className={`rounded px-1.5 py-0.5 text-[10.5px] font-medium ${
                              r.mode === "include"
                                ? "bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
                                : "bg-rose-500/10 text-rose-700 dark:text-rose-300"
                            }`}
                          >
                            {r.mode === "include"
                              ? t("rules.modeInclude")
                              : t("rules.modeExclude")}
                          </span>
                          <span className="font-medium text-[var(--mote-accent)]">
                            #{r.topic}
                          </span>
                        </div>
                        <button
                          type="button"
                          disabled={savingRules}
                          title={t("common.delete")}
                          aria-label={`${t("common.delete")} ${r.keyword}`}
                          onClick={() => void handleDeleteKeywordRule(r.id)}
                          className="shrink-0 rounded p-0.5 text-[var(--mote-text-muted)] hover:bg-[var(--mote-hover)] hover:text-rose-500 disabled:opacity-45"
                        >
                          <Trash2 className="h-3 w-3" />
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </div>
              </div>

              {/* 高级自定义偏好指令 */}
              <div className="border-t border-[var(--mote-border)] pt-4">
              <div data-setting-id="rules.advancedPrompt" className="scroll-mt-16 space-y-2 rounded-lg">
                <div className="text-[12.5px] font-medium text-[var(--mote-text)]">
                  {t("rules.advancedPromptTitle")}
                </div>
                <textarea
                  rows={3}
                  value={customPrompt}
                  onChange={(e) => setCustomPrompt(e.target.value)}
                  onBlur={() =>
                    handleBlur("customPrompt", () => void commitCustomPrompt())
                  }
                  onKeyDown={(e) => {
                    if (isImeComposing(e)) return;
                    if (e.key === "Escape") {
                      e.preventDefault();
                      cancelAndBlur("customPrompt", e.currentTarget, () =>
                        setCustomPrompt(
                          config.custom_classification_prompt ?? "",
                        ),
                      );
                    }
                  }}
                  placeholder={t("rules.advancedPromptPlaceholder")}
                  className="w-full rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] px-3 py-2 text-[12px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
                />
              </div>
              </div>
            </div>
          </DisclosureRow>
      </SettingListCard>
    </SettingsSection>
  );
}
