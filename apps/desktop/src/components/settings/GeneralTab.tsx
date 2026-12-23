import { useEffect, useState } from "react";
import { ChevronDown } from "lucide-react";
import { useI18n, type LanguagePreference } from "@/i18n";
import { isImeComposing } from "@/lib/ime";
import type { GlobalConfig, ThemePreference } from "@/types/mote";
import {
  SegmentedControl,
  SettingListCard,
  SettingRow,
  SettingsSection,
  useFieldBlurCancel,
  type CommitConfigPatch,
} from "./SettingsShared";

import type { SettingsExpandGroup } from "./settingsSearchIndex";

interface GeneralTabProps {
  config: GlobalConfig;
  commitPatch: CommitConfigPatch;
  expandRequest?: { expandGroup?: SettingsExpandGroup; token: number } | null;
}

export function GeneralTab({
  config,
  commitPatch,
  expandRequest,
}: GeneralTabProps) {
  const { t, language, setLanguage } = useI18n();
  const { cancelAndBlur, handleBlur } = useFieldBlurCancel();

  const [quickCapture, setQuickCapture] = useState(
    config.quick_capture_shortcut ?? "Alt+Space",
  );
  const [quickSearch, setQuickSearch] = useState(
    config.quick_search_shortcut ?? "",
  );
  const effectiveStreamLimit = Math.min(20, Math.max(1, config.sidebar_stream_limit ?? 8));
  const [streamLimitDraft, setStreamLimitDraft] = useState(String(effectiveStreamLimit));
  const [shortcutsExpanded, setShortcutsExpanded] = useState(false);

  useEffect(() => {
    setQuickCapture(config.quick_capture_shortcut ?? "Alt+Space");
  }, [config.quick_capture_shortcut]);

  useEffect(() => {
    setQuickSearch(config.quick_search_shortcut ?? "");
  }, [config.quick_search_shortcut]);

  useEffect(() => {
    setStreamLimitDraft(String(effectiveStreamLimit));
  }, [effectiveStreamLimit]);

  useEffect(() => {
    if (expandRequest?.expandGroup === "shortcuts") {
      setShortcutsExpanded(true);
    }
  }, [expandRequest]);

  const commitStreamLimit = async (rawValue: number | string) => {
    const num = typeof rawValue === "number" ? rawValue : Number(rawValue);
    const parsed = Math.min(20, Math.max(1, Math.round(Number.isFinite(num) && num > 0 ? num : 8)));
    setStreamLimitDraft(String(parsed));
    if (parsed === effectiveStreamLimit) return;
    const ok = await commitPatch({ sidebar_stream_limit: parsed });
    if (!ok) {
      setStreamLimitDraft(String(effectiveStreamLimit));
    }
  };

  const commitQuickCapture = async () => {
    const next = quickCapture.trim() || "Alt+Space";
    if (next === (config.quick_capture_shortcut ?? "Alt+Space")) {
      setQuickCapture(next);
      return;
    }
    const ok = await commitPatch({ quick_capture_shortcut: next });
    if (!ok) {
      setQuickCapture(config.quick_capture_shortcut ?? "Alt+Space");
    }
  };

  const commitQuickSearch = async () => {
    const next = quickSearch.trim() ? quickSearch.trim() : null;
    if (next === (config.quick_search_shortcut ?? null)) {
      setQuickSearch(next ?? "");
      return;
    }
    const ok = await commitPatch({ quick_search_shortcut: next });
    if (!ok) {
      setQuickSearch(config.quick_search_shortcut ?? "");
    }
  };

  return (
    <div className="space-y-6">
      <SettingsSection title={t("settings.general.appearanceSection")}>
        <SettingListCard>
          <SettingRow
            settingId="general.theme"
            label={t("settings.general.themeLabel")}
            hint={t("settings.general.themeHint")}
            stackOnSmall
          >
            <SegmentedControl<ThemePreference>
              value={config.theme ?? "system"}
              onChange={(val) => void commitPatch({ theme: val })}
              options={[
                { id: "system", label: t("theme.followSystem") },
                { id: "light", label: t("theme.light") },
                { id: "dark", label: t("theme.dark") },
              ]}
            />
          </SettingRow>

          <SettingRow
            settingId="general.language"
            label={t("settings.general.languageLabel")}
            hint={t("settings.general.languageHint")}
            stackOnSmall
          >
            <SegmentedControl<LanguagePreference>
              value={language}
              onChange={setLanguage}
              options={[
                { id: "system", label: t("lang.system") },
                { id: "zh", label: t("lang.zh") },
                { id: "en", label: t("lang.en") },
              ]}
            />
          </SettingRow>

          <SettingRow
            settingId="general.sidebarStreams"
            label={t("settings.general.sidebarStreamsLabel")}
            hint={t("settings.general.sidebarStreamsHint")}
            stackOnSmall
          >
            <div className="flex flex-wrap items-center gap-2">
              <SegmentedControl<number>
                value={effectiveStreamLimit}
                onChange={(preset) => void commitStreamLimit(preset)}
                options={[
                  { id: 5, label: "5" },
                  { id: 8, label: "8" },
                  { id: 12, label: "12" },
                ]}
              />
              <div className="relative w-[88px]">
                <input
                  type="number"
                  min={1}
                  max={20}
                  aria-label={t("settings.general.sidebarStreamsCustom")}
                  placeholder={t("settings.general.sidebarStreamsCustom")}
                  value={streamLimitDraft}
                  onChange={(e) => setStreamLimitDraft(e.target.value)}
                  onBlur={() =>
                    handleBlur("streamLimit", () =>
                      void commitStreamLimit(streamLimitDraft),
                    )
                  }
                  onKeyDown={(e) => {
                    if (isImeComposing(e)) return;
                    if (e.key === "Enter") {
                      e.currentTarget.blur();
                    } else if (e.key === "Escape") {
                      e.preventDefault();
                      cancelAndBlur("streamLimit", e.currentTarget, () =>
                        setStreamLimitDraft(String(effectiveStreamLimit)),
                      );
                    }
                  }}
                  className="w-full rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] py-1 pl-2.5 pr-7 text-right text-[12px] tabular-nums text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
                />
                <span className="pointer-events-none absolute right-2 top-1/2 -translate-y-1/2 text-[11px] text-[var(--mote-text-muted)]">
                  {t("settings.general.sidebarStreamsUnit")}
                </span>
              </div>
            </div>
          </SettingRow>
        </SettingListCard>
      </SettingsSection>

      <SettingsSection title={t("settings.general.shortcutsSection")}>
        <SettingListCard>
          <SettingRow
            settingId="general.quickCapture"
            label={t("settings.shortcuts.quickCaptureLabel")}
            hint={t("settings.shortcuts.quickCaptureHint")}
            stackOnSmall
          >
            <input
              type="text"
              value={quickCapture}
              onChange={(e) => setQuickCapture(e.target.value)}
              onBlur={() =>
                handleBlur("quickCapture", () => void commitQuickCapture())
              }
              onKeyDown={(e) => {
                if (isImeComposing(e)) return;
                if (e.key === "Enter") {
                  e.currentTarget.blur();
                } else if (e.key === "Escape") {
                  e.preventDefault();
                  cancelAndBlur("quickCapture", e.currentTarget, () =>
                    setQuickCapture(config.quick_capture_shortcut ?? "Alt+Space"),
                  );
                }
              }}
              placeholder="Alt+Space"
              className="w-full rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] px-3 py-1.5 font-mono text-[12px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none sm:w-[190px]"
            />
          </SettingRow>

          <SettingRow
            settingId="general.quickSearch"
            label={t("settings.shortcuts.quickSearchLabel")}
            hint={t("settings.shortcuts.quickSearchHint")}
            stackOnSmall
          >
            <input
              type="text"
              value={quickSearch}
              onChange={(e) => setQuickSearch(e.target.value)}
              onBlur={() =>
                handleBlur("quickSearch", () => void commitQuickSearch())
              }
              onKeyDown={(e) => {
                if (isImeComposing(e)) return;
                if (e.key === "Enter") {
                  e.currentTarget.blur();
                } else if (e.key === "Escape") {
                  e.preventDefault();
                  cancelAndBlur("quickSearch", e.currentTarget, () =>
                    setQuickSearch(config.quick_search_shortcut ?? ""),
                  );
                }
              }}
              placeholder={t("settings.shortcuts.quickSearchPlaceholder")}
              className="w-full rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] px-3 py-1.5 font-mono text-[12px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none sm:w-[190px]"
            />
          </SettingRow>

          {/* 窗口内快捷键速查（默认折叠） */}
          <div data-setting-id="general.inWindowShortcuts" className="scroll-mt-16">
            <button
              type="button"
              onClick={() => setShortcutsExpanded((v) => !v)}
              className="flex w-full items-center justify-between px-4 py-2.5 text-left text-[12.5px] font-medium text-[var(--mote-text-secondary)] transition-colors hover:bg-[var(--mote-hover)]/45 hover:text-[var(--mote-text)]"
            >
              <span>{t("settings.shortcuts.inWindowTitle")}</span>
              <ChevronDown
                className={`h-3.5 w-3.5 text-[var(--mote-text-muted)] transition-transform duration-150 ${
                  shortcutsExpanded ? "rotate-180" : ""
                }`}
              />
            </button>

            {shortcutsExpanded && (
              <div className="grid grid-cols-1 gap-x-6 gap-y-2 border-t border-[var(--mote-border)] bg-[var(--mote-list)]/40 px-4 py-3 text-[12px] sm:grid-cols-2">
                {[
                  [t("settings.shortcuts.newNote"), "⌘N"],
                  [t("settings.shortcuts.quickSearch"), "⌘K"],
                  [t("settings.shortcuts.toggleSidebar"), "⌘\\"],
                  [t("settings.shortcuts.backToAll"), "⌘0"],
                  [t("settings.shortcuts.openLens"), "/"],
                  [t("settings.shortcuts.moveToTrash"), "⌘⇧⌫"],
                  [t("settings.shortcuts.openSettings"), "⌘,"],
                ].map(([name, key]) => (
                  <div key={name} className="flex items-center justify-between">
                    <span className="text-[var(--mote-text-secondary)]">
                      {name}
                    </span>
                    <kbd className="rounded border border-[var(--mote-border)] bg-[var(--mote-paper)] px-1.5 py-0.5 font-mono text-[11px] text-[var(--mote-text-muted)]">
                      {key}
                    </kbd>
                  </div>
                ))}
              </div>
            )}
          </div>
        </SettingListCard>
      </SettingsSection>
    </div>
  );
}
