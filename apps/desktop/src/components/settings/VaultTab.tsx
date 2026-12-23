import { useEffect, useState } from "react";
import { ShieldCheck } from "lucide-react";
import { useMoteStore } from "@/store/useMoteStore";
import { useI18n } from "@/i18n";
import { isImeComposing } from "@/lib/ime";
import type { EcosystemStatus, GlobalConfig } from "@/types/mote";
import {
  SettingListCard,
  SettingRow,
  SettingsSection,
  ToggleSwitch,
  useFieldBlurCancel,
  type CommitConfigPatch,
} from "./SettingsShared";
import { ClassificationRulesSection } from "./ClassificationRulesSection";
import type { SettingsExpandGroup } from "./settingsSearchIndex";

interface VaultTabProps {
  config: GlobalConfig;
  eco: EcosystemStatus | null;
  commitPatch: CommitConfigPatch;
  expandRequest?: { expandGroup?: SettingsExpandGroup; token: number } | null;
}

export function VaultTab({
  config,
  eco,
  commitPatch,
  expandRequest,
}: VaultTabProps) {
  const { t } = useI18n();
  const { cancelAndBlur, handleBlur } = useFieldBlurCancel();
  const auditing = useMoteStore((s) => s.auditing);
  const startClassificationAudit = useMoteStore((s) => s.startClassificationAudit);

  const [vaultPath, setVaultPath] = useState(config.vault_path);
  const [trashDays, setTrashDays] = useState(String(config.trash_retention_days));
  const [activeDays, setActiveDays] = useState(String(config.active_topic_days));

  useEffect(() => {
    setVaultPath(config.vault_path);
  }, [config.vault_path]);

  useEffect(() => {
    setTrashDays(String(config.trash_retention_days));
  }, [config.trash_retention_days]);

  useEffect(() => {
    setActiveDays(String(config.active_topic_days));
  }, [config.active_topic_days]);

  const commitVaultPath = async () => {
    const next = vaultPath.trim();
    if (!next || next === config.vault_path) {
      setVaultPath(config.vault_path);
      return;
    }
    const ok = await commitPatch({ vault_path: next }, { refreshModels: true });
    if (!ok) {
      setVaultPath(config.vault_path);
    }
  };

  const commitTrashDays = async () => {
    const parsed = Math.min(365, Math.max(1, Math.round(Number(trashDays) || 30)));
    setTrashDays(String(parsed));
    if (parsed === config.trash_retention_days) return;
    const ok = await commitPatch({ trash_retention_days: parsed });
    if (!ok) {
      setTrashDays(String(config.trash_retention_days));
    }
  };

  const commitActiveDays = async () => {
    const parsed = Math.min(180, Math.max(7, Math.round(Number(activeDays) || 30)));
    setActiveDays(String(parsed));
    if (parsed === config.active_topic_days) return;
    const ok = await commitPatch({ active_topic_days: parsed });
    if (!ok) {
      setActiveDays(String(config.active_topic_days));
    }
  };

  const watcherActive = eco?.watcher_active !== false;

  return (
    <div className="space-y-6">
      <SettingsSection title={t("settings.vault.storageSection")}>
        <SettingListCard>
          <div data-setting-id="vault.path" className="scroll-mt-16 space-y-2 px-4 py-3.5">
            <div>
              <div className="text-[13px] font-medium text-[var(--mote-text)]">
                {t("settings.general.vaultLabel")}
              </div>
              <p className="mt-0.5 text-[11.5px] leading-relaxed text-[var(--mote-text-muted)]">
                {t("settings.general.vaultHint")}
              </p>
            </div>
            <input
              type="text"
              value={vaultPath}
              onChange={(e) => setVaultPath(e.target.value)}
              onBlur={() =>
                handleBlur("vaultPath", () => void commitVaultPath())
              }
              onKeyDown={(e) => {
                if (isImeComposing(e)) return;
                if (e.key === "Enter") {
                  e.currentTarget.blur();
                } else if (e.key === "Escape") {
                  e.preventDefault();
                  cancelAndBlur("vaultPath", e.currentTarget, () =>
                    setVaultPath(config.vault_path),
                  );
                }
              }}
              className="w-full rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] px-3 py-1.5 font-mono text-[12px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
            />
          </div>

          <SettingRow
            settingId="vault.watcher"
            label={t("settings.eco.watcherTitle")}
          >
            <div className="inline-flex items-center gap-2 text-[12px]">
              <span
                className={`h-2 w-2 shrink-0 rounded-full ${
                  watcherActive
                    ? "bg-emerald-500"
                    : "bg-[var(--mote-text-muted)]/60"
                }`}
              />
              <span className="font-medium text-[var(--mote-text)]">
                {watcherActive
                  ? t("settings.eco.watcherRunning")
                  : t("settings.eco.watcherIdle")}
              </span>
            </div>
          </SettingRow>
        </SettingListCard>
      </SettingsSection>

      <SettingsSection title={t("settings.vault.lifecycleSection")}>
        <SettingListCard>
          <SettingRow
            settingId="vault.trashDays"
            label={t("settings.general.trashDaysLabel")}
            hint={t("settings.general.trashDaysHint")}
          >
            <div className="relative w-[108px]">
              <input
                type="number"
                min={1}
                max={365}
                value={trashDays}
                onChange={(e) => setTrashDays(e.target.value)}
                onBlur={() =>
                  handleBlur("trashDays", () => void commitTrashDays())
                }
                onKeyDown={(e) => {
                  if (isImeComposing(e)) return;
                  if (e.key === "Enter") {
                    e.currentTarget.blur();
                  } else if (e.key === "Escape") {
                    e.preventDefault();
                    cancelAndBlur("trashDays", e.currentTarget, () =>
                      setTrashDays(String(config.trash_retention_days)),
                    );
                  }
                }}
                className="w-full rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] py-1.5 pl-3 pr-9 text-right text-[12.5px] tabular-nums text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
              />
              <span className="pointer-events-none absolute right-2.5 top-1/2 -translate-y-1/2 text-[11.5px] text-[var(--mote-text-muted)]">
                {t("settings.vault.daysUnit")}
              </span>
            </div>
          </SettingRow>

          <SettingRow
            settingId="vault.activeDays"
            label={t("settings.general.activeDaysLabel")}
            hint={t("settings.general.activeDaysHint")}
          >
            <div className="relative w-[108px]">
              <input
                type="number"
                min={7}
                max={180}
                value={activeDays}
                onChange={(e) => setActiveDays(e.target.value)}
                onBlur={() =>
                  handleBlur("activeDays", () => void commitActiveDays())
                }
                onKeyDown={(e) => {
                  if (isImeComposing(e)) return;
                  if (e.key === "Enter") {
                    e.currentTarget.blur();
                  } else if (e.key === "Escape") {
                    e.preventDefault();
                    cancelAndBlur("activeDays", e.currentTarget, () =>
                      setActiveDays(String(config.active_topic_days)),
                    );
                  }
                }}
                className="w-full rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] py-1.5 pl-3 pr-9 text-right text-[12.5px] tabular-nums text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
              />
              <span className="pointer-events-none absolute right-2.5 top-1/2 -translate-y-1/2 text-[11.5px] text-[var(--mote-text-muted)]">
                {t("settings.vault.daysUnit")}
              </span>
            </div>
          </SettingRow>
        </SettingListCard>
      </SettingsSection>

      <SettingsSection title={t("settings.vault.organizeSection")}>
        <SettingListCard>
          <SettingRow
            settingId="vault.autoOrganize"
            label={t("settings.ai.autoOrganizeTitle")}
            hint={t("settings.ai.autoOrganizeDesc")}
          >
            <ToggleSwitch
              checked={config.auto_organize_enabled ?? true}
              onChange={() =>
                void commitPatch({
                  auto_organize_enabled: !(config.auto_organize_enabled ?? true),
                })
              }
            />
          </SettingRow>

          <SettingRow
            settingId="vault.classificationAudit"
            label={t("audit.settingTitle")}
            hint={t("audit.settingDesc")}
            stackOnSmall
          >
            <button
              type="button"
              disabled={auditing}
              onClick={() => void startClassificationAudit()}
              className="flex shrink-0 items-center gap-1.5 rounded-lg bg-[var(--mote-accent)] px-3 py-1.5 text-[12px] font-medium text-white transition-opacity hover:opacity-90 disabled:opacity-60"
            >
              <ShieldCheck className="h-3.5 w-3.5" />
              <span>
                {auditing ? t("audit.auditingShort") : t("audit.startNow")}
              </span>
            </button>
          </SettingRow>
        </SettingListCard>
      </SettingsSection>

      <ClassificationRulesSection
        config={config}
        commitPatch={commitPatch}
        expandRequest={expandRequest}
      />
    </div>
  );
}
