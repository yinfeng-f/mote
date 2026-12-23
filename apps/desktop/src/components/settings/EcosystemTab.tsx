import { useEffect, useRef, useState } from "react";
import { AlertCircle, Check, CheckCircle2, Copy, Download } from "lucide-react";
import { moteApi } from "@/lib/moteApi";
import { useMoteStore } from "@/store/useMoteStore";
import { useI18n } from "@/i18n";
import type { EcosystemStatus } from "@/types/mote";
import { SettingListCard, SettingRow, SettingsSection } from "./SettingsShared";

interface EcosystemTabProps {
  eco: EcosystemStatus | null;
  onEcoChange: (next: EcosystemStatus | null) => void;
}

export function EcosystemTab({ eco, onEcoChange }: EcosystemTabProps) {
  const { t } = useI18n();
  const showNotice = useMoteStore((s) => s.showNotice);

  const [copiedMcp, setCopiedMcp] = useState(false);
  const [installingSkill, setInstallingSkill] = useState(false);
  const copiedTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    return () => {
      if (copiedTimerRef.current) clearTimeout(copiedTimerRef.current);
    };
  }, []);

  const mcpText =
    eco?.mcp_json ??
    eco?.mcp_config_json ??
    '{\n  "mcpServers": {\n    "mote": {\n      "command": "mote",\n      "args": ["mcp", "serve"]\n    }\n  }\n}';

  const handleCopyMcp = async () => {
    if (!mcpText) return;
    try {
      await navigator.clipboard.writeText(mcpText);
      setCopiedMcp(true);
      showNotice(t("settings.eco.copiedMcpNotice"));
      if (copiedTimerRef.current) clearTimeout(copiedTimerRef.current);
      copiedTimerRef.current = setTimeout(() => {
        copiedTimerRef.current = null;
        setCopiedMcp(false);
      }, 1600);
    } catch {
      showNotice(t("ctx.copyFailed"));
    }
  };

  const handleInstallSkill = async () => {
    setInstallingSkill(true);
    try {
      const res = await moteApi.installSkill();
      const updated = await moteApi.getEcosystemStatus();
      onEcoChange(updated);
      showNotice(res.message ?? t("settings.eco.skillInstalledNotice"));
    } catch (err) {
      showNotice(err instanceof Error ? err.message : String(err));
    } finally {
      setInstallingSkill(false);
    }
  };

  return (
    <div className="space-y-6">
      <SettingsSection
        settingId="eco.cli"
        title={t("settings.eco.sectionCli")}
      >
        <SettingListCard>
          <SettingRow
            label={t("settings.eco.cliTitle")}
            hint={eco?.cli_path || t("settings.eco.cliInstallHint")}
          >
            <span className="inline-flex items-center gap-1.5 rounded-full border border-[var(--mote-border)] bg-[var(--mote-paper)] px-2.5 py-0.5 text-[11px] font-medium text-[var(--mote-text-secondary)]">
              {eco?.cli_installed ? (
                <CheckCircle2 className="h-3.5 w-3.5 text-emerald-500" />
              ) : (
                <AlertCircle className="h-3.5 w-3.5 text-[var(--mote-text-muted)]" />
              )}
              <span>
                {eco?.cli_installed
                  ? t("settings.eco.cliReady")
                  : t("settings.eco.cliMissing")}
              </span>
            </span>
          </SettingRow>
        </SettingListCard>
      </SettingsSection>

      <SettingsSection
        settingId="eco.mcp"
        title={t("settings.eco.sectionMcp")}
        description={t("settings.eco.mcpHint")}
      >
        <SettingListCard>
          <div className="relative p-3.5">
            <pre className="mote-scroll overflow-x-auto rounded-lg bg-[var(--mote-code-bg)] p-3 font-mono text-[11.5px] leading-relaxed text-[var(--mote-text)]">
              {mcpText}
            </pre>
            <button
              type="button"
              onClick={() => void handleCopyMcp()}
              title={
                copiedMcp ? t("common.copied") : t("settings.eco.copyOneClick")
              }
              aria-label={t("settings.eco.copyOneClick")}
              className="absolute right-5 top-5 flex h-7 w-7 items-center justify-center rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-surface-elevated)] text-[var(--mote-text)] shadow-xs transition-colors hover:bg-[var(--mote-hover)]"
            >
              {copiedMcp ? (
                <Check className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" />
              ) : (
                <Copy className="h-3.5 w-3.5" />
              )}
            </button>
          </div>
        </SettingListCard>
      </SettingsSection>

      <SettingsSection
        settingId="eco.skill"
        title={t("settings.eco.sectionSkill")}
      >
        <SettingListCard>
          <SettingRow
            label={t("settings.eco.skillTitle")}
            hint={
              eco?.skill_paths?.[0] ||
              eco?.skill_path ||
              t("settings.eco.skillDesc")
            }
            stackOnSmall
          >
            <div className="flex items-center gap-2">
              {eco?.skill_installed && (
                <span className="rounded bg-[var(--mote-accent-soft)] px-1.5 py-0.5 text-[10.5px] font-medium text-[var(--mote-accent)]">
                  {t("settings.eco.skillInstalled")}
                </span>
              )}
              <button
                type="button"
                disabled={installingSkill}
                onClick={() => void handleInstallSkill()}
                className="inline-flex shrink-0 items-center gap-1.5 rounded-lg bg-[var(--mote-accent)] px-3 py-1.5 text-[12px] font-medium text-white transition-opacity hover:opacity-90 disabled:opacity-60"
              >
                <Download className="h-3.5 w-3.5" />
                <span>
                  {installingSkill
                    ? t("settings.eco.installing")
                    : t("settings.eco.installOneClick")}
                </span>
              </button>
            </div>
          </SettingRow>
        </SettingListCard>
      </SettingsSection>
    </div>
  );
}
