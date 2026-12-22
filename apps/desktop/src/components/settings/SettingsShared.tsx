import type { ReactNode } from "react";
import {
  FileText,
  FolderArchive,
  Info,
  Mic,
  SlidersHorizontal,
  Sparkles,
  Terminal,
} from "lucide-react";
import type { SettingsTabId } from "@/store/useMoteStore";
import { useI18n, type TranslationKey } from "@/i18n";
import type {
  GlobalConfig,
  ModelHardwareCheck,
  SystemHardwareSummary,
} from "@/types/mote";

export type CommitConfigPatch = (
  patch: Partial<GlobalConfig>,
  opts?: { refreshModels?: boolean },
) => Promise<boolean>;

export interface SettingsNavItem {
  id: SettingsTabId;
  labelKey: TranslationKey;
  icon: typeof SlidersHorizontal;
  group: "basics" | "intelligence" | "integration" | "about";
}

export const SETTINGS_NAV_ITEMS: SettingsNavItem[] = [
  {
    id: "general",
    labelKey: "settings.tab.general",
    icon: SlidersHorizontal,
    group: "basics",
  },
  {
    id: "vault",
    labelKey: "settings.tab.vault",
    icon: FolderArchive,
    group: "basics",
  },
  {
    id: "ai",
    labelKey: "settings.tab.ai",
    icon: Sparkles,
    group: "intelligence",
  },
  {
    id: "voice",
    labelKey: "settings.tab.voice",
    icon: Mic,
    group: "intelligence",
  },
  {
    id: "templates",
    labelKey: "settings.tab.templates",
    icon: FileText,
    group: "intelligence",
  },
  {
    id: "ecosystem",
    labelKey: "settings.tab.ecosystem",
    icon: Terminal,
    group: "integration",
  },
  {
    id: "about",
    labelKey: "settings.tab.about",
    icon: Info,
    group: "about",
  },
];

export function SettingsSection({
  title,
  description,
  action,
  children,
}: {
  title: string;
  description?: string;
  action?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section className="space-y-3">
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <h4 className="text-[13px] font-semibold text-[var(--mote-text)]">
            {title}
          </h4>
          {description && (
            <p className="mt-0.5 text-[11.5px] leading-relaxed text-[var(--mote-text-muted)]">
              {description}
            </p>
          )}
        </div>
        {action && <div className="shrink-0">{action}</div>}
      </div>
      <div className="space-y-3.5">{children}</div>
    </section>
  );
}

/** 参考 macOS / Magpie 风格的圆角列表卡片容器（行间 1px 细分隔线） */
export function SettingListCard({ children }: { children: ReactNode }) {
  return (
    <div className="divide-y divide-[var(--mote-border)] rounded-xl border border-[var(--mote-border)] bg-[var(--mote-surface)]">
      {children}
    </div>
  );
}

/** 左标题与说明 + 右控件的舒展设置行 */
export function SettingRow({
  label,
  hint,
  children,
  stackOnSmall = false,
}: {
  label: string;
  hint?: string;
  children: ReactNode;
  stackOnSmall?: boolean;
}) {
  return (
    <div
      className={`flex gap-3 px-4 py-3 ${
        stackOnSmall
          ? "flex-col sm:flex-row sm:items-center sm:justify-between"
          : "items-center justify-between"
      }`}
    >
      <div className="min-w-0 flex-1 pr-2">
        <div className="text-[13px] font-medium text-[var(--mote-text)]">
          {label}
        </div>
        {hint && (
          <p className="mt-0.5 text-[11.5px] leading-relaxed text-[var(--mote-text-muted)]">
            {hint}
          </p>
        )}
      </div>
      <div className="shrink-0">{children}</div>
    </div>
  );
}

export function FieldGroup({
  label,
  hint,
  children,
}: {
  label: string;
  hint?: string;
  children: ReactNode;
}) {
  return (
    <div className="space-y-1.5">
      <div className="text-[12.5px] font-medium text-[var(--mote-text)]">
        {label}
      </div>
      {children}
      {hint && (
        <p className="text-[11.5px] leading-relaxed text-[var(--mote-text-muted)]">
          {hint}
        </p>
      )}
    </div>
  );
}

export function formatBytesMb(bytes?: number | null): string {
  if (!bytes || bytes <= 0) return "0 MB";
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

/** 仅当因内存不足被阻止、且未下载且未激活时直接隐藏卡片（保留磁盘不足与历史已用兜底） */
export function shouldHideModelByHardware(
  check: ModelHardwareCheck | undefined,
  downloaded: boolean,
  active: boolean,
): boolean {
  return (
    check?.level === "blocked" &&
    check.block_reason === "memory" &&
    !downloaded &&
    !active
  );
}

export function formatPeakMemoryShort(peakMb: number): string {
  if (peakMb >= 1000) {
    return `${(peakMb / 1000).toFixed(1)} GB`;
  }
  return `${peakMb} MB`;
}

export function formatHardwareCheckTooltip(
  check: ModelHardwareCheck,
  hardware: SystemHardwareSummary | null | undefined,
  t: (key: TranslationKey, params?: Record<string, string | number>) => string,
): string {
  const lines: string[] = [];
  const metaParts: string[] = [];
  if (hardware && hardware.total_memory_gb > 0) {
    const gb =
      hardware.total_memory_gb % 1 === 0
        ? hardware.total_memory_gb.toFixed(0)
        : hardware.total_memory_gb.toFixed(1);
    metaParts.push(t("settings.model.tooltipDeviceMem", { gb }));
  }
  if (check.estimated_peak_mb > 0) {
    metaParts.push(
      check.estimated_peak_mb >= 1000
        ? t("settings.model.tooltipPeakGb", {
            gb: (check.estimated_peak_mb / 1000).toFixed(1),
          })
        : t("settings.model.tooltipPeakMb", { mb: check.estimated_peak_mb }),
    );
  }
  if (metaParts.length > 0) {
    lines.push(metaParts.join(" · "));
  }
  if (check.headline) {
    lines.push(check.headline);
  }
  for (const reason of check.reasons) {
    if (reason) lines.push(`· ${reason}`);
  }
  return lines.join("\n");
}

export function getBlockedActionLabel(
  check: ModelHardwareCheck | undefined,
  t: (key: TranslationKey, params?: Record<string, string | number>) => string,
): string {
  if (check?.block_reason === "disk") return t("settings.model.hwLowDisk");
  if (check?.block_reason === "memory") return t("settings.model.hwLowMemory");
  return t("settings.model.hwUnsupported");
}

export function ModelHardwareBadges({
  check,
  hardware,
  showTier = true,
  forceDefaultPick = false,
}: {
  check?: ModelHardwareCheck;
  hardware?: SystemHardwareSummary | null;
  showTier?: boolean;
  forceDefaultPick?: boolean;
}) {
  const { t } = useI18n();
  const isDefaultPick = Boolean(check?.is_default_pick || forceDefaultPick);
  const tooltip = check ? formatHardwareCheckTooltip(check, hardware, t) : undefined;

  const renderTier = () => {
    if (!check || (!showTier && check.level === "recommended")) return null;
    if (check.level === "recommended") {
      return (
        <span
          title={tooltip}
          className="inline-flex items-center gap-1 rounded-full bg-emerald-500/12 px-2 py-0.5 text-[10.5px] font-medium text-emerald-700 dark:text-emerald-300"
        >
          <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
          <span>{t("settings.model.hwRecommended")}</span>
        </span>
      );
    }
    if (check.level === "caution") {
      return (
        <span
          title={tooltip}
          className="inline-flex items-center gap-1 rounded-full bg-amber-500/15 px-2 py-0.5 text-[10.5px] font-medium text-amber-700 dark:text-amber-300"
        >
          <span className="h-1.5 w-1.5 rounded-full bg-amber-500" />
          <span>{t("settings.model.hwCaution")}</span>
        </span>
      );
    }
    return (
      <span
        title={tooltip}
        className="inline-flex items-center gap-1 rounded-full bg-red-500/12 px-2 py-0.5 text-[10.5px] font-medium text-red-600 dark:text-red-400"
      >
        <span className="h-1.5 w-1.5 rounded-full bg-red-500" />
        <span>{getBlockedActionLabel(check, t)}</span>
      </span>
    );
  };

  return (
    <>
      {isDefaultPick && (
        <span
          title={tooltip}
          className="inline-flex items-center rounded-full bg-[var(--mote-accent-soft)] px-2 py-0.5 text-[10.5px] font-medium text-[var(--mote-accent)]"
        >
          {t("settings.model.defaultPick")}
        </span>
      )}
      {renderTier()}
    </>
  );
}
