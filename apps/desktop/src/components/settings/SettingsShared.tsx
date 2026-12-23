import { useEffect, useRef, type ReactNode } from "react";
import {
  ChevronDown,
  ChevronRight,
  FileText,
  FolderArchive,
  Info,
  SlidersHorizontal,
  Sparkles,
  Terminal,
  X,
} from "lucide-react";
import type { SettingsTabId } from "@/store/useMoteStore";
import { isImeComposing } from "@/lib/ime";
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

/**
 * 防止输入框按 Esc 撤销草稿后同步 blur() 触发 onBlur 反向保存脏值。
 * 在组件内调用一次即可按 fieldId 为多个输入框复用。
 */
export function useFieldBlurCancel() {
  const skipBlurRef = useRef<Record<string, boolean>>({});

  const cancelAndBlur = (
    fieldId: string,
    target: HTMLElement,
    reset: () => void,
  ) => {
    skipBlurRef.current[fieldId] = true;
    reset();
    target.blur();
    queueMicrotask(() => {
      skipBlurRef.current[fieldId] = false;
    });
  };

  const handleBlur = (fieldId: string, commit: () => void) => {
    if (skipBlurRef.current[fieldId]) {
      skipBlurRef.current[fieldId] = false;
      return;
    }
    commit();
  };

  return { cancelAndBlur, handleBlur };
}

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
  settingId,
  children,
}: {
  title: string;
  description?: string;
  action?: ReactNode;
  settingId?: string;
  children: ReactNode;
}) {
  return (
    <section
      data-setting-id={settingId}
      className="scroll-mt-16 space-y-2.5 rounded-xl"
    >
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
      <div className="space-y-3">{children}</div>
    </section>
  );
}

/** macOS 风格圆角分组列表卡片（行间 1px 细分隔线） */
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
  settingId,
  children,
  stackOnSmall = false,
}: {
  label: string;
  hint?: string;
  settingId?: string;
  children: ReactNode;
  stackOnSmall?: boolean;
}) {
  return (
    <div
      data-setting-id={settingId}
      className={`scroll-mt-16 flex gap-3 px-4 py-3 ${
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

/** 统一开关控件 */
export function ToggleSwitch({
  checked,
  onChange,
  disabled = false,
  ariaLabel,
}: {
  checked: boolean;
  onChange: () => void;
  disabled?: boolean;
  ariaLabel?: string;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={ariaLabel}
      disabled={disabled}
      onClick={onChange}
      className={`relative h-5 w-9 shrink-0 rounded-full transition-colors disabled:opacity-50 ${
        checked ? "bg-[var(--mote-accent)]" : "bg-[var(--mote-border-strong)]"
      }`}
    >
      <span
        className={`block h-4 w-4 rounded-full bg-white shadow-xs transition-transform duration-150 ${
          checked ? "translate-x-[18px]" : "translate-x-[2px]"
        }`}
      />
    </button>
  );
}

/** 统一分段切换控件 */
export function SegmentedControl<T extends string | number>({
  value,
  options,
  onChange,
  size = "md",
  fullWidth = false,
}: {
  value: T;
  options: Array<{ id: T; label: string }>;
  onChange: (next: T) => void;
  size?: "sm" | "md";
  fullWidth?: boolean;
}) {
  return (
    <div
      className={`${
        fullWidth ? "grid w-full" : "inline-flex shrink-0"
      } rounded-lg bg-[var(--mote-hover)]/80 p-0.5`}
      style={
        fullWidth
          ? { gridTemplateColumns: `repeat(${options.length}, minmax(0, 1fr))` }
          : undefined
      }
    >
      {options.map((opt) => {
        const active = value === opt.id;
        return (
          <button
            key={String(opt.id)}
            type="button"
            onClick={() => onChange(opt.id)}
            className={`whitespace-nowrap rounded-md transition-colors ${
              size === "sm"
                ? "px-2.5 py-1 text-[11.5px]"
                : "px-3 py-1 text-[12px]"
            } ${
              active
                ? "bg-[var(--mote-surface-elevated)] font-medium text-[var(--mote-text)] shadow-xs"
                : "text-[var(--mote-text-secondary)] hover:text-[var(--mote-text)]"
            }`}
          >
            {opt.label}
          </button>
        );
      })}
    </div>
  );
}

/** 列表卡片内折叠展开行 */
export function DisclosureRow({
  title,
  summary,
  open,
  onToggle,
  settingId,
  children,
}: {
  title: string;
  summary?: string;
  open: boolean;
  onToggle: () => void;
  settingId?: string;
  children: ReactNode;
}) {
  return (
    <div data-setting-id={settingId} className="scroll-mt-16">
      <button
        type="button"
        onClick={onToggle}
        aria-expanded={open}
        className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left transition-colors hover:bg-[var(--mote-hover)]/45"
      >
        <div className="flex min-w-0 items-center gap-2">
          {open ? (
            <ChevronDown className="h-3.5 w-3.5 shrink-0 text-[var(--mote-text-muted)]" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5 shrink-0 text-[var(--mote-text-muted)]" />
          )}
          <span className="truncate text-[13px] font-medium text-[var(--mote-text)]">
            {title}
          </span>
        </div>
        {summary && !open && (
          <span className="truncate text-[11.5px] text-[var(--mote-text-muted)]">
            {summary}
          </span>
        )}
      </button>
      {open && (
        <div className="border-t border-[var(--mote-border)] bg-[var(--mote-list)]/35 px-4 py-3.5">
          {children}
        </div>
      )}
    </div>
  );
}

/** 设置页统一居中弹层（支持 Esc 关闭与遮罩点击关闭） */
export function SettingsModal({
  open,
  title,
  onClose,
  maxWidthClass = "max-w-[460px]",
  footer,
  children,
}: {
  open: boolean;
  title: string;
  onClose: () => void;
  maxWidthClass?: string;
  footer?: ReactNode;
  children: ReactNode;
}) {
  const { t } = useI18n();

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (isImeComposing(e)) return;
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={title}
      onClick={onClose}
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4 backdrop-blur-[1px]"
    >
      <div
        onClick={(e) => e.stopPropagation()}
        className={`flex max-h-[86vh] w-full ${maxWidthClass} flex-col overflow-hidden rounded-2xl border border-[var(--mote-border-strong)] bg-[var(--mote-surface-elevated)] shadow-[var(--mote-shadow-float)]`}
      >
        <div className="flex shrink-0 items-center justify-between border-b border-[var(--mote-border)] px-5 py-3.5">
          <h3 className="truncate text-[14px] font-semibold text-[var(--mote-text)]">
            {title}
          </h3>
          <button
            type="button"
            onClick={onClose}
            aria-label={t("common.close")}
            className="flex h-7 w-7 items-center justify-center rounded-lg text-[var(--mote-text-muted)] transition-colors hover:bg-[var(--mote-hover)] hover:text-[var(--mote-text)]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="mote-scroll min-h-0 flex-1 overflow-y-auto px-5 py-4">
          {children}
        </div>

        {footer && (
          <div className="flex shrink-0 items-center justify-between gap-2 border-t border-[var(--mote-border)] px-5 py-3">
            {footer}
          </div>
        )}
      </div>
    </div>
  );
}

export function formatBytesMb(bytes?: number | null): string {
  if (!bytes || bytes <= 0) return "0 MB";
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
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

/** 硬件适配三态标签（可流畅运行 / 可以运行 / 不可运行） */
export function getHardwareTierDisplay(
  check: ModelHardwareCheck | undefined,
  t: (key: TranslationKey, params?: Record<string, string | number>) => string,
): {
  level: "recommended" | "caution" | "blocked";
  label: string;
  dotClass: string;
  textClass: string;
} {
  if (check?.level === "blocked" || check?.can_download === false) {
    return {
      level: "blocked",
      label: t("settings.models.hwBlocked"),
      dotClass: "bg-red-500",
      textClass: "text-red-600 dark:text-red-400",
    };
  }
  if (check?.level === "caution") {
    return {
      level: "caution",
      label: t("settings.models.hwRunnable"),
      dotClass: "bg-amber-500",
      textClass: "text-amber-700 dark:text-amber-300",
    };
  }
  return {
    level: "recommended",
    label: t("settings.models.hwSmooth"),
    dotClass: "bg-emerald-500",
    textClass: "text-emerald-700 dark:text-emerald-300",
  };
}
