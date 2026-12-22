import { useEffect, useRef, useState } from "react";
import {
  ChevronDown,
  Eye,
  EyeOff,
  PlugZap,
  RefreshCw,
  Trash2,
} from "lucide-react";
import { moteApi } from "@/lib/moteApi";
import { isImeComposing } from "@/lib/ime";
import {
  detectProviderIdForRole,
  getProviderPresetById,
  getProviderPresetsForRole,
  testApiProfileConnection,
} from "@/lib/modelProviders";
import { useI18n, type TranslationKey } from "@/i18n";
import type { ApiProfile, ApiProfileRole } from "@/types/mote";
import { SegmentedControl, SettingsModal } from "./SettingsShared";

export interface ApiProfileModalProps {
  open: boolean;
  editing: ApiProfile | null;
  defaultRole: ApiProfileRole;
  onClose: () => void;
  onSave: (
    profile: ApiProfile,
    opts: { isNew: boolean; latencyMs?: number | null },
  ) => Promise<boolean>;
  onDelete?: (id: string) => Promise<boolean>;
}

const ROLE_MODEL_LABEL_KEY: Record<ApiProfileRole, TranslationKey> = {
  llm: "settings.models.modelLlmLabel",
  embedding: "settings.models.modelEmbeddingLabel",
  rerank: "settings.models.modelRerankLabel",
  asr: "settings.models.modelAsrLabel",
};

export function ApiProfileModal({
  open,
  editing,
  defaultRole,
  onClose,
  onSave,
  onDelete,
}: ApiProfileModalProps) {
  const { t } = useI18n();

  const [role, setRole] = useState<ApiProfileRole>(defaultRole);
  const [providerId, setProviderId] = useState<string>("deepseek");
  const [name, setName] = useState("");
  const [baseUrl, setBaseUrl] = useState("");
  const [apiKey, setApiKey] = useState("");
  const [model, setModel] = useState("");
  const [customModelInput, setCustomModelInput] = useState(false);
  const [fetchedModels, setFetchedModels] = useState<string[]>([]);
  const [fetching, setFetching] = useState(false);
  const [testing, setTesting] = useState(false);
  const [saving, setSaving] = useState(false);
  const [showKey, setShowKey] = useState(false);
  const [feedback, setFeedback] = useState<{
    ok: boolean;
    text: string;
    latencyMs?: number | null;
  } | null>(null);

  const fetchSeqRef = useRef(0);
  const testSeqRef = useRef(0);

  const invalidatePendingRequests = () => {
    fetchSeqRef.current += 1;
    testSeqRef.current += 1;
    setFetching(false);
    setTesting(false);
  };

  // 打开/关闭或切换编辑对象时作废在途请求并初始化表单
  useEffect(() => {
    fetchSeqRef.current += 1;
    testSeqRef.current += 1;
    if (!open) {
      setFetching(false);
      setTesting(false);
      return;
    }
    setFetchedModels([]);
    setFetching(false);
    setTesting(false);
    setSaving(false);
    setShowKey(false);
    setFeedback(null);

    if (editing) {
      const nextRole = editing.role;
      const detectedProvider =
        editing.provider_id ||
        detectProviderIdForRole(nextRole, editing.base_url, editing.model);
      const preset = getProviderPresetById(nextRole, detectedProvider);
      const savedModel = editing.model.trim();
      setRole(nextRole);
      setProviderId(preset.id);
      setName(editing.name);
      setBaseUrl(editing.base_url);
      setApiKey(editing.api_key ?? "");
      setModel(savedModel);
      setCustomModelInput(
        preset.models.length === 0 ||
          (Boolean(savedModel) && !preset.models.includes(savedModel)),
      );
    } else {
      const presets = getProviderPresetsForRole(defaultRole);
      const first = presets[0];
      setRole(defaultRole);
      setProviderId(first.id);
      setName(first.id === "custom" ? "" : first.name);
      setBaseUrl(first.baseUrl);
      setApiKey("");
      setModel(first.defaultModel);
      setCustomModelInput(first.models.length === 0);
    }

    return () => {
      fetchSeqRef.current += 1;
      testSeqRef.current += 1;
    };
  }, [open, editing, defaultRole]);

  const presets = getProviderPresetsForRole(role);
  const activePreset = getProviderPresetById(role, providerId);
  const cloudPresets = presets.filter((p) => p.group === "cloud");
  const localPresets = presets.filter((p) => p.group === "local");
  const customPresets = presets.filter((p) => p.group === "custom");

  const mergedModels = Array.from(
    new Set([...activePreset.models, ...fetchedModels]),
  );
  const showDropdown = !customModelInput && mergedModels.length > 0;

  const handleChangeRole = (nextRole: ApiProfileRole) => {
    if (nextRole === role) return;
    invalidatePendingRequests();
    const first = getProviderPresetsForRole(nextRole)[0];
    setRole(nextRole);
    setProviderId(first.id);
    setName(first.id === "custom" ? "" : first.name);
    setBaseUrl(first.baseUrl);
    setModel(first.defaultModel);
    setCustomModelInput(first.models.length === 0);
    setFetchedModels([]);
    setFeedback(null);
    if (!first.requiresApiKey) setApiKey("");
  };

  const handleChangePreset = (nextProviderId: string) => {
    invalidatePendingRequests();
    const preset = getProviderPresetById(role, nextProviderId);
    setProviderId(preset.id);
    setName(preset.id === "custom" ? "" : preset.name);
    setBaseUrl(preset.baseUrl);
    setModel(preset.defaultModel);
    setCustomModelInput(preset.models.length === 0);
    setFetchedModels([]);
    setFeedback(null);
    if (!preset.requiresApiKey) setApiKey("");
  };

  const handleFetchModels = async () => {
    if (fetching) return;
    const url = baseUrl.trim();
    if (!url) {
      setFeedback({ ok: false, text: t("settings.ai.enterBaseUrl") });
      return;
    }
    const seq = ++fetchSeqRef.current;
    setFetching(true);
    setFeedback(null);
    try {
      const list = await moteApi.fetchLlmModels({
        baseUrl: url,
        apiKey: apiKey.trim() || null,
      });
      if (fetchSeqRef.current !== seq) return;
      if (list.length === 0) {
        setFeedback({ ok: false, text: t("settings.ai.noModelsFetched") });
      } else {
        setFetchedModels(list);
        setCustomModelInput(false);
        if (!model.trim() || !list.includes(model.trim())) {
          setModel(list[0]);
        }
        setFeedback({
          ok: true,
          text: t("settings.ai.syncedModels", { count: list.length }),
        });
      }
    } catch (err) {
      if (fetchSeqRef.current !== seq) return;
      setFeedback({
        ok: false,
        text: err instanceof Error ? err.message : String(err),
      });
    } finally {
      if (fetchSeqRef.current === seq) {
        setFetching(false);
      }
    }
  };

  const handleTest = async () => {
    if (testing) return;
    const url = baseUrl.trim();
    const mod = model.trim();
    const key = apiKey.trim() || null;
    if (!url || !mod) {
      setFeedback({
        ok: false,
        text: t("settings.models.saveProfileNeedUrlModel"),
      });
      return;
    }
    if (activePreset.requiresApiKey && !key) {
      setFeedback({ ok: false, text: t("settings.models.testNeedKey") });
      return;
    }
    const seq = ++testSeqRef.current;
    setTesting(true);
    setFeedback(null);
    try {
      const res = await testApiProfileConnection({
        role,
        base_url: url,
        api_key: key,
        model: mod,
      });
      if (testSeqRef.current !== seq) return;
      setFeedback({
        ok: res.ok,
        text: res.ok
          ? role === "asr"
            ? `${res.message || t("settings.ai.connSuccessShort")} · ${res.latency_ms}ms`
            : res.message || t("settings.ai.connSuccess", { ms: res.latency_ms })
          : res.message || t("settings.ai.connFailed"),
        latencyMs: res.latency_ms,
      });
    } catch (err) {
      if (testSeqRef.current !== seq) return;
      setFeedback({
        ok: false,
        text: err instanceof Error ? err.message : String(err),
      });
    } finally {
      if (testSeqRef.current === seq) {
        setTesting(false);
      }
    }
  };

  const handleSave = async () => {
    if (saving) return;
    const url = baseUrl.trim();
    const mod = model.trim();
    if (!url || !mod) {
      setFeedback({
        ok: false,
        text: t("settings.models.saveProfileNeedUrlModel"),
      });
      return;
    }
    const finalName =
      name.trim() ||
      (activePreset.id === "custom" ? mod : activePreset.name);
    const id =
      editing?.id ??
      `api-${role}-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;

    setSaving(true);
    try {
      const ok = await onSave(
        {
          id,
          role,
          name: finalName,
          provider_id: providerId,
          base_url: url,
          api_key: apiKey.trim() || null,
          model: mod,
        },
        {
          isNew: !editing,
          latencyMs: feedback?.ok ? (feedback.latencyMs ?? null) : null,
        },
      );
      if (ok) {
        onClose();
      } else {
        setFeedback({ ok: false, text: t("settings.saveFailed") });
      }
    } catch (err) {
      setFeedback({
        ok: false,
        text: err instanceof Error ? err.message : String(err),
      });
    } finally {
      setSaving(false);
    }
  };

  const handleDelete = async () => {
    if (!editing || !onDelete || saving) return;
    setSaving(true);
    setFeedback(null);
    try {
      const ok = await onDelete(editing.id);
      if (ok) {
        onClose();
      } else {
        setFeedback({ ok: false, text: t("settings.saveFailed") });
      }
    } catch (err) {
      setFeedback({
        ok: false,
        text: err instanceof Error ? err.message : String(err),
      });
    } finally {
      setSaving(false);
    }
  };

  const handleSafeClose = () => {
    if (saving) return;
    onClose();
  };

  return (
    <SettingsModal
      open={open}
      title={editing ? t("settings.models.editApi") : t("settings.models.addApi")}
      onClose={handleSafeClose}
      maxWidthClass="max-w-[450px]"
      footer={
        <>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={testing || saving}
              onClick={() => void handleTest()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] px-3 py-1.5 text-[12px] font-medium text-[var(--mote-text)] transition-colors hover:bg-[var(--mote-hover)] disabled:opacity-50"
            >
              <PlugZap
                className={`h-3.5 w-3.5 ${testing ? "animate-pulse text-[var(--mote-accent)]" : ""}`}
              />
              <span>
                {testing
                  ? t("settings.models.testingModel")
                  : t("settings.models.testModel")}
              </span>
            </button>
            {editing && onDelete && (
              <button
                type="button"
                disabled={saving}
                onClick={() => void handleDelete()}
                title={t("common.delete")}
                aria-label={t("common.delete")}
                className="flex h-8 w-8 items-center justify-center rounded-lg text-[var(--mote-text-muted)] transition-colors hover:bg-[var(--mote-danger-soft)] hover:text-[var(--mote-danger)] disabled:opacity-50"
              >
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            )}
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={saving}
              onClick={handleSafeClose}
              className="rounded-lg px-3 py-1.5 text-[12px] text-[var(--mote-text-secondary)] transition-colors hover:bg-[var(--mote-hover)] disabled:opacity-50"
            >
              {t("common.cancel")}
            </button>
            <button
              type="button"
              disabled={saving}
              onClick={() => void handleSave()}
              className="rounded-lg bg-[var(--mote-accent)] px-3.5 py-1.5 text-[12px] font-medium text-white transition-opacity hover:opacity-90 disabled:opacity-55"
            >
              {saving ? t("common.saving") : t("common.save")}
            </button>
          </div>
        </>
      }
    >
      <div className="space-y-3.5">
        {/* 第 1 步：用途四选一 */}
        <SegmentedControl<ApiProfileRole>
          value={role}
          onChange={handleChangeRole}
          fullWidth
          size="sm"
          options={[
            { id: "llm", label: t("settings.models.roleLlm") },
            { id: "embedding", label: t("settings.models.roleEmbedding") },
            { id: "rerank", label: t("settings.models.roleRerank") },
            { id: "asr", label: t("settings.models.roleAsr") },
          ]}
        />

        {/* 第 2 步：服务商预设下拉 */}
        <div className="space-y-1">
          <label className="text-[11.5px] text-[var(--mote-text-muted)]">
            {t("settings.models.providerPresetLabel")}
          </label>
          <div className="relative">
            <select
              aria-label={t("settings.models.providerPresetLabel")}
              value={providerId}
              onChange={(e) => handleChangePreset(e.target.value)}
              className="w-full appearance-none rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] py-1.5 pl-3 pr-8 text-[12px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
            >
              {cloudPresets.length > 0 && (
                <optgroup label={t("settings.models.cloudServiceGroup")}>
                  {cloudPresets.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name}
                    </option>
                  ))}
                </optgroup>
              )}
              {localPresets.length > 0 && (
                <optgroup label={t("settings.models.localServiceGroup")}>
                  {localPresets.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name}
                    </option>
                  ))}
                </optgroup>
              )}
              {customPresets.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </select>
            <ChevronDown className="pointer-events-none absolute right-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--mote-text-muted)]" />
          </div>
        </div>

        {/* 第 3 步：精简表单 */}
        <div className="space-y-2.5">
          <div className="space-y-1">
            <label className="text-[11.5px] text-[var(--mote-text-muted)]">
              {t("settings.models.profileNameLabel")}
            </label>
            <input
              type="text"
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder={t("settings.models.profileNamePlaceholder")}
              className="w-full rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] px-3 py-1.5 text-[12px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
            />
          </div>

          <div className="space-y-1">
            <label className="text-[11.5px] text-[var(--mote-text-muted)]">
              Base URL
            </label>
            <input
              type="text"
              value={baseUrl}
              onChange={(e) => {
                setFeedback(null);
                setBaseUrl(e.target.value);
              }}
              placeholder={
                activePreset.baseUrlPlaceholder ??
                t("settings.ai.baseUrlPlaceholder")
              }
              className="w-full rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] px-3 py-1.5 font-mono text-[12px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
            />
          </div>

          {(activePreset.requiresApiKey ||
            providerId === "custom" ||
            Boolean(apiKey)) && (
            <div className="space-y-1">
              <label className="text-[11.5px] text-[var(--mote-text-muted)]">
                API Key
              </label>
              <div className="relative">
                <input
                  type={showKey ? "text" : "password"}
                  value={apiKey}
                  onChange={(e) => {
                    setFeedback(null);
                    setApiKey(e.target.value);
                  }}
                  placeholder={activePreset.apiKeyPlaceholder ?? "API Key"}
                  className="w-full rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] py-1.5 pl-3 pr-9 font-mono text-[12px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
                />
                <button
                  type="button"
                  onClick={() => setShowKey((v) => !v)}
                  title={
                    showKey
                      ? t("settings.ai.hideApiKey")
                      : t("settings.ai.showApiKey")
                  }
                  className="absolute right-2 top-1/2 -translate-y-1/2 rounded p-1 text-[var(--mote-text-muted)] hover:text-[var(--mote-text)]"
                >
                  {showKey ? (
                    <EyeOff className="h-3.5 w-3.5" />
                  ) : (
                    <Eye className="h-3.5 w-3.5" />
                  )}
                </button>
              </div>
            </div>
          )}

          <div className="space-y-1">
            <div className="flex items-center justify-between">
              <label className="text-[11.5px] text-[var(--mote-text-muted)]">
                {t(ROLE_MODEL_LABEL_KEY[role])}
              </label>
              {mergedModels.length > 0 && (
                <button
                  type="button"
                  onClick={() => {
                    if (customModelInput) {
                      setCustomModelInput(false);
                      if (!mergedModels.includes(model)) {
                        setFeedback(null);
                        setModel(mergedModels[0] ?? "");
                      }
                    } else {
                      setCustomModelInput(true);
                    }
                  }}
                  className="text-[11px] text-[var(--mote-accent)] hover:underline"
                >
                  {customModelInput
                    ? t("settings.models.selectFromList")
                    : t("settings.models.manualModelInput")}
                </button>
              )}
            </div>

            <div className="flex items-center gap-1.5">
              {showDropdown ? (
                <div className="relative min-w-0 flex-1">
                  <select
                    aria-label={t(ROLE_MODEL_LABEL_KEY[role])}
                    value={mergedModels.includes(model) ? model : mergedModels[0]}
                    onChange={(e) => {
                      setFeedback(null);
                      setModel(e.target.value);
                    }}
                    className="w-full appearance-none rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] py-1.5 pl-3 pr-8 font-mono text-[12px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
                  >
                    {mergedModels.map((id) => (
                      <option key={id} value={id}>
                        {id}
                      </option>
                    ))}
                  </select>
                  <ChevronDown className="pointer-events-none absolute right-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--mote-text-muted)]" />
                </div>
              ) : (
                <input
                  type="text"
                  value={model}
                  onChange={(e) => {
                    setFeedback(null);
                    setModel(e.target.value);
                  }}
                  onKeyDown={(e) => {
                    if (isImeComposing(e)) return;
                    if (e.key === "Enter") {
                      e.preventDefault();
                      void handleSave();
                    }
                  }}
                  placeholder={
                    activePreset.modelPlaceholder ??
                    t("settings.ai.modelIdPlaceholder")
                  }
                  className="min-w-0 flex-1 rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] px-3 py-1.5 font-mono text-[12px] text-[var(--mote-text)] focus:border-[var(--mote-accent)] focus:outline-none"
                />
              )}

              <button
                type="button"
                disabled={fetching}
                onClick={() => void handleFetchModels()}
                title={t("settings.ai.fetchModelsTooltip")}
                className="inline-flex h-[32px] shrink-0 items-center gap-1 rounded-lg border border-[var(--mote-border-strong)] bg-[var(--mote-paper)] px-2.5 text-[11.5px] text-[var(--mote-text)] transition-colors hover:bg-[var(--mote-hover)] disabled:opacity-50"
              >
                <RefreshCw
                  className={`h-3.5 w-3.5 ${fetching ? "animate-spin text-[var(--mote-accent)]" : ""}`}
                />
                <span>
                  {fetching
                    ? t("settings.models.fetchingModels")
                    : t("settings.models.fetchModels")}
                </span>
              </button>
            </div>
          </div>
        </div>

        {feedback && (
          <div
            className={`rounded-lg border px-3 py-1.5 text-[11.5px] ${
              feedback.ok
                ? "border-emerald-500/30 bg-emerald-500/[0.08] text-emerald-700 dark:text-emerald-300"
                : "border-red-500/30 bg-red-500/[0.08] text-red-600 dark:text-red-400"
            }`}
          >
            {feedback.ok ? "✓ " : "✕ "}
            {feedback.text}
          </div>
        )}
      </div>
    </SettingsModal>
  );
}
