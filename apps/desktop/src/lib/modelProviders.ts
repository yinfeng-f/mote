import { ASR_PROVIDER_PRESETS, detectAsrProviderId } from "@/lib/asrProviders";
import { LLM_PROVIDER_PRESETS, detectLlmProviderId } from "@/lib/llmProviders";
import { moteApi } from "@/lib/moteApi";
import type { ApiProfile, ApiProfileRole, GlobalConfig } from "@/types/mote";

export type ProviderPresetGroup = "cloud" | "local" | "custom";

export interface UnifiedProviderPreset {
  id: string;
  name: string;
  group: ProviderPresetGroup;
  baseUrl: string;
  defaultModel: string;
  models: string[];
  requiresApiKey: boolean;
  baseUrlPlaceholder?: string;
  apiKeyPlaceholder?: string;
  modelPlaceholder?: string;
}

const EMBEDDING_PROVIDER_PRESETS: UnifiedProviderPreset[] = [
  {
    id: "siliconflow",
    name: "硅基流动（SiliconFlow）",
    group: "cloud",
    baseUrl: "https://api.siliconflow.cn/v1",
    defaultModel: "BAAI/bge-m3",
    models: ["BAAI/bge-m3", "BAAI/bge-large-zh-v1.5", "Pro/BAAI/bge-m3"],
    requiresApiKey: true,
    apiKeyPlaceholder: "sk-...",
  },
  {
    id: "openai",
    name: "OpenAI",
    group: "cloud",
    baseUrl: "https://api.openai.com/v1",
    defaultModel: "text-embedding-3-small",
    models: ["text-embedding-3-small", "text-embedding-3-large"],
    requiresApiKey: true,
    apiKeyPlaceholder: "sk-...",
  },
  {
    id: "qwen",
    name: "通义千问（阿里云百炼）",
    group: "cloud",
    baseUrl: "https://dashscope.aliyuncs.com/compatible-mode/v1",
    defaultModel: "text-embedding-v3",
    models: ["text-embedding-v3", "text-embedding-v4"],
    requiresApiKey: true,
    apiKeyPlaceholder: "sk-...",
  },
  {
    id: "jina",
    name: "Jina AI",
    group: "cloud",
    baseUrl: "https://api.jina.ai/v1",
    defaultModel: "jina-embeddings-v3",
    models: ["jina-embeddings-v3"],
    requiresApiKey: true,
    apiKeyPlaceholder: "jina_...",
  },
  {
    id: "ollama",
    name: "Ollama（本机）",
    group: "local",
    baseUrl: "http://127.0.0.1:11434",
    defaultModel: "bge-m3",
    models: ["bge-m3", "nomic-embed-text", "qwen3-embedding"],
    requiresApiKey: false,
    modelPlaceholder: "bge-m3",
  },
  {
    id: "lmstudio",
    name: "LM Studio（本机）",
    group: "local",
    baseUrl: "http://127.0.0.1:1234/v1",
    defaultModel: "text-embedding-nomic-embed-text-v1.5",
    models: ["text-embedding-nomic-embed-text-v1.5"],
    requiresApiKey: false,
  },
  {
    id: "custom",
    name: "自定义 OpenAI 兼容",
    group: "custom",
    baseUrl: "",
    defaultModel: "",
    models: [],
    requiresApiKey: false,
    baseUrlPlaceholder: "https://your-gateway.example.com/v1",
    apiKeyPlaceholder: "API Key（无鉴权可留空）",
    modelPlaceholder: "BAAI/bge-m3",
  },
];

const RERANK_PROVIDER_PRESETS: UnifiedProviderPreset[] = [
  {
    id: "siliconflow",
    name: "硅基流动（SiliconFlow）",
    group: "cloud",
    baseUrl: "https://api.siliconflow.cn/v1",
    defaultModel: "BAAI/bge-reranker-v2-m3",
    models: ["BAAI/bge-reranker-v2-m3", "Pro/BAAI/bge-reranker-v2-m3"],
    requiresApiKey: true,
    apiKeyPlaceholder: "sk-...",
  },
  {
    id: "jina",
    name: "Jina AI",
    group: "cloud",
    baseUrl: "https://api.jina.ai/v1",
    defaultModel: "jina-reranker-v2-base-multilingual",
    models: ["jina-reranker-v2-base-multilingual"],
    requiresApiKey: true,
    apiKeyPlaceholder: "jina_...",
  },
  {
    id: "cohere",
    name: "Cohere",
    group: "cloud",
    baseUrl: "https://api.cohere.com/v2",
    defaultModel: "rerank-v3.5",
    models: ["rerank-v3.5", "rerank-multilingual-v3.0"],
    requiresApiKey: true,
    apiKeyPlaceholder: "API Key",
  },
  {
    id: "custom",
    name: "自定义 Rerank 接口",
    group: "custom",
    baseUrl: "",
    defaultModel: "",
    models: [],
    requiresApiKey: false,
    baseUrlPlaceholder: "https://api.siliconflow.cn/v1",
    apiKeyPlaceholder: "API Key（本地网关可留空）",
    modelPlaceholder: "BAAI/bge-reranker-v2-m3",
  },
];

export function getProviderPresetsForRole(
  role: ApiProfileRole,
): UnifiedProviderPreset[] {
  if (role === "llm") {
    return LLM_PROVIDER_PRESETS.filter((p) => p.id !== "none").map((p) => ({
      id: p.id,
      name: p.name,
      group: p.group === "local" ? "local" : p.group === "custom" ? "custom" : "cloud",
      baseUrl: p.baseUrl,
      defaultModel: p.defaultModel,
      models: p.models.map((m) => m.id),
      requiresApiKey: p.requiresApiKey,
      baseUrlPlaceholder: p.baseUrlPlaceholder,
      apiKeyPlaceholder: p.apiKeyPlaceholder,
      modelPlaceholder: p.modelPlaceholder,
    }));
  }
  if (role === "embedding") return EMBEDDING_PROVIDER_PRESETS;
  if (role === "rerank") return RERANK_PROVIDER_PRESETS;
  return ASR_PROVIDER_PRESETS.map((p) => ({
    id: p.id,
    name: p.name,
    group: p.id === "custom" ? "custom" : "cloud",
    baseUrl: p.baseUrl,
    defaultModel: p.defaultModel,
    models: p.models.map((m) => m.id),
    requiresApiKey: p.requiresApiKey,
    baseUrlPlaceholder: p.baseUrlPlaceholder,
    apiKeyPlaceholder: p.apiKeyPlaceholder,
    modelPlaceholder: p.modelPlaceholder,
  }));
}

export function getProviderPresetById(
  role: ApiProfileRole,
  providerId?: string | null,
): UnifiedProviderPreset {
  const list = getProviderPresetsForRole(role);
  return list.find((p) => p.id === providerId) ?? list[list.length - 1];
}

function normalizeUrl(raw?: string | null): string {
  return (raw ?? "")
    .trim()
    .replace(/\/+$/, "")
    .replace("://localhost:", "://127.0.0.1:")
    .toLowerCase();
}

export function detectProviderIdForRole(
  role: ApiProfileRole,
  baseUrl?: string | null,
  model?: string | null,
): string {
  if (role === "llm") {
    const id = detectLlmProviderId(baseUrl, model);
    return id === "none" ? "deepseek" : id;
  }
  if (role === "asr") {
    return detectAsrProviderId(baseUrl);
  }
  const norm = normalizeUrl(baseUrl);
  if (!norm) return getProviderPresetsForRole(role)[0]?.id ?? "custom";
  for (const preset of getProviderPresetsForRole(role)) {
    if (!preset.baseUrl) continue;
    if (norm === normalizeUrl(preset.baseUrl)) return preset.id;
  }
  return "custom";
}

function sameEndpointAndModel(
  a: { base_url?: string | null; model?: string | null },
  b: { base_url?: string | null; model?: string | null },
): boolean {
  return (
    normalizeUrl(a.base_url) === normalizeUrl(b.base_url) &&
    (a.model ?? "").trim() === (b.model ?? "").trim()
  );
}

export function sameProfileSlot(
  a: { base_url?: string | null; model?: string | null; api_key?: string | null },
  b: { base_url?: string | null; model?: string | null; api_key?: string | null },
): boolean {
  return (
    sameEndpointAndModel(a, b) &&
    (a.api_key ?? "").trim() === (b.api_key ?? "").trim()
  );
}

export function getLegacySlotForRole(
  config: GlobalConfig,
  role: ApiProfileRole,
): { base_url?: string | null; api_key?: string | null; model?: string | null } {
  if (role === "llm") {
    return {
      base_url: config.llm_base_url,
      api_key: config.llm_api_key,
      model: config.llm_model,
    };
  }
  if (role === "embedding") {
    return {
      base_url: config.embedding_base_url,
      api_key: config.embedding_api_key,
      model: config.embedding_api_model,
    };
  }
  if (role === "rerank") {
    return {
      base_url: config.reranker_api_base_url,
      api_key: config.reranker_api_key,
      model: config.reranker_api_model,
    };
  }
  return {
    base_url: config.asr_api_base_url,
    api_key: config.asr_api_key,
    model: config.asr_api_model,
  };
}

export function buildClearSlotFieldsPatch(
  role: ApiProfileRole,
  opts?: { resetPreset?: boolean },
): Partial<GlobalConfig> {
  if (role === "llm") {
    return {
      llm_base_url: null,
      llm_api_key: null,
      llm_model: null,
      active_llm_profile_id: null,
    };
  }
  if (role === "embedding") {
    return {
      embedding_base_url: null,
      embedding_api_key: null,
      embedding_api_model: null,
      active_embedding_profile_id: null,
    };
  }
  if (role === "rerank") {
    return {
      ...(opts?.resetPreset ? { reranker_preset: "disabled" as const } : {}),
      reranker_api_base_url: null,
      reranker_api_key: null,
      reranker_api_model: null,
      active_rerank_profile_id: null,
    };
  }
  return {
    ...(opts?.resetPreset
      ? { asr_preset: "sense-voice-small-int8" as const }
      : {}),
    asr_api_base_url: null,
    asr_api_key: null,
    asr_api_model: null,
    active_asr_profile_id: null,
  };
}

export function makeStableMigratedId(
  role: ApiProfileRole,
  usedIds: Set<string>,
): string {
  const base = `api-${role}-migrated`;
  if (!usedIds.has(base)) {
    usedIds.add(base);
    return base;
  }
  let idx = 2;
  while (usedIds.has(`${base}-${idx}`)) {
    idx += 1;
  }
  const next = `${base}-${idx}`;
  usedIds.add(next);
  return next;
}

/**
 * 合并已保存的 api_profiles 与旧版单槽位字段（平滑兼容老用户配置，零迁移成本）
 */
export function resolveEffectiveApiProfiles(config: GlobalConfig): ApiProfile[] {
  const list: ApiProfile[] = [...(config.api_profiles ?? [])];

  const ensureSlot = (
    role: ApiProfileRole,
    baseUrl?: string | null,
    apiKey?: string | null,
    model?: string | null,
  ) => {
    const url = (baseUrl ?? "").trim();
    const mod = (model ?? "").trim();
    if (!url || !mod) return;
    const exists = list.some(
      (p) =>
        p.role === role &&
        sameProfileSlot(p, { base_url: url, model: mod, api_key: apiKey }),
    );
    if (exists) return;
    const providerId = detectProviderIdForRole(role, url, mod);
    const preset = getProviderPresetById(role, providerId);
    list.push({
      id: `legacy-${role}`,
      role,
      name: preset.id === "custom" ? mod : preset.name,
      provider_id: providerId,
      base_url: url,
      api_key: apiKey?.trim() || null,
      model: mod,
    });
  };

  ensureSlot("llm", config.llm_base_url, config.llm_api_key, config.llm_model);
  ensureSlot(
    "embedding",
    config.embedding_base_url,
    config.embedding_api_key,
    config.embedding_api_model,
  );
  ensureSlot(
    "rerank",
    config.reranker_api_base_url,
    config.reranker_api_key,
    config.reranker_api_model,
  );
  ensureSlot("asr", config.asr_api_base_url, config.asr_api_key, config.asr_api_model);

  return list;
}

/**
 * 将 resolveEffectiveApiProfiles 中的所有 legacy-* 虚拟条目归一化为正式稳定 ID，
 * 用于在切换/清空槽位、推荐配置、恢复默认前持久化老用户的旧单槽凭据。
 */
export function materializeLegacyProfiles(config: GlobalConfig): {
  profiles: ApiProfile[];
  idMap: Record<string, string>;
  changed: boolean;
} {
  const effective = resolveEffectiveApiProfiles(config);
  if (!effective.some((p) => p.id.startsWith("legacy-"))) {
    return { profiles: effective, idMap: {}, changed: false };
  }
  const usedIds = new Set(
    effective.filter((p) => !p.id.startsWith("legacy-")).map((p) => p.id),
  );
  const idMap: Record<string, string> = {};
  const normalized = effective.map((p) => {
    if (!p.id.startsWith("legacy-")) return p;
    const nextId = makeStableMigratedId(p.role, usedIds);
    idMap[p.id] = nextId;
    return { ...p, id: nextId };
  });
  return { profiles: normalized, idMap, changed: true };
}

/**
 * 在提交会清空或切换单槽字段的配置 patch 前，若存在尚未落盘的老单槽凭据，
 * 自动将其归一化写入 patch.api_profiles，确保原 URL 与 API Key 永久保留。
 */
export function withPreservedLegacyProfiles(
  config: GlobalConfig,
  patch: Partial<GlobalConfig>,
): Partial<GlobalConfig> {
  const migrated = materializeLegacyProfiles(config);
  if (!migrated.changed) return patch;

  const nextPatch: Partial<GlobalConfig> = { ...patch };
  if (nextPatch.api_profiles === undefined) {
    nextPatch.api_profiles = migrated.profiles;
  }

  const effectiveBefore = resolveEffectiveApiProfiles(config);
  const roleActiveKey: Record<
    ApiProfileRole,
    | "active_llm_profile_id"
    | "active_embedding_profile_id"
    | "active_rerank_profile_id"
    | "active_asr_profile_id"
  > = {
    llm: "active_llm_profile_id",
    embedding: "active_embedding_profile_id",
    rerank: "active_rerank_profile_id",
    asr: "active_asr_profile_id",
  };

  for (const role of ["llm", "embedding", "rerank", "asr"] as const) {
    const key = roleActiveKey[role];
    if (nextPatch[key] !== undefined) continue;
    const prevActiveId = findActiveProfileId(effectiveBefore, role, config);
    if (prevActiveId && migrated.idMap[prevActiveId]) {
      nextPatch[key] = migrated.idMap[prevActiveId];
    }
  }

  return nextPatch;
}

/** 查找当前槽位对应的已激活 Profile ID */
export function findActiveProfileId(
  profiles: ApiProfile[],
  role: ApiProfileRole,
  config: GlobalConfig,
): string | null {
  let url: string | null | undefined;
  let key: string | null | undefined;
  let model: string | null | undefined;
  let activeId: string | null | undefined;
  if (role === "llm") {
    url = config.llm_base_url;
    key = config.llm_api_key;
    model = config.llm_model;
    activeId = config.active_llm_profile_id;
  } else if (role === "embedding") {
    url = config.embedding_base_url;
    key = config.embedding_api_key;
    model = config.embedding_api_model;
    activeId = config.active_embedding_profile_id;
  } else if (role === "rerank") {
    if (config.reranker_preset !== "remote-api") return null;
    url = config.reranker_api_base_url;
    key = config.reranker_api_key;
    model = config.reranker_api_model;
    activeId = config.active_rerank_profile_id;
  } else {
    if (config.asr_preset !== "remote-api") return null;
    url = config.asr_api_base_url;
    key = config.asr_api_key;
    model = config.asr_api_model;
    activeId = config.active_asr_profile_id;
  }
  if (!url?.trim() || !model?.trim()) return null;

  const slot = { base_url: url, api_key: key, model };
  const trimmedActiveId = activeId?.trim();
  if (trimmedActiveId) {
    const exact = profiles.find(
      (p) => p.role === role && p.id === trimmedActiveId,
    );
    if (exact && sameProfileSlot(exact, slot)) {
      return exact.id;
    }
  }

  const hit = profiles.find(
    (p) => p.role === role && sameProfileSlot(p, slot),
  );
  return hit?.id ?? null;
}

/** 构造将某个 Profile 应用到对应全局配置槽位的 patch */
export function buildSlotPatchForProfile(
  profile: ApiProfile,
): Partial<GlobalConfig> {
  const url = profile.base_url.trim() || null;
  const key = profile.api_key?.trim() || null;
  const model = profile.model.trim() || null;
  if (profile.role === "llm") {
    return {
      llm_base_url: url,
      llm_api_key: key,
      llm_model: model,
      active_llm_profile_id: profile.id,
    };
  }
  if (profile.role === "embedding") {
    return {
      embedding_base_url: url,
      embedding_api_key: key,
      embedding_api_model: model,
      active_embedding_profile_id: profile.id,
    };
  }
  if (profile.role === "rerank") {
    return {
      reranker_preset: "remote-api",
      reranker_api_base_url: url,
      reranker_api_key: key,
      reranker_api_model: model,
      active_rerank_profile_id: profile.id,
    };
  }
  return {
    asr_preset: "remote-api",
    asr_api_base_url: url,
    asr_api_key: key,
    asr_api_model: model,
    active_asr_profile_id: profile.id,
  };
}

export interface ApiProfileConnectionTestResult {
  ok: boolean;
  latency_ms: number;
  model: string;
  endpoint: string;
  message: string;
}

/** 公共 API Profile 连通性测试入口（统一 LLM / Embedding / Rerank / ASR 四路接口） */
export async function testApiProfileConnection(profileLike: {
  role: ApiProfileRole;
  base_url: string;
  api_key?: string | null;
  model: string;
}): Promise<ApiProfileConnectionTestResult> {
  const baseUrl = profileLike.base_url.trim();
  const apiKey = profileLike.api_key?.trim() || null;
  const model = profileLike.model.trim();
  if (profileLike.role === "llm") {
    return moteApi.testLlmConnection({ baseUrl, apiKey, model });
  }
  if (profileLike.role === "embedding") {
    return moteApi.testEmbeddingConnection({ baseUrl, apiKey, model });
  }
  if (profileLike.role === "rerank") {
    return moteApi.testRerankerConnection(baseUrl, apiKey, model);
  }
  return moteApi.testAsrApiConnection({ baseUrl, apiKey, model });
}
