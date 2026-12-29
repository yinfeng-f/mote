use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{MoteError, Result};
pub use crate::hardware::recommended_default_embedding_preset;
use crate::hardware::{detect_system_hardware, SystemHardwareSummary};
use crate::storage::write_atomic_private;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ThemeMode {
    System,
    Light,
    Dark,
}

impl Default for ThemeMode {
    fn default() -> Self {
        Self::System
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "lowercase")]
pub enum ApiProfileRole {
    Llm,
    Embedding,
    Rerank,
    Asr,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ApiProfile {
    pub id: String,
    pub role: ApiProfileRole,
    pub name: String,
    #[serde(default)]
    pub provider_id: Option<String>,
    pub base_url: String,
    #[serde(default)]
    pub api_key: Option<String>,
    pub model: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlobalConfig {
    pub vault_path: PathBuf,
    #[serde(default = "default_trash_retention_days")]
    pub trash_retention_days: u32,
    #[serde(default = "default_embedding_preset")]
    pub embedding_preset: EmbeddingPreset,
    #[serde(default)]
    pub hf_endpoint: Option<String>,
    #[serde(default = "default_active_topic_days")]
    pub active_topic_days: u32,
    /// 外观主题：system | light | dark
    #[serde(default)]
    pub theme: ThemeMode,
    /// 全局速记快捷键（避开 ⌘⇧N，默认 Alt+Space）
    #[serde(default = "default_quick_capture_shortcut")]
    pub quick_capture_shortcut: String,
    /// 可选全局瞬查快捷键
    #[serde(default)]
    pub quick_search_shortcut: Option<String>,
    /// 自动归类总开关（默认开启本地规则+原型）
    #[serde(default = "default_auto_organize_enabled")]
    pub auto_organize_enabled: bool,
    /// 允许 AI 一键体检调整用户手动设置的分类（默认关闭：手动分类永不自动改动）
    #[serde(default)]
    pub audit_allow_modify_manual: bool,
    /// 一键体检时将导入来源的分类视同手动完全保护（默认关闭：导入标签默认保留，仅明显矛盾时出建议且默认不勾选）
    #[serde(default)]
    pub audit_treat_imported_as_manual: bool,
    /// 允许 AI 自动新建瀑布流（默认开启）
    #[serde(default = "default_auto_create_stream_enabled")]
    pub auto_create_stream_enabled: bool,
    /// 一键体检时允许拆分历史大杂烩流并聚出新流（默认开启）
    #[serde(default = "default_audit_split_mixed_streams")]
    pub audit_split_mixed_streams: bool,
    /// 极短随手记 / 零散生活杂记的默认去向："quick_notes"（归入「随手记」，默认） | "uncategorized"（留白在「全部」）
    #[serde(default = "default_short_note_fallback_mode")]
    pub short_note_fallback_mode: String,
    /// 高级：用户自由填写的额外分类偏好指令（追加至 AI 分类提示词）
    #[serde(default)]
    pub custom_classification_prompt: String,
    /// 可选 OpenAI 兼容 / Ollama LLM 接口地址
    #[serde(default)]
    pub llm_base_url: Option<String>,
    /// 可选 LLM API Key（本地 Ollama 可留空）
    #[serde(default)]
    pub llm_api_key: Option<String>,
    /// 可选 LLM 模型名（如 gpt-4o-mini / qwen2.5:7b）
    #[serde(default)]
    pub llm_model: Option<String>,
    /// 可选远端/本地 HTTP Embedding 接口地址
    #[serde(default)]
    pub embedding_base_url: Option<String>,
    /// 可选 Embedding API Key
    #[serde(default)]
    pub embedding_api_key: Option<String>,
    /// 可选 Embedding 模型名
    #[serde(default)]
    pub embedding_api_model: Option<String>,
    /// 问答重排（Reranker）引擎预设：disabled | jina-reranker-v2-base-int8 | bge-reranker-v2-m3-int8 | qwen3-reranker-0.6b-int8 | remote-api
    #[serde(default)]
    pub reranker_preset: RerankerPreset,
    /// 可选第三方 / 本地 HTTP Rerank 接口地址（如 https://api.jina.ai/v1 或 https://api.siliconflow.cn/v1）
    #[serde(default)]
    pub reranker_api_base_url: Option<String>,
    /// 可选 Rerank API Key（本地 vLLM / TEI 网关可留空）
    #[serde(default)]
    pub reranker_api_key: Option<String>,
    /// 可选 Rerank 模型名（如 jina-reranker-v2-base-multilingual / BAAI/bge-reranker-v2-m3）
    #[serde(default)]
    pub reranker_api_model: Option<String>,
    /// 用户固定/创建的顶部命名无限流列表（流 = 主题切片，底层仍为扁平 Markdown）
    #[serde(default)]
    pub pinned_streams: Vec<String>,
    /// 侧边栏瀑布流默认展示上限（默认 8；用户手动固定的流可越权显示，容器始终受最大高度约束）
    #[serde(default = "default_sidebar_stream_limit")]
    pub sidebar_stream_limit: u32,
    /// 本地离线语音识别（ASR）模型预设
    #[serde(default)]
    pub asr_preset: AsrPreset,
    /// 本地离线语音识别语言（"auto" | "zh" | "en" | "yue" | "ja" | "ko"）
    #[serde(default = "default_asr_language")]
    pub asr_language: String,
    /// 可选第三方 OpenAI 兼容云端 ASR 接口地址（如 https://api.openai.com/v1）
    #[serde(default)]
    pub asr_api_base_url: Option<String>,
    /// 可选第三方云端 ASR API Key
    #[serde(default)]
    pub asr_api_key: Option<String>,
    /// 可选第三方云端 ASR 模型名（如 gpt-4o-transcribe / whisper-large-v3-turbo）
    #[serde(default)]
    pub asr_api_model: Option<String>,
    /// 可选 ASR 热词 / 专业术语提示词（同时支持云端 API prompt 与本地高精度 Fun-ASR-Nano 热词注入）
    #[serde(default)]
    pub asr_api_prompt: Option<String>,
    /// 文档生成默认模板 ID
    #[serde(default = "default_recording_template")]
    pub recording_default_template: String,
    /// 文档生成默认输出文风 ID（支持内置 balanced/formal/conversational/professional 或自定义 style-* ID）
    #[serde(default = "default_writing_style")]
    pub document_writing_style: String,
    /// 启动时自动静默检查软件更新（默认开启）
    #[serde(default = "default_auto_check_updates")]
    pub auto_check_updates: bool,
    /// 用户主动忽略提醒的更新版本号（如 "0.2.0"）
    #[serde(default)]
    pub ignored_update_version: Option<String>,
    /// 当前激活的 LLM API Profile ID（解决同 URL+同 Model 多 Key 冲突）
    #[serde(default)]
    pub active_llm_profile_id: Option<String>,
    /// 当前激活的 Embedding API Profile ID
    #[serde(default)]
    pub active_embedding_profile_id: Option<String>,
    /// 当前激活的 Rerank API Profile ID
    #[serde(default)]
    pub active_rerank_profile_id: Option<String>,
    /// 当前激活的 ASR API Profile ID
    #[serde(default)]
    pub active_asr_profile_id: Option<String>,
    /// 多 API 接口配置池（按用途分类：llm | embedding | rerank | asr），同步映射至各槽位生效字段
    #[serde(default)]
    pub api_profiles: Vec<ApiProfile>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, Default)]
#[serde(rename_all = "kebab-case")]
pub enum WritingStyle {
    /// 平衡清晰（默认）：自然书面语，适合多数常规同步与通用文档
    #[default]
    Balanced,
    /// 正式商务：措辞严谨克制、完整书面句式，适合直接发给客户或汇报
    Formal,
    /// 自然口语：保留沟通节奏与亲和力、减少公文腔，适合内部交流与个人思路整理
    Conversational,
    /// 专业严谨：强保留专有名词、技术参数、量化指标与严谨因果，适合技术/方案文档
    Professional,
}

impl WritingStyle {
    pub fn from_opt_str(raw: Option<&str>) -> Option<Self> {
        let s = raw?.trim().to_ascii_lowercase();
        match s.as_str() {
            "balanced" => Some(Self::Balanced),
            "formal" => Some(Self::Formal),
            "conversational" | "casual" => Some(Self::Conversational),
            "professional" | "technical" => Some(Self::Professional),
            _ => None,
        }
    }

    pub fn display_name_zh(self) -> &'static str {
        match self {
            Self::Balanced => "平衡清晰",
            Self::Formal => "正式商务",
            Self::Conversational => "自然口语",
            Self::Professional => "专业严谨",
        }
    }

    pub fn prompt_directive(self) -> &'static str {
        match self {
            Self::Balanced => {
                "【输出文风：平衡清晰】采用自然、干净、条理清晰的书面中文，客观简洁，既不生硬官僚也不过度口语化。"
            }
            Self::Formal => {
                "【输出文风：正式商务】采用严谨、克制、得体的正式商务书面语，主谓结构完整，避免口语词、情绪化表达或随意缩写，确保可直接通过邮件发给客户或作为正式汇报文档。"
            }
            Self::Conversational => {
                "【输出文风：自然口语】采用轻松、真诚、贴近真人沟通的自然表达，保留说话人的核心语气、生动比喻与交流温度，避免生硬的套话和公文腔，同时去除无意义的口水词和重复。"
            }
            Self::Professional => {
                "【输出文风：专业严谨】采用高度专业、精确的行业/技术书面语，严格保留专有名词、英文缩写、数据指标、边界条件与因果推演，表述精确无歧义，杜绝笼统概括。"
            }
        }
    }
}

const MAX_HOTWORDS_COUNT: usize = 80;
const MAX_HOTWORDS_TOTAL_CHARS: usize = 600;

/// 将新确认的专有名词术语安全合并进现有 ASR 热词提示词（大小写不敏感去重，最多保留 80 条且总字符数 ≤ 600）
pub fn merge_hotwords(existing: Option<&str>, new_terms: &[String]) -> Option<String> {
    let mut ordered: Vec<String> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();

    for raw in existing
        .unwrap_or_default()
        .split([',', '，', ';', '；', '\n', '、'])
    {
        let term = raw.trim();
        if term.is_empty() {
            continue;
        }
        if seen.insert(term.to_ascii_lowercase()) {
            ordered.push(term.to_string());
        }
    }

    for raw in new_terms {
        let term = raw.trim();
        if term.is_empty() || term.chars().count() > 40 {
            continue;
        }
        let key = term.to_ascii_lowercase();
        if seen.insert(key) {
            ordered.push(term.to_string());
        }
    }

    let mut bounded: Vec<String> = Vec::new();
    let mut total_chars = 0usize;
    for term in ordered {
        if bounded.len() >= MAX_HOTWORDS_COUNT {
            break;
        }
        let sep_len = if bounded.is_empty() { 0 } else { 2 }; // ", "
        let term_chars = term.chars().count();
        if total_chars + sep_len + term_chars > MAX_HOTWORDS_TOTAL_CHARS {
            if bounded.is_empty() {
                continue;
            }
            break;
        }
        total_chars += sep_len + term_chars;
        bounded.push(term);
    }

    if bounded.is_empty() {
        None
    } else {
        Some(bounded.join(", "))
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "kebab-case")]
pub enum AsrPreset {
    /// 默认本地轻量档：Silero VAD v5 + SenseVoice-Small (INT8, ~230MB)
    SenseVoiceSmallInt8,
    /// 本地高精度大模型档：Silero VAD v5 + Fun-ASR-Nano-2512 (INT8, ~960MB)
    #[serde(rename = "fun-asr-nano-2512-int8", alias = "fun-asr-nano2512-int8")]
    FunAsrNano2512Int8,
    /// 第三方 OpenAI 兼容云端 ASR API
    RemoteApi,
    /// 关闭语音转写
    Disabled,
}

impl Default for AsrPreset {
    fn default() -> Self {
        Self::SenseVoiceSmallInt8
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum EmbeddingPreset {
    /// 默认均衡档：EmbeddingGemma-300M (Q4, ~220MB, 2048 context)
    EmbeddingGemma300mQ4,
    /// 极致轻量档：bge-small-zh-v1.5 (INT8, ~25MB, 512 context)
    BgeSmallZhV15Int8,
    /// 长文/代码高精档：Qwen3-Embedding-0.6B (Q4, ~380MB, 32K context)
    Qwen3Embedding06bQ4,
    /// 仅本地词项兜底（无外部模型权重）
    LexicalOnly,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, Default)]
#[serde(rename_all = "kebab-case")]
pub enum RerankerPreset {
    /// 关闭深度模型重排（默认：使用零模型多特征启发式精排，零额外内存开销）
    #[default]
    Disabled,
    /// 本地均衡档：Jina Reranker v2 Base Multilingual (INT8, ~280MB)
    JinaRerankerV2BaseInt8,
    /// 本地高精档：BGE Reranker v2 M3 (INT8, ~570MB)
    BgeRerankerV2M3Int8,
    /// 本地新一代高精档：Qwen3-Reranker-0.6B YesNo (INT8, ~572MB)
    #[serde(rename = "qwen3-reranker-0.6b-int8", alias = "qwen3-reranker06b-int8")]
    Qwen3Reranker06bInt8,
    /// 第三方 / 本地兼容 /rerank 协议的 HTTP API
    RemoteApi,
}

impl RerankerPreset {
    /// 是否为需要本地下载并通过 ONNX Runtime 推理的离线重排模型档位
    pub fn is_local_onnx_preset(self) -> bool {
        matches!(
            self,
            Self::JinaRerankerV2BaseInt8
                | Self::BgeRerankerV2M3Int8
                | Self::Qwen3Reranker06bInt8
        )
    }
}

fn default_trash_retention_days() -> u32 {
    30
}

fn default_embedding_preset() -> EmbeddingPreset {
    EmbeddingPreset::EmbeddingGemma300mQ4
}

fn default_active_topic_days() -> u32 {
    30
}

fn default_sidebar_stream_limit() -> u32 {
    8
}

fn default_quick_capture_shortcut() -> String {
    "Alt+Space".to_string()
}

fn default_auto_organize_enabled() -> bool {
    true
}

fn default_auto_create_stream_enabled() -> bool {
    true
}

fn default_audit_split_mixed_streams() -> bool {
    true
}

fn default_short_note_fallback_mode() -> String {
    "quick_notes".to_string()
}

fn default_asr_language() -> String {
    "auto".to_string()
}

fn default_recording_template() -> String {
    "meeting-standard".to_string()
}

fn default_writing_style() -> String {
    "balanced".to_string()
}

fn default_auto_check_updates() -> bool {
    true
}

impl Default for GlobalConfig {
    fn default() -> Self {
        Self {
            vault_path: default_vault_path(),
            trash_retention_days: default_trash_retention_days(),
            embedding_preset: default_embedding_preset(),
            hf_endpoint: None,
            active_topic_days: default_active_topic_days(),
            theme: ThemeMode::System,
            quick_capture_shortcut: default_quick_capture_shortcut(),
            quick_search_shortcut: None,
            auto_organize_enabled: default_auto_organize_enabled(),
            audit_allow_modify_manual: false,
            audit_treat_imported_as_manual: false,
            auto_create_stream_enabled: default_auto_create_stream_enabled(),
            audit_split_mixed_streams: default_audit_split_mixed_streams(),
            short_note_fallback_mode: default_short_note_fallback_mode(),
            custom_classification_prompt: String::new(),
            llm_base_url: None,
            llm_api_key: None,
            llm_model: None,
            embedding_base_url: None,
            embedding_api_key: None,
            embedding_api_model: None,
            reranker_preset: RerankerPreset::default(),
            reranker_api_base_url: None,
            reranker_api_key: None,
            reranker_api_model: None,
            pinned_streams: Vec::new(),
            sidebar_stream_limit: default_sidebar_stream_limit(),
            asr_preset: AsrPreset::default(),
            asr_language: default_asr_language(),
            asr_api_base_url: None,
            asr_api_key: None,
            asr_api_model: None,
            asr_api_prompt: None,
            recording_default_template: default_recording_template(),
            document_writing_style: default_writing_style(),
            auto_check_updates: default_auto_check_updates(),
            ignored_update_version: None,
            active_llm_profile_id: None,
            active_embedding_profile_id: None,
            active_rerank_profile_id: None,
            active_asr_profile_id: None,
            api_profiles: Vec::new(),
        }
    }
}

/// ~/.config/mote/config.toml (优先遵循 XDG / dotfiles 友好路径)
pub fn config_file_path() -> PathBuf {
    if let Ok(xdg) = env::var("XDG_CONFIG_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("mote").join("config.toml");
        }
    }
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".config")
        .join("mote")
        .join("config.toml")
}

pub fn models_cache_dir() -> PathBuf {
    config_file_path()
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("models")
}

/// 默认使用 ~/Mote，避开 macOS ~/Documents 的系统 TCC 隐私拦截；
/// 用户可在设置中随时指向 ~/Documents/Mote 或 iCloud Drive 目录。
pub fn default_vault_path() -> PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("Mote")
}

impl GlobalConfig {
    /// 按给定本机硬件摘要生成首次初始化默认配置（`< 11.5GB` 内存默认选用极致轻量 `BgeSmallZhV15Int8`）
    pub fn default_for_hardware(hw: &SystemHardwareSummary) -> Self {
        let mut cfg = Self::default();
        cfg.embedding_preset = recommended_default_embedding_preset(hw);
        cfg
    }

    pub fn load() -> Result<Self> {
        let path = config_file_path();
        if !path.exists() {
            let hw = detect_system_hardware(&models_cache_dir());
            return Ok(Self::default_for_hardware(&hw));
        }
        let raw = fs::read_to_string(&path)?;
        let cfg: Self = toml::from_str(&raw)?;
        Ok(cfg)
    }

    pub fn save(&self) -> Result<PathBuf> {
        let path = config_file_path();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let encoded = toml::to_string_pretty(self)?;
        write_atomic_private(&path, encoded.as_bytes())?;
        Ok(path)
    }

    pub fn has_llm_config(&self) -> bool {
        non_empty_opt(&self.llm_base_url).is_some() && non_empty_opt(&self.llm_model).is_some()
    }

    pub fn has_remote_embedding_config(&self) -> bool {
        non_empty_opt(&self.embedding_base_url).is_some()
            && non_empty_opt(&self.embedding_api_model).is_some()
    }

    /// 是否已配置可用的远端/本地 HTTP Rerank API（本地网关允许留空 API Key）
    pub fn has_remote_reranker_config(&self) -> bool {
        non_empty_opt(&self.reranker_api_base_url).is_some()
            && non_empty_opt(&self.reranker_api_model).is_some()
    }

    /// 是否已配置可用的第三方 OpenAI 兼容云端 ASR API（本地网关允许留空 API Key）
    pub fn has_remote_asr_config(&self) -> bool {
        non_empty_opt(&self.asr_api_base_url).is_some()
            && non_empty_opt(&self.asr_api_model).is_some()
    }

    /// 生成隐藏完整 API Key 的安全展示副本（供 CLI / 日志输出）
    pub fn masked(&self) -> Self {
        let mut copy = self.clone();
        copy.llm_api_key = copy.llm_api_key.as_deref().map(mask_secret);
        copy.embedding_api_key = copy.embedding_api_key.as_deref().map(mask_secret);
        copy.reranker_api_key = copy.reranker_api_key.as_deref().map(mask_secret);
        copy.asr_api_key = copy.asr_api_key.as_deref().map(mask_secret);
        for profile in &mut copy.api_profiles {
            profile.api_key = profile.api_key.as_deref().map(mask_secret);
        }
        copy
    }
}

fn non_empty_opt(val: &Option<String>) -> Option<&str> {
    val.as_deref().map(str::trim).filter(|s| !s.is_empty())
}

fn mask_secret(secret: &str) -> String {
    let trimmed = secret.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let chars: Vec<char> = trimmed.chars().collect();
    if chars.len() <= 8 {
        "***".to_string()
    } else {
        let head: String = chars[..4].iter().collect();
        let tail: String = chars[chars.len() - 4..].iter().collect();
        format!("{}***{}", head, tail)
    }
}

/// 统一 Vault 路径解析优先级：
/// 1. 显式传入的 CLI `--vault` 参数
/// 2. 环境变量 `MOTE_VAULT`
/// 3. `~/.config/mote/config.toml` 中的 `vault_path`
/// 4. 默认 `~/Mote`
pub fn resolve_vault_path(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        return Ok(expand_tilde(p));
    }
    if let Ok(env_path) = env::var("MOTE_VAULT") {
        if !env_path.trim().is_empty() {
            return Ok(expand_tilde(Path::new(&env_path)));
        }
    }
    let cfg = GlobalConfig::load().map_err(|e| MoteError::Config(e.to_string()))?;
    Ok(expand_tilde(&cfg.vault_path))
}

pub fn expand_tilde(path: &Path) -> PathBuf {
    let s = path.to_string_lossy();
    if let Some(rest) = s.strip_prefix("~/") {
        if let Some(home) = dirs::home_dir() {
            return home.join(rest);
        }
    } else if s == "~" {
        if let Some(home) = dirs::home_dir() {
            return home;
        }
    }
    path.to_path_buf()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_config_toml_deserializes_with_defaults() {
        let legacy_toml = r#"
vault_path = "/tmp/my-mote"
trash_retention_days = 14
"#;
        let cfg: GlobalConfig = toml::from_str(legacy_toml).unwrap();
        assert_eq!(cfg.vault_path, PathBuf::from("/tmp/my-mote"));
        assert_eq!(cfg.trash_retention_days, 14);
        assert_eq!(cfg.sidebar_stream_limit, 8);
        assert_eq!(cfg.theme, ThemeMode::System);
        assert_eq!(cfg.quick_capture_shortcut, "Alt+Space");
        assert_eq!(cfg.quick_search_shortcut, None);
        assert!(cfg.auto_organize_enabled);
        assert!(cfg.auto_check_updates);
        assert_eq!(cfg.ignored_update_version, None);
        assert!(!cfg.has_llm_config());
        assert!(!cfg.has_remote_embedding_config());
        assert_eq!(cfg.reranker_preset, RerankerPreset::Disabled);
        assert!(!cfg.has_remote_reranker_config());
    }

    #[test]
    fn reranker_preset_kebab_case_and_remote_config_masking() {
        assert_eq!(
            serde_json::to_string(&RerankerPreset::Disabled).unwrap(),
            "\"disabled\""
        );
        assert_eq!(
            serde_json::to_string(&RerankerPreset::JinaRerankerV2BaseInt8).unwrap(),
            "\"jina-reranker-v2-base-int8\""
        );
        assert_eq!(
            serde_json::to_string(&RerankerPreset::BgeRerankerV2M3Int8).unwrap(),
            "\"bge-reranker-v2-m3-int8\""
        );
        assert_eq!(
            serde_json::to_string(&RerankerPreset::Qwen3Reranker06bInt8).unwrap(),
            "\"qwen3-reranker-0.6b-int8\""
        );
        assert_eq!(
            serde_json::from_str::<RerankerPreset>("\"qwen3-reranker06b-int8\"").unwrap(),
            RerankerPreset::Qwen3Reranker06bInt8
        );
        assert!(RerankerPreset::Qwen3Reranker06bInt8.is_local_onnx_preset());
        assert!(!RerankerPreset::Disabled.is_local_onnx_preset());
        assert!(!RerankerPreset::RemoteApi.is_local_onnx_preset());
        assert_eq!(
            serde_json::to_string(&RerankerPreset::RemoteApi).unwrap(),
            "\"remote-api\""
        );

        let mut cfg = GlobalConfig::default();
        assert_eq!(cfg.reranker_preset, RerankerPreset::Disabled);
        assert!(!cfg.has_remote_reranker_config());

        cfg.reranker_preset = RerankerPreset::RemoteApi;
        cfg.reranker_api_base_url = Some("https://api.jina.ai/v1".into());
        cfg.reranker_api_key = Some("jina_secret_token_9876".into());
        cfg.reranker_api_model = Some("jina-reranker-v2-base-multilingual".into());
        assert!(cfg.has_remote_reranker_config());

        let encoded = toml::to_string_pretty(&cfg).unwrap();
        let decoded: GlobalConfig = toml::from_str(&encoded).unwrap();
        assert_eq!(decoded.reranker_preset, RerankerPreset::RemoteApi);
        assert!(decoded.has_remote_reranker_config());
        assert_eq!(
            decoded.masked().reranker_api_key.as_deref(),
            Some("jina***9876")
        );
    }

    #[test]
    fn config_roundtrip_with_ai_and_theme_fields() {
        let mut cfg = GlobalConfig::default();
        cfg.theme = ThemeMode::Dark;
        cfg.quick_capture_shortcut = "CommandOrControl+Shift+M".into();
        cfg.quick_search_shortcut = Some("Alt+K".into());
        cfg.llm_base_url = Some("http://localhost:11434/v1".into());
        cfg.llm_api_key = Some("sk-1234567890abcdef".into());
        cfg.llm_model = Some("qwen2.5:7b".into());

        let encoded = toml::to_string_pretty(&cfg).unwrap();
        let decoded: GlobalConfig = toml::from_str(&encoded).unwrap();
        assert_eq!(decoded.theme, ThemeMode::Dark);
        assert!(decoded.has_llm_config());
        assert_eq!(
            decoded.masked().llm_api_key.as_deref(),
            Some("sk-1***cdef")
        );
    }

    #[test]
    fn asr_preset_kebab_case_and_remote_config_masking() {
        assert_eq!(
            serde_json::to_string(&AsrPreset::SenseVoiceSmallInt8).unwrap(),
            "\"sense-voice-small-int8\""
        );
        assert_eq!(
            serde_json::to_string(&AsrPreset::FunAsrNano2512Int8).unwrap(),
            "\"fun-asr-nano-2512-int8\""
        );
        assert_eq!(
            serde_json::to_string(&AsrPreset::RemoteApi).unwrap(),
            "\"remote-api\""
        );
        assert_eq!(
            serde_json::to_string(&AsrPreset::Disabled).unwrap(),
            "\"disabled\""
        );

        let mut cfg = GlobalConfig::default();
        assert_eq!(cfg.asr_preset, AsrPreset::SenseVoiceSmallInt8);
        assert!(!cfg.has_remote_asr_config());

        cfg.asr_preset = AsrPreset::FunAsrNano2512Int8;
        cfg.asr_api_base_url = Some("https://api.openai.com/v1".into());
        cfg.asr_api_key = Some("sk-proj-secret123456".into());
        cfg.asr_api_model = Some("gpt-4o-transcribe".into());
        cfg.asr_api_prompt = Some("Mote, Redis, Kubernetes".into());
        assert!(cfg.has_remote_asr_config());

        let encoded = toml::to_string_pretty(&cfg).unwrap();
        let decoded: GlobalConfig = toml::from_str(&encoded).unwrap();
        assert_eq!(decoded.asr_preset, AsrPreset::FunAsrNano2512Int8);
        assert!(decoded.has_remote_asr_config());
        assert_eq!(
            decoded.asr_api_prompt.as_deref(),
            Some("Mote, Redis, Kubernetes")
        );
        assert_eq!(
            decoded.masked().asr_api_key.as_deref(),
            Some("sk-p***3456")
        );
    }

    #[test]
    fn merge_hotwords_enforces_count_and_total_char_limits() {
        // 1. 超过 80 条短词：严格截断至 80 条
        let short_terms: Vec<String> = (0..120).map(|i| format!("T{:02}", i)).collect();
        let merged = merge_hotwords(None, &short_terms).unwrap();
        let parts: Vec<&str> = merged.split(", ").collect();
        assert_eq!(parts.len(), 80);
        assert!(merged.chars().count() <= 600);

        // 2. 较长术语：严格控制在 600 字符以内
        let long_terms: Vec<String> = (0..60).map(|i| format!("企业级专业术语编号{:02}", i)).collect();
        let merged_long = merge_hotwords(Some("Mote"), &long_terms).unwrap();
        assert!(merged_long.starts_with("Mote"));
        assert!(merged_long.chars().count() <= 600);
        assert!(merged_long.split(", ").count() <= 80);
    }

    #[test]
    fn default_for_hardware_adapts_embedding_preset_without_breaking_default() {
        // GlobalConfig::default() 保持确定性，不破坏既有单测
        assert_eq!(
            GlobalConfig::default().embedding_preset,
            EmbeddingPreset::EmbeddingGemma300mQ4
        );

        let hw_8g = SystemHardwareSummary {
            arch: "arm64".into(),
            cpu_brand: "Apple M1".into(),
            physical_cores: 8,
            total_memory_gb: 8.0,
            available_memory_gb: 4.0,
            disk_free_gb: 50.0,
        };
        let hw_12g = SystemHardwareSummary {
            total_memory_gb: 12.0,
            ..hw_8g.clone()
        };
        assert_eq!(
            GlobalConfig::default_for_hardware(&hw_8g).embedding_preset,
            EmbeddingPreset::BgeSmallZhV15Int8
        );
        assert_eq!(
            GlobalConfig::default_for_hardware(&hw_12g).embedding_preset,
            EmbeddingPreset::EmbeddingGemma300mQ4
        );
    }

    #[test]
    fn legacy_config_without_api_profiles_and_active_ids_deserializes_to_defaults() {
        let legacy_toml = r#"
vault_path = "/tmp/legacy-mote"
llm_base_url = "https://api.openai.com/v1"
llm_model = "gpt-4o-mini"
"#;
        let cfg: GlobalConfig = toml::from_str(legacy_toml).unwrap();
        assert!(cfg.api_profiles.is_empty());
        assert_eq!(cfg.active_llm_profile_id, None);
        assert_eq!(cfg.active_embedding_profile_id, None);
        assert_eq!(cfg.active_rerank_profile_id, None);
        assert_eq!(cfg.active_asr_profile_id, None);
    }

    #[test]
    fn toml_roundtrip_with_api_profiles_and_active_ids_avoids_value_after_table() {
        let mut cfg = GlobalConfig::default();
        cfg.active_llm_profile_id = Some("api-llm-work".into());
        cfg.active_embedding_profile_id = Some("api-embed-prod".into());
        cfg.active_rerank_profile_id = Some("api-rerank-jina".into());
        cfg.active_asr_profile_id = Some("api-asr-openai".into());
        cfg.api_profiles = vec![
            ApiProfile {
                id: "api-llm-work".into(),
                role: ApiProfileRole::Llm,
                name: "OpenAI Work".into(),
                provider_id: Some("openai".into()),
                base_url: "https://api.openai.com/v1".into(),
                api_key: Some("sk-work-1234567890".into()),
                model: "gpt-4o-mini".into(),
            },
            ApiProfile {
                id: "api-embed-prod".into(),
                role: ApiProfileRole::Embedding,
                name: "Embed Prod".into(),
                provider_id: Some("openai".into()),
                base_url: "https://api.openai.com/v1".into(),
                api_key: Some("sk-embed-abcdef1234".into()),
                model: "text-embedding-3-small".into(),
            },
            ApiProfile {
                id: "api-rerank-jina".into(),
                role: ApiProfileRole::Rerank,
                name: "Jina Rerank".into(),
                provider_id: Some("jina".into()),
                base_url: "https://api.jina.ai/v1".into(),
                api_key: None,
                model: "jina-reranker-v2-base-multilingual".into(),
            },
            ApiProfile {
                id: "api-asr-openai".into(),
                role: ApiProfileRole::Asr,
                name: "Whisper Cloud".into(),
                provider_id: Some("openai".into()),
                base_url: "https://api.openai.com/v1".into(),
                api_key: Some("short".into()),
                model: "gpt-4o-transcribe".into(),
            },
        ];

        // 专门防止 active_*_profile_id 排在 [[api_profiles]] 之后导致 TOML ValueAfterTable 错误
        let encoded = toml::to_string_pretty(&cfg).expect("TOML serialization must succeed");
        let decoded: GlobalConfig = toml::from_str(&encoded).expect("TOML deserialization must succeed");

        assert_eq!(decoded.active_llm_profile_id.as_deref(), Some("api-llm-work"));
        assert_eq!(
            decoded.active_embedding_profile_id.as_deref(),
            Some("api-embed-prod")
        );
        assert_eq!(
            decoded.active_rerank_profile_id.as_deref(),
            Some("api-rerank-jina")
        );
        assert_eq!(
            decoded.active_asr_profile_id.as_deref(),
            Some("api-asr-openai")
        );
        assert_eq!(decoded.api_profiles, cfg.api_profiles);
    }

    #[test]
    fn masked_redacts_api_profile_keys_for_none_short_and_long_values() {
        let mut cfg = GlobalConfig::default();
        cfg.api_profiles = vec![
            ApiProfile {
                id: "p-none".into(),
                role: ApiProfileRole::Llm,
                name: "Local Ollama".into(),
                provider_id: Some("ollama".into()),
                base_url: "http://localhost:11434/v1".into(),
                api_key: None,
                model: "qwen2.5:7b".into(),
            },
            ApiProfile {
                id: "p-blank".into(),
                role: ApiProfileRole::Rerank,
                name: "Blank Key".into(),
                provider_id: Some("custom".into()),
                base_url: "http://localhost:8080/v1".into(),
                api_key: Some("   ".into()),
                model: "bge-reranker".into(),
            },
            ApiProfile {
                id: "p-short".into(),
                role: ApiProfileRole::Embedding,
                name: "Short Key".into(),
                provider_id: Some("custom".into()),
                base_url: "https://embed.example.com/v1".into(),
                api_key: Some("sk-12345".into()),
                model: "bge-m3".into(),
            },
            ApiProfile {
                id: "p-long".into(),
                role: ApiProfileRole::Asr,
                name: "Long Key".into(),
                provider_id: Some("openai".into()),
                base_url: "https://api.openai.com/v1".into(),
                api_key: Some("sk-proj-secret-987654".into()),
                model: "gpt-4o-transcribe".into(),
            },
        ];

        let masked = cfg.masked();
        assert_eq!(masked.api_profiles[0].api_key, None);
        assert_eq!(masked.api_profiles[1].api_key.as_deref(), Some(""));
        assert_eq!(masked.api_profiles[2].api_key.as_deref(), Some("***"));
        assert_eq!(
            masked.api_profiles[3].api_key.as_deref(),
            Some("sk-p***7654")
        );
    }
}
