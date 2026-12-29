import type { SettingsTabId } from "@/store/useMoteStore";
import type { TranslationKey } from "@/i18n";

export type SettingsExpandGroup =
  | "shortcuts"
  | "behaviorRules"
  | "fineRules"
  | "advancedEngines";
export type TemplatesSubTabTarget = "templates" | "styles" | "memory";

export type ActiveSettingsTabId = Exclude<SettingsTabId, "voice">;

export interface SettingsSearchItem {
  /** 对应 DOM 上的 data-setting-id */
  id: string;
  tab: ActiveSettingsTabId;
  tabLabelKey: TranslationKey;
  sectionKey: TranslationKey;
  labelKey: TranslationKey;
  hintKey?: TranslationKey;
  /** 中英文检索别名（仅用于模糊/同义命中，不直接展示在 UI 上） */
  keywords: readonly string[];
  /** 跳转前需自动展开的折叠区 */
  expandGroup?: SettingsExpandGroup;
  /** 跳转前需自动切换的文档模板子标签 */
  templatesSubTab?: TemplatesSubTabTarget;
}

export interface SettingsSearchMatch {
  item: SettingsSearchItem;
  score: number;
}

export const SETTINGS_SEARCH_INDEX: readonly SettingsSearchItem[] = [
  // ── 常规（General）─────────────────────────────────────────
  {
    id: "general.theme",
    tab: "general",
    tabLabelKey: "settings.tab.general",
    sectionKey: "settings.general.appearanceSection",
    labelKey: "settings.general.themeLabel",
    hintKey: "settings.general.themeHint",
    keywords: ["theme", "dark", "light", "appearance", "color", "主题", "深色", "浅色", "暗黑", "外观", "跟随系统"],
  },
  {
    id: "general.language",
    tab: "general",
    tabLabelKey: "settings.tab.general",
    sectionKey: "settings.general.appearanceSection",
    labelKey: "settings.general.languageLabel",
    hintKey: "settings.general.languageHint",
    keywords: ["language", "locale", "i18n", "chinese", "english", "语言", "中文", "英文"],
  },
  {
    id: "general.sidebarStreams",
    tab: "general",
    tabLabelKey: "settings.tab.general",
    sectionKey: "settings.general.appearanceSection",
    labelKey: "settings.general.sidebarStreamsLabel",
    hintKey: "settings.general.sidebarStreamsHint",
    keywords: ["sidebar", "stream", "limit", "count", "侧边栏", "瀑布流", "数量", "显示数"],
  },
  {
    id: "general.quickCapture",
    tab: "general",
    tabLabelKey: "settings.tab.general",
    sectionKey: "settings.general.shortcutsSection",
    labelKey: "settings.shortcuts.quickCaptureLabel",
    hintKey: "settings.shortcuts.quickCaptureHint",
    keywords: ["shortcut", "hotkey", "capture", "floating", "alt+space", "快捷键", "热键", "速记", "浮窗"],
  },
  {
    id: "general.quickSearch",
    tab: "general",
    tabLabelKey: "settings.tab.general",
    sectionKey: "settings.general.shortcutsSection",
    labelKey: "settings.shortcuts.quickSearchLabel",
    hintKey: "settings.shortcuts.quickSearchHint",
    keywords: ["shortcut", "hotkey", "search", "cmd+k", "alt+k", "快捷键", "瞬查", "全局搜索", "问笔记"],
  },
  {
    id: "general.inWindowShortcuts",
    tab: "general",
    tabLabelKey: "settings.tab.general",
    sectionKey: "settings.general.shortcutsSection",
    labelKey: "settings.shortcuts.inWindowTitle",
    keywords: ["shortcuts", "cheatsheet", "keybindings", "快捷键", "速查", "按键"],
    expandGroup: "shortcuts",
  },

  // ── 笔记库与整理（Vault）────────────────────────────────────
  {
    id: "vault.path",
    tab: "vault",
    tabLabelKey: "settings.tab.vault",
    sectionKey: "settings.vault.storageSection",
    labelKey: "settings.general.vaultLabel",
    hintKey: "settings.general.vaultHint",
    keywords: ["vault", "path", "folder", "storage", "icloud", "git", "markdown", "目录", "路径", "存储", "笔记库"],
  },
  {
    id: "vault.watcher",
    tab: "vault",
    tabLabelKey: "settings.tab.vault",
    sectionKey: "settings.vault.storageSection",
    labelKey: "settings.eco.watcherTitle",
    keywords: ["watcher", "sync", "file", "monitor", "监听", "文件监听", "同步"],
  },
  {
    id: "vault.trashDays",
    tab: "vault",
    tabLabelKey: "settings.tab.vault",
    sectionKey: "settings.vault.lifecycleSection",
    labelKey: "settings.general.trashDaysLabel",
    hintKey: "settings.general.trashDaysHint",
    keywords: ["trash", "retention", "delete", "cleanup", "days", "回收站", "保留", "清理", "天数"],
  },
  {
    id: "vault.activeDays",
    tab: "vault",
    tabLabelKey: "settings.tab.vault",
    sectionKey: "settings.vault.lifecycleSection",
    labelKey: "settings.general.activeDaysLabel",
    hintKey: "settings.general.activeDaysHint",
    keywords: ["active", "archive", "topic", "days", "沉淀", "活跃", "归档", "主题", "天数"],
  },
  {
    id: "vault.autoOrganize",
    tab: "vault",
    tabLabelKey: "settings.tab.vault",
    sectionKey: "settings.vault.organizeSection",
    labelKey: "settings.ai.autoOrganizeTitle",
    hintKey: "settings.ai.autoOrganizeDesc",
    keywords: ["organize", "auto", "classify", "tag", "topic", "归类", "自动归类", "整理", "标签"],
  },
  {
    id: "vault.classificationAudit",
    tab: "vault",
    tabLabelKey: "settings.tab.vault",
    sectionKey: "settings.vault.organizeSection",
    labelKey: "audit.settingTitle",
    hintKey: "audit.settingDesc",
    keywords: ["audit", "fix", "merge", "cleanup", "体检", "分类体检", "纠偏", "合并"],
  },

  // ── 分类与体检控制规则（Vault 内嵌）────────────────────────
  {
    id: "rules.allowModifyManual",
    tab: "vault",
    tabLabelKey: "settings.tab.vault",
    sectionKey: "rules.sectionTitle",
    labelKey: "rules.allowModifyManualTitle",
    hintKey: "rules.allowModifyManualOffDesc",
    keywords: ["manual", "lock", "audit", "protect", "手动", "锁定", "保护", "体检", "覆盖"],
    expandGroup: "behaviorRules",
  },
  {
    id: "rules.treatImportedAsManual",
    tab: "vault",
    tabLabelKey: "settings.tab.vault",
    sectionKey: "rules.sectionTitle",
    labelKey: "rules.treatImportedAsManualTitle",
    hintKey: "rules.treatImportedAsManualOnDesc",
    keywords: ["import", "imported", "manual", "lock", "导入", "保护", "手动"],
    expandGroup: "behaviorRules",
  },
  {
    id: "rules.autoCreateStream",
    tab: "vault",
    tabLabelKey: "settings.tab.vault",
    sectionKey: "rules.sectionTitle",
    labelKey: "rules.autoCreateStreamTitle",
    hintKey: "rules.autoCreateStreamOnDesc",
    keywords: ["stream", "create", "new", "auto", "新建", "自动建流", "瀑布流"],
    expandGroup: "behaviorRules",
  },
  {
    id: "rules.splitMixed",
    tab: "vault",
    tabLabelKey: "settings.tab.vault",
    sectionKey: "rules.sectionTitle",
    labelKey: "rules.splitMixedTitle",
    hintKey: "rules.splitMixedOnDesc",
    keywords: ["split", "mixed", "audit", "拆分", "混杂", "体检"],
    expandGroup: "behaviorRules",
  },
  {
    id: "rules.shortFallback",
    tab: "vault",
    tabLabelKey: "settings.tab.vault",
    sectionKey: "rules.sectionTitle",
    labelKey: "rules.shortFallbackTitle",
    hintKey: "rules.shortFallbackQuickDesc",
    keywords: ["short", "fallback", "quick notes", "uncategorized", "短记", "随手记", "未分类", "兜底"],
    expandGroup: "behaviorRules",
  },
  {
    id: "rules.fineRules",
    tab: "vault",
    tabLabelKey: "settings.tab.vault",
    sectionKey: "rules.sectionTitle",
    labelKey: "rules.fineRulesTitle",
    hintKey: "rules.fineRulesSummary",
    keywords: ["fine", "rules", "advanced", "精细", "规则", "高级"],
    expandGroup: "fineRules",
  },
  {
    id: "rules.streamDesc",
    tab: "vault",
    tabLabelKey: "settings.tab.vault",
    sectionKey: "rules.sectionTitle",
    labelKey: "rules.streamDescTitle",
    hintKey: "rules.streamDescHint",
    keywords: ["stream", "description", "manual", "瀑布流说明", "说明", "标记手动"],
    expandGroup: "fineRules",
  },
  {
    id: "rules.keywordRules",
    tab: "vault",
    tabLabelKey: "settings.tab.vault",
    sectionKey: "rules.sectionTitle",
    labelKey: "rules.keywordRulesTitle",
    hintKey: "rules.keywordRulesHint",
    keywords: ["keyword", "rule", "include", "exclude", "关键词", "规则", "包含", "排除"],
    expandGroup: "fineRules",
  },
  {
    id: "rules.advancedPrompt",
    tab: "vault",
    tabLabelKey: "settings.tab.vault",
    sectionKey: "rules.sectionTitle",
    labelKey: "rules.advancedPromptTitle",
    keywords: ["prompt", "custom", "instruction", "提示词", "自定义", "指令"],
    expandGroup: "fineRules",
  },

  // ── AI 模型（AI Models）────────────────────────────────────
  {
    id: "ai.apiProfiles",
    tab: "ai",
    tabLabelKey: "settings.tab.ai",
    sectionKey: "settings.models.apiSection",
    labelKey: "settings.models.apiSection",
    keywords: ["api", "key", "provider", "openai", "anthropic", "ollama", "deepseek", "url", "接口", "密钥", "服务商"],
  },
  {
    id: "ai.modelAssignment",
    tab: "ai",
    tabLabelKey: "settings.tab.ai",
    sectionKey: "settings.models.assignmentSection",
    labelKey: "settings.models.assignmentSection",
    hintKey: "settings.models.assignmentDesc",
    keywords: ["model", "assign", "recommended", "reset", "模型", "分配", "推荐配置", "恢复默认"],
  },
  {
    id: "ai.chatSlot",
    tab: "ai",
    tabLabelKey: "settings.tab.ai",
    sectionKey: "settings.models.assignmentSection",
    labelKey: "settings.models.chatSlotLabel",
    hintKey: "settings.models.chatSlotHint",
    keywords: ["llm", "chat", "gpt", "claude", "dialogue", "对话", "大语言模型", "整理", "问答"],
  },
  {
    id: "ai.embedSlot",
    tab: "ai",
    tabLabelKey: "settings.tab.ai",
    sectionKey: "settings.models.advancedEnginesTitle",
    labelKey: "settings.models.embedSlotLabel",
    hintKey: "settings.models.embedSlotHint",
    keywords: ["embedding", "embed", "vector", "onnx", "bge", "gemma", "qwen", "semantic", "向量", "语义搜索"],
    expandGroup: "advancedEngines",
  },
  {
    id: "ai.rerankSlot",
    tab: "ai",
    tabLabelKey: "settings.tab.ai",
    sectionKey: "settings.models.advancedEnginesTitle",
    labelKey: "settings.models.rerankSlotLabel",
    hintKey: "settings.models.rerankSlotHint",
    keywords: ["rerank", "rank", "precision", "重排", "精排", "问答"],
    expandGroup: "advancedEngines",
  },
  {
    id: "ai.asrSlot",
    tab: "ai",
    tabLabelKey: "settings.tab.ai",
    sectionKey: "settings.models.assignmentSection",
    labelKey: "settings.models.asrSlotLabel",
    hintKey: "settings.models.asrSlotHint",
    keywords: ["asr", "voice", "audio", "whisper", "speech", "transcript", "hotwords", "语音", "转写", "录音", "热词", "语种"],
  },
  {
    id: "ai.hfMirror",
    tab: "ai",
    tabLabelKey: "settings.tab.ai",
    sectionKey: "settings.models.advancedEnginesTitle",
    labelKey: "settings.ai.hfMirrorLabel",
    hintKey: "settings.ai.hfMirrorHint",
    keywords: ["mirror", "huggingface", "hf", "proxy", "download", "china", "镜像", "代理", "下载源", "国内"],
    expandGroup: "advancedEngines",
  },
  {
    id: "ai.modelCache",
    tab: "ai",
    tabLabelKey: "settings.tab.ai",
    sectionKey: "settings.models.advancedEnginesTitle",
    labelKey: "settings.eco.modelCacheTitle",
    keywords: ["cache", "models", "dir", "disk", "folder", "缓存", "模型目录", "路径"],
    expandGroup: "advancedEngines",
  },

  // ── 文档模板（Doc Templates）────────────────────────────────
  {
    id: "templates.defaultTemplate",
    tab: "templates",
    tabLabelKey: "settings.tab.templates",
    sectionKey: "settings.templates.defaultsSection",
    labelKey: "settings.voice.defaultTemplateLabel",
    hintKey: "settings.voice.defaultTemplateHint",
    keywords: ["template", "meeting", "default", "recording", "模板", "默认模板", "会议纪要", "录音"],
  },
  {
    id: "templates.writingStyle",
    tab: "templates",
    tabLabelKey: "settings.tab.templates",
    sectionKey: "settings.templates.defaultsSection",
    labelKey: "settings.voice.writingStyleLabel",
    hintKey: "settings.voice.writingStyleHint",
    keywords: ["style", "tone", "writing", "default", "文风", "写作风格", "语气"],
  },
  {
    id: "templates.library",
    tab: "templates",
    tabLabelKey: "settings.tab.templates",
    sectionKey: "settings.templates.manageSection",
    labelKey: "settings.templates.tabTemplates",
    keywords: ["template", "library", "distill", "create", "模板库", "提炼", "新建模板"],
    templatesSubTab: "templates",
  },
  {
    id: "templates.styles",
    tab: "templates",
    tabLabelKey: "settings.tab.templates",
    sectionKey: "settings.templates.manageSection",
    labelKey: "settings.templates.tabStyles",
    keywords: ["style", "library", "writing", "文风库", "写作风格"],
    templatesSubTab: "styles",
  },
  {
    id: "templates.memory",
    tab: "templates",
    tabLabelKey: "settings.tab.templates",
    sectionKey: "settings.templates.manageSection",
    labelKey: "settings.templates.tabMemory",
    keywords: ["memory", "learning", "preference", "habit", "ai记忆", "偏好", "习惯", "学习"],
    templatesSubTab: "memory",
  },

  // ── Agent 生态（Ecosystem）──────────────────────────────────
  {
    id: "eco.cli",
    tab: "ecosystem",
    tabLabelKey: "settings.tab.ecosystem",
    sectionKey: "settings.eco.sectionCli",
    labelKey: "settings.eco.cliTitle",
    keywords: ["cli", "terminal", "command", "mote", "命令行", "终端"],
  },
  {
    id: "eco.mcp",
    tab: "ecosystem",
    tabLabelKey: "settings.tab.ecosystem",
    sectionKey: "settings.eco.sectionMcp",
    labelKey: "settings.eco.sectionMcp",
    hintKey: "settings.eco.mcpHint",
    keywords: ["mcp", "server", "json", "agent", "claude", "cursor", "protocol", "协议"],
  },
  {
    id: "eco.skill",
    tab: "ecosystem",
    tabLabelKey: "settings.tab.ecosystem",
    sectionKey: "settings.eco.sectionSkill",
    labelKey: "settings.eco.skillTitle",
    keywords: ["skill", "agent", "install", "markdown", "技能", "安装"],
  },

  // ── 关于与更新（About & Updates）────────────────────────────
  {
    id: "about.versionUpdate",
    tab: "about",
    tabLabelKey: "settings.tab.about",
    sectionKey: "settings.tab.about",
    labelKey: "settings.about.checkNow",
    hintKey: "settings.about.tagline",
    keywords: ["update", "version", "upgrade", "check", "更新", "版本", "检查更新", "升级"],
  },
  {
    id: "about.autoCheck",
    tab: "about",
    tabLabelKey: "settings.tab.about",
    sectionKey: "settings.about.preferencesSection",
    labelKey: "settings.about.autoCheckLabel",
    hintKey: "settings.about.autoCheckHint",
    keywords: ["auto", "update", "check", "startup", "自动检查", "更新", "启动"],
  },
  {
    id: "about.channel",
    tab: "about",
    tabLabelKey: "settings.tab.about",
    sectionKey: "settings.about.preferencesSection",
    labelKey: "settings.about.channelLabel",
    keywords: ["channel", "source", "install", "in-app", "更新源", "渠道", "安装方式"],
  },
  {
    id: "about.repo",
    tab: "about",
    tabLabelKey: "settings.tab.about",
    sectionKey: "settings.about.resourcesSection",
    labelKey: "settings.about.repoLabel",
    hintKey: "settings.about.repoHint",
    keywords: ["github", "repo", "source", "issue", "仓库", "开源", "源码", "反馈"],
  },
  {
    id: "about.releases",
    tab: "about",
    tabLabelKey: "settings.tab.about",
    sectionKey: "settings.about.resourcesSection",
    labelKey: "settings.about.releasesLabel",
    hintKey: "settings.about.releasesHint",
    keywords: ["release", "changelog", "history", "发布", "更新日志", "历史版本"],
  },
  {
    id: "about.diagnostics",
    tab: "about",
    tabLabelKey: "settings.tab.about",
    sectionKey: "settings.about.resourcesSection",
    labelKey: "settings.about.diagnosticsLabel",
    hintKey: "settings.about.diagnosticsHint",
    keywords: ["diagnostics", "info", "debug", "copy", "platform", "环境", "诊断", "版本信息"],
  },
];

export function searchSettingsItems(
  rawQuery: string,
  t: (key: TranslationKey) => string,
  items: readonly SettingsSearchItem[] = SETTINGS_SEARCH_INDEX,
): SettingsSearchMatch[] {
  const normalized = rawQuery.trim().toLowerCase();
  if (!normalized) return [];

  const tokens = normalized.split(/\s+/).filter(Boolean);
  if (tokens.length === 0) return [];

  const results: Array<{ match: SettingsSearchMatch; index: number }> = [];

  items.forEach((item, index) => {
    const label = t(item.labelKey).toLowerCase();
    const hint = item.hintKey ? t(item.hintKey).toLowerCase() : "";
    const section = t(item.sectionKey).toLowerCase();
    const tabLabel = t(item.tabLabelKey).toLowerCase();
    const keywords = item.keywords.map((k) => k.toLowerCase());

    let score = 0;
    let allTokensMatched = true;

    for (const token of tokens) {
      let tokenScore = 0;
      if (label === token) tokenScore = 100;
      else if (label.startsWith(token)) tokenScore = 80;
      else if (label.includes(token)) tokenScore = 60;
      else if (keywords.some((k) => k === token)) tokenScore = 50;
      else if (keywords.some((k) => k.includes(token))) tokenScore = 40;
      else if (section.includes(token) || tabLabel.includes(token)) tokenScore = 25;
      else if (hint.includes(token)) tokenScore = 15;

      if (tokenScore === 0) {
        allTokensMatched = false;
        break;
      }
      score += tokenScore;
    }

    if (allTokensMatched) {
      results.push({ match: { item, score }, index });
    }
  });

  results.sort((a, b) => b.match.score - a.match.score || a.index - b.index);
  return results.map((r) => r.match);
}
