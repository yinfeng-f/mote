use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use chrono::Local;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::chunker::{extract_relevant_context, slice_chars};
use crate::embedder::Embedder;
use crate::error::{MoteError, Result};
use crate::frontmatter::validate_note_id;
use crate::index::{AskRecallCandidate, IndexDb};
use crate::llm::{ChatMessage, LlmClient};
use crate::organize::truncate_chars;
use crate::query_parser::purify_question_for_fts;
use crate::reranker::{RerankCandidate, RerankOptions, Reranker};
use crate::storage::write_atomic;
use crate::templates::{SUMMARY_END_MARKER, SUMMARY_START_MARKER};
use crate::tokenizer::tokenize_for_query;
use crate::vault::{retrieve_ask_plan, AskNotesExecutionOptions};

/// 单篇文档最多提炼的疑问数量（严控 LLM 与检索成本，保证高信噪比）
pub const MAX_EXTRACTED_QUESTIONS: usize = 5;
/// 每个问题送入 LLM 核验的最大历史证据条数
pub const MAX_EVIDENCE_PER_QUESTION: usize = 4;
/// 疑问抽取 / 答案合成的 LLM 超时时间（秒）
const INSIGHTS_LLM_TIMEOUT_SECS: u64 = 90;

/// 历史库核验结果三态
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InsightAnswerStatus {
    /// 历史笔记中有明确、可直接复用的标准答案或既有事实
    Answered,
    /// 历史笔记中有同类客户/项目的参考方案或间接经验（需用户核对适用性）
    Reference,
    /// 当前笔记库中未找到可靠依据
    NotFound,
}

/// 用户对单条联想结果的处置状态
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InsightDecision {
    #[default]
    Pending,
    Accepted,
    Ignored,
}

/// 单条历史笔记证据链（含更新时间与所属瀑布流，便于跨客户核实来源与时效）
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InsightCitation {
    pub note_id: String,
    pub title: String,
    #[serde(default)]
    pub topics: Vec<String>,
    pub updated_at: String,
    pub snippet: String,
    /// "body" | "transcript"
    #[serde(default = "default_source_kind")]
    pub source_kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heading_path: Option<String>,
}

fn default_source_kind() -> String {
    "body".to_string()
}

/// 单条文档疑问及其历史联想结果
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuestionInsightItem {
    pub id: String,
    pub question: String,
    pub original_excerpt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub section_heading: Option<String>,
    pub status: InsightAnswerStatus,
    #[serde(default)]
    pub answer: String,
    #[serde(default)]
    pub citations: Vec<InsightCitation>,
    #[serde(default)]
    pub decision: InsightDecision,
}

/// 整篇文档的疑问联想结果（持久化于 `.mote/question_insights/<note_id>.json`）
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DocumentQuestionInsights {
    pub note_id: String,
    pub content_hash: String,
    pub analyzed_at: String,
    pub total_questions: usize,
    pub answered_count: usize,
    pub items: Vec<QuestionInsightItem>,
}

/// 前端读取缓存时的快照（携带正文是否已变更的 `is_stale` 标记）
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuestionInsightsSnapshot {
    pub insights: Option<DocumentQuestionInsights>,
    pub is_stale: bool,
}

/// 第一步抽取出的文档疑问
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedQuestion {
    pub question: String,
    pub original_excerpt: String,
    pub section_heading: Option<String>,
}

/// 第二步阶段 A（SQLite 只读召回）的中间产物，可脱离 DB 连接传递给重排与合成阶段
#[derive(Debug, Clone)]
pub struct QuestionRetrievalPlan {
    pub extracted: ExtractedQuestion,
    pub candidates: Vec<AskRecallCandidate>,
}

/// 第二步阶段 B（重排与正文读取）后的证据包
#[derive(Debug, Clone)]
pub struct RetrievedEvidence {
    pub citation: InsightCitation,
    pub context_text: String,
}

#[derive(Debug, Clone)]
pub struct QuestionEvidenceBundle {
    pub index: usize,
    pub extracted: ExtractedQuestion,
    pub evidence: Vec<RetrievedEvidence>,
}

/// 提取文档中需要分析的目标文本：
/// 若存在 AI 纪要隔离区块（`<!-- mote:summary:start --> ... <!-- mote:summary:end -->`），
/// 优先仅分析该区块（聚焦刚生成的纪要）；否则分析完整正文。
pub fn extract_analysis_target(body: &str) -> (String, bool) {
    if let Some((start_idx, end_idx)) = find_summary_block_byte_range(body) {
        let inner = body[start_idx..end_idx].trim();
        if !inner.is_empty() {
            return (inner.to_string(), true);
        }
    }
    (body.trim().to_string(), false)
}

fn find_summary_block_byte_range(body: &str) -> Option<(usize, usize)> {
    let start_pos = body.find(SUMMARY_START_MARKER)?;
    let content_start = start_pos + SUMMARY_START_MARKER.len();
    let end_rel = body[content_start..].find(SUMMARY_END_MARKER)?;
    Some((content_start, content_start + end_rel))
}

/// 计算分析目标内容哈希（用于判断文档变更后侧车缓存是否过期）
pub fn compute_insights_content_hash(title: &str, body: &str) -> String {
    let (target, _) = extract_analysis_target(body);
    let mut hasher = Sha256::new();
    hasher.update(title.trim().as_bytes());
    hasher.update(b"\n---\n");
    hasher.update(target.as_bytes());
    let digest = hasher.finalize();
    digest.iter().map(|b| format!("{:02x}", b)).collect()
}

/// 侧车目录：`<vault>/.mote/question_insights`
pub fn insights_dir(vault_root: &Path) -> PathBuf {
    vault_root.join(".mote").join("question_insights")
}

fn insight_file_path(vault_root: &Path, note_id: &str) -> Result<PathBuf> {
    validate_note_id(note_id)?;
    Ok(insights_dir(vault_root).join(format!("{}.json", note_id)))
}

/// 读取指定笔记的侧车疑问联想缓存
pub fn load_question_insights(
    vault_root: &Path,
    note_id: &str,
) -> Result<Option<DocumentQuestionInsights>> {
    let path = insight_file_path(vault_root, note_id)?;
    if !path.exists() {
        return Ok(None);
    }
    let raw = fs::read_to_string(&path)?;
    match serde_json::from_str::<DocumentQuestionInsights>(&raw) {
        Ok(parsed) => Ok(Some(parsed)),
        Err(_) => Ok(None),
    }
}

/// 原子保存指定笔记的疑问联想结果至侧车文件
pub fn save_question_insights(
    vault_root: &Path,
    insights: &DocumentQuestionInsights,
) -> Result<()> {
    let path = insight_file_path(vault_root, &insights.note_id)?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let encoded = serde_json::to_string_pretty(insights)?;
    write_atomic(&path, encoded.as_bytes())
}

/// 删除指定笔记的疑问联想侧车缓存（如笔记彻底删除时调用）
pub fn purge_question_insights(vault_root: &Path, note_id: &str) -> Result<()> {
    let path = insight_file_path(vault_root, note_id)?;
    if path.exists() {
        let _ = fs::remove_file(path);
    }
    Ok(())
}

/// 更新单条联想项的处置状态（accepted / ignored）并落盘
pub fn update_question_insight_decision(
    vault_root: &Path,
    note_id: &str,
    item_id: &str,
    decision: InsightDecision,
) -> Result<DocumentQuestionInsights> {
    let mut insights = load_question_insights(vault_root, note_id)?.ok_or_else(|| {
        MoteError::NoteNotFound(format!("未找到笔记 {} 的文档疑问联想记录", note_id))
    })?;
    let mut found = false;
    for item in &mut insights.items {
        if item.id == item_id {
            item.decision = decision;
            found = true;
            break;
        }
    }
    if !found {
        return Err(MoteError::Config(format!(
            "未找到疑问条目 {}",
            item_id
        )));
    }
    save_question_insights(vault_root, &insights)?;
    Ok(insights)
}

// ============================================================================
// Step 1: 语义抽取文档中的真实疑问
// ============================================================================

/// 调用 LLM 识别文档中存在的真实疑问 / 待确认事实 / 跨场次可复用问题
pub fn extract_document_questions(
    llm: &LlmClient,
    title: &str,
    doc_text: &str,
) -> Result<Vec<ExtractedQuestion>> {
    let trimmed = doc_text.trim();
    if trimmed.chars().count() < 15 {
        return Ok(Vec::new());
    }

    let truncated_doc = truncate_chars(trimmed, 12_000);
    let system_prompt = concat!(
        "你是本地笔记应用 Mote 的文档疑问分析助手。\n",
        "你的任务是从当前会议纪要或文档中，精准识别出「文档里明确提及、但尚未定论或值得去历史笔记库核查参考的疑问」。\n\n",
        "【应当提取的疑问类型】\n",
        "1. 客户、参会方或作者在文档中明确提出的问题、顾虑、技术/产品/商务/合规疑问（如“是否支持私有化部署？”“API 并发上限是多少？”“国产化数据库适配情况待确认”）。\n",
        "2. 文档中标注了「待确认 / 待核实 / 需进一步了解 / 尚不清楚」且指向既有事实、产品能力、技术方案、行业经验或过往同类案例的疑点。\n",
        "3. 同一问题可能曾被其他客户问过，或在过往技术文档、FAQ、历史纪要中已有解法的问题。\n\n",
        "【严禁提取的噪音类型】\n",
        "- 纯行政日程与未来行动安排（如“下周三拉对齐会”“等对方确认签约时间”“会后发邮件跟进”）。\n",
        "- 文档模板中本场完全未提及的空白字段（不要臆测或脑补文档里没提到的内容）。\n",
        "- 文档内部当场已经给出了完整明确最终结论、毫无悬念的事项。\n\n",
        "【输出格式】\n",
        "严格输出一个合法 JSON 对象，不要输出任何额外解释或前后缀文字：\n",
        "{\n",
        "  \"questions\": [\n",
        "    {\n",
        "      \"question\": \"改写为脱离上下文也能独立检索的完整中文问句（简明精准）\",\n",
        "      \"original_excerpt\": \"逐字摘自原文中包含该疑问的一句短文或单行（用于精准定位回填位置，不要改写）\",\n",
        "      \"section_heading\": \"该疑问所属的 Markdown 标题文本（无则留空字符串）\"\n",
        "    }\n",
        "  ]\n",
        "}\n\n",
        "规则：最多输出 5 条最高价值的疑问；如果文档中没有任何需要核查的疑问，返回 {\"questions\": []}。"
    );

    let title_line = if title.trim().is_empty() {
        "（无标题）"
    } else {
        title.trim()
    };
    let user_prompt = format!(
        "当前文档标题：{}\n\n=== 文档正文 ===\n{}\n\n请严格按 JSON 格式提取文档中的疑问：",
        title_line, truncated_doc
    );

    let messages = vec![
        ChatMessage::system(system_prompt),
        ChatMessage::user(user_prompt),
    ];
    let raw = llm.chat_messages(&messages, 0.1, INSIGHTS_LLM_TIMEOUT_SECS)?;
    Ok(parse_extracted_questions_json(&raw))
}

/// 解析疑问抽取 JSON（容忍 markdown code fence、去重与上限裁剪）
pub fn parse_extracted_questions_json(raw: &str) -> Vec<ExtractedQuestion> {
    let Some(val) = parse_loose_json(raw) else {
        return Vec::new();
    };
    let arr_opt = val
        .get("questions")
        .and_then(|v| v.as_array())
        .or_else(|| val.as_array());
    let Some(arr) = arr_opt else {
        return Vec::new();
    };

    let mut out = Vec::new();
    let mut seen_q: HashSet<String> = HashSet::new();
    for item in arr {
        let question = item
            .get("question")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .unwrap_or_default()
            .to_string();
        if question.chars().count() < 4 {
            continue;
        }
        let norm_key = normalize_for_match(&question);
        if norm_key.is_empty() || !seen_q.insert(norm_key) {
            continue;
        }
        let original_excerpt = item
            .get("original_excerpt")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(question.as_str())
            .to_string();
        let section_heading = item
            .get("section_heading")
            .and_then(|v| v.as_str())
            .map(|s| s.trim().trim_start_matches('#').trim().to_string())
            .filter(|s| !s.is_empty());

        out.push(ExtractedQuestion {
            question,
            original_excerpt,
            section_heading,
        });
        if out.len() >= MAX_EXTRACTED_QUESTIONS {
            break;
        }
    }
    out
}

// ============================================================================
// Step 2: 全库跨流混合检索与精排（强制排除当前笔记自身）
// ============================================================================

/// 阶段 2A：在只读 SQLite 连接池内为所有问题执行全库跨流宽召回，并排除当前笔记自身
pub fn retrieve_evidence_plans(
    db: &IndexDb,
    current_note_id: &str,
    questions: &[ExtractedQuestion],
    embedder: &dyn Embedder,
    recall_limit: usize,
) -> Result<Vec<QuestionRetrievalPlan>> {
    let mut plans = Vec::with_capacity(questions.len());
    let effective_recall = recall_limit.clamp(8, 30);

    for q in questions {
        let opts = AskNotesExecutionOptions {
            limit: MAX_EVIDENCE_PER_QUESTION,
            recall_limit: effective_recall,
            topic_scope: None, // 全库跨瀑布流检索，支持跨客户/跨项目复用知识
            rerank_options: RerankOptions::default(),
            precomputed_query_vec: None,
            max_parents_per_note: 2,
        };
        let plan = retrieve_ask_plan(db, &q.question, &opts, embedder)?;
        let filtered: Vec<AskRecallCandidate> = plan
            .candidates
            .into_iter()
            .filter(|c| c.note.id != current_note_id)
            .collect();
        plans.push(QuestionRetrievalPlan {
            extracted: q.clone(),
            candidates: filtered,
        });
    }

    Ok(plans)
}

/// 阶段 2B：脱离数据库连接执行精排与磁盘正文抽取，为每个问题产出 Top-N 证据片段
pub fn build_evidence_bundles<FRead>(
    plans: Vec<QuestionRetrievalPlan>,
    reranker: &dyn Reranker,
    rerank_options: &RerankOptions,
    mut read_note_content: FRead,
) -> Result<Vec<QuestionEvidenceBundle>>
where
    FRead: FnMut(&str) -> Option<(String, String)>,
{
    let mut disk_cache: HashMap<String, Option<(String, String)>> = HashMap::new();
    let mut bundles = Vec::with_capacity(plans.len());

    for (q_idx, plan) in plans.into_iter().enumerate() {
        if plan.candidates.is_empty() {
            bundles.push(QuestionEvidenceBundle {
                index: q_idx,
                extracted: plan.extracted,
                evidence: Vec::new(),
            });
            continue;
        }

        let trimmed_q = plan.extracted.question.trim();
        let purified_q = purify_question_for_fts(trimmed_q);
        let query_tokens = tokenize_for_query(&purified_q);

        struct PreparedEvidence {
            citation: InsightCitation,
            context_text: String,
            rerank_cand: RerankCandidate,
        }

        let mut prepared: Vec<PreparedEvidence> = Vec::with_capacity(plan.candidates.len());

        for cand in plan.candidates {
            let live_pair = disk_cache
                .entry(cand.note.id.clone())
                .or_insert_with(|| read_note_content(&cand.note.id));
            let (body, transcript): (&str, &str) = match live_pair.as_ref() {
                Some((b, t)) => (b.as_str(), t.as_str()),
                None => (cand.body_raw.as_str(), cand.transcript_text.as_str()),
            };

            let (source_kind, heading_path, context_text, rerank_text, snippet) =
                if let Some(ref ch) = cand.chunk {
                    let is_transcript = ch.source_kind.eq_ignore_ascii_case("transcript");
                    let src = if is_transcript { transcript } else { body };
                    let parent_slice = slice_chars(src, ch.parent_start, ch.parent_end).trim();
                    let child_slice = slice_chars(src, ch.child_start, ch.child_end).trim();
                    let hp = (!ch.heading_path.trim().is_empty())
                        .then(|| ch.heading_path.trim().to_string());
                    if !parent_slice.is_empty() {
                        let sk = if is_transcript {
                            "transcript".to_string()
                        } else {
                            "body".to_string()
                        };
                        let core = if !child_slice.is_empty() {
                            child_slice
                        } else {
                            parent_slice
                        };
                        let rerank_body = match hp.as_deref() {
                            Some(h) => format!("[{} | {}]\n{}", cand.note.title, h, core),
                            None => format!("[{}]\n{}", cand.note.title, core),
                        };
                        let focused =
                            extract_relevant_context(core, "", trimmed_q, &query_tokens, 200);
                        let snip = if !focused.snippet.trim().is_empty() {
                            focused.snippet
                        } else {
                            truncate_chars(&core.replace('\n', " "), 180)
                        };
                        (
                            sk,
                            hp,
                            truncate_chars(parent_slice, 1100),
                            truncate_chars(&rerank_body, 750),
                            snip,
                        )
                    } else {
                        let ext = extract_relevant_context(
                            body,
                            transcript,
                            trimmed_q,
                            &query_tokens,
                            1100,
                        );
                        let snip = if ext.snippet.trim().is_empty() {
                            truncate_chars(&ext.text.replace('\n', " "), 180)
                        } else {
                            ext.snippet
                        };
                        (
                            ext.source_kind,
                            ext.heading_path,
                            ext.text.clone(),
                            truncate_chars(&ext.text, 700),
                            snip,
                        )
                    }
                } else {
                    let ext =
                        extract_relevant_context(body, transcript, trimmed_q, &query_tokens, 1100);
                    let snip = if ext.snippet.trim().is_empty() {
                        truncate_chars(&ext.text.replace('\n', " "), 180)
                    } else {
                        ext.snippet
                    };
                    (
                        ext.source_kind,
                        ext.heading_path,
                        ext.text.clone(),
                        truncate_chars(&ext.text, 700),
                        snip,
                    )
                };

            if context_text.trim().is_empty() {
                continue;
            }

            let citation = InsightCitation {
                note_id: cand.note.id.clone(),
                title: cand.note.title.clone(),
                topics: cand.note.topics.clone(),
                updated_at: cand.note.updated_at.to_rfc3339(),
                snippet,
                source_kind: source_kind.clone(),
                heading_path: heading_path.clone(),
            };

            let rerank_cand = RerankCandidate {
                id: cand.candidate_id,
                note_id: cand.note.id.clone(),
                text: rerank_text,
                title: cand.note.title,
                tags: cand.tags,
                dense_sim: (cand.dense_sim > 0.0).then_some(cand.dense_sim as f32),
                coarse_score: cand.recall_score,
                updated_at_ms: Some(cand.updated_at_ms),
                parent_idx: cand.chunk.as_ref().map(|ch| ch.parent_idx),
                source_kind: Some(source_kind),
                heading_path,
            };

            prepared.push(PreparedEvidence {
                citation,
                context_text,
                rerank_cand,
            });
        }

        let rerank_inputs: Vec<RerankCandidate> =
            prepared.iter().map(|p| p.rerank_cand.clone()).collect();
        let ranked = reranker
            .rerank(trimmed_q, &rerank_inputs, rerank_options)
            .unwrap_or_else(|_| {
                (0..prepared.len())
                    .map(|idx| crate::reranker::RerankResult {
                        index: idx,
                        id: prepared[idx].rerank_cand.id.clone(),
                        note_id: prepared[idx].rerank_cand.note_id.clone(),
                        score: prepared[idx].rerank_cand.coarse_score,
                        raw_score: None,
                    })
                    .collect()
            });

        // 同一篇来源笔记在同一问题下最多保留 2 条片段，总计最多 MAX_EVIDENCE_PER_QUESTION 条
        let mut per_note_count: HashMap<String, usize> = HashMap::new();
        let mut selected: Vec<RetrievedEvidence> = Vec::new();
        for rr in ranked {
            let Some(item) = prepared.get(rr.index) else {
                continue;
            };
            let cnt = per_note_count
                .entry(item.citation.note_id.clone())
                .or_insert(0);
            if *cnt >= 2 {
                continue;
            }
            *cnt += 1;
            selected.push(RetrievedEvidence {
                citation: item.citation.clone(),
                context_text: item.context_text.clone(),
            });
            if selected.len() >= MAX_EVIDENCE_PER_QUESTION {
                break;
            }
        }

        bundles.push(QuestionEvidenceBundle {
            index: q_idx,
            extracted: plan.extracted,
            evidence: selected,
        });
    }

    Ok(bundles)
}

// ============================================================================
// Step 3: 批量带证核验与参考答复合成（防幻觉 & 防跨客户串台）
// ============================================================================

/// 一次性将所有有召回证据的问题提交给 LLM 核验并生成带证据链的参考答复
pub fn synthesize_question_answers(
    llm: &LlmClient,
    doc_title: &str,
    bundles: &[QuestionEvidenceBundle],
) -> Result<Vec<QuestionInsightItem>> {
    if bundles.is_empty() {
        return Ok(Vec::new());
    }

    let with_evidence: Vec<&QuestionEvidenceBundle> = bundles
        .iter()
        .filter(|b| !b.evidence.is_empty())
        .collect();

    let mut synthesized_map: HashMap<usize, (InsightAnswerStatus, String, Vec<usize>)> =
        HashMap::new();

    if !with_evidence.is_empty() {
        let system_prompt = concat!(
            "你是本地笔记应用 Mote 的跨文档知识核验助手。\n",
            "你将收到若干个来自当前会议纪要的疑问，以及从用户个人历史笔记库中跨项目检索出的候选证据片段。\n",
            "请严格基于给定证据，逐一判断每个疑问在历史笔记中是否已有可复用的答案。\n\n",
            "【核心原则（必须严格遵守）】\n",
            "1. 绝不编造：只能依据给定证据作答。如果候选片段与问题无关、信息太模糊或无法得出有效结论，必须判定为 \"not_found\"。\n",
            "2. 三态分类：\n",
            "   - \"answered\"：历史证据中有明确、可直接复用的产品能力、技术指标、标准口径或既有定论。\n",
            "   - \"reference\"：历史证据来自其他客户或项目的同类经验、过往处理方式或间接线索，可供借鉴但需要用户结合当前场景核对适用性。\n",
            "   - \"not_found\"：证据无法支撑回答。\n",
            "3. 跨客户防串台：如果证据来自其他客户的会议记录，只提炼通用的方案、能力或处理思路，严禁把其他客户的私密报价、定制承诺或客户名称冒充为当前会议的事实。\n",
            "4. 精炼可回填：answer 需简明、专业、客观（1~3 句话，建议 20~140 字），适合直接作为「参考答复」插入原问题下一行；不要在 answer 开头重复写“参考答复：”或“根据笔记[1]”。\n",
            "5. 证据绑定：citation_indices 必须填写实际支撑该答复的证据编号数组（从 1 开始的整数）；若判定为 not_found，answer 留空字符串且 citation_indices 为 []。\n\n",
            "严格输出合法 JSON 对象，不要输出任何额外文字：\n",
            "{\n",
            "  \"results\": [\n",
            "    {\n",
            "      \"question_index\": 0,\n",
            "      \"status\": \"answered | reference | not_found\",\n",
            "      \"answer\": \"精炼客观的参考答复\",\n",
            "      \"citation_indices\": [1, 2]\n",
            "    }\n",
            "  ]\n",
            "}"
        );

        let mut user_buf = String::new();
        let title_str = if doc_title.trim().is_empty() {
            "（无标题）"
        } else {
            doc_title.trim()
        };
        user_buf.push_str(&format!("当前文档标题：{}\n\n", title_str));

        for bundle in &with_evidence {
            user_buf.push_str(&format!(
                "=== 问题 {} (question_index={}) ===\n",
                bundle.index + 1,
                bundle.index
            ));
            user_buf.push_str(&format!("问句：{}\n", bundle.extracted.question));
            user_buf.push_str(&format!(
                "原文摘录：{}\n",
                truncate_chars(&bundle.extracted.original_excerpt, 180)
            ));
            user_buf.push_str("候选历史证据：\n");
            for (e_idx, ev) in bundle.evidence.iter().enumerate() {
                let date_label = short_date_str(&ev.citation.updated_at);
                let topic_label = if ev.citation.topics.is_empty() {
                    String::new()
                } else {
                    format!(" | 瀑布流: {}", ev.citation.topics.join("/"))
                };
                let heading_label = match ev.citation.heading_path.as_deref() {
                    Some(h) if !h.is_empty() => format!(" | 章节: {}", h),
                    _ => String::new(),
                };
                let kind_label = if ev.citation.source_kind == "transcript" {
                    " | 逐字稿"
                } else {
                    ""
                };
                user_buf.push_str(&format!(
                    "[证据{}] 《{}》（更新于 {}{}{}{}）\n{}\n\n",
                    e_idx + 1,
                    ev.citation.title,
                    date_label,
                    topic_label,
                    heading_label,
                    kind_label,
                    truncate_chars(ev.context_text.trim(), 700)
                ));
            }
        }
        user_buf.push_str("请严格按 JSON 格式返回所有问题的核验结果：");

        let messages = vec![
            ChatMessage::system(system_prompt),
            ChatMessage::user(user_buf),
        ];
        let raw = llm.chat_messages(&messages, 0.1, INSIGHTS_LLM_TIMEOUT_SECS)?;
        synthesized_map = parse_synthesized_answers_json(&raw);
    }

    let mut items = Vec::with_capacity(bundles.len());
    for bundle in bundles {
        let item_id = format!("q-{}", bundle.index + 1);
        let (status, answer, citations) = match synthesized_map.get(&bundle.index) {
            Some((st, ans, indices)) if *st != InsightAnswerStatus::NotFound => {
                let cleaned_ans = clean_synthesized_answer(ans);
                let mut picked_citations: Vec<InsightCitation> = Vec::new();
                let mut seen_key: HashSet<(String, String)> = HashSet::new();
                for &one_based in indices {
                    if one_based >= 1 && one_based <= bundle.evidence.len() {
                        let c = &bundle.evidence[one_based - 1].citation;
                        let key = (c.note_id.clone(), c.snippet.clone());
                        if seen_key.insert(key) {
                            picked_citations.push(c.clone());
                        }
                    }
                }
                if cleaned_ans.is_empty() || picked_citations.is_empty() {
                    (InsightAnswerStatus::NotFound, String::new(), Vec::new())
                } else {
                    (*st, cleaned_ans, picked_citations)
                }
            }
            _ => (InsightAnswerStatus::NotFound, String::new(), Vec::new()),
        };

        items.push(QuestionInsightItem {
            id: item_id,
            question: bundle.extracted.question.clone(),
            original_excerpt: bundle.extracted.original_excerpt.clone(),
            section_heading: bundle.extracted.section_heading.clone(),
            status,
            answer,
            citations,
            decision: InsightDecision::Pending,
        });
    }

    Ok(items)
}

pub fn parse_synthesized_answers_json(
    raw: &str,
) -> HashMap<usize, (InsightAnswerStatus, String, Vec<usize>)> {
    let mut map = HashMap::new();
    let Some(val) = parse_loose_json(raw) else {
        return map;
    };
    let arr_opt = val
        .get("results")
        .and_then(|v| v.as_array())
        .or_else(|| val.as_array());
    let Some(arr) = arr_opt else {
        return map;
    };

    for entry in arr {
        let Some(q_idx) = entry
            .get("question_index")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
        else {
            continue;
        };
        let status_str = entry
            .get("status")
            .and_then(|v| v.as_str())
            .unwrap_or("not_found")
            .trim()
            .to_ascii_lowercase();
        let status = match status_str.as_str() {
            "answered" => InsightAnswerStatus::Answered,
            "reference" => InsightAnswerStatus::Reference,
            _ => InsightAnswerStatus::NotFound,
        };
        let answer = entry
            .get("answer")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .trim()
            .to_string();
        let citation_indices: Vec<usize> = entry
            .get("citation_indices")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|v| {
                        v.as_u64()
                            .map(|n| n as usize)
                            .or_else(|| v.as_str().and_then(|s| s.trim().parse::<usize>().ok()))
                    })
                    .collect()
            })
            .unwrap_or_default();

        map.insert(q_idx, (status, answer, citation_indices));
    }
    map
}

/// 组装完整的 `DocumentQuestionInsights`
pub fn build_document_question_insights(
    note_id: &str,
    title: &str,
    body: &str,
    items: Vec<QuestionInsightItem>,
) -> DocumentQuestionInsights {
    let total_questions = items.len();
    let answered_count = items
        .iter()
        .filter(|it| it.status != InsightAnswerStatus::NotFound && !it.answer.trim().is_empty())
        .count();
    DocumentQuestionInsights {
        note_id: note_id.to_string(),
        content_hash: compute_insights_content_hash(title, body),
        analyzed_at: Local::now().to_rfc3339(),
        total_questions,
        answered_count,
        items,
    }
}

// ============================================================================
// Step 4: 精准「问题下一行」Markdown 回填器（兼容列表 / 段落 / 表格 / Word 导出）
// ============================================================================

/// 将单条参考答复精准插入到文档中对应问题的下一行。
///
/// 返回 `(updated_body, inserted)`：
/// - `inserted == false` 表示已存在相同答复（幂等防重复）或答案为空；
/// - 优先在 `<!-- mote:summary:start --> ... <!-- mote:summary:end -->` 区间内定位，无区间则搜全文；
/// - 自适应列表项（缩进一级子列表）、普通段落（`>` 引用块）、Markdown 表格（紧跟表格结束后插引用块，防炸表）。
pub fn insert_insight_answer_into_body(
    body: &str,
    item: &QuestionInsightItem,
    prefix_label: &str,
) -> (String, bool) {
    let clean_answer = clean_synthesized_answer(&item.answer);
    if clean_answer.is_empty() {
        return (body.to_string(), false);
    }
    let label = if prefix_label.trim().is_empty() {
        "参考答复"
    } else {
        prefix_label.trim()
    };

    let has_trailing_newline = body.ends_with('\n');
    let mut lines: Vec<String> = body.lines().map(ToString::to_string).collect();

    if lines.is_empty() {
        let line = format!("> **{}**：{}", label, clean_answer);
        return (line, true);
    }

    // 确定优先搜索的行区间：有 summary 标记则限定在 summary 块内
    let (range_start, range_end) = find_summary_line_range(&lines).unwrap_or((0, lines.len()));

    // 1. 定位原问题所在行
    let matched_line = locate_question_line(
        &lines,
        range_start,
        range_end,
        &item.original_excerpt,
        &item.question,
        item.section_heading.as_deref(),
    )
    .or_else(|| {
        if range_start > 0 || range_end < lines.len() {
            locate_question_line(
                &lines,
                0,
                lines.len(),
                &item.original_excerpt,
                &item.question,
                item.section_heading.as_deref(),
            )
        } else {
            None
        }
    });

    // 2. 确定插入位置和自适应 Markdown 行
    let (insert_at, lines_to_insert) = if let Some(target_idx) = matched_line {
        let target_line = lines[target_idx].clone();
        if is_markdown_table_line(&target_line) {
            // 防炸表：向后跳到表格结束后的下一行
            let mut tbl_end = target_idx + 1;
            while tbl_end < lines.len() && is_markdown_table_line(&lines[tbl_end]) {
                tbl_end += 1;
            }
            if is_duplicate_answer_near(&lines, tbl_end, &clean_answer) {
                return (body.to_string(), false);
            }
            let topic_hint = truncate_chars(
                item.question.trim().trim_end_matches(['？', '?']),
                22,
            );
            let quote_line = format!("> **{}（{}）**：{}", label, topic_hint, clean_answer);
            let mut to_insert = Vec::new();
            if tbl_end > 0 && !lines[tbl_end - 1].trim().is_empty() {
                to_insert.push(String::new());
            }
            to_insert.push(quote_line);
            if tbl_end < lines.len() && !lines[tbl_end].trim().is_empty() {
                to_insert.push(String::new());
            }
            (tbl_end, to_insert)
        } else if let Some(list_indent) = detect_list_child_indent(&target_line) {
            // 列表项：下一行插入缩进一级的子列表项
            let insert_pos = target_idx + 1;
            if is_duplicate_answer_near(&lines, insert_pos, &clean_answer) {
                return (body.to_string(), false);
            }
            let child_line = format!("{}- **{}**：{}", list_indent, label, clean_answer);
            (insert_pos, vec![child_line])
        } else {
            // 普通段落 / 标题行：下一行插入引用块 >
            let insert_pos = target_idx + 1;
            if is_duplicate_answer_near(&lines, insert_pos, &clean_answer) {
                return (body.to_string(), false);
            }
            let quote_line = format!("> **{}**：{}", label, clean_answer);
            (insert_pos, vec![quote_line])
        }
    } else {
        // 兜底：插入到目标章节末尾或目标区块末尾
        let fallback_pos = find_section_end_line(
            &lines,
            range_start,
            range_end,
            item.section_heading.as_deref(),
        )
        .unwrap_or(range_end);
        if is_duplicate_answer_near(&lines, fallback_pos, &clean_answer) {
            return (body.to_string(), false);
        }
        let topic_hint = truncate_chars(
            item.question.trim().trim_end_matches(['？', '?']),
            26,
        );
        let quote_line = format!("> **{}（{}）**：{}", label, topic_hint, clean_answer);
        let mut to_insert = Vec::new();
        if fallback_pos > 0 && !lines[fallback_pos - 1].trim().is_empty() {
            to_insert.push(String::new());
        }
        to_insert.push(quote_line);
        (fallback_pos, to_insert)
    };

    let safe_pos = insert_at.min(lines.len());
    lines.splice(safe_pos..safe_pos, lines_to_insert);

    let mut out = lines.join("\n");
    if has_trailing_newline {
        out.push('\n');
    }
    (out, true)
}

fn find_summary_line_range(lines: &[String]) -> Option<(usize, usize)> {
    let start_line = lines.iter().position(|l| l.contains(SUMMARY_START_MARKER))?;
    let end_rel = lines[start_line + 1..]
        .iter()
        .position(|l| l.contains(SUMMARY_END_MARKER))?;
    let content_start = start_line + 1;
    let content_end = start_line + 1 + end_rel;
    if content_start < content_end {
        Some((content_start, content_end))
    } else {
        None
    }
}

fn locate_question_line(
    lines: &[String],
    start: usize,
    end: usize,
    excerpt: &str,
    question: &str,
    section_heading: Option<&str>,
) -> Option<usize> {
    if start >= end || end > lines.len() {
        return None;
    }

    let trimmed_excerpt = excerpt.trim();
    // 1. 精确子串匹配（跳过分隔行与纯注释行）
    if !trimmed_excerpt.is_empty() {
        let excerpt_first_line = trimmed_excerpt
            .lines()
            .map(str::trim)
            .find(|s| !s.is_empty())
            .unwrap_or(trimmed_excerpt);
        for idx in start..end {
            let line = lines[idx].trim();
            if is_ignorable_anchor_line(line) {
                continue;
            }
            if line.contains(excerpt_first_line) {
                return Some(idx);
            }
        }
    }

    // 2. 归一化空白与中英文标点后子串匹配
    let norm_excerpt = normalize_for_match(trimmed_excerpt);
    if norm_excerpt.chars().count() >= 4 {
        let mut best_sub: Option<(usize, usize)> = None;
        for idx in start..end {
            let line = lines[idx].trim();
            if is_ignorable_anchor_line(line) {
                continue;
            }
            let norm_line = normalize_for_match(line);
            if norm_line.is_empty() {
                continue;
            }
            if norm_line.contains(&norm_excerpt)
                || (norm_line.chars().count() >= 6 && norm_excerpt.contains(&norm_line))
            {
                let overlap_len = norm_line.chars().count().min(norm_excerpt.chars().count());
                if best_sub.map(|(_, l)| overlap_len > l).unwrap_or(true) {
                    best_sub = Some((idx, overlap_len));
                }
            }
        }
        if let Some((idx, _)) = best_sub {
            return Some(idx);
        }
    }

    // 3. 按章节优先的字符 bigram Dice 相似度匹配
    let (sec_start, sec_end) = find_section_line_range(lines, start, end, section_heading)
        .unwrap_or((start, end));

    let query_bg_excerpt = char_bigrams(&norm_excerpt);
    let query_bg_question = char_bigrams(&normalize_for_match(question));

    let score_range = |r_start: usize, r_end: usize| -> Option<(usize, f64)> {
        let mut best: Option<(usize, f64)> = None;
        for idx in r_start..r_end {
            let line = lines[idx].trim();
            if is_ignorable_anchor_line(line) || line.starts_with('#') {
                continue;
            }
            let norm_line = normalize_for_match(line);
            if norm_line.chars().count() < 4 {
                continue;
            }
            let line_bg = char_bigrams(&norm_line);
            let s1 = dice_similarity(&query_bg_excerpt, &line_bg);
            let s2 = dice_similarity(&query_bg_question, &line_bg);
            let score = s1.max(s2 * 0.92);
            if best.map(|(_, b)| score > b).unwrap_or(true) {
                best = Some((idx, score));
            }
        }
        best
    };

    if let Some((idx, score)) = score_range(sec_start, sec_end) {
        if score >= 0.35 {
            return Some(idx);
        }
    }
    if sec_start != start || sec_end != end {
        if let Some((idx, score)) = score_range(start, end) {
            if score >= 0.42 {
                return Some(idx);
            }
        }
    }

    None
}

fn find_section_line_range(
    lines: &[String],
    start: usize,
    end: usize,
    section_heading: Option<&str>,
) -> Option<(usize, usize)> {
    let heading = section_heading.map(str::trim).filter(|s| !s.is_empty())?;
    let norm_target = normalize_for_match(heading);
    if norm_target.is_empty() {
        return None;
    }

    let mut heading_idx = None;
    let mut heading_level = 0usize;
    for idx in start..end {
        let trimmed = lines[idx].trim();
        if let Some((lvl, text)) = parse_md_heading(trimmed) {
            let norm_h = normalize_for_match(text);
            if norm_h == norm_target
                || norm_h.contains(&norm_target)
                || norm_target.contains(&norm_h)
            {
                heading_idx = Some(idx);
                heading_level = lvl;
                break;
            }
        }
    }

    let h_idx = heading_idx?;
    let mut sec_end = end;
    for idx in (h_idx + 1)..end {
        if let Some((lvl, _)) = parse_md_heading(lines[idx].trim()) {
            if lvl <= heading_level {
                sec_end = idx;
                break;
            }
        }
    }
    Some((h_idx + 1, sec_end))
}

fn find_section_end_line(
    lines: &[String],
    start: usize,
    end: usize,
    section_heading: Option<&str>,
) -> Option<usize> {
    let (_, mut sec_end) = find_section_line_range(lines, start, end, section_heading)?;
    while sec_end > start && lines[sec_end - 1].trim().is_empty() {
        sec_end -= 1;
    }
    Some(sec_end)
}

fn parse_md_heading(trimmed: &str) -> Option<(usize, &str)> {
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    if hashes == 0 || hashes > 6 {
        return None;
    }
    let rest = trimmed[hashes..].trim();
    if rest.is_empty() {
        return None;
    }
    Some((hashes, rest))
}

fn is_ignorable_anchor_line(trimmed: &str) -> bool {
    trimmed.is_empty()
        || trimmed.starts_with("<!--")
        || trimmed.starts_with("```")
        || is_table_delimiter_line(trimmed)
}

fn is_markdown_table_line(raw: &str) -> bool {
    let t = raw.trim();
    if t.is_empty() || !t.contains('|') {
        return false;
    }
    t.starts_with('|') || t.ends_with('|') || t.matches('|').count() >= 2
}

fn is_table_delimiter_line(trimmed: &str) -> bool {
    if !trimmed.contains('|') || !trimmed.contains('-') {
        return false;
    }
    trimmed
        .chars()
        .all(|c| matches!(c, '|' | '-' | ':' | ' ' | '\t'))
}

/// 若给定行是 Markdown 列表项，返回其子列表项应当使用的缩进前缀
fn detect_list_child_indent(raw: &str) -> Option<String> {
    let leading_ws: String = raw
        .chars()
        .take_while(|c| *c == ' ' || *c == '\t')
        .collect();
    let rest = &raw[leading_ws.len()..];

    // 无序列表 / 任务列表：- / * / + 后跟空格
    if rest.starts_with("- ") || rest.starts_with("* ") || rest.starts_with("+ ") {
        return Some(format!("{}  ", leading_ws));
    }
    // 有序列表：1. / 12) 后跟空格
    let digit_len = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digit_len > 0 && digit_len <= 6 {
        let after = &rest[digit_len..];
        if after.starts_with(". ") || after.starts_with(") ") {
            return Some(format!("{}  ", leading_ws));
        }
    }
    None
}

fn is_duplicate_answer_near(lines: &[String], insert_pos: usize, clean_answer: &str) -> bool {
    let fingerprint = normalize_for_match(&truncate_chars(clean_answer, 28));
    if fingerprint.chars().count() < 6 {
        return false;
    }
    let check_end = (insert_pos + 3).min(lines.len());
    let check_start = insert_pos.saturating_sub(1);
    for line in &lines[check_start..check_end] {
        if normalize_for_match(line).contains(&fingerprint) {
            return true;
        }
    }
    false
}

// ============================================================================
// 通用文本与 JSON 辅助工具
// ============================================================================

fn parse_loose_json(raw: &str) -> Option<Value> {
    let trimmed = raw.trim();
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        return Some(v);
    }
    // 剥离 ```json ... ``` 或 ``` ... ``` 代码块
    if let Some(start) = trimmed.find("```") {
        let after_fence = &trimmed[start + 3..];
        let body_start = after_fence.find('\n').map(|i| i + 1).unwrap_or(0);
        let rest = &after_fence[body_start..];
        if let Some(end) = rest.rfind("```") {
            let candidate = rest[..end].trim();
            if let Ok(v) = serde_json::from_str::<Value>(candidate) {
                return Some(v);
            }
        }
    }
    // 兜底提取最外层 `{ ... }`
    let obj_start = trimmed.find('{')?;
    let obj_end = trimmed.rfind('}')?;
    if obj_end > obj_start {
        if let Ok(v) = serde_json::from_str::<Value>(&trimmed[obj_start..=obj_end]) {
            return Some(v);
        }
    }
    None
}

fn clean_synthesized_answer(raw: &str) -> String {
    let collapsed: Vec<&str> = raw
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let mut joined = collapsed.join(" ");
    for prefix in [
        "参考答复：",
        "参考答复:",
        "历史参考：",
        "历史参考:",
        "**参考答复**：",
        "**参考答复**:",
    ] {
        if let Some(rest) = joined.strip_prefix(prefix) {
            joined = rest.trim().to_string();
            break;
        }
    }
    joined.trim().to_string()
}

fn normalize_for_match(input: &str) -> String {
    input
        .chars()
        .filter(|c| c.is_alphanumeric() || ('\u{4e00}'..='\u{9fff}').contains(c))
        .flat_map(|c| c.to_lowercase())
        .collect()
}

fn char_bigrams(norm: &str) -> HashSet<(char, char)> {
    let chars: Vec<char> = norm.chars().collect();
    let mut set = HashSet::new();
    if chars.len() < 2 {
        return set;
    }
    for w in chars.windows(2) {
        set.insert((w[0], w[1]));
    }
    set
}

fn dice_similarity(a: &HashSet<(char, char)>, b: &HashSet<(char, char)>) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count();
    (2.0 * inter as f64) / ((a.len() + b.len()) as f64)
}

fn short_date_str(rfc3339: &str) -> &str {
    if rfc3339.len() >= 10 {
        &rfc3339[..10]
    } else {
        rfc3339
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn sample_item(excerpt: &str, question: &str, section: Option<&str>, answer: &str) -> QuestionInsightItem {
        QuestionInsightItem {
            id: "q-1".to_string(),
            question: question.to_string(),
            original_excerpt: excerpt.to_string(),
            section_heading: section.map(ToString::to_string),
            status: InsightAnswerStatus::Answered,
            answer: answer.to_string(),
            citations: vec![InsightCitation {
                note_id: "20260101-100000-abcd".to_string(),
                title: "产品私有化部署规范".to_string(),
                topics: vec!["技术方案".to_string()],
                updated_at: "2026-08-12T10:00:00+08:00".to_string(),
                snippet: "私有化部署最低需 8C16G 服务器".to_string(),
                source_kind: "body".to_string(),
                heading_path: Some("硬件配置".to_string()),
            }],
            decision: InsightDecision::Pending,
        }
    }

    #[test]
    fn parse_extracted_questions_handles_fence_dedup_and_limit() {
        let raw = r###"```json
{
  "questions": [
    {"question": "是否支持私有化部署？", "original_excerpt": "- 客户询问是否支持私有化部署（待确认）", "section_heading": "## 核心议题"},
    {"question": "是否支持私有化部署", "original_excerpt": "重复项", "section_heading": ""},
    {"question": "API 限流上限是多少？", "original_excerpt": "限流策略待核实", "section_heading": "技术细节"},
    {"question": "Q3", "original_excerpt": "短", "section_heading": ""},
    {"question": "国产化信创数据库适配清单是什么？", "original_excerpt": "是否支持达梦数据库", "section_heading": ""},
    {"question": "单点登录是否支持 SAML 2.0？", "original_excerpt": "SSO 协议待确认", "section_heading": ""},
    {"question": "数据备份保留周期默认几天？", "original_excerpt": "备份周期", "section_heading": ""},
    {"question": "第六条超出上限应被截断？", "original_excerpt": "第六条", "section_heading": ""}
  ]
}
```"###;
        let parsed = parse_extracted_questions_json(raw);
        assert_eq!(parsed.len(), 5);
        assert_eq!(parsed[0].question, "是否支持私有化部署？");
        assert_eq!(parsed[0].section_heading.as_deref(), Some("核心议题"));
        assert_eq!(parsed[1].question, "API 限流上限是多少？");
    }

    #[test]
    fn insert_into_list_item_adds_indented_child_and_is_idempotent() {
        let body = concat!(
            "<!-- mote:summary:start -->\n",
            "## 客户疑问\n",
            "- 客户询问是否支持私有化部署及最低配置？（待确认）\n",
            "- 下一步：安排 PoC 测试。\n",
            "<!-- mote:summary:end -->\n"
        );
        let item = sample_item(
            "客户询问是否支持私有化部署及最低配置",
            "是否支持私有化部署及最低配置？",
            Some("客户疑问"),
            "支持私有化部署，标准版最低需 8C16G 服务器。",
        );

        let (updated, inserted) = insert_insight_answer_into_body(body, &item, "参考答复");
        assert!(inserted);
        assert!(updated.contains(
            "- 客户询问是否支持私有化部署及最低配置？（待确认）\n  - **参考答复**：支持私有化部署，标准版最低需 8C16G 服务器。\n- 下一步：安排 PoC 测试。"
        ));

        // 幂等验证：再次采纳不会重复写入
        let (again, inserted_again) = insert_insight_answer_into_body(&updated, &item, "参考答复");
        assert!(!inserted_again);
        assert_eq!(again, updated);
    }

    #[test]
    fn insert_into_paragraph_adds_blockquote_below() {
        let body = "## 合规讨论\n\n客户关注是否支持国产化信创数据库适配。\n\n其余事项无异议。\n";
        let item = sample_item(
            "客户关注是否支持国产化信创数据库适配",
            "是否支持国产化信创数据库适配？",
            Some("合规讨论"),
            "已完成麒麟 OS 与达梦数据库适配。",
        );

        let (updated, inserted) = insert_insight_answer_into_body(body, &item, "参考答复");
        assert!(inserted);
        assert!(updated.contains(
            "客户关注是否支持国产化信创数据库适配。\n> **参考答复**：已完成麒麟 OS 与达梦数据库适配。"
        ));
    }

    #[test]
    fn insert_into_table_places_blockquote_after_table_without_breaking_it() {
        let body = concat!(
            "## 需求清单\n\n",
            "| 编号 | 客户疑问 | 状态 |\n",
            "| --- | --- | --- |\n",
            "| 1 | 是否支持 SAML 2.0 单点登录 | 待确认 |\n",
            "| 2 | 报表导出格式 | 已支持 |\n\n",
            "## 行动项\n"
        );
        let item = sample_item(
            "是否支持 SAML 2.0 单点登录",
            "是否支持 SAML 2.0 单点登录？",
            Some("需求清单"),
            "支持 OIDC 与 SAML 2.0，标准对接周期约 2 个工作日。",
        );

        let (updated, inserted) = insert_insight_answer_into_body(body, &item, "参考答复");
        assert!(inserted);
        // 表格两行必须仍然紧邻不被破坏
        assert!(updated.contains(
            "| 1 | 是否支持 SAML 2.0 单点登录 | 待确认 |\n| 2 | 报表导出格式 | 已支持 |\n\n> **参考答复（是否支持 SAML 2.0 单点登录）**：支持 OIDC 与 SAML 2.0，标准对接周期约 2 个工作日。"
        ));
    }

    #[test]
    fn sidecar_save_load_and_decision_update_roundtrip() {
        let dir = tempdir().unwrap();
        let note_id = "20261221-230000-test";
        let item = sample_item("私有化部署", "是否支持私有化部署？", None, "支持，最低 8C16G。");
        let insights = build_document_question_insights(note_id, "客户沟通", "是否支持私有化部署？", vec![item]);

        save_question_insights(dir.path(), &insights).unwrap();
        let loaded = load_question_insights(dir.path(), note_id).unwrap().unwrap();
        assert_eq!(loaded.total_questions, 1);
        assert_eq!(loaded.answered_count, 1);
        assert_eq!(loaded.items[0].decision, InsightDecision::Pending);

        let updated =
            update_question_insight_decision(dir.path(), note_id, "q-1", InsightDecision::Accepted)
                .unwrap();
        assert_eq!(updated.items[0].decision, InsightDecision::Accepted);
    }
}
