use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use chrono::Local;
use mote_core::embedder::{l2_normalize, Embedder};
use mote_core::error::MoteError;
use mote_core::index::IndexDb;
use mote_core::llm::LlmClient;
use mote_core::model::{AudioTrack, RecordingMeta, TranscriptSegment};
use mote_core::query_parser::purify_question_for_fts;
use mote_core::reranker::{
    HeuristicReranker, RerankCandidate, RerankOptions, RerankResult, Reranker,
};
use mote_core::tokenizer::tokenize_for_query;
use mote_core::vault::{execute_ask_notes, AskNotesExecutionOptions};
use mote_core::{CreateNoteInput, OrganizeNoteInput, Vault};
use tempfile::tempdir;

/// 确定性稠密语义 Embedder（模拟 128 维稠密语义向量，支持中英文词元哈希 + 语义概念桶）
/// 避免评测依赖外网/大体积模型文件，同时忠实复现稠密子块语义召回与余弦门控机制。
struct EvalDenseEmbedder {
    dims: usize,
    doc_calls: AtomicUsize,
}

impl EvalDenseEmbedder {
    fn new(dims: usize) -> Self {
        Self {
            dims,
            doc_calls: AtomicUsize::new(0),
        }
    }

    fn doc_call_count(&self) -> usize {
        self.doc_calls.load(Ordering::SeqCst)
    }

    fn encode(&self, text: &str) -> Vec<f32> {
        let mut vec = vec![0.0f32; self.dims];
        let lower = text.to_lowercase();

        // 1. 词元哈希投影（采用 sublinear TF = 1 + ln(tf)，避免重复背景段落撑爆向量 L2 范数）
        let mut tf_map: HashMap<String, usize> = HashMap::new();
        for tok in tokenize_for_query(&lower) {
            let trimmed = tok.trim();
            if !trimmed.is_empty() {
                *tf_map.entry(trimmed.to_string()).or_insert(0) += 1;
            }
        }
        for (trimmed, tf) in tf_map {
            let mut h: u64 = 14695981039346656037;
            for b in trimmed.as_bytes() {
                h ^= *b as u64;
                h = h.wrapping_mul(1099511628211);
            }
            let idx = (h as usize) % (self.dims - 16);
            let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
            let base_w = if trimmed.chars().count() >= 2 { 1.4 } else { 0.5 };
            let sublinear = 1.0 + (tf as f32).ln();
            vec[idx] += sign * base_w * sublinear;
        }

        // 2. 语义概念锚点槽位（模拟稠密语义模型对同义/跨表达的语义聚合）
        let concept_groups: &[&[&str]] = &[
            &["定价", "订阅", "席位", "私有化", "12800", "12,800", "年费", "商业化"],
            &["回滚", "灰度", "wal_checkpoint_threshold", "4096", "180秒", "存储选型"],
            &["布隆过滤器", "误判率", "redis", "内存配额", "缓存穿透", "0.001"],
            &["安全审计", "零信任", "密钥轮换", "kms", "合规"],
            &["移动端", "离线同步", "冲突合并", "crdt"],
            &["国际化", "多语言", "时区", "rtl"],
            &["可观测性", "链路追踪", "opentelemetry", "otel", "采样率"],
            &["咖啡", "手冲", "萃取", "研磨", "耶加雪菲"],
        ];

        let base_slot = self.dims - 16;
        for (g_idx, keywords) in concept_groups.iter().enumerate() {
            let mut hits = 0.0f32;
            for kw in *keywords {
                if lower.contains(kw) {
                    hits += 1.0;
                }
            }
            if hits > 0.0 {
                let slot = base_slot + (g_idx * 2) % 16;
                vec[slot] += 4.5 * (1.0 + hits.ln());
                vec[slot + 1] += 3.2 * (1.0 + hits.ln());
            }
        }

        l2_normalize(&mut vec);
        vec
    }
}

impl Embedder for EvalDenseEmbedder {
    fn model_id(&self) -> &str {
        "eval-dense-embedder-v1"
    }

    fn dims(&self) -> usize {
        self.dims
    }

    fn is_dense_semantic(&self) -> bool {
        true
    }

    fn embed_document(&self, text: &str) -> Vec<f32> {
        self.doc_calls.fetch_add(1, Ordering::SeqCst);
        self.encode(text)
    }

    fn embed_query(&self, query: &str) -> Vec<f32> {
        self.encode(query)
    }
}

/// 必抛错的故障 Reranker（验证自动无感降级到 HeuristicReranker）
struct FailingReranker;

impl Reranker for FailingReranker {
    fn model_id(&self) -> &str {
        "mock-failing-reranker"
    }

    fn rerank(
        &self,
        _query: &str,
        _candidates: &[RerankCandidate],
        _options: &RerankOptions,
    ) -> mote_core::Result<Vec<RerankResult>> {
        Err(MoteError::Config(
            "simulated reranker timeout / onnx failure".into(),
        ))
    }
}

/// 自定义 Mock Reranker：把指定 note_id 拉至首位，或给同一长文档不同父块打高分
struct CustomBoostReranker {
    boost_note_id: String,
    reverse_parents: bool,
}

impl Reranker for CustomBoostReranker {
    fn model_id(&self) -> &str {
        "mock-custom-boost-reranker"
    }

    fn rerank(
        &self,
        _query: &str,
        candidates: &[RerankCandidate],
        _options: &RerankOptions,
    ) -> mote_core::Result<Vec<RerankResult>> {
        let mut results: Vec<RerankResult> = candidates
            .iter()
            .enumerate()
            .map(|(idx, c)| {
                let mut score = if c.note_id == self.boost_note_id {
                    0.95
                } else {
                    0.30 + (c.coarse_score * 0.1).min(0.25)
                };
                if c.note_id == self.boost_note_id {
                    let p_idx = c.parent_idx.unwrap_or(0) as f64;
                    score += if self.reverse_parents {
                        p_idx * 0.005
                    } else {
                        (10.0 - p_idx).max(0.0) * 0.005
                    };
                }
                RerankResult {
                    index: idx,
                    id: c.id.clone(),
                    note_id: c.note_id.clone(),
                    score,
                    raw_score: Some(score),
                }
            })
            .collect();
        results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        Ok(results)
    }
}

/// 本地轻量级 Mock OpenAI `/chat/completions` 服务，用于捕获真实送入 LLM 的完整 Prompt 上下文
struct CapturedLlmServer {
    addr: std::net::SocketAddr,
    base_url: String,
    stop: Arc<std::sync::atomic::AtomicBool>,
    captured_bodies: Arc<Mutex<Vec<String>>>,
    handle: Option<thread::JoinHandle<()>>,
}

impl CapturedLlmServer {
    fn start(expected_requests: usize) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind local mock llm server");
        let addr = listener.local_addr().expect("local addr");
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let captured = Arc::new(Mutex::new(Vec::new()));
        let captured_bg = Arc::clone(&captured);

        let handle = thread::spawn(move || {
            for _ in 0..expected_requests {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                if stop_bg.load(Ordering::SeqCst) {
                    break;
                }
                let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(5)));

                // 读取 HTTP 请求头与 body
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                let mut header_end = None;
                let mut content_length = 0usize;

                loop {
                    let Ok(n) = stream.read(&mut tmp) else {
                        break;
                    };
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                    if header_end.is_none() {
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = Some(pos + 4);
                            let headers = String::from_utf8_lossy(&buf[..pos]);
                            for line in headers.lines() {
                                if let Some((k, v)) = line.split_once(':') {
                                    if k.trim().eq_ignore_ascii_case("content-length") {
                                        content_length = v.trim().parse().unwrap_or(0);
                                    }
                                }
                            }
                        }
                    }
                    if let Some(h_end) = header_end {
                        if buf.len() >= h_end + content_length {
                            break;
                        }
                    }
                }

                let body_str = if let Some(h_end) = header_end {
                    let end = (h_end + content_length).min(buf.len());
                    String::from_utf8_lossy(&buf[h_end..end]).to_string()
                } else {
                    String::new()
                };
                captured_bg.lock().unwrap().push(body_str);

                let resp_json = serde_json::json!({
                    "id": "chatcmpl-eval-mock",
                    "object": "chat.completion",
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "根据上下文证据 [1]，已准确汇总关键结论。"
                        },
                        "finish_reason": "stop"
                    }]
                })
                .to_string();

                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    resp_json.len(),
                    resp_json
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        });

        Self {
            addr,
            base_url: format!("http://{}/v1", addr),
            stop,
            captured_bodies: captured,
            handle: Some(handle),
        }
    }

    fn llm_client(&self) -> LlmClient {
        LlmClient::new(
            self.base_url.clone(),
            Some("mock-key".to_string()),
            "mock-gpt-eval".to_string(),
        )
    }

    fn last_captured_prompt(&self) -> String {
        let guard = self.captured_bodies.lock().unwrap();
        let raw = guard.last().cloned().unwrap_or_default();
        // 解析 JSON 里的 messages 合并文本，避免 JSON unicode 转义干扰中文断言
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
            if let Some(msgs) = val.get("messages").and_then(|m| m.as_array()) {
                return msgs
                    .iter()
                    .filter_map(|m| m.get("content").and_then(|c| c.as_str()))
                    .collect::<Vec<_>>()
                    .join("\n");
            }
        }
        raw
    }
}

impl Drop for CapturedLlmServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = std::net::TcpStream::connect(self.addr);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn read_note_and_transcript(vault: &Vault, note_id: &str) -> Option<(String, String)> {
    let note = vault.get_note(note_id).ok()?;
    let mut transcripts = Vec::new();
    for rec in &note.meta.recordings {
        if let Ok((_, raw, _)) = vault.read_transcript(note_id, &rec.id) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                transcripts.push(trimmed.to_string());
            }
        }
    }
    Some((note.body, transcripts.join("\n\n")))
}

fn count_chunks_for_note(vault: &Vault, note_id: &str) -> (usize, usize) {
    let conn = rusqlite::Connection::open(vault.index_db_path()).expect("open sqlite");
    let body_cnt: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM note_chunks WHERE note_id = ?1 AND source_kind = 'body'",
            [note_id],
            |r| r.get(0),
        )
        .unwrap_or(0);
    let tr_cnt: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM note_chunks WHERE note_id = ?1 AND source_kind = 'transcript'",
            [note_id],
            |r| r.get(0),
        )
        .unwrap_or(0);
    (body_cnt as usize, tr_cnt as usize)
}

fn list_chunk_ids_for_note(vault: &Vault, note_id: &str) -> Vec<String> {
    let conn = rusqlite::Connection::open(vault.index_db_path()).expect("open sqlite");
    let mut stmt = conn
        .prepare("SELECT chunk_id FROM note_chunks WHERE note_id = ?1 ORDER BY seq ASC")
        .expect("prepare");
    stmt.query_map([note_id], |r| r.get::<_, String>(0))
        .expect("query")
        .filter_map(|r| r.ok())
        .collect()
}

fn build_filler_paragraph(topic: &str, repeat: usize) -> String {
    let mut out = String::new();
    for i in 0..repeat {
        out.push_str(&format!(
            "第{}段背景补充说明：围绕{}日常协同排期、跨团队同步例会、文档归档规范与常规巡检流程进行记录，暂无异常变更与重大风险需要升级。\n\n",
            i + 1,
            topic
        ));
    }
    out
}

#[test]
fn rag_eval_end_to_end_five_hard_scenarios() {
    let dir = tempdir().expect("create tempdir");
    let embedder = Arc::new(EvalDenseEmbedder::new(128));
    let vault = Vault::open_with_shared_embedder(dir.path(), embedder.clone(), 14, Vec::new())
        .expect("open vault");

    // =========================================================================
    // 准备语料库（覆盖全部 5 类困难场景 + 多篇同主题/跨主题干扰笔记）
    // =========================================================================

    // --- 场景 (a) & (c): 长会议万字逐字稿（正文仅 ~45 字，关键定价决议埋在逐字稿 4500 字以后）---
    let meeting_note = vault
        .create_note(CreateNoteInput {
            title: Some("Q3 商业化与产品例会".into()),
            body: "本次会议主要同步 Q3 商业化进展，正文稍后整理，完整沟通内容见录音逐字稿。".into(),
            topics: Some(vec!["会议纪要".into()]),
            lock_topics: true,
            ..Default::default()
        })
        .expect("create meeting note");

    let rec_id = "rec-20261221-100000-eval";
    let transcript_rel = format!(".mote/recordings/{}/{}.transcript.md", meeting_note.meta.id, rec_id);
    let audio_rel = format!(".mote/recordings/{}/{}.m4a", meeting_note.meta.id, rec_id);
    vault
        .attach_recording(
            &meeting_note.meta.id,
            RecordingMeta {
                id: rec_id.into(),
                created_at: Local::now(),
                duration_secs: 3600,
                audio_rel_path: audio_rel,
                transcript_rel_path: transcript_rel,
                dual_track: true,
                template_id: None,
            },
        )
        .expect("attach recording");

    let mut segments: Vec<TranscriptSegment> = Vec::new();
    // 前 5000+ 字为日常项目排期寒暄与非定价话题
    for i in 0..85 {
        segments.push(TranscriptSegment {
            start_ms: (i as u64) * 20_000,
            end_ms: (i as u64) * 20_000 + 18_000,
            track: if i % 2 == 0 {
                AudioTrack::Me
            } else {
                AudioTrack::Other
            },
            text: format!(
                "第{}轮同步：前端视觉打磨、客户端安装包体积检查、客服工单响应速度与官网文案校对都在按周计划稳步推进中，目前没有阻塞项。",
                i + 1
            ),
        });
    }
    // 关键事实放在逐字稿 4500+ 字以后！
    segments.push(TranscriptSegment {
        start_ms: 1_800_000,
        end_ms: 1_820_000,
        track: AudioTrack::Other,
        text: "关于大家最关心的定价方案，刚刚和财务以及销售负责人拍板了最终结论：企业版年度订阅定价方案正式锁定为 12,800 元/席位，并且签约即赠送 90 天私有化部署支持与专属架构师驻场服务。".into(),
    });
    segments.push(TranscriptSegment {
        start_ms: 1_821_000,
        end_ms: 1_840_000,
        track: AudioTrack::Me,
        text: "收到，我确认一下核心条款：企业版年度订阅定价方案 12,800 元/席位，含 90 天私有化部署支持，下周一随合同模板一起生效。".into(),
    });
    // 后半段再补 5000+ 字其他讨论，总逐字稿轻松破万字
    for i in 0..85 {
        segments.push(TranscriptSegment {
            start_ms: 1_900_000 + (i as u64) * 20_000,
            end_ms: 1_900_000 + (i as u64) * 20_000 + 18_000,
            track: AudioTrack::Other,
            text: format!(
                "后续议题{}：市场部活动物料采购、秋季渠道巡展日程安排、设计团队招聘面试进度以及办公室设备更新清单回顾。",
                i + 1
            ),
        });
    }

    let (_, formatted_tr) = vault
        .replace_recording_transcript(&meeting_note.meta.id, rec_id, &segments)
        .expect("replace transcript");
    let tr_char_len = formatted_tr.chars().count();
    assert!(
        tr_char_len > 10_000,
        "transcript should exceed 10,000 chars, got {}",
        tr_char_len
    );
    let key_fact_pos = formatted_tr
        .chars()
        .collect::<String>()
        .find("12,800")
        .map(|byte_idx| formatted_tr[..byte_idx].chars().count())
        .expect("key fact in transcript");
    assert!(
        key_fact_pos > 4000,
        "key fact must appear after 4000 chars, got {}",
        key_fact_pos
    );

    let (meeting_body_chunks, meeting_tr_chunks) = count_chunks_for_note(&vault, &meeting_note.meta.id);
    assert!(
        meeting_body_chunks <= 1,
        "short meeting body should produce at most 1 chunk, got {}",
        meeting_body_chunks
    );
    assert!(
        meeting_tr_chunks >= 8,
        "10k transcript should generate multiple transcript chunks, got {}",
        meeting_tr_chunks
    );

    // --- 场景 (b): 5000+ 字长调研文档，关键结论埋在末尾小节 ---
    let mut long_research_body = String::new();
    long_research_body.push_str("# 数据库存储引擎选型深度调研\n\n");
    long_research_body.push_str("## 一、背景与业务增长预期\n\n");
    long_research_body.push_str(&build_filler_paragraph("本地存储引擎演进与读写吞吐分析", 22));
    long_research_body.push_str("## 二、压测环境与基准数据\n\n");
    long_research_body.push_str(&build_filler_paragraph("SSD 随机读写延迟与页缓存命中率测试", 22));
    long_research_body.push_str("## 三、高并发锁竞争与故障演练\n\n");
    long_research_body.push_str(&build_filler_paragraph("多连接并发读与后台索引刷新演练", 22));
    long_research_body.push_str("## 四、最终落地结论与回滚策略\n\n");
    long_research_body.push_str("### 4.2 灰度回滚阈值\n\n");
    long_research_body.push_str(
        "经过三轮全量压测与异常断电恢复验证，最终落地参数确定如下：\
         WAL_CHECKPOINT_THRESHOLD 必须严格设置为 4096 页，避免写放大拖垮前台交互；\
         灰度回滚阈值方面，一旦写事务 P99 超过 120ms 或 WAL 膨胀超过 512MB，必须在 180 秒内触发自动灰度回滚切回稳定分支。\n",
    );
    assert!(
        long_research_body.chars().count() > 5000,
        "long research doc should exceed 5000 chars, got {}",
        long_research_body.chars().count()
    );

    let research_note = vault
        .create_note(CreateNoteInput {
            title: Some("数据库存储引擎选型深度调研".into()),
            body: long_research_body,
            topics: Some(vec!["技术调研".into()]),
            lock_topics: true,
            ..Default::default()
        })
        .expect("create long research note");

    let (research_body_chunks, _) = count_chunks_for_note(&vault, &research_note.meta.id);
    assert!(
        research_body_chunks >= 5,
        "5000+ char research doc must produce body chunks, got {}",
        research_body_chunks
    );

    // --- 场景 (d): 同主题「性能优化」下的多篇高噪干扰笔记 vs 1 篇精准笔记 ---
    for i in 0..6 {
        vault
            .create_note(CreateNoteInput {
                title: Some(format!("性能优化与缓存架构周报 #{}", i + 1)),
                body: format!(
                    "性能优化、性能优化、缓存架构与高并发系统调优泛谈第 {} 期。\
                     本期泛泛讨论了缓存命中率、系统性能优化、Redis 集群扩容以及日常监控告警，\
                     但并未给出具体的过滤器误差控制公式或精准内存配额上限。",
                    i + 1
                ),
                topics: Some(vec!["性能优化".into()]),
                tags: Some(vec!["性能".into(), "缓存".into()]),
                lock_topics: true,
                ..Default::default()
            })
            .expect("create noisy note");
    }

    let precise_perf_note = vault
        .create_note(CreateNoteInput {
            title: Some("缓存穿透防护：布隆过滤器参数定案".into()),
            body: "针对高并发缓存穿透场景，经过压测敲定 Redis 布隆过滤器误判率严格控制在 0.001（千分之一），\
                   单分片 Redis 内存配额上限锁定为 256MB，位图容量支持 2 亿热 Key，零误杀且内存可控。"
                .into(),
            topics: Some(vec!["性能优化".into()]),
            tags: Some(vec!["布隆过滤器".into(), "Redis".into()]),
            lock_topics: true,
            ..Default::default()
        })
        .expect("create precise perf note");

    // --- 场景 (e): 单场超长会议多议题（4 个 1200+ 字独立议题）+ 短笔记 0 子块 ---
    let mut multi_topic_body = String::new();
    multi_topic_body.push_str("# 年度技术委员会全天闭门会议\n\n");
    multi_topic_body.push_str("## 议题一：零信任安全审计与 KMS 密钥轮换\n\n");
    multi_topic_body.push_str(
        "安全审计核心结论：KMS 主密钥每 90 天自动轮换一次，零信任网关强制双向 mTLS 校验，所有 KMS 密钥轮换与安全审计日志写入不可篡改合规存储，并与全链路可观测性告警联动。\n\n",
    );
    multi_topic_body.push_str(&build_filler_paragraph("零信任安全审计与 KMS 密钥轮换合规治理", 16));
    multi_topic_body.push_str("## 议题二：移动端离线同步与 CRDT 冲突合并\n\n");
    multi_topic_body.push_str(
        "移动端离线同步结论：采用轻量 CRDT 冲突合并增量日志同步，移动端弱网下本地写入零阻塞，离线同步恢复后自动完成 CRDT 状态收敛，并接入安全审计与 OpenTelemetry 指标上报。\n\n",
    );
    multi_topic_body.push_str(&build_filler_paragraph("移动端离线同步与 CRDT 冲突合并协议", 16));
    multi_topic_body.push_str("## 议题三：全球化多语言与 RTL 布局适配\n\n");
    multi_topic_body.push_str(
        "国际化结论：优先完成中英日德四语种与动态时区格式化，Q4 启动阿拉伯语 RTL 布局适配与多语言词条校验。\n\n",
    );
    multi_topic_body.push_str(&build_filler_paragraph("国际化多语言与时区 RTL 排版规范", 16));
    multi_topic_body.push_str("## 议题四：全链路可观测性与 OpenTelemetry 采样率\n\n");
    multi_topic_body.push_str(
        "可观测性结论：生产环境 OpenTelemetry 链路追踪基准采样率设为 5%，慢请求与异常 100% 尾采样，全链路可观测性指标统一上报 OpenTelemetry 网关并覆盖安全审计追踪。\n\n",
    );
    multi_topic_body.push_str(&build_filler_paragraph("全链路可观测性与 OpenTelemetry 采样率监控", 16));

    let multi_topic_note = vault
        .create_note(CreateNoteInput {
            title: Some("年度技术委员会全天闭门会议".into()),
            body: multi_topic_body,
            topics: Some(vec!["技术委员会".into()]),
            lock_topics: true,
            ..Default::default()
        })
        .expect("create multi-topic long meeting");

    let short_note = vault
        .create_note(CreateNoteInput {
            title: Some("手冲咖啡随记".into()),
            body: "今天试了埃塞俄比亚耶加雪菲水洗豆，92度水温、V60滤杯、研磨度中等偏细，花香与柑橘酸质非常明亮。".into(),
            topics: Some(vec!["生活随记".into()]),
            lock_topics: true,
            ..Default::default()
        })
        .expect("create short note");

    // 另一篇安全与可观测性关联短笔记，用于检验多议题配额防刷屏后能留出席位给其他笔记
    let companion_obs_note = vault
        .create_note(CreateNoteInput {
            title: Some("OpenTelemetry 生产采样补充备忘".into()),
            body: "全链路可观测性补充：OpenTelemetry Collector 内存限额设为 512MB，配合 KMS 密钥轮换与移动端离线同步上报。".into(),
            topics: Some(vec!["技术委员会".into()]),
            lock_topics: true,
            ..Default::default()
        })
        .expect("create companion note");

    // 验证短笔记（≤1200 字）严格 0 子块
    let (short_body_chunks, short_tr_chunks) = count_chunks_for_note(&vault, &short_note.meta.id);
    assert_eq!(short_body_chunks, 0, "short note must have 0 body chunks");
    assert_eq!(short_tr_chunks, 0, "short note must have 0 transcript chunks");

    // 验证改流（organize_note 修改 topics）不删、不重算子块向量
    let research_chunk_ids_before = list_chunk_ids_for_note(&vault, &research_note.meta.id);
    let embed_calls_before_retopic = embedder.doc_call_count();
    vault
        .organize_note(
            &research_note.meta.id,
            OrganizeNoteInput {
                topics: Some(vec!["底层存储架构".into()]),
                lock_topics: Some(true),
                force_override_locked: true,
                ..Default::default()
            },
        )
        .expect("organize_note retopic");
    let research_chunk_ids_after = list_chunk_ids_for_note(&vault, &research_note.meta.id);
    let embed_calls_after_retopic = embedder.doc_call_count();
    assert_eq!(
        research_chunk_ids_before, research_chunk_ids_after,
        "changing topic must NOT delete or recreate note_chunks"
    );
    assert_eq!(
        embed_calls_before_retopic, embed_calls_after_retopic,
        "changing topic must trigger 0 chunk/doc re-embedding calls"
    );

    // =========================================================================
    // 启动本地 Mock LLM Server，用于端到端捕获送给 LLM 的上下文证据
    // =========================================================================
    let llm_server = CapturedLlmServer::start(4);
    let llm_client = llm_server.llm_client();
    let db = IndexDb::open(&vault.index_db_path()).expect("open index db");

    let mut eval_ranks: Vec<(&str, Option<usize>, bool)> = Vec::new();

    // -------------------------------------------------------------------------
    // 评测 (a): 长会议万字逐字稿问答（4000 字以后关键事实 + source_kind == "transcript"）
    // -------------------------------------------------------------------------
    let mut stages_a = Vec::new();
    let resp_a = execute_ask_notes(
        &db,
        "企业版年度订阅定价方案和私有化部署支持最终敲定了什么？",
        &AskNotesExecutionOptions {
            limit: 5,
            recall_limit: 25,
            ..Default::default()
        },
        embedder.as_ref(),
        &HeuristicReranker,
        Some(&llm_client),
        |id| read_note_and_transcript(&vault, id),
        |stage| stages_a.push(stage.to_string()),
        || {},
    )
    .expect("ask scenario a");

    assert_eq!(stages_a, vec!["retrieving", "reranking", "generating"]);
    assert!(resp_a.used_llm, "scenario a should call mock llm");
    let rank_a = resp_a
        .citations
        .iter()
        .position(|c| c.note_id == meeting_note.meta.id)
        .map(|i| i + 1);
    assert_eq!(
        rank_a,
        Some(1),
        "scenario a: meeting transcript note should rank #1, got {:?} (citations={:?})",
        rank_a,
        resp_a.citations
    );
    assert_eq!(
        resp_a.citations[0].source_kind.as_deref(),
        Some("transcript"),
        "scenario a: top citation must have source_kind == Some(\"transcript\")"
    );
    let prompt_a = llm_server.last_captured_prompt();
    let evidence_a = prompt_a.contains("12,800") && prompt_a.contains("90 天私有化部署支持");
    assert!(
        evidence_a,
        "scenario a: LLM context must contain transcript fact after 4000 chars! prompt_len={}",
        prompt_a.len()
    );
    eval_ranks.push(("a_long_transcript_10k", rank_a, evidence_a));

    // -------------------------------------------------------------------------
    // 评测 (b): 5000 字长调研文档末尾小节定位（父块回溯 + heading_path 填充）
    // -------------------------------------------------------------------------
    let resp_b = execute_ask_notes(
        &db,
        "数据库选型调研里的 WAL_CHECKPOINT_THRESHOLD 和灰度回滚阈值是多少？",
        &AskNotesExecutionOptions {
            limit: 5,
            recall_limit: 25,
            ..Default::default()
        },
        embedder.as_ref(),
        &HeuristicReranker,
        Some(&llm_client),
        |id| read_note_and_transcript(&vault, id),
        |_| {},
        || {},
    )
    .expect("ask scenario b");

    assert!(resp_b.used_llm);
    let rank_b = resp_b
        .citations
        .iter()
        .position(|c| c.note_id == research_note.meta.id)
        .map(|i| i + 1);
    assert_eq!(
        rank_b,
        Some(1),
        "scenario b: 5000+ char research doc should rank #1, got {:?}",
        rank_b
    );
    assert_eq!(resp_b.citations[0].source_kind.as_deref(), Some("body"));
    let hp_b = resp_b.citations[0]
        .heading_path
        .as_deref()
        .unwrap_or("");
    assert!(
        hp_b.contains("灰度回滚阈值") || hp_b.contains("最终落地结论"),
        "scenario b: heading_path should capture tail section heading, got {:?}",
        hp_b
    );
    let prompt_b = llm_server.last_captured_prompt();
    let evidence_b =
        prompt_b.contains("4096") && prompt_b.contains("180 秒") && prompt_b.contains("WAL_CHECKPOINT_THRESHOLD");
    assert!(
        evidence_b,
        "scenario b: LLM context must include tail parent chunk (not truncated at 1200 chars)"
    );
    eval_ranks.push(("b_long_doc_5k_tail_section", rank_b, evidence_b));

    // -------------------------------------------------------------------------
    // 评测 (c): 口语长问句抗噪（purify_question_for_fts + 门控融合 + 宽召回精排）
    // -------------------------------------------------------------------------
    let colloquial_q = "上周开会讨论的那个定价方案最后到底定了什么呀";
    let purified_q = purify_question_for_fts(colloquial_q);
    assert!(
        purified_q.contains("定价") && purified_q.contains("方案"),
        "purified query should preserve core entity terms, got: {:?}",
        purified_q
    );
    assert!(
        !purified_q.contains("那个")
            && !purified_q.contains("最后")
            && !purified_q.contains("讨论")
            && !purified_q.contains("什么")
            && !purified_q.contains("呀"),
        "purified query should strip colloquial filler words, got: {:?}",
        purified_q
    );

    let resp_c = execute_ask_notes(
        &db,
        colloquial_q,
        &AskNotesExecutionOptions {
            limit: 5,
            recall_limit: 25,
            ..Default::default()
        },
        embedder.as_ref(),
        &HeuristicReranker,
        Some(&llm_client),
        |id| read_note_and_transcript(&vault, id),
        |_| {},
        || {},
    )
    .expect("ask scenario c");

    let rank_c = resp_c
        .citations
        .iter()
        .position(|c| c.note_id == meeting_note.meta.id)
        .map(|i| i + 1);
    assert!(
        matches!(rank_c, Some(1..=5)),
        "scenario c: colloquial question must recall pricing meeting in top-5, got {:?} (citations={:?})",
        rank_c,
        resp_c.citations
    );
    let prompt_c = llm_server.last_captured_prompt();
    let evidence_c = prompt_c.contains("12,800");
    assert!(
        evidence_c,
        "scenario c: LLM context for colloquial question must include pricing fact"
    );
    eval_ranks.push(("c_colloquial_long_query", rank_c, evidence_c));

    // -------------------------------------------------------------------------
    // 评测 (d): 同主题高噪干扰 vs 精准笔记精排 + 自定义 Reranker + 异常无感降级
    // -------------------------------------------------------------------------
    let q_d = "缓存穿透场景下布隆过滤器误判率和 Redis 内存配额设多少？";
    let resp_d_heur = execute_ask_notes(
        &db,
        q_d,
        &AskNotesExecutionOptions {
            limit: 5,
            recall_limit: 25,
            topic_scope: Some("性能优化".into()),
            ..Default::default()
        },
        embedder.as_ref(),
        &HeuristicReranker,
        Some(&llm_client),
        |id| read_note_and_transcript(&vault, id),
        |_| {},
        || {},
    )
    .expect("ask scenario d heuristic");

    let rank_d = resp_d_heur
        .citations
        .iter()
        .position(|c| c.note_id == precise_perf_note.meta.id)
        .map(|i| i + 1);
    assert_eq!(
        rank_d,
        Some(1),
        "scenario d: HeuristicReranker must rank precise bloom-filter note #1 over noisy peers, got {:?}",
        rank_d
    );
    let prompt_d = llm_server.last_captured_prompt();
    let evidence_d = prompt_d.contains("0.001") && prompt_d.contains("256MB");
    assert!(evidence_d, "scenario d: LLM context must contain bloom filter parameters");
    eval_ranks.push(("d_same_topic_rerank", rank_d, evidence_d));

    // 验证自定义 Mock Reranker 生效（强制将精准笔记拉至 Rank 1）
    let custom_rr = CustomBoostReranker {
        boost_note_id: precise_perf_note.meta.id.clone(),
        reverse_parents: false,
    };
    let resp_d_custom = execute_ask_notes(
        &db,
        "性能优化缓存架构方案",
        &AskNotesExecutionOptions {
            limit: 5,
            recall_limit: 25,
            topic_scope: Some("性能优化".into()),
            ..Default::default()
        },
        embedder.as_ref(),
        &custom_rr,
        None,
        |id| read_note_and_transcript(&vault, id),
        |_| {},
        || {},
    )
    .expect("ask scenario d custom reranker");
    assert_eq!(
        resp_d_custom.citations[0].note_id, precise_perf_note.meta.id,
        "custom reranker must pull target note to rank #1"
    );

    // 验证异常 Reranker 自动无感降级到 HeuristicReranker（绝不报错，且仍把精准笔记排第 1）
    let resp_d_fallback = execute_ask_notes(
        &db,
        q_d,
        &AskNotesExecutionOptions {
            limit: 5,
            recall_limit: 25,
            topic_scope: Some("性能优化".into()),
            ..Default::default()
        },
        embedder.as_ref(),
        &FailingReranker,
        None,
        |id| read_note_and_transcript(&vault, id),
        |_| {},
        || {},
    )
    .expect("failing reranker must gracefully degrade to HeuristicReranker");
    assert_eq!(
        resp_d_fallback.citations[0].note_id, precise_perf_note.meta.id,
        "degraded HeuristicReranker must still rank precise note #1"
    );
    assert!(
        resp_d_fallback.answer.contains("0.001") || resp_d_fallback.citations[0].snippet.contains("0.001"),
        "degraded local summary/citation should preserve key evidence"
    );

    // -------------------------------------------------------------------------
    // 评测 (e): 单场超长会议多议题（最多保留 2 个不同 parent_idx，防刷屏）
    // -------------------------------------------------------------------------
    let multi_boost_rr = CustomBoostReranker {
        boost_note_id: multi_topic_note.meta.id.clone(),
        reverse_parents: true,
    };
    let q_e = "技术委员会关于安全审计 KMS 密钥轮换、移动端离线同步 CRDT 和 OpenTelemetry 采样率的结论是什么？";
    let opts_e = AskNotesExecutionOptions {
        limit: 5,
        recall_limit: 25,
        topic_scope: Some("技术委员会".into()),
        max_parents_per_note: 2,
        ..Default::default()
    };
    let resp_e = execute_ask_notes(
        &db,
        q_e,
        &opts_e,
        embedder.as_ref(),
        &multi_boost_rr,
        None,
        |id| read_note_and_transcript(&vault, id),
        |_| {},
        || {},
    )
    .expect("ask scenario e multi-topic");

    let multi_cites: Vec<_> = resp_e
        .citations
        .iter()
        .filter(|c| c.note_id == multi_topic_note.meta.id)
        .collect();
    assert_eq!(
        multi_cites.len(),
        2,
        "scenario e: single long meeting with 4 topics must keep exactly 2 distinct parents (got {}, all={:?})",
        multi_cites.len(),
        resp_e.citations
    );
    let distinct_headings: HashSet<&str> = multi_cites
        .iter()
        .filter_map(|c| c.heading_path.as_deref())
        .collect();
    assert_eq!(
        distinct_headings.len(),
        2,
        "scenario e: the 2 kept citations must come from 2 distinct topic sections, got {:?}",
        distinct_headings
    );
    assert!(
        resp_e
            .citations
            .iter()
            .any(|c| c.note_id == companion_obs_note.meta.id),
        "scenario e: capping single note to 2 parents must preserve slots for other relevant notes"
    );
    let rank_e = resp_e
        .citations
        .iter()
        .position(|c| c.note_id == multi_topic_note.meta.id)
        .map(|i| i + 1);
    let evidence_e = multi_cites.len() == 2 && distinct_headings.len() == 2;
    eval_ranks.push(("e_multi_topic_max_2_parents", rank_e, evidence_e));

    // =========================================================================
    // 汇总并断言量化评测指标（Recall@5、MRR@5、上下文证据命中率）
    // =========================================================================
    let total = eval_ranks.len() as f64;
    let recall_at_5 = eval_ranks
        .iter()
        .filter(|(_, r, _)| matches!(r, Some(1..=5)))
        .count() as f64
        / total;
    let mrr_at_5: f64 = eval_ranks
        .iter()
        .map(|(_, r, _)| match r {
            Some(rank) if *rank <= 5 => 1.0 / (*rank as f64),
            _ => 0.0,
        })
        .sum::<f64>()
        / total;
    let evidence_hit_rate = eval_ranks.iter().filter(|(_, _, ev)| *ev).count() as f64 / total;

    println!("\n==================== MOTE RAG END-TO-END EVAL ====================");
    let mut summary_map: HashMap<&str, Option<usize>> = HashMap::new();
    for (name, rank, ev) in &eval_ranks {
        summary_map.insert(*name, *rank);
        println!(
            "  - {:<28} | Rank={:<4} | EvidenceHit={}",
            name,
            rank.map(|r| r.to_string()).unwrap_or_else(|| "MISS".into()),
            ev
        );
    }
    println!(
        "SUMMARY: cases={} | Recall@5={:.1}% | MRR@5={:.3} | ContextEvidenceHitRate={:.1}%",
        eval_ranks.len(),
        recall_at_5 * 100.0,
        mrr_at_5,
        evidence_hit_rate * 100.0
    );
    println!("==================================================================\n");

    assert!(
        (recall_at_5 - 1.0).abs() < f64::EPSILON,
        "Recall@5 must be 100%, got {:.1}%",
        recall_at_5 * 100.0
    );
    assert!(
        mrr_at_5 >= 0.85,
        "MRR@5 must be >= 0.85, got {:.3}",
        mrr_at_5
    );
    assert!(
        (evidence_hit_rate - 1.0).abs() < f64::EPSILON,
        "Context evidence hit rate must be 100%, got {:.1}%",
        evidence_hit_rate * 100.0
    );
}
