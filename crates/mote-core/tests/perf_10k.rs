use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use chrono::{Datelike, Local, TimeZone, Timelike};
use mote_core::embedder::{l2_normalize, Embedder, LocalLexicalEmbedder};
use mote_core::frontmatter::serialize_note_file;
use mote_core::model::{TaxonomyStore, TopicCorrection};
use mote_core::organize::{analyze_body, save_taxonomy_store};
use mote_core::storage::{sync_dir, write_atomic_fast};
use mote_core::{
    CreateNoteInput, NoteMeta, SearchMode, SearchQuery, StreamQuery, TitleSource, Vault,
};
use tempfile::tempdir;

/// 24 个中英文混合语义领域原型，确保万篇合成笔记具备真实多簇分布
const DOMAINS: &[(&str, &str, &[&str], &str)] = &[
    (
        "Rust 并发",
        "Rust Tokio async runtime mutex rwlock channel send sync lifetime borrow checker",
        &["rust", "concurrency"],
        "异步运行时、读写锁拆分与零拷贝通道吞吐量优化笔记",
    ),
    (
        "SQLite 索引",
        "SQLite WAL FTS5 BTree cursor pagination covering index query planner busy_timeout",
        &["sqlite", "database"],
        "游标分页、覆盖索引与复合主键避免全表扫描实测记录",
    ),
    (
        "Redis 缓存",
        "Redis cluster cache penetration avalanche bloom filter TTL eviction Lua script",
        &["redis", "cache"],
        "高并发缓存穿透布隆过滤器与热点 key 续期方案复盘",
    ),
    (
        "React 虚拟列表",
        "React virtualizer tanstack scrollMargin measureElement reflow layout thrashing Zustand",
        &["react", "frontend"],
        "万级瀑布流虚拟滚动动态高度测量与 selector 引用稳定优化",
    ),
    (
        "Kubernetes 编排",
        "Kubernetes pod deployment HPA ingress service mesh helm chart readiness probe",
        &["k8s", "devops"],
        "生产集群弹性伸缩探针配置与滚动发布零中断演练",
    ),
    (
        "Agent 工程",
        "LLM prompt engineering tool calling structured output context window evaluation agent",
        &["ai", "agent"],
        "多智能体协作工具调用协议与上下文压缩评测基准",
    ),
    (
        "语音识别 ASR",
        "ASR FunASR SenseVoice Silero VAD mel filterbank LFR CTC decode transcript",
        &["asr", "speech"],
        "端侧语音端点检测与双轨说话人去重逐字稿管线调优",
    ),
    (
        "音频信号 DSP",
        "PCM 16kHz FFT windowing resampling loudness normalization noise suppression echo cancellation",
        &["audio", "dsp"],
        "实时麦克风与系统回采电平计量及低延迟重采样算法",
    ),
    (
        "产品增长",
        "retention funnel onboarding activation cohort analysis north star metric experiment",
        &["product", "growth"],
        "新用户首日留存漏斗拆解与 A/B 实验显著性复盘",
    ),
    (
        "设计系统",
        "typography editorial grid patina spacing tokens dark mode contrast accessibility",
        &["design", "ui"],
        "杂志风时间流排版栅格、纸张氧化色阶与无障碍对比度规范",
    ),
    (
        "日本旅行",
        "Kyoto Tokyo Shinkansen ryokan ramen shrine itinerary subway pass autumn foliage",
        &["travel", "japan"],
        "关西京都寺庙红叶路线、新干线车票与温泉旅馆预约清单",
    ),
    (
        "手冲咖啡",
        "pour over V60 Gesha Ethiopia roast profile grind size bloom extraction TDS",
        &["coffee", "lifestyle"],
        "埃塞俄比亚水洗豆研磨度、闷蒸水温与萃取率风味记录",
    ),
    (
        "个人财务",
        "index fund ETF asset allocation rebalancing cashflow tax bracket emergency reserve",
        &["finance", "invest"],
        "宽基指数定投再平衡比例、现金流预算与年度资产盘点",
    ),
    (
        "电影剧作",
        "screenplay three act structure inciting incident midpoint montage cinematography pacing",
        &["cinema", "writing"],
        "三幕剧激励事件转折点与非线性剪辑节奏拉片分析",
    ),
    (
        "力量训练",
        "hypertrophy squat deadlift bench press progressive overload RPE protein recovery",
        &["fitness", "health"],
        "三大项渐进超负荷周期计划、核心稳定与睡眠恢复追踪",
    ),
    (
        "供应链库存",
        "inventory turnover safety stock lead time ERP warehouse SKU demand forecasting",
        &["supplychain", "ops"],
        "安全库存水位模型、供应商交期波动与仓库周转率改善",
    ),
    (
        "PostgreSQL 内核",
        "PostgreSQL MVCC vacuum autovacuum GIN index JSONB logical replication isolation",
        &["postgres", "database"],
        "事务隔离级别、膨胀表清理策略与逻辑复制槽监控",
    ),
    (
        "Tauri 桌面端",
        "Tauri IPC WebView2 WKWebView macOS notarization bundle updater filesystem watcher",
        &["tauri", "desktop"],
        "跨端原生桥接异步命令调度、FSEvents 去抖与签名打包",
    ),
    (
        "摄影光学",
        "aperture shutter ISO bokeh prime lens dynamic range RAW Lightroom color grading",
        &["photo", "camera"],
        "定焦大光圈人文街拍测光宽容度与暗部调色曲线",
    ),
    (
        "英语表达",
        "idiomatic phrasing concise prose active voice rhetorical transition essay revision",
        &["english", "writing"],
        "技术文档地道英文表达、主动语态精简与逻辑衔接句式",
    ),
    (
        "端侧量化推理",
        "ONNX Runtime INT8 quantization KV cache matmul SIMD NEON memory footprint batching",
        &["onnx", "ml"],
        "端侧模型量化内存水位协调、批处理吞吐与冷启动耗时",
    ),
    (
        "安全与加密",
        "TLS certificate zero trust threat model SHA256 Argon2 secret rotation audit log",
        &["security", "crypto"],
        "本地密钥轮换、路径穿越校验与零信任审计日志加固",
    ),
    (
        "开源维护",
        "semver changelog release workflow issue triage RFC governance contributor guide",
        &["opensource", "community"],
        "语义化版本发布流水线、RFC 提案评审与贡献者指引",
    ),
    (
        "认知科学阅读",
        "spaced repetition mental model evergreen note synthesis metacognition working memory",
        &["reading", "pkm"],
        "间隔重复记忆曲线、常青卡片综合提炼与心智模型笔记",
    ),
];

/// 模拟远端 HTTP Embedding：带真实 150ms 网络延迟且可统计同步/异步调用次数
struct MockRemoteEmbedder {
    dims: usize,
    latency: Duration,
    doc_calls: AtomicUsize,
    query_calls: AtomicUsize,
}

impl MockRemoteEmbedder {
    fn new(dims: usize, latency: Duration) -> Self {
        Self {
            dims,
            latency,
            doc_calls: AtomicUsize::new(0),
            query_calls: AtomicUsize::new(0),
        }
    }

    fn doc_call_count(&self) -> usize {
        self.doc_calls.load(Ordering::SeqCst)
    }

    fn compute_vec(&self, text: &str) -> Vec<f32> {
        let mut v = vec![0.0f32; self.dims];
        for (i, b) in text.as_bytes().iter().enumerate() {
            let idx = ((*b as usize).wrapping_mul(31) + i * 7) % self.dims;
            v[idx] += 1.0;
        }
        // 加入稳定基线特征保证相关文本余弦相似度高
        if text.contains("量子计算") || text.contains("quantum") {
            for slot in v.iter_mut().take(16) {
                *slot += 5.0;
            }
        }
        l2_normalize(&mut v);
        v
    }
}

impl Embedder for MockRemoteEmbedder {
    fn model_id(&self) -> &str {
        "mock-remote-embed-v1"
    }

    fn dims(&self) -> usize {
        self.dims
    }

    fn is_remote(&self) -> bool {
        true
    }

    fn is_dense_semantic(&self) -> bool {
        true
    }

    fn embed_document(&self, text: &str) -> Vec<f32> {
        self.doc_calls.fetch_add(1, Ordering::SeqCst);
        thread::sleep(self.latency);
        self.compute_vec(text)
    }

    fn embed_query(&self, query: &str) -> Vec<f32> {
        self.query_calls.fetch_add(1, Ordering::SeqCst);
        self.compute_vec(query)
    }
}

fn make_month_timestamp(months_ago: i32, day: u32, hour: u32, minute: u32, sec: u32) -> chrono::DateTime<Local> {
    let now = Local::now();
    let total_months = now.year() * 12 + (now.month() as i32 - 1) - months_ago;
    let year = total_months.div_euclid(12);
    let month = (total_months.rem_euclid(12) + 1) as u32;
    let clamped_day = day.min(28).max(1);
    Local
        .with_ymd_and_hms(year, month, clamped_day, hour % 24, minute % 60, sec % 60)
        .earliest()
        .unwrap_or(now)
}

#[test]
fn benchmark_10k_notes_end_to_end() {
    const TOTAL_NOTES: usize = 10_000;
    const LOCKED_NOTES: usize = 300;
    const CORRECTION_COUNT: usize = 200;
    const LOCKED_TOPIC: &str = "锁定专属流";

    let dir = tempdir().expect("create tempdir");
    let embedder: Arc<dyn Embedder> = Arc::new(LocalLexicalEmbedder::default());
    let vault = Vault::open_with_shared_embedder(dir.path(), embedder.clone(), 14, Vec::new())
        .expect("init vault");

    // 1. 批量生成 10,000 篇跨 24 个月的真实中英文合成笔记并写入磁盘
    let t_seed = Instant::now();
    let mut locked_ids: Vec<(String, u64)> = Vec::with_capacity(LOCKED_NOTES);
    let mut sample_note_id = String::new();

    for i in 0..TOTAL_NOTES {
        let domain_idx = i % DOMAINS.len();
        let (domain_zh, domain_en, domain_tags, domain_desc) = DOMAINS[domain_idx];
        let months_ago = (i % 24) as i32;
        let day = ((i / 24) % 28 + 1) as u32;
        let hour = ((i / 7) % 24) as u32;
        let minute = (i % 60) as u32;
        let sec = ((i * 13) % 60) as u32;
        let created_at = make_month_timestamp(months_ago, day, hour, minute, sec);
        let id = format!(
            "{:04}{:02}{:02}-{:02}{:02}{:02}-{:05}",
            created_at.year(),
            created_at.month(),
            created_at.day(),
            created_at.hour(),
            created_at.minute(),
            created_at.second(),
            i
        );
        if i == 500 {
            sample_note_id = id.clone();
        }

        let mut body = format!(
            "{} 实战笔记 #{}\n{}\n核心术语：{}。\n标签：#{} #{}\n",
            domain_zh, i, domain_desc, domain_en, domain_tags[0], domain_tags[1]
        );
        if i % 5 == 0 {
            body.push_str("\n- [ ] 跟进性能回归压测并记录关键指标\n");
        }
        if i % 7 == 0 {
            body.push_str("\n```rust\nlet score = dot_product(&a, &b);\n```\n");
        }
        if i % 11 == 0 {
            body.push_str("\n参考文档：https://example.com/mote/spec\n");
        }
        if i % 13 == 0 {
            body.push_str("\n![架构示意图](assets/diagram.png)\n");
        }

        let analysis = analyze_body(&body);
        let is_locked = i < LOCKED_NOTES;
        let initial_topics = if is_locked {
            vec![LOCKED_TOPIC.to_string()]
        } else {
            // 故意分配 72 个碎片化旧主题，确保 recluster 会真实重洗并合并收敛
            vec![format!("碎片主题-{:02}", i % 72)]
        };

        let meta = NoteMeta {
            id: id.clone(),
            title: analysis.auto_title,
            title_source: TitleSource::Auto,
            created_at,
            updated_at: created_at,
            deleted_at: None,
            version: 1,
            topics: initial_topics,
            topics_locked: is_locked,
            topic_sources: std::collections::BTreeMap::new(),
            note_kind: mote_core::NoteKind::Note,
            tags: analysis.inline_tags,
            summary: analysis.auto_summary,
            has_image: analysis.has_image,
            has_code: analysis.has_code,
            has_todo: analysis.has_todo,
            has_link: analysis.has_link,
            has_audio: false,
            recordings: Vec::new(),
        };

        if is_locked {
            locked_ids.push((id.clone(), meta.version));
        }

        let md = serialize_note_file(&meta, &body).expect("serialize note");
        write_atomic_fast(&vault.note_path(&id), md.as_bytes()).expect("write synthetic note");
    }
    sync_dir(&vault.notes_dir());
    let seed_disk_ms = t_seed.elapsed().as_secs_f64() * 1000.0;

    // 写入 200 条历史纠偏样本到 taxonomy.json
    let mut store = TaxonomyStore::default();
    for i in 0..CORRECTION_COUNT {
        let (domain_zh, domain_en, _, domain_desc) = DOMAINS[i % DOMAINS.len()];
        store.corrections.push(TopicCorrection {
            note_id: format!("corr-note-{:04}", i),
            sample_text: format!(
                "{} {} {} 历史纠偏样本 {}",
                domain_zh, domain_desc, domain_en, i
            ),
            topics: vec![domain_zh.to_string()],
            removed_topics: Vec::new(),
            recorded_at: Local::now(),
        });
    }
    save_taxonomy_store(&vault.taxonomy_path(), &store).expect("save taxonomy store");

    // 执行批量 reindex（每批 64 篇 + 单事务写入 + 向量矩阵构建）
    let t_reindex = Instant::now();
    let mut last_reindex_progress = (0usize, 0usize);
    let indexed = vault
        .reindex_with_progress(|done, total| {
            last_reindex_progress = (done, total);
        })
        .expect("reindex 10k notes");
    let reindex_ms = t_reindex.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(indexed, TOTAL_NOTES, "reindex should index all 10,000 notes");
    assert_eq!(last_reindex_progress, (TOTAL_NOTES, TOTAL_NOTES));

    println!("\n==================== MOTE 10,000 NOTES BENCHMARK ====================");
    println!(
        "[Setup] Seed 10k MD files: {:.1} ms | Batch Reindex 10k: {:.1} ms",
        seed_disk_ms, reindex_ms
    );

    // ------------------------------------------------------------------
    // a) 5 阶段分类体检 audit_classification（10,000 篇，纯只读分析）
    // ------------------------------------------------------------------
    let t_audit = Instant::now();
    let mut progress_stages: Vec<String> = Vec::new();
    let audit_cfg = mote_core::GlobalConfig::default();
    let audit_report = vault
        .audit_classification_with_progress(&audit_cfg, |p| {
            if progress_stages.last().map(|s| s.as_str()) != Some(p.stage.as_str()) {
                progress_stages.push(p.stage);
            }
        })
        .expect("audit 10k notes");
    let audit_ms = t_audit.elapsed().as_secs_f64() * 1000.0;

    assert_eq!(audit_report.summary.total_notes, TOTAL_NOTES);
    assert_eq!(audit_report.summary.locked_count, LOCKED_NOTES);
    assert!(
        progress_stages.iter().any(|s| s == "done"),
        "audit progress should emit done stage"
    );

    // 验证 300 篇锁定笔记 100% 未被修改（抽检磁盘 + 全量查索引）
    let locked_id_list: Vec<String> = locked_ids.iter().map(|(id, _)| id.clone()).collect();
    let locked_cards = vault
        .get_stream_cards_by_ids(&locked_id_list)
        .expect("load locked cards");
    assert_eq!(locked_cards.len(), LOCKED_NOTES);
    for card in &locked_cards {
        assert!(card.note.topics_locked, "locked flag must remain true");
        assert_eq!(
            card.note.topics,
            vec![LOCKED_TOPIC.to_string()],
            "locked note {} topics mutated!",
            card.note.id
        );
        assert_eq!(
            card.note.version, 1,
            "locked note {} version mutated!",
            card.note.id
        );
    }
    // 再抽检前 20 篇磁盘 Markdown 文件确认原文无损
    for (id, orig_ver) in locked_ids.iter().take(20) {
        let on_disk = vault.get_note(id).expect("read locked note from disk");
        assert_eq!(on_disk.meta.topics, vec![LOCKED_TOPIC.to_string()]);
        assert_eq!(on_disk.meta.version, *orig_ver);
        assert!(on_disk.meta.topics_locked);
    }

    let taxonomy = vault.list_taxonomy().expect("list taxonomy");
    let auto_topics: HashSet<String> = taxonomy
        .active_topics
        .iter()
        .chain(taxonomy.archived_topics.iter())
        .map(|t| t.name.clone())
        .filter(|name| name != LOCKED_TOPIC)
        .collect();
    let top_topic_count = auto_topics.len();
    println!(
        "[a] audit_classification (10k): {:.1} ms | total={} locked={} kept={} changes={} | topics={} | stages={:?}",
        audit_ms,
        audit_report.summary.total_notes,
        audit_report.summary.locked_count,
        audit_report.summary.kept_count,
        audit_report.changes.len(),
        top_topic_count,
        progress_stages
    );
    assert!(top_topic_count > 0, "expected non-empty topics");

    // 选一个有足够多笔记的自动主题用于后续过滤测试
    let hottest_topic = taxonomy
        .active_topics
        .iter()
        .chain(taxonomy.archived_topics.iter())
        .filter(|t| t.name != LOCKED_TOPIC)
        .max_by_key(|t| t.note_count)
        .expect("at least one auto topic")
        .name
        .clone();

    // ------------------------------------------------------------------
    // b) 瀑布流游标翻页 list_stream（首页 + topic/feature 过滤 + anchor_month 跳 20 个月前）
    // ------------------------------------------------------------------
    // 预热 SQLite 页缓存（一次轻量查询，模拟应用已打开）
    let _ = vault
        .list_stream(&StreamQuery {
            limit: Some(36),
            ..Default::default()
        })
        .expect("warmup list_stream");

    let t_page1 = Instant::now();
    let page1 = vault
        .list_stream(&StreamQuery {
            limit: Some(36),
            ..Default::default()
        })
        .expect("list_stream page1");
    let page1_ms = t_page1.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(page1.items.len(), 36);
    assert!(page1.has_more);
    assert!(!page1.has_newer);
    assert_eq!(page1.total_matched, TOTAL_NOTES);

    // 带 topic + has_todo 过滤的游标翻页
    let t_filter_p1 = Instant::now();
    let filtered_p1 = vault
        .list_stream(&StreamQuery {
            topic: Some(hottest_topic.clone()),
            has_todo: Some(true),
            limit: Some(36),
            ..Default::default()
        })
        .expect("filtered list_stream p1");
    let filter_p1_ms = t_filter_p1.elapsed().as_secs_f64() * 1000.0;
    assert!(!filtered_p1.items.is_empty());
    assert!(filtered_p1
        .items
        .iter()
        .all(|c| c.note.has_todo && c.note.topics.contains(&hottest_topic)));

    let t_filter_p2 = Instant::now();
    let filtered_p2 = vault
        .list_stream(&StreamQuery {
            topic: Some(hottest_topic.clone()),
            has_todo: Some(true),
            before_created_at: filtered_p1.next_cursor_created_at,
            before_id: filtered_p1.next_cursor_id.clone(),
            limit: Some(36),
            ..Default::default()
        })
        .expect("filtered list_stream p2");
    let filter_p2_ms = t_filter_p2.elapsed().as_secs_f64() * 1000.0;
    if filtered_p1.has_more {
        assert!(!filtered_p2.items.is_empty());
        assert_ne!(filtered_p1.items[0].note.id, filtered_p2.items[0].note.id);
    }

    // anchor_month 直跳 20 个月前
    let anchor_ts = make_month_timestamp(20, 15, 12, 0, 0);
    let anchor_month = format!("{:04}-{:02}", anchor_ts.year(), anchor_ts.month());
    let t_anchor = Instant::now();
    let anchor_page = vault
        .list_stream(&StreamQuery {
            anchor_month: Some(anchor_month.clone()),
            limit: Some(36),
            ..Default::default()
        })
        .expect("list_stream anchor_month 20 months ago");
    let anchor_ms = t_anchor.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(anchor_page.items.len(), 36);
    assert!(
        anchor_page.has_newer,
        "20 months ago anchor should have newer notes"
    );
    assert!(anchor_page.has_more);
    assert!(
        anchor_page.items[0]
            .note
            .created_at
            .format("%Y-%m")
            .to_string()
            == anchor_month,
        "first card should be in anchor_month {}, got {}",
        anchor_month,
        anchor_page.items[0].note.created_at.format("%Y-%m")
    );

    // 验证向上翻新页（after_created_at / after_id）
    let t_newer = Instant::now();
    let newer_page = vault
        .list_stream(&StreamQuery {
            after_created_at: anchor_page.prev_cursor_created_at,
            after_id: anchor_page.prev_cursor_id.clone(),
            limit: Some(36),
            ..Default::default()
        })
        .expect("list_stream newer page");
    let newer_ms = t_newer.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(newer_page.items.len(), 36);
    assert!(
        newer_page.items.last().unwrap().note.created_at
            >= anchor_page.items[0].note.created_at
    );

    println!(
        "[b] list_stream: page1={:.2} ms | topic+todo p1={:.2} ms p2={:.2} ms | anchor_month({})={:.2} ms | load_newer={:.2} ms (target < 15 ms)",
        page1_ms, filter_p1_ms, filter_p2_ms, anchor_month, anchor_ms, newer_ms
    );
    if !cfg!(debug_assertions) {
        assert!(page1_ms < 15.0, "page1 took {:.2} ms >= 15 ms", page1_ms);
        assert!(
            filter_p1_ms < 15.0,
            "filtered p1 took {:.2} ms >= 15 ms",
            filter_p1_ms
        );
        assert!(
            filter_p2_ms < 15.0,
            "filtered p2 took {:.2} ms >= 15 ms",
            filter_p2_ms
        );
        assert!(
            anchor_ms < 15.0,
            "anchor_month jump took {:.2} ms >= 15 ms",
            anchor_ms
        );
        assert!(
            newer_ms < 15.0,
            "load_newer took {:.2} ms >= 15 ms",
            newer_ms
        );
    }

    // ------------------------------------------------------------------
    // c) list_timeline_months 时间轴聚合（10,000 篇跨 24 个月）
    // ------------------------------------------------------------------
    let t_timeline = Instant::now();
    let months = vault
        .list_timeline_months(&StreamQuery::default())
        .expect("list_timeline_months");
    let timeline_ms = t_timeline.elapsed().as_secs_f64() * 1000.0;
    let total_in_timeline: usize = months.iter().map(|m| m.count).sum();
    println!(
        "[c] list_timeline_months: {:.2} ms | months={} total_notes={} (target < 15 ms)",
        timeline_ms,
        months.len(),
        total_in_timeline
    );
    assert_eq!(months.len(), 24);
    assert_eq!(total_in_timeline, TOTAL_NOTES);
    if !cfg!(debug_assertions) {
        assert!(
            timeline_ms < 15.0,
            "list_timeline_months took {:.2} ms >= 15 ms",
            timeline_ms
        );
    }

    // ------------------------------------------------------------------
    // d) 200 条纠偏样本下 create_note 耗时（目标 < 30ms）
    // ------------------------------------------------------------------
    // 首次创建会惰性构建并持久化 200 条纠偏向量缓存到 auxiliary_embeddings，记录冷/热两组耗时
    let t_create_cold = Instant::now();
    let cold_note = vault
        .create_note(CreateNoteInput {
            body: "Redis 缓存雪崩与布隆过滤器穿透防护方案复盘 #redis #cache".into(),
            ..Default::default()
        })
        .expect("create_note cold");
    let create_cold_ms = t_create_cold.elapsed().as_secs_f64() * 1000.0;
    assert!(!cold_note.meta.id.is_empty());

    let mut create_hot_times = Vec::with_capacity(10);
    for k in 0..10 {
        let (d_zh, d_en, d_tags, d_desc) = DOMAINS[k % DOMAINS.len()];
        let t = Instant::now();
        let n = vault
            .create_note(CreateNoteInput {
                body: format!(
                    "{} 新建零摩擦验证 #{}\n{}\n关键词：{}\n#{}",
                    d_zh, k, d_desc, d_en, d_tags[0]
                ),
                ..Default::default()
            })
            .expect("create_note hot");
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        assert!(!n.meta.id.is_empty());
        create_hot_times.push(ms);
    }
    let create_hot_avg =
        create_hot_times.iter().sum::<f64>() / create_hot_times.len() as f64;
    let create_hot_max = create_hot_times
        .iter()
        .cloned()
        .fold(0.0f64, f64::max);
    println!(
        "[d] create_note (200 corrections): cold={:.2} ms | hot_avg={:.2} ms hot_max={:.2} ms (target < 30 ms)",
        create_cold_ms, create_hot_avg, create_hot_max
    );
    if !cfg!(debug_assertions) {
        assert!(
            create_hot_avg < 30.0 && create_hot_max < 30.0,
            "create_note exceeded 30ms: avg={:.2}ms max={:.2}ms",
            create_hot_avg,
            create_hot_max
        );
    }

    // ------------------------------------------------------------------
    // e) FTS5 search_notes（keyword 与 hybrid 模式，目标 < 30ms）
    // ------------------------------------------------------------------
    let t_kw = Instant::now();
    let kw_hits = vault
        .search_notes(&SearchQuery {
            query: "布隆过滤器 缓存穿透".into(),
            mode: SearchMode::Keyword,
            limit: Some(20),
            ..Default::default()
        })
        .expect("search keyword");
    let kw_ms = t_kw.elapsed().as_secs_f64() * 1000.0;
    assert!(!kw_hits.is_empty(), "keyword search should return hits");
    assert!(
        kw_hits[0].snippet.contains("**"),
        "keyword hit should include highlight markers"
    );

    let t_hybrid = Instant::now();
    let hybrid_hits = vault
        .search_notes(&SearchQuery {
            query: "Rust Tokio 读写锁 异步".into(),
            mode: SearchMode::Hybrid,
            has_code: Some(true),
            limit: Some(20),
            ..Default::default()
        })
        .expect("search hybrid");
    let hybrid_ms = t_hybrid.elapsed().as_secs_f64() * 1000.0;
    assert!(!hybrid_hits.is_empty(), "hybrid search should return hits");
    assert!(hybrid_hits.iter().all(|h| h.note.has_code));

    println!(
        "[e] search_notes (10k): keyword={:.2} ms ({} hits) | hybrid+filter={:.2} ms ({} hits) (target < 30 ms)",
        kw_ms,
        kw_hits.len(),
        hybrid_ms,
        hybrid_hits.len()
    );
    if !cfg!(debug_assertions) {
        assert!(kw_ms < 30.0, "keyword search took {:.2} ms >= 30 ms", kw_ms);
        assert!(
            hybrid_ms < 30.0,
            "hybrid search took {:.2} ms >= 30 ms",
            hybrid_ms
        );
    }

    // ------------------------------------------------------------------
    // f) related_notes（常驻连续向量矩阵点积，目标 < 15ms）
    // ------------------------------------------------------------------
    let mut related_times = Vec::with_capacity(5);
    let mut related_count = 0usize;
    for offset in 0..5 {
        let target_id = if offset == 0 {
            sample_note_id.clone()
        } else {
            page1.items[offset * 3].note.id.clone()
        };
        let t_rel = Instant::now();
        let rel = vault
            .related_notes(&target_id, 8)
            .expect("related_notes");
        let ms = t_rel.elapsed().as_secs_f64() * 1000.0;
        assert!(!rel.is_empty(), "related_notes should find similar notes");
        related_count = rel.len();
        related_times.push(ms);
    }
    let rel_avg = related_times.iter().sum::<f64>() / related_times.len() as f64;
    let rel_max = related_times.iter().cloned().fold(0.0f64, f64::max);
    println!(
        "[f] related_notes (10k matrix dot): avg={:.2} ms max={:.2} ms (returned {} items, target < 15 ms)",
        rel_avg, rel_max, related_count
    );
    if !cfg!(debug_assertions) {
        assert!(
            rel_avg < 15.0 && rel_max < 15.0,
            "related_notes exceeded 15ms: avg={:.2}ms max={:.2}ms",
            rel_avg,
            rel_max
        );
    }

    // ------------------------------------------------------------------
    // g) 远端 Embedding 下 create_note_fast + backfill_note_embedding
    // ------------------------------------------------------------------
    let remote_dir = tempdir().expect("create remote tempdir");
    let mock_remote = Arc::new(MockRemoteEmbedder::new(256, Duration::from_millis(150)));
    assert!(mock_remote.is_remote());
    let remote_vault = Vault::open_with_shared_embedder(
        remote_dir.path(),
        mock_remote.clone(),
        14,
        vec!["量子研究".to_string()],
    )
    .expect("open remote vault");

    // 预先放一篇已补算向量的同主题笔记，供后续验证 related_notes 召回
    let (seed_remote, seed_needs_async) = remote_vault
        .create_note_fast(CreateNoteInput {
            body: "量子计算纠错码与超导比特相干时间实验记录 quantum error correction".into(),
            topics: Some(vec!["量子研究".into()]),
            lock_topics: true,
            ..Default::default()
        })
        .expect("create seed remote note");
    assert!(seed_needs_async);
    assert_eq!(
        mock_remote.doc_call_count(),
        0,
        "create_note_fast must make 0 remote embed calls synchronously"
    );
    assert!(remote_vault
        .backfill_note_embedding(&seed_remote.meta.id)
        .expect("backfill seed note"));
    let calls_after_seed_backfill = mock_remote.doc_call_count();
    assert!(calls_after_seed_backfill >= 1);

    // 测试新建零网络阻塞
    let t_fast = Instant::now();
    let (fast_note, needs_async) = remote_vault
        .create_note_fast(CreateNoteInput {
            body: "量子计算门保真度基准测试 quantum gate fidelity benchmark".into(),
            ..Default::default()
        })
        .expect("create_note_fast");
    let fast_ms = t_fast.elapsed().as_secs_f64() * 1000.0;
    assert!(needs_async, "remote embedder must set needs_async = true");
    assert_eq!(
        mock_remote.doc_call_count(),
        calls_after_seed_backfill,
        "create_note_fast must NOT invoke remote embedding synchronously"
    );
    assert!(
        fast_ms < 50.0,
        "create_note_fast blocked for {:.2} ms (simulated remote latency is 150 ms)",
        fast_ms
    );

    // 立即 FTS5 关键词搜得到
    let immediate_kw = remote_vault
        .search_notes(&SearchQuery {
            query: "保真度".into(),
            mode: SearchMode::Keyword,
            ..Default::default()
        })
        .expect("immediate keyword search after create_note_fast");
    assert_eq!(immediate_kw.len(), 1);
    assert_eq!(immediate_kw[0].note.id, fast_note.meta.id);

    // 后台补算向量并验证写入与召回
    let t_backfill = Instant::now();
    let backfilled = remote_vault
        .backfill_note_embedding(&fast_note.meta.id)
        .expect("backfill_note_embedding");
    let backfill_ms = t_backfill.elapsed().as_secs_f64() * 1000.0;
    assert!(backfilled, "backfill_note_embedding should succeed");
    assert!(
        mock_remote.doc_call_count() > calls_after_seed_backfill,
        "backfill_note_embedding should invoke remote embedder"
    );

    let related_after_backfill = remote_vault
        .related_notes(&fast_note.meta.id, 5)
        .expect("related_notes after backfill");
    assert!(
        related_after_backfill
            .iter()
            .any(|r| r.note.id == seed_remote.meta.id),
        "backfilled vector should recall related quantum note"
    );

    println!(
        "[g] remote create_note_fast: {:.2} ms (sync_net_calls=0, remote_latency=150ms) | backfill_note_embedding: {:.1} ms (recalled related={})",
        fast_ms,
        backfill_ms,
        related_after_backfill.len()
    );
    println!("=====================================================================\n");
}

#[test]
fn benchmark_10k_mixed_long_notes_and_chunks() {
    const TOTAL_NOTES: usize = 10_000;
    // 18% 长文/会议逐字稿（> 1200 字），82% 短笔记（≤ 1200 字）
    const LONG_NOTE_COUNT: usize = 1_800;

    let dir = tempdir().expect("create tempdir for mixed 10k benchmark");
    let embedder: Arc<dyn Embedder> = Arc::new(LocalLexicalEmbedder::default());
    let vault = Vault::open_with_shared_embedder(dir.path(), embedder.clone(), 14, Vec::new())
        .expect("init mixed vault");

    // 预生成不同长度段落模板，保证长笔记稳定超过 1200 字门槛（~1800~2800 字，约 5~7 子块/篇）
    let long_section_padding = "在真实大规模个人与团队知识库场景中，长篇调研文档与会议纪要往往包含背景同步、方案对比、指标验证与回滚策略等多个章节，通过父子块分层检索可确保末尾关键结论不被截头丢失。".repeat(7);

    let t_seed = Instant::now();
    let mut short_note_ids: Vec<String> = Vec::with_capacity(TOTAL_NOTES - LONG_NOTE_COUNT);
    let mut long_note_ids: Vec<String> = Vec::with_capacity(LONG_NOTE_COUNT);

    for i in 0..TOTAL_NOTES {
        let domain_idx = i % DOMAINS.len();
        let (domain_zh, domain_en, domain_tags, domain_desc) = DOMAINS[domain_idx];
        let months_ago = (i % 24) as i32;
        let day = ((i / 24) % 28 + 1) as u32;
        let hour = ((i / 7) % 24) as u32;
        let minute = (i % 60) as u32;
        let sec = ((i * 17) % 60) as u32;
        let created_at = make_month_timestamp(months_ago, day, hour, minute, sec);
        let id = format!(
            "{:04}{:02}{:02}-{:02}{:02}{:02}-m{:05}",
            created_at.year(),
            created_at.month(),
            created_at.day(),
            created_at.hour(),
            created_at.minute(),
            created_at.second(),
            i
        );

        let is_long = i < LONG_NOTE_COUNT;
        let body = if is_long {
            long_note_ids.push(id.clone());
            format!(
                "# {} 深度长文档 #{}\n\n## 一、背景与现状\n{}\n{}\n\n## 二、核心技术细节\n核心术语：{}。\n{}\n\n## 三、落地结论与参数\n最终结论编号 MOTE-LONG-{:05}：{}，标签 #{} #{}。\n",
                domain_zh,
                i,
                domain_desc,
                long_section_padding,
                domain_en,
                long_section_padding,
                i,
                domain_desc,
                domain_tags[0],
                domain_tags[1]
            )
        } else {
            short_note_ids.push(id.clone());
            format!(
                "{} 速记 #{}\n{}\n术语：{} #{} #{}",
                domain_zh, i, domain_desc, domain_en, domain_tags[0], domain_tags[1]
            )
        };

        let analysis = analyze_body(&body);
        let meta = NoteMeta {
            id: id.clone(),
            title: analysis.auto_title,
            title_source: TitleSource::Auto,
            created_at,
            updated_at: created_at,
            deleted_at: None,
            version: 1,
            topics: vec![domain_zh.to_string()],
            topics_locked: false,
            topic_sources: std::collections::BTreeMap::new(),
            note_kind: if is_long && i % 3 == 0 {
                mote_core::NoteKind::Meeting
            } else {
                mote_core::NoteKind::Note
            },
            tags: analysis.inline_tags,
            summary: analysis.auto_summary,
            has_image: analysis.has_image,
            has_code: analysis.has_code,
            has_todo: analysis.has_todo,
            has_link: analysis.has_link,
            has_audio: false,
            recordings: Vec::new(),
        };

        let md = serialize_note_file(&meta, &body).expect("serialize mixed note");
        write_atomic_fast(&vault.note_path(&id), md.as_bytes()).expect("write mixed note");
    }
    sync_dir(&vault.notes_dir());
    let seed_ms = t_seed.elapsed().as_secs_f64() * 1000.0;

    let t_reindex = Instant::now();
    let indexed = vault.reindex().expect("reindex 10k mixed vault");
    let reindex_ms = t_reindex.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(indexed, TOTAL_NOTES);

    // 1. 校验短笔记零子块写入 & 长文子块矩阵内存红线（目标 ≤ 40 MB）
    let db = mote_core::IndexDb::open(&vault.index_db_path()).expect("open mixed index db");
    db.ensure_chunk_vector_cache_loaded(embedder.model_id())
        .expect("load chunk vector cache");

    let (chunk_count, chunk_dims, distinct_chunk_notes, actual_mem_mb, est_768d_mem_mb) = {
        let cache = db.chunk_vector_cache();
        let guard = cache.read().unwrap();
        let n_chunks = guard.metas.len();
        let dims = guard.dims;
        let note_cnt = guard.note_to_rows.len();

        // 验证 8,200 篇短笔记全部零子块
        for sid in &short_note_ids {
            assert!(
                !guard.note_to_rows.contains_key(sid),
                "short note {} (<=1200 chars) must have 0 chunks!",
                sid
            );
        }
        // 验证全部 1,800 篇长文均有子块
        assert_eq!(
            note_cnt, LONG_NOTE_COUNT,
            "all {} long notes should have chunks, got {}",
            LONG_NOTE_COUNT, note_cnt
        );

        let vec_bytes = guard.vector_memory_bytes();
        let meta_bytes: usize = guard
            .metas
            .iter()
            .map(|m| {
                std::mem::size_of::<mote_core::index::ChunkMetaRow>()
                    + m.chunk_id.capacity()
                    + m.note_id.capacity()
                    + m.source_kind.capacity()
                    + m.heading_path.capacity()
            })
            .sum();
        let actual_mb = (vec_bytes + meta_bytes) as f64 / (1024.0 * 1024.0);
        // 同时按主流 768 维稠密模型（i8 标量量化 + 每行 4B scale）估算内存矩阵占用
        let est_768_bytes =
            n_chunks * (768 * std::mem::size_of::<i8>() + std::mem::size_of::<f32>()) + meta_bytes;
        let est_768_mb = est_768_bytes as f64 / (1024.0 * 1024.0);
        (n_chunks, dims, note_cnt, actual_mb, est_768_mb)
    };

    assert!(chunk_count >= LONG_NOTE_COUNT * 2);
    assert!(
        actual_mem_mb <= 40.0,
        "chunk matrix memory exceeded 40 MB budget: {:.2} MB",
        actual_mem_mb
    );
    assert!(
        est_768d_mem_mb <= 40.0,
        "estimated 768-dim chunk matrix memory exceeded 40 MB budget: {:.2} MB (chunks={})",
        est_768d_mem_mb,
        chunk_count
    );

    // 2. Cmd+K Hybrid 搜索 P95 延迟（30 轮多样化中英文查询，目标 ≤ 50ms）
    let queries = [
        "布隆过滤器 缓存穿透",
        "Rust Tokio 读写锁 异步",
        "SQLite WAL 覆盖索引",
        "Kubernetes 滚动发布 探针",
        "React 虚拟列表 滚动",
        "FunASR SenseVoice 双轨逐字稿",
        "手冲咖啡 耶加雪菲 萃取率",
        "ONNX Runtime INT8 量化内存",
        "PostgreSQL MVCC 膨胀清理",
        "Tauri WKWebView IPC 桥接",
        "MOTE-LONG-00420 落地结论",
        "零信任 密钥轮换 审计日志",
        "京都 红叶 新干线 温泉旅馆",
        "宽基指数 再平衡 现金流",
        "三幕剧 激励事件 非线性剪辑",
    ];

    // 预热一次，确保向量缓存与 SQLite 页缓存就绪
    let _ = vault
        .search_notes(&SearchQuery {
            query: queries[0].into(),
            mode: SearchMode::Hybrid,
            limit: Some(20),
            ..Default::default()
        })
        .expect("warmup hybrid search");

    let mut hybrid_latencies_ms: Vec<f64> = Vec::with_capacity(queries.len() * 2);
    for round in 0..2 {
        for q in &queries {
            let t = Instant::now();
            let hits = vault
                .search_notes(&SearchQuery {
                    query: (*q).into(),
                    mode: SearchMode::Hybrid,
                    limit: Some(20),
                    ..Default::default()
                })
                .expect("hybrid search in 10k mixed vault");
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            assert!(!hits.is_empty(), "query {:?} round {} returned 0 hits", q, round);
            hybrid_latencies_ms.push(ms);
        }
    }
    hybrid_latencies_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = hybrid_latencies_ms[hybrid_latencies_ms.len() / 2];
    let p95_idx = ((hybrid_latencies_ms.len() as f64) * 0.95).ceil() as usize - 1;
    let p95 = hybrid_latencies_ms[p95_idx.min(hybrid_latencies_ms.len() - 1)];
    let max_ms = *hybrid_latencies_ms.last().unwrap();

    println!("\n============ MOTE 10,000 MIXED NOTES (18% LONG) BENCHMARK ============");
    println!(
        "[Setup] Seed 10k mixed (8200 short + 1800 long): {:.1} ms | Reindex: {:.1} ms",
        seed_ms, reindex_ms
    );
    println!(
        "[Chunks] long_notes_with_chunks={} | short_notes_chunks=0 | total_chunks={} | dims={} | actual_mem={:.2} MB | est_768d_mem={:.2} MB (budget <= 40 MB)",
        distinct_chunk_notes, chunk_count, chunk_dims, actual_mem_mb, est_768d_mem_mb
    );
    println!(
        "[Cmd+K Hybrid (30 queries)] P50={:.2} ms | P95={:.2} ms | Max={:.2} ms (target P95 <= 50 ms)",
        p50, p95, max_ms
    );
    println!("======================================================================\n");

    if !cfg!(debug_assertions) {
        assert!(
            p95 <= 50.0,
            "Cmd+K Hybrid search P95 exceeded 50 ms target: {:.2} ms",
            p95
        );
    }
}
