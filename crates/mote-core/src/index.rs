use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use chrono::{DateTime, Datelike, Duration, Local, NaiveDate, TimeZone};
use rusqlite::{params, params_from_iter, types::Value, Connection, OpenFlags, OptionalExtension};

use crate::embedder::{
    decode_vector_i8_into, decode_vector_i8_mrl_into, decode_vector_le, dequantize_vector_i8,
    dot_product_i8_scaled, encode_vector_i8, hybrid_fuse_gated, l2_normalize, quantize_vector_i8,
    quantize_vector_i8_into, truncate_mrl_and_normalize, Embedder,
};
use crate::error::{MoteError, Result};
use crate::model::{
    effective_topic_source, ListNotesFilter, MatchKind, NoteKind, NoteMeta, NoteSummary,
    RelatedNote, RelatedNotesResult, SearchHit, SearchMode, SearchQuery, StreamCard,
    StreamExplorerData, StreamExplorerNode, StreamPage, StreamQuery, TaxonomyOverview,
    TimelineElevationPoint, TimelineMonth, TitleSource, TopicInfo, TopicSource,
};
use crate::organize::{is_placeholder_topic, truncate_chars};
use crate::storage::sha256_hex;
use crate::tokenizer::{tokenize_for_index, tokenize_for_query};

/// 单飞加载锁：避免只读连接池并发失效时多个线程同时全量扫描 `note_embeddings` 引发缓存击穿
static VECTOR_CACHE_LOAD_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
/// 子块向量缓存独立单飞加载锁（与整篇向量缓存解耦，杜绝互斥等待）
static CHUNK_VECTOR_CACHE_LOAD_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

fn vector_cache_load_lock() -> &'static Mutex<()> {
    VECTOR_CACHE_LOAD_LOCK.get_or_init(|| Mutex::new(()))
}

fn chunk_vector_cache_load_lock() -> &'static Mutex<()> {
    CHUNK_VECTOR_CACHE_LOAD_LOCK.get_or_init(|| Mutex::new(()))
}

const MAX_AUX_VECTOR_CACHE_ENTRIES: usize = 4096;
const MAX_FTS_QUERY_TOKENS: usize = 32;
const MAX_INCREMENTAL_VEC_REV_GAP: i64 = 256;

#[inline]
fn is_user_managed_topic(
    topic: &str,
    topic_sources: &BTreeMap<String, TopicSource>,
    topics_locked: bool,
) -> i64 {
    matches!(
        effective_topic_source(topic, topic_sources, topics_locked),
        TopicSource::Manual | TopicSource::Imported
    ) as i64
}

/// 老文件分类体检所需的单篇活跃笔记轻量元数据行（零磁盘读，含 `has_audio` 防录音误归随手记）
#[derive(Debug, Clone)]
pub struct AuditNoteRow {
    pub id: String,
    pub title: String,
    pub summary: String,
    pub excerpt: String,
    pub topics: Vec<String>,
    pub topic_sources: BTreeMap<String, TopicSource>,
    pub topics_locked: bool,
    pub has_audio: bool,
}

/// 批量改流单事务同步 SQLite 索引的入参（同步更新 `topics_json`、`topic_sources_json` 与 `note_topics.is_user_src`）
#[derive(Debug, Clone)]
pub struct NoteTopicBatchUpdate {
    pub id: String,
    pub topics: Vec<String>,
    pub topic_sources: BTreeMap<String, TopicSource>,
    pub topics_locked: bool,
    pub version: u64,
    pub content_hash: String,
}

/// 向量缓存行级元数据位标志（用于语义/混合检索零 SQL 回表位过滤）：
pub const NOTE_FLAG_IMAGE: u8 = 1 << 0;
pub const NOTE_FLAG_CODE: u8 = 1 << 1;
pub const NOTE_FLAG_TODO: u8 = 1 << 2;
pub const NOTE_FLAG_LINK: u8 = 1 << 3;
pub const NOTE_FLAG_AUDIO: u8 = 1 << 4;

#[inline]
pub fn pack_note_flags(
    has_image: bool,
    has_code: bool,
    has_todo: bool,
    has_link: bool,
    has_audio: bool,
) -> u8 {
    (has_image as u8)
        | ((has_code as u8) << 1)
        | ((has_todo as u8) << 2)
        | ((has_link as u8) << 3)
        | ((has_audio as u8) << 4)
}

/// 常驻内存连续向量矩阵缓存：
/// - 扁平行存储 `data`（第 i 篇笔记位于 `data[i*dims .. (i+1)*dims]`）
/// - 同步缓存 `flags_by_row`、`updated_at_ms_by_row` 与 `tags_lc_by_row`，让带特征/主题/时间过滤的混合检索完全跳过 SQLite ID 集查询与 HashSet 分配
/// - 同步增量维护 `centroid_sums` 与 `centroids_arc`，实现单篇更新 O(1) 质心维护与零拷贝读取
/// - 内嵌 `aux_vectors`（带容量上限）缓存纠偏样本与候选流名向量
#[derive(Debug)]
pub struct VectorMatrixCache {
    pub model_id: String,
    pub dims: usize,
    /// 对称标量量化 `i8` 扁平矩阵（第 i 行位于 `q_data[i*dims .. (i+1)*dims]`，体积仅为 `f32` 的 1/4）
    pub q_data: Vec<i8>,
    /// 每行反量化系数 `scale = max_abs / 127.0`
    pub scales: Vec<f32>,
    pub ids: Vec<String>,
    pub id_to_row: HashMap<String, usize>,
    pub topics_by_row: Vec<Vec<String>>,
    pub locked_by_row: Vec<bool>,
    pub centroids: HashMap<String, Vec<f32>>,
    pub centroids_dirty: bool,
    pub loaded: bool,
    pub db_rev: i64,
    pub aux_vectors: HashMap<(String, String), (String, Vec<f32>)>,
    /// 行级特征位标志（image/code/todo/link/audio）
    flags_by_row: Vec<u8>,
    /// 行级笔记形态（用于 note_kind 零 SQL 过滤）
    note_kind_by_row: Vec<NoteKind>,
    /// 行级创建毫秒时间戳（用于相关笔记时间相邻加权）
    created_at_ms_by_row: Vec<i64>,
    /// 行级更新毫秒时间戳（用于 since/until 零 SQL 过滤）
    updated_at_ms_by_row: Vec<i64>,
    /// 行级小写标签列表（用于 tag 零 SQL 过滤）
    tags_lc_by_row: Vec<Vec<String>>,
    /// 各主题未归一化向量和 + 计数，用于 O(1) 增量质心维护
    centroid_sums: HashMap<String, (Vec<f32>, usize)>,
    /// 供 `load_topic_centroids_arc` 零拷贝读取的质心快照
    centroids_arc: Arc<HashMap<String, Vec<f32>>>,
    /// 与该整篇缓存成对共享的独立长文子块向量缓存句柄（确保旧版 `open_with_cache`/`open_read_only` 零改动即可共享）
    paired_chunk_cache: SharedChunkVectorCache,
}

impl Default for VectorMatrixCache {
    fn default() -> Self {
        Self {
            model_id: String::new(),
            dims: 0,
            q_data: Vec::new(),
            scales: Vec::new(),
            ids: Vec::new(),
            id_to_row: HashMap::new(),
            topics_by_row: Vec::new(),
            locked_by_row: Vec::new(),
            centroids: HashMap::new(),
            centroids_dirty: false,
            loaded: false,
            db_rev: 0,
            aux_vectors: HashMap::new(),
            flags_by_row: Vec::new(),
            note_kind_by_row: Vec::new(),
            created_at_ms_by_row: Vec::new(),
            updated_at_ms_by_row: Vec::new(),
            tags_lc_by_row: Vec::new(),
            centroid_sums: HashMap::new(),
            centroids_arc: Arc::new(HashMap::new()),
            paired_chunk_cache: new_shared_chunk_vector_cache(),
        }
    }
}

impl VectorMatrixCache {
    /// 返回向量矩阵及行级缩放系数所占字节数
    #[inline]
    pub fn vector_memory_bytes(&self) -> usize {
        self.q_data.len() * std::mem::size_of::<i8>()
            + self.scales.len() * std::mem::size_of::<f32>()
    }

    #[inline]
    pub fn row_q_slice(&self, row: usize) -> (&[i8], f32) {
        let start = row * self.dims;
        (&self.q_data[start..start + self.dims], self.scales[row])
    }

    #[inline]
    pub fn dequantize_row(&self, row: usize) -> Vec<f32> {
        let (q, scale) = self.row_q_slice(row);
        dequantize_vector_i8(q, scale)
    }

    pub fn clear_matrix(&mut self) {
        self.dims = 0;
        self.q_data.clear();
        self.scales.clear();
        self.ids.clear();
        self.id_to_row.clear();
        self.topics_by_row.clear();
        self.locked_by_row.clear();
        self.flags_by_row.clear();
        self.note_kind_by_row.clear();
        self.created_at_ms_by_row.clear();
        self.updated_at_ms_by_row.clear();
        self.tags_lc_by_row.clear();
        self.centroids.clear();
        self.centroid_sums.clear();
        self.centroids_arc = Arc::new(HashMap::new());
        self.centroids_dirty = false;
        self.loaded = false;
    }

    fn apply_centroid_delta(
        &mut self,
        topics: &[String],
        vec: &[f32],
        locked: bool,
        add: bool,
        affected: &mut HashSet<String>,
    ) {
        if self.dims == 0 || vec.len() != self.dims || topics.is_empty() {
            return;
        }
        // 用户显式锁定的黄金样板笔记在流质心中占 3x 权重，防止少量噪声拉偏健康流中心
        let weight: usize = if locked { 3 } else { 1 };
        let wf = weight as f32;
        for topic in topics {
            if topic.is_empty() {
                continue;
            }
            if add {
                let entry = self
                    .centroid_sums
                    .entry(topic.clone())
                    .or_insert_with(|| (vec![0.0f32; self.dims], 0));
                for (acc, &v) in entry.0.iter_mut().zip(vec.iter()) {
                    *acc += v * wf;
                }
                entry.1 += weight;
                affected.insert(topic.clone());
            } else if let Some(entry) = self.centroid_sums.get_mut(topic) {
                if entry.1 <= weight {
                    self.centroid_sums.remove(topic);
                } else {
                    for (acc, &v) in entry.0.iter_mut().zip(vec.iter()) {
                        *acc -= v * wf;
                    }
                    entry.1 -= weight;
                }
                affected.insert(topic.clone());
            }
        }
    }

    fn refresh_affected_centroids(&mut self, affected: &HashSet<String>) {
        if affected.is_empty() {
            return;
        }
        for topic in affected {
            if let Some((sum_vec, count)) = self.centroid_sums.get(topic) {
                if *count > 0 {
                    let mut norm_vec = sum_vec.clone();
                    let inv = 1.0 / (*count as f32);
                    for v in &mut norm_vec {
                        *v *= inv;
                    }
                    l2_normalize(&mut norm_vec);
                    self.centroids.insert(topic.clone(), norm_vec);
                    continue;
                }
            }
            self.centroids.remove(topic);
        }
        self.centroids_arc = Arc::new(self.centroids.clone());
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upsert_row_full(
        &mut self,
        id: &str,
        vec: &[f32],
        topics: Vec<String>,
        locked: bool,
        flags: u8,
        note_kind: NoteKind,
        created_at_ms: i64,
        updated_at_ms: i64,
        tags_lc: Vec<String>,
    ) {
        if vec.is_empty() {
            return;
        }
        if !self.loaded {
            return;
        }
        if self.dims == 0 {
            self.dims = vec.len();
        } else if self.dims != vec.len() {
            self.loaded = false;
            return;
        }

        let incremental = !self.centroids_dirty;
        let mut affected = HashSet::new();

        if let Some(&row) = self.id_to_row.get(id) {
            let start = row * self.dims;
            if incremental {
                let old_topics = self.topics_by_row[row].clone();
                let old_locked = self.locked_by_row[row];
                let old_vec = self.dequantize_row(row);
                self.apply_centroid_delta(&old_topics, &old_vec, old_locked, false, &mut affected);
            }
            let (q_row, scale) = quantize_vector_i8(vec);
            self.q_data[start..start + self.dims].copy_from_slice(&q_row);
            self.scales[row] = scale;
            self.topics_by_row[row] = topics.clone();
            self.locked_by_row[row] = locked;
            if row < self.flags_by_row.len() {
                self.flags_by_row[row] = flags;
            }
            if row < self.note_kind_by_row.len() {
                self.note_kind_by_row[row] = note_kind;
            }
            if row < self.created_at_ms_by_row.len() {
                self.created_at_ms_by_row[row] = created_at_ms;
            }
            if row < self.updated_at_ms_by_row.len() {
                self.updated_at_ms_by_row[row] = updated_at_ms;
            }
            if row < self.tags_lc_by_row.len() {
                self.tags_lc_by_row[row] = tags_lc;
            }
            if incremental {
                self.apply_centroid_delta(&topics, vec, locked, true, &mut affected);
                self.refresh_affected_centroids(&affected);
            }
        } else {
            let row = self.ids.len();
            self.ids.push(id.to_string());
            self.id_to_row.insert(id.to_string(), row);
            let scale = quantize_vector_i8_into(vec, &mut self.q_data);
            self.scales.push(scale);
            self.topics_by_row.push(topics.clone());
            self.locked_by_row.push(locked);
            self.flags_by_row.push(flags);
            self.note_kind_by_row.push(note_kind);
            self.created_at_ms_by_row.push(created_at_ms);
            self.updated_at_ms_by_row.push(updated_at_ms);
            self.tags_lc_by_row.push(tags_lc);
            if incremental {
                self.apply_centroid_delta(&topics, vec, locked, true, &mut affected);
                self.refresh_affected_centroids(&affected);
            }
        }
    }

    pub fn remove_row(&mut self, id: &str) {
        if !self.loaded {
            return;
        }
        let Some(row) = self.id_to_row.remove(id) else {
            return;
        };
        let incremental = !self.centroids_dirty;
        let mut affected = HashSet::new();
        if incremental {
            let old_topics = self.topics_by_row[row].clone();
            let old_locked = self.locked_by_row[row];
            let old_vec = self.dequantize_row(row);
            self.apply_centroid_delta(&old_topics, &old_vec, old_locked, false, &mut affected);
        }

        let last_row = self.ids.len() - 1;
        if row != last_row {
            let last_id = self.ids[last_row].clone();
            let dst_start = row * self.dims;
            let src_start = last_row * self.dims;
            self.q_data
                .copy_within(src_start..src_start + self.dims, dst_start);
            self.scales.swap(row, last_row);
            self.ids[row] = last_id.clone();
            self.topics_by_row.swap(row, last_row);
            self.locked_by_row.swap(row, last_row);
            if last_row < self.flags_by_row.len() {
                self.flags_by_row.swap(row, last_row);
            }
            if last_row < self.note_kind_by_row.len() {
                self.note_kind_by_row.swap(row, last_row);
            }
            if last_row < self.created_at_ms_by_row.len() {
                self.created_at_ms_by_row.swap(row, last_row);
            }
            if last_row < self.updated_at_ms_by_row.len() {
                self.updated_at_ms_by_row.swap(row, last_row);
            }
            if last_row < self.tags_lc_by_row.len() {
                self.tags_lc_by_row.swap(row, last_row);
            }
            self.id_to_row.insert(last_id, row);
        }
        self.ids.pop();
        self.scales.pop();
        self.topics_by_row.pop();
        self.locked_by_row.pop();
        self.flags_by_row.pop();
        self.note_kind_by_row.pop();
        self.created_at_ms_by_row.pop();
        self.updated_at_ms_by_row.pop();
        self.tags_lc_by_row.pop();
        self.q_data.truncate(self.ids.len() * self.dims);

        if incremental {
            self.refresh_affected_centroids(&affected);
        }
    }

    #[inline]
    pub fn row_matches_search_filter(&self, row: usize, q: &SearchQuery) -> bool {
        let flags = self.flags_by_row.get(row).copied().unwrap_or(0);
        if let Some(v) = q.has_image {
            if ((flags & NOTE_FLAG_IMAGE) != 0) != v {
                return false;
            }
        }
        if let Some(v) = q.has_code {
            if ((flags & NOTE_FLAG_CODE) != 0) != v {
                return false;
            }
        }
        if let Some(v) = q.has_todo {
            if ((flags & NOTE_FLAG_TODO) != 0) != v {
                return false;
            }
        }
        if let Some(v) = q.has_link {
            if ((flags & NOTE_FLAG_LINK) != 0) != v {
                return false;
            }
        }
        if let Some(kind) = q.note_kind {
            let row_kind = self
                .note_kind_by_row
                .get(row)
                .copied()
                .unwrap_or(NoteKind::Note);
            if row_kind != kind {
                return false;
            }
        }
        if let Some(since) = q.since {
            let ms = self.updated_at_ms_by_row.get(row).copied().unwrap_or(0);
            if ms < since.timestamp_millis() {
                return false;
            }
        }
        if let Some(until) = q.until {
            let ms = self.updated_at_ms_by_row.get(row).copied().unwrap_or(0);
            if ms > until.timestamp_millis() {
                return false;
            }
        }
        if q.uncategorized_only && !self.topics_by_row[row].is_empty() {
            return false;
        }
        if let Some(ref topic) = q.topic {
            let clean = topic.trim();
            if !clean.is_empty() && !self.topics_by_row[row].iter().any(|t| t == clean) {
                return false;
            }
        }
        for topic in &q.topics {
            let clean = topic.trim();
            if !clean.is_empty() && !self.topics_by_row[row].iter().any(|t| t == clean) {
                return false;
            }
        }
        if let Some(ref tag) = q.tag {
            let tag_lc = tag.to_lowercase();
            let tags = &self.tags_lc_by_row[row];
            if !tags.iter().any(|t| t == &tag_lc) {
                return false;
            }
        }
        true
    }

    #[inline]
    pub fn row_matches_stream_filter(&self, row: usize, q: &StreamQuery) -> bool {
        let flags = self.flags_by_row.get(row).copied().unwrap_or(0);
        if let Some(v) = q.has_image {
            if ((flags & NOTE_FLAG_IMAGE) != 0) != v {
                return false;
            }
        }
        if let Some(v) = q.has_code {
            if ((flags & NOTE_FLAG_CODE) != 0) != v {
                return false;
            }
        }
        if let Some(v) = q.has_todo {
            if ((flags & NOTE_FLAG_TODO) != 0) != v {
                return false;
            }
        }
        if let Some(v) = q.has_link {
            if ((flags & NOTE_FLAG_LINK) != 0) != v {
                return false;
            }
        }
        if let Some(kind) = q.note_kind {
            let row_kind = self
                .note_kind_by_row
                .get(row)
                .copied()
                .unwrap_or(NoteKind::Note);
            if row_kind != kind {
                return false;
            }
        }
        if q.uncategorized_only && !self.topics_by_row[row].is_empty() {
            return false;
        }
        if let Some(ref topic) = q.topic {
            let clean = topic.trim();
            if !clean.is_empty() && !self.topics_by_row[row].iter().any(|t| t == clean) {
                return false;
            }
        }
        for topic in &q.topics {
            let clean = topic.trim();
            if !clean.is_empty() && !self.topics_by_row[row].iter().any(|t| t == clean) {
                return false;
            }
        }
        if let Some(ref tag) = q.tag {
            let tag_lc = tag.to_lowercase();
            let tags = &self.tags_lc_by_row[row];
            if !tags.iter().any(|t| t == &tag_lc) {
                return false;
            }
        }
        true
    }

    pub fn update_row_meta(&mut self, id: &str, topics: Vec<String>, locked: bool) {
        if !self.loaded {
            return;
        }
        if let Some(&row) = self.id_to_row.get(id) {
            let topics_changed = self.topics_by_row[row] != topics;
            let locked_changed = self.locked_by_row[row] != locked;
            if (topics_changed || locked_changed) && !self.centroids_dirty {
                let mut affected = HashSet::new();
                let old_topics = self.topics_by_row[row].clone();
                let old_locked = self.locked_by_row[row];
                let row_vec = self.dequantize_row(row);
                self.apply_centroid_delta(&old_topics, &row_vec, old_locked, false, &mut affected);
                self.topics_by_row[row] = topics.clone();
                self.locked_by_row[row] = locked;
                self.apply_centroid_delta(&topics, &row_vec, locked, true, &mut affected);
                self.refresh_affected_centroids(&affected);
            } else {
                self.topics_by_row[row] = topics;
                self.locked_by_row[row] = locked;
                if topics_changed || locked_changed {
                    self.centroids_dirty = true;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update_row_meta_full(
        &mut self,
        id: &str,
        topics: Vec<String>,
        locked: bool,
        flags: u8,
        note_kind: NoteKind,
        updated_at_ms: i64,
        tags_lc: Vec<String>,
    ) {
        self.update_row_meta(id, topics, locked);
        if !self.loaded {
            return;
        }
        if let Some(&row) = self.id_to_row.get(id) {
            if row < self.flags_by_row.len() {
                self.flags_by_row[row] = flags;
            }
            if row < self.note_kind_by_row.len() {
                self.note_kind_by_row[row] = note_kind;
            }
            if row < self.updated_at_ms_by_row.len() {
                self.updated_at_ms_by_row[row] = updated_at_ms;
            }
            if row < self.tags_lc_by_row.len() {
                self.tags_lc_by_row[row] = tags_lc;
            }
        }
    }

    pub fn update_row_meta_deferred(&mut self, id: &str, topics: Vec<String>, locked: bool) {
        if !self.loaded {
            return;
        }
        if let Some(&row) = self.id_to_row.get(id) {
            if self.topics_by_row[row] != topics || self.locked_by_row[row] != locked {
                self.topics_by_row[row] = topics;
                self.locked_by_row[row] = locked;
                self.centroids_dirty = true;
            }
        }
    }

    pub fn rebuild_centroids_if_dirty(&mut self) {
        if !self.centroids_dirty {
            return;
        }
        self.centroids.clear();
        self.centroid_sums.clear();
        if self.dims == 0 || self.ids.is_empty() {
            self.centroids_arc = Arc::new(HashMap::new());
            self.centroids_dirty = false;
            return;
        }

        let dims = self.dims;
        let mut sums: HashMap<String, (Vec<f32>, usize)> = HashMap::new();
        for row in 0..self.ids.len() {
            let topics = &self.topics_by_row[row];
            if topics.is_empty() {
                continue;
            }
            let weight: usize = if self.locked_by_row.get(row).copied().unwrap_or(false) {
                3
            } else {
                1
            };
            let wf_scaled = (weight as f32) * self.scales[row];
            let row_q = &self.q_data[row * dims..(row + 1) * dims];
            for topic in topics {
                if topic.is_empty() {
                    continue;
                }
                let entry = sums
                    .entry(topic.clone())
                    .or_insert_with(|| (vec![0.0f32; dims], 0));
                for (acc, &qv) in entry.0.iter_mut().zip(row_q.iter()) {
                    *acc += (qv as f32) * wf_scaled;
                }
                entry.1 += weight;
            }
        }

        self.centroids.reserve(sums.len());
        for (topic, (sum_vec, count)) in &sums {
            if *count > 0 {
                let mut norm_vec = sum_vec.clone();
                let inv = 1.0 / (*count as f32);
                for v in &mut norm_vec {
                    *v *= inv;
                }
                l2_normalize(&mut norm_vec);
                self.centroids.insert(topic.clone(), norm_vec);
            }
        }
        self.centroid_sums = sums;
        self.centroids_arc = Arc::new(self.centroids.clone());
        self.centroids_dirty = false;
    }
}

pub type SharedVectorCache = Arc<RwLock<VectorMatrixCache>>;

/// 长文子块行级元数据（与 `ChunkVectorCache.data` 中的连续向量行一一对应）
#[derive(Debug, Clone)]
pub struct ChunkMetaRow {
    pub chunk_id: String,
    pub note_id: String,
    pub region: String,
    pub source_kind: String,
    pub seq: usize,
    pub heading_path: String,
    pub parent_idx: usize,
    pub parent_start: usize,
    pub parent_end: usize,
    pub child_start: usize,
    pub child_end: usize,
}

impl ChunkMetaRow {
    /// 有效分区名：优先返回 `region`，老库未标注时回退 `source_kind`
    #[inline]
    pub fn effective_region(&self) -> &str {
        if self.region.is_empty() {
            self.source_kind.as_str()
        } else {
            self.region.as_str()
        }
    }
}

/// 独立常驻内存长文子块向量矩阵缓存（与 `VectorMatrixCache` 同构）：
/// - 扁平连续 `data` 向量矩阵，配合 NEON SIMD `dot_product` 实现万级子块毫秒扫描；
/// - 维护 `note_to_rows` 实现单篇笔记更新/删除的 O(chunks) 增量 swap-remove 同步；
/// - 基于共享 `vec_rev` / `vec_changelog` 增量同步，改流/重洗（`"M"` / `"MR"`）零回表、零重载；
/// - 检索过滤时复用 `VectorMatrixCache` 的行级 `note_id` 元数据，避免重复存储 topics/tags/flags。
#[derive(Debug, Default)]
pub struct ChunkVectorCache {
    pub model_id: String,
    pub dims: usize,
    /// 对称标量量化 `i8` 子块扁平矩阵（第 i 行位于 `q_data[i*dims .. (i+1)*dims]`）
    pub q_data: Vec<i8>,
    /// 每行反量化系数 `scale = max_abs / 127.0`
    pub scales: Vec<f32>,
    pub metas: Vec<ChunkMetaRow>,
    pub note_to_rows: HashMap<String, Vec<usize>>,
    pub loaded: bool,
    pub db_rev: i64,
}

impl ChunkVectorCache {
    /// 返回子块向量矩阵及行级缩放系数所占字节数
    #[inline]
    pub fn vector_memory_bytes(&self) -> usize {
        self.q_data.len() * std::mem::size_of::<i8>()
            + self.scales.len() * std::mem::size_of::<f32>()
    }

    #[inline]
    pub fn row_q_slice(&self, row: usize) -> (&[i8], f32) {
        let start = row * self.dims;
        (&self.q_data[start..start + self.dims], self.scales[row])
    }

    pub fn clear(&mut self) {
        self.dims = 0;
        self.q_data.clear();
        self.scales.clear();
        self.metas.clear();
        self.note_to_rows.clear();
        self.loaded = false;
    }

    pub fn remove_note(&mut self, note_id: &str) {
        if !self.loaded {
            return;
        }
        let Some(mut rows) = self.note_to_rows.remove(note_id) else {
            return;
        };
        if self.dims == 0 {
            return;
        }
        // 按行号降序 swap-remove，确保每次交换的 last_row 不会指向待删除列表中的行
        rows.sort_unstable_by(|a, b| b.cmp(a));
        for row in rows {
            if row >= self.metas.len() {
                continue;
            }
            let last_row = self.metas.len() - 1;
            if row != last_row {
                let dst_start = row * self.dims;
                let src_start = last_row * self.dims;
                self.q_data
                    .copy_within(src_start..src_start + self.dims, dst_start);
                self.scales.swap(row, last_row);
                self.metas.swap(row, last_row);
                let moved_note_id = self.metas[row].note_id.clone();
                if let Some(moved_rows) = self.note_to_rows.get_mut(&moved_note_id) {
                    for r in moved_rows.iter_mut() {
                        if *r == last_row {
                            *r = row;
                            break;
                        }
                    }
                }
            }
            self.metas.pop();
            self.scales.pop();
            self.q_data.truncate(self.metas.len() * self.dims);
        }
    }

    pub fn replace_note(&mut self, note_id: &str, items: Vec<(ChunkMetaRow, Vec<f32>)>) {
        if !self.loaded {
            return;
        }
        self.remove_note(note_id);
        if items.is_empty() {
            return;
        }
        for (meta, vec) in items {
            if vec.is_empty() {
                continue;
            }
            let scale = if self.dims == 0 {
                self.dims = vec.len();
                quantize_vector_i8_into(&vec, &mut self.q_data)
            } else if vec.len() == self.dims {
                quantize_vector_i8_into(&vec, &mut self.q_data)
            } else if vec.len() > self.dims {
                let truncated = truncate_mrl_and_normalize(&vec, self.dims);
                quantize_vector_i8_into(&truncated, &mut self.q_data)
            } else {
                self.loaded = false;
                return;
            };
            let row = self.metas.len();
            self.scales.push(scale);
            self.note_to_rows
                .entry(meta.note_id.clone())
                .or_default()
                .push(row);
            self.metas.push(meta);
        }
    }

    /// 仅移除某篇笔记指定 `region`（及可选匹配的 legacy `region == ""` 行或显式指定的 `chunk_id`）的缓存条目，
    /// 绝不触碰该笔记其他 `region` 或其他笔记的缓存行。
    pub fn remove_note_region(
        &mut self,
        note_id: &str,
        region: &str,
        legacy_source_kind: Option<&str>,
        extra_chunk_ids: Option<&HashSet<String>>,
    ) {
        if !self.loaded || self.dims == 0 {
            return;
        }
        let mut to_remove: Vec<usize> = Vec::new();
        {
            let Some(rows) = self.note_to_rows.get_mut(note_id) else {
                return;
            };
            let mut kept: Vec<usize> = Vec::with_capacity(rows.len());
            for &row in rows.iter() {
                if row >= self.metas.len() {
                    continue;
                }
                let m = &self.metas[row];
                let hit_region = m.region == region;
                let hit_legacy = legacy_source_kind
                    .is_some_and(|sk| m.region.is_empty() && m.source_kind == sk);
                let hit_extra = extra_chunk_ids.is_some_and(|ids| ids.contains(&m.chunk_id));
                if hit_region || hit_legacy || hit_extra {
                    to_remove.push(row);
                } else {
                    kept.push(row);
                }
            }
            if to_remove.is_empty() {
                return;
            }
            *rows = kept;
        }
        if self
            .note_to_rows
            .get(note_id)
            .is_some_and(|rows| rows.is_empty())
        {
            self.note_to_rows.remove(note_id);
        }

        // 降序 swap-remove：每次循环时所有 > row 的待删行都已移除，故 last_row 必然是存活行（可能属于同一 note_id 的其他 region）
        to_remove.sort_unstable_by(|a, b| b.cmp(a));
        for row in to_remove {
            if row >= self.metas.len() {
                continue;
            }
            let last_row = self.metas.len() - 1;
            if row != last_row {
                let dst_start = row * self.dims;
                let src_start = last_row * self.dims;
                self.q_data
                    .copy_within(src_start..src_start + self.dims, dst_start);
                self.scales.swap(row, last_row);
                self.metas.swap(row, last_row);
                let moved_note_id = self.metas[row].note_id.clone();
                if let Some(moved_rows) = self.note_to_rows.get_mut(&moved_note_id) {
                    for r in moved_rows.iter_mut() {
                        if *r == last_row {
                            *r = row;
                            break;
                        }
                    }
                }
            }
            self.metas.pop();
            self.scales.pop();
            self.q_data.truncate(self.metas.len() * self.dims);
        }
    }

    /// 增量替换某篇笔记指定 `region` 的缓存条目，完全保留其他 `region` 的内存行
    pub fn replace_note_region(
        &mut self,
        note_id: &str,
        region: &str,
        legacy_source_kind: Option<&str>,
        extra_removed_chunk_ids: Option<&HashSet<String>>,
        items: Vec<(ChunkMetaRow, Vec<f32>)>,
    ) {
        if !self.loaded {
            return;
        }
        self.remove_note_region(note_id, region, legacy_source_kind, extra_removed_chunk_ids);
        if items.is_empty() {
            return;
        }
        for (meta, vec) in items {
            if vec.is_empty() {
                continue;
            }
            let scale = if self.dims == 0 {
                self.dims = vec.len();
                quantize_vector_i8_into(&vec, &mut self.q_data)
            } else if vec.len() == self.dims {
                quantize_vector_i8_into(&vec, &mut self.q_data)
            } else if vec.len() > self.dims {
                let truncated = truncate_mrl_and_normalize(&vec, self.dims);
                quantize_vector_i8_into(&truncated, &mut self.q_data)
            } else {
                self.loaded = false;
                return;
            };
            let row = self.metas.len();
            self.scales.push(scale);
            self.note_to_rows
                .entry(meta.note_id.clone())
                .or_default()
                .push(row);
            self.metas.push(meta);
        }
    }

    /// 原地更新缓存中指定 `chunk_id` 的 `region` 字段（零向量拷贝，供老库预热使用）
    pub fn update_chunk_regions(&mut self, region_by_chunk_id: &HashMap<&str, &str>) {
        if !self.loaded || region_by_chunk_id.is_empty() {
            return;
        }
        for meta in &mut self.metas {
            if let Some(&new_region) = region_by_chunk_id.get(meta.chunk_id.as_str()) {
                meta.region = new_region.to_string();
            }
        }
    }
}

pub type SharedChunkVectorCache = Arc<RwLock<ChunkVectorCache>>;

pub fn new_shared_chunk_vector_cache() -> SharedChunkVectorCache {
    Arc::new(RwLock::new(ChunkVectorCache::default()))
}

/// 写入 `note_chunks` 的单条子块记录（偏移均为 UTF-8 字符偏移）
#[derive(Debug, Clone)]
pub struct ChunkInsertItem {
    pub chunk_id: String,
    pub region: String,
    pub source_kind: String,
    pub seq: usize,
    pub heading_path: String,
    pub parent_idx: usize,
    pub parent_start: usize,
    pub parent_end: usize,
    pub child_start: usize,
    pub child_end: usize,
    pub text_hash: String,
    pub vector: Vec<f32>,
}

/// 从 `note_chunks` 读取的既有子块行（供分区局部 Diff 与老库零推理预热使用）
#[derive(Debug, Clone)]
pub struct ExistingChunkRow {
    pub chunk_id: String,
    pub region: String,
    pub source_kind: String,
    pub parent_idx: i64,
    pub child_idx: i64,
    pub parent_start: i64,
    pub parent_end: i64,
    pub child_start: i64,
    pub child_end: i64,
    pub heading_path: String,
    pub text_hash: String,
    pub vector_bytes: Vec<u8>,
}

/// 分区局部 Diff 同步结果统计
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RegionSyncStats {
    pub unchanged: usize,
    pub offset_only_updated: usize,
    pub upserted: usize,
    pub deleted: usize,
}

/// 子块向量语义检索的单条命中结果
#[derive(Debug, Clone)]
pub struct ChunkSearchHit {
    pub chunk_id: String,
    pub note_id: String,
    pub region: String,
    pub source_kind: String,
    pub seq: usize,
    pub heading_path: String,
    pub parent_idx: usize,
    pub parent_start: usize,
    pub parent_end: usize,
    pub child_start: usize,
    pub child_end: usize,
    pub sim: f64,
}

impl ChunkSearchHit {
    /// 有效分区名：优先返回 `region`，老库未标注时回退 `source_kind`
    #[inline]
    pub fn effective_region(&self) -> &str {
        if self.region.is_empty() {
            self.source_kind.as_str()
        } else {
            self.region.as_str()
        }
    }
}

/// 后台增量补算长文子块时，从 SQLite 选出的待补算笔记候选（零磁盘读）
#[derive(Debug, Clone)]
pub struct ChunkBackfillCandidate {
    pub note_id: String,
    pub title: String,
    pub body_raw: String,
    pub transcript_text: String,
    pub updated_at: String,
}

/// 问答专用宽召回单条候选（包含整篇短笔记或长文命中的子块，供下游 Reranker 与父块回溯使用）
#[derive(Debug, Clone)]
pub struct AskRecallCandidate {
    pub candidate_id: String,
    pub note: NoteSummary,
    pub body_raw: String,
    pub transcript_text: String,
    pub tags: Vec<String>,
    pub updated_at_ms: i64,
    pub keyword_score: f64,
    pub dense_sim: f64,
    pub recall_score: f64,
    pub match_kind: MatchKind,
    pub chunk: Option<ChunkSearchHit>,
}

/// 经验分布自适应相似度阈值校准结果
#[derive(Debug, Clone, Copy)]
pub struct SimilarityCalibration {
    /// 强置信归入/新归类门槛（高于背景 p95 明显间隔）
    pub assign_threshold: f64,
    /// 老文件健康留存（Stay）门槛（宽松保护已匹配老文件）
    pub stay_threshold: f64,
    /// 明显错配（Suspect）警戒线（低于此值且无文本提及判为疑似错配）
    pub suspect_threshold: f64,
    /// Top1 领先 Top2 的显著优势间隔
    pub margin: f64,
    pub bg_mean: f64,
    pub bg_p95: f64,
}

impl SimilarityCalibration {
    pub fn default_for(is_dense: bool) -> Self {
        if is_dense {
            Self {
                assign_threshold: 0.54,
                stay_threshold: 0.38,
                suspect_threshold: 0.28,
                margin: 0.08,
                bg_mean: 0.25,
                bg_p95: 0.45,
            }
        } else {
            Self {
                assign_threshold: 0.22,
                stay_threshold: 0.12,
                suspect_threshold: 0.07,
                margin: 0.06,
                bg_mean: 0.05,
                bg_p95: 0.15,
            }
        }
    }
}

/// 全部活跃笔记向量矩阵快照（含锁定与未锁定）
#[derive(Debug, Clone)]
pub struct ActiveVectorSnapshot {
    pub ids: Vec<String>,
    pub topics_by_row: Vec<Vec<String>>,
    pub locked_by_row: Vec<bool>,
    pub data: Vec<f32>,
    pub dims: usize,
}

pub fn new_shared_vector_cache() -> SharedVectorCache {
    Arc::new(RwLock::new(VectorMatrixCache::default()))
}

/// 批量重索引入库条目（未预分词，向后兼容）
pub struct BatchNoteItem<'a> {
    pub meta: &'a NoteMeta,
    pub body: &'a str,
    pub transcript_text: &'a str,
    pub content_hash: &'a str,
    pub in_trash: bool,
    pub embedding: Option<&'a [f32]>,
}

/// 预分词后的高速批量重索引入库条目（分词与向量化均在 SQLite 写事务外并行完成）
pub struct PreTokenizedBatchItem<'a> {
    pub meta: &'a NoteMeta,
    pub body: &'a str,
    pub transcript_text: &'a str,
    pub content_hash: &'a str,
    pub in_trash: bool,
    pub embedding: Option<&'a [f32]>,
    pub embed_hash: String,
    pub title_tok: String,
    pub summary_tok: String,
    pub topics_tok: String,
    pub tags_tok: String,
    pub body_tok: String,
}

fn created_ym_from_ms(ms: i64, fallback_rfc3339: &str) -> String {
    if let Some(dt) = DateTime::from_timestamp_millis(ms) {
        return dt.with_timezone(&Local).format("%Y-%m").to_string();
    }
    if fallback_rfc3339.len() >= 7 {
        fallback_rfc3339[..7].to_string()
    } else {
        String::new()
    }
}

/// 构造用于向量语义编码的正文摘要文本：
/// 故意**不包含 `meta.topics`**，彻底解耦主题分类与内容向量，确保重洗/删流/改名流完全无需重算向量。
pub fn build_embed_text(meta: &NoteMeta, body: &str, transcript_text: &str) -> String {
    let title_part = if !meta.title.is_empty()
        && !(meta.title_source == TitleSource::Auto && is_placeholder_topic(&meta.title))
        && !body.contains(&meta.title)
    {
        meta.title.as_str()
    } else {
        ""
    };
    let transcript_excerpt: String = if transcript_text.trim().is_empty() {
        String::new()
    } else {
        transcript_text.chars().take(1500).collect()
    };
    let meta_terms: Vec<&str> = meta.tags.iter().map(String::as_str).collect();
    format!(
        "{}\n{}\n{}\n{}",
        title_part,
        meta_terms.join(" "),
        body,
        transcript_excerpt
    )
}

pub struct IndexDb {
    conn: Connection,
    vector_cache: SharedVectorCache,
    chunk_vector_cache: SharedChunkVectorCache,
    read_only: bool,
}

impl IndexDb {
    /// 打开或初始化 SQLite 索引库（带独立常驻向量缓存）：
    /// 强制 WAL 模式 + busy_timeout=5000ms，支持 GUI / CLI / MCP 多进程安全并发读写
    pub fn open(db_path: &Path) -> Result<Self> {
        Self::open_with_cache(db_path, new_shared_vector_cache())
    }

    /// 打开或初始化 SQLite 索引库并共享外部常驻向量缓存（自动共享成对的 `SharedChunkVectorCache`）
    pub fn open_with_cache(db_path: &Path, cache: SharedVectorCache) -> Result<Self> {
        let chunk_cache = {
            let guard = cache.read().unwrap_or_else(|e| e.into_inner());
            Arc::clone(&guard.paired_chunk_cache)
        };
        Self::open_with_caches(db_path, cache, chunk_cache)
    }

    /// 打开或初始化 SQLite 索引库并显式传入整篇向量缓存与子块向量缓存
    pub fn open_with_caches(
        db_path: &Path,
        cache: SharedVectorCache,
        chunk_cache: SharedChunkVectorCache,
    ) -> Result<Self> {
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(db_path)?;
        conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            PRAGMA busy_timeout = 5000;
            PRAGMA foreign_keys = ON;
            PRAGMA cache_size = -16000;
            PRAGMA temp_store = MEMORY;
            PRAGMA mmap_size = 268435456;
            ",
        )?;

        let db = Self {
            conn,
            vector_cache: cache,
            chunk_vector_cache: chunk_cache,
            read_only: false,
        };
        db.init_schema()?;
        Ok(db)
    }

    /// 只读模式打开 SQLite 索引库（供 Tauri 只读连接池并发服务读请求，彻底摆脱写锁阻塞）
    pub fn open_read_only(db_path: &Path, cache: SharedVectorCache) -> Result<Self> {
        let chunk_cache = {
            let guard = cache.read().unwrap_or_else(|e| e.into_inner());
            Arc::clone(&guard.paired_chunk_cache)
        };
        Self::open_read_only_with_caches(db_path, cache, chunk_cache)
    }

    /// 只读模式打开 SQLite 索引库并显式传入整篇向量缓存与子块向量缓存
    pub fn open_read_only_with_caches(
        db_path: &Path,
        cache: SharedVectorCache,
        chunk_cache: SharedChunkVectorCache,
    ) -> Result<Self> {
        let conn = Connection::open_with_flags(
            db_path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        conn.execute_batch(
            "
            PRAGMA query_only = ON;
            PRAGMA busy_timeout = 5000;
            PRAGMA cache_size = -16000;
            PRAGMA temp_store = MEMORY;
            PRAGMA mmap_size = 268435456;
            ",
        )?;
        Ok(Self {
            conn,
            vector_cache: cache,
            chunk_vector_cache: chunk_cache,
            read_only: true,
        })
    }

    pub fn vector_cache(&self) -> SharedVectorCache {
        Arc::clone(&self.vector_cache)
    }

    pub fn chunk_vector_cache(&self) -> SharedChunkVectorCache {
        Arc::clone(&self.chunk_vector_cache)
    }

    fn init_schema(&self) -> Result<()> {
        self.conn.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS notes_meta (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                title_source TEXT NOT NULL,
                summary TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                created_at_ms INTEGER NOT NULL DEFAULT 0,
                updated_at_ms INTEGER NOT NULL DEFAULT 0,
                created_ym TEXT NOT NULL DEFAULT '',
                deleted_at TEXT,
                version INTEGER NOT NULL,
                topics_json TEXT NOT NULL,
                topics_locked INTEGER NOT NULL DEFAULT 0,
                topic_sources_json TEXT NOT NULL DEFAULT '{}',
                tags_json TEXT NOT NULL,
                has_image INTEGER NOT NULL DEFAULT 0,
                has_code INTEGER NOT NULL DEFAULT 0,
                has_todo INTEGER NOT NULL DEFAULT 0,
                has_link INTEGER NOT NULL DEFAULT 0,
                has_audio INTEGER NOT NULL DEFAULT 0,
                recording_count INTEGER NOT NULL DEFAULT 0,
                note_kind TEXT NOT NULL DEFAULT 'note',
                body_raw TEXT NOT NULL,
                transcript_text TEXT NOT NULL DEFAULT '',
                content_hash TEXT NOT NULL,
                in_trash INTEGER NOT NULL DEFAULT 0,
                last_touched_at TEXT,
                touch_count INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS note_topics (
                note_id TEXT NOT NULL,
                topic TEXT NOT NULL,
                created_at_ms INTEGER NOT NULL DEFAULT 0,
                in_trash INTEGER NOT NULL DEFAULT 0,
                flags INTEGER NOT NULL DEFAULT 0,
                is_user_src INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (topic, note_id),
                FOREIGN KEY(note_id) REFERENCES notes_meta(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_note_topics_note ON note_topics(note_id);

            CREATE TABLE IF NOT EXISTS note_tags (
                note_id TEXT NOT NULL,
                tag_lc TEXT NOT NULL,
                tag_raw TEXT NOT NULL,
                PRIMARY KEY (tag_lc, note_id),
                FOREIGN KEY(note_id) REFERENCES notes_meta(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_note_tags_note ON note_tags(note_id);

            CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
                note_id UNINDEXED,
                title_tok,
                summary_tok,
                topics_tok,
                tags_tok,
                body_tok
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS notes_topics_fts USING fts5(
                note_id UNINDEXED,
                topics_tok
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS notes_trigram USING fts5(
                title,
                body_text,
                tokenize = 'trigram'
            );

            CREATE TABLE IF NOT EXISTS note_embeddings (
                note_id TEXT PRIMARY KEY,
                model_id TEXT NOT NULL,
                dims INTEGER NOT NULL,
                vector BLOB NOT NULL,
                embed_hash TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL,
                FOREIGN KEY(note_id) REFERENCES notes_meta(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS note_chunks (
                chunk_id TEXT PRIMARY KEY,
                note_id TEXT NOT NULL,
                region TEXT NOT NULL DEFAULT '',
                source_kind TEXT NOT NULL DEFAULT 'body',
                seq INTEGER NOT NULL DEFAULT 0,
                heading_path TEXT NOT NULL DEFAULT '',
                parent_idx INTEGER NOT NULL DEFAULT 0,
                parent_start INTEGER NOT NULL DEFAULT 0,
                parent_end INTEGER NOT NULL DEFAULT 0,
                child_start INTEGER NOT NULL DEFAULT 0,
                child_end INTEGER NOT NULL DEFAULT 0,
                text_hash TEXT NOT NULL DEFAULT '',
                model_id TEXT NOT NULL,
                dims INTEGER NOT NULL,
                vector BLOB NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(note_id) REFERENCES notes_meta(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_note_chunks_note ON note_chunks(note_id);
            CREATE INDEX IF NOT EXISTS idx_note_chunks_model ON note_chunks(model_id, note_id);

            CREATE TABLE IF NOT EXISTS note_region_fingerprints (
                note_id TEXT NOT NULL,
                region TEXT NOT NULL,
                model_id TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (note_id, region, model_id)
            );

            CREATE TABLE IF NOT EXISTS auxiliary_embeddings (
                cache_key TEXT NOT NULL,
                model_id TEXT NOT NULL,
                text_hash TEXT NOT NULL,
                vector BLOB NOT NULL,
                PRIMARY KEY (cache_key, model_id)
            );

            CREATE TABLE IF NOT EXISTS index_meta (
                key TEXT PRIMARY KEY,
                val INTEGER NOT NULL DEFAULT 0
            );
            INSERT OR IGNORE INTO index_meta (key, val) VALUES ('vec_rev', 1);

            CREATE TABLE IF NOT EXISTS vec_changelog (
                rev INTEGER NOT NULL,
                note_id TEXT NOT NULL,
                op TEXT NOT NULL,
                PRIMARY KEY (rev, note_id)
            );
            CREATE INDEX IF NOT EXISTS idx_vec_changelog_rev ON vec_changelog(rev);
            ",
        )?;
        self.migrate_schema()?;
        Ok(())
    }

    /// 兼容旧版 index.db：幂等补充缺失列、毫秒时间戳、`created_ym`、关联表、FTS rowid 对齐与新索引
    fn migrate_schema(&self) -> Result<()> {
        let mut stmt = self.conn.prepare("PRAGMA table_info(notes_meta)")?;
        let cols: HashSet<String> = stmt
            .query_map([], |row| row.get::<_, String>(1))?
            .filter_map(|r| r.ok())
            .collect();
        drop(stmt);

        if !cols.contains("last_touched_at") {
            self.conn
                .execute("ALTER TABLE notes_meta ADD COLUMN last_touched_at TEXT", [])?;
            self.conn.execute(
                "UPDATE notes_meta SET last_touched_at = updated_at WHERE last_touched_at IS NULL",
                [],
            )?;
        }
        if !cols.contains("touch_count") {
            self.conn.execute(
                "ALTER TABLE notes_meta ADD COLUMN touch_count INTEGER NOT NULL DEFAULT 0",
                [],
            )?;
        }
        if !cols.contains("has_audio") {
            self.conn.execute(
                "ALTER TABLE notes_meta ADD COLUMN has_audio INTEGER NOT NULL DEFAULT 0",
                [],
            )?;
        }
        if !cols.contains("recording_count") {
            self.conn.execute(
                "ALTER TABLE notes_meta ADD COLUMN recording_count INTEGER NOT NULL DEFAULT 0",
                [],
            )?;
        }
        if !cols.contains("transcript_text") {
            self.conn.execute(
                "ALTER TABLE notes_meta ADD COLUMN transcript_text TEXT NOT NULL DEFAULT ''",
                [],
            )?;
        }
        if !cols.contains("created_at_ms") {
            self.conn.execute(
                "ALTER TABLE notes_meta ADD COLUMN created_at_ms INTEGER NOT NULL DEFAULT 0",
                [],
            )?;
        }
        if !cols.contains("updated_at_ms") {
            self.conn.execute(
                "ALTER TABLE notes_meta ADD COLUMN updated_at_ms INTEGER NOT NULL DEFAULT 0",
                [],
            )?;
        }
        if !cols.contains("created_ym") {
            self.conn.execute(
                "ALTER TABLE notes_meta ADD COLUMN created_ym TEXT NOT NULL DEFAULT ''",
                [],
            )?;
        }

        // 回填旧行的毫秒时间戳与 created_ym
        let needs_ms_backfill: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM notes_meta WHERE created_at_ms = 0 OR updated_at_ms = 0 OR created_ym = ''",
            [],
            |r| r.get(0),
        )?;
        if needs_ms_backfill > 0 {
            let rows_to_fix: Vec<(String, String, String, i64, i64)> = {
                let mut s = self.conn.prepare(
                    "SELECT id, created_at, updated_at, created_at_ms, updated_at_ms
                     FROM notes_meta
                     WHERE created_at_ms = 0 OR updated_at_ms = 0 OR created_ym = ''",
                )?;
                let iter = s.query_map([], |r| {
                    Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
                })?;
                iter.filter_map(|r| r.ok()).collect()
            };
            self.conn.execute_batch("BEGIN IMMEDIATE;")?;
            let tx_res = (|| -> Result<()> {
                let mut upd = self.conn.prepare(
                    "UPDATE notes_meta SET created_at_ms = ?2, updated_at_ms = ?3, created_ym = ?4 WHERE id = ?1",
                )?;
                for (id, c_str, u_str, old_c_ms, old_u_ms) in rows_to_fix {
                    let c_ms = if old_c_ms != 0 {
                        old_c_ms
                    } else {
                        DateTime::parse_from_rfc3339(&c_str)
                            .map(|d| d.timestamp_millis())
                            .unwrap_or(0)
                    };
                    let u_ms = if old_u_ms != 0 {
                        old_u_ms
                    } else {
                        DateTime::parse_from_rfc3339(&u_str)
                            .map(|d| d.timestamp_millis())
                            .unwrap_or(c_ms)
                    };
                    let ym = created_ym_from_ms(c_ms, &c_str);
                    upd.execute(params![id, c_ms, u_ms, ym])?;
                }
                Ok(())
            })();
            match tx_res {
                Ok(()) => self.conn.execute_batch("COMMIT;")?,
                Err(e) => {
                    let _ = self.conn.execute_batch("ROLLBACK;");
                    return Err(e);
                }
            }
        }

        // 清理已废弃的字符串时间索引，减少写入放大；补建覆盖索引与稀疏特征部分索引
        self.conn.execute_batch(
            "
            DROP INDEX IF EXISTS idx_notes_updated;
            DROP INDEX IF EXISTS idx_notes_created;
            CREATE INDEX IF NOT EXISTS idx_notes_stream_cursor
                ON notes_meta(in_trash, created_at_ms DESC, id DESC);
            CREATE INDEX IF NOT EXISTS idx_notes_updated_ms
                ON notes_meta(in_trash, updated_at_ms DESC, id DESC);
            CREATE INDEX IF NOT EXISTS idx_notes_created_ym
                ON notes_meta(in_trash, created_ym DESC, created_at_ms DESC);
            CREATE INDEX IF NOT EXISTS idx_notes_has_todo
                ON notes_meta(created_at_ms DESC, id DESC) WHERE in_trash = 0 AND has_todo = 1;
            CREATE INDEX IF NOT EXISTS idx_notes_has_image
                ON notes_meta(created_at_ms DESC, id DESC) WHERE in_trash = 0 AND has_image = 1;
            CREATE INDEX IF NOT EXISTS idx_notes_has_code
                ON notes_meta(created_at_ms DESC, id DESC) WHERE in_trash = 0 AND has_code = 1;
            CREATE INDEX IF NOT EXISTS idx_notes_has_link
                ON notes_meta(created_at_ms DESC, id DESC) WHERE in_trash = 0 AND has_link = 1;
            CREATE INDEX IF NOT EXISTS idx_notes_has_audio
                ON notes_meta(created_at_ms DESC, id DESC) WHERE in_trash = 0 AND has_audio = 1;
            ",
        )?;

        if !cols.contains("note_kind") {
            self.conn.execute(
                "ALTER TABLE notes_meta ADD COLUMN note_kind TEXT NOT NULL DEFAULT 'note'",
                [],
            )?;
        }
        if !cols.contains("topic_sources_json") {
            self.conn.execute(
                "ALTER TABLE notes_meta ADD COLUMN topic_sources_json TEXT NOT NULL DEFAULT '{}'",
                [],
            )?;
        }
        self.conn.execute_batch(
            "
            DROP TABLE IF EXISTS note_entities;
            DROP INDEX IF EXISTS idx_notes_has_pending_entities;
            CREATE INDEX IF NOT EXISTS idx_notes_note_kind
                ON notes_meta(in_trash, note_kind, created_at_ms DESC, id DESC);
            ",
        )?;

        // note_embeddings 整篇有效前缀哈希列迁移（支持 embed_hash 短路零推理跳过）
        {
            let mut stmt_ne = self.conn.prepare("PRAGMA table_info(note_embeddings)")?;
            let ne_cols: HashSet<String> = stmt_ne
                .query_map([], |row| row.get::<_, String>(1))?
                .filter_map(|r| r.ok())
                .collect();
            drop(stmt_ne);
            if !ne_cols.contains("embed_hash") {
                self.conn.execute(
                    "ALTER TABLE note_embeddings ADD COLUMN embed_hash TEXT NOT NULL DEFAULT ''",
                    [],
                )?;
            }
        }

        // note_chunks 增量内容哈希与三区隔离列迁移（支持分区局部 Diff 与 100% 复用未变更子块向量）
        {
            let mut stmt_nc = self.conn.prepare("PRAGMA table_info(note_chunks)")?;
            let nc_cols: HashSet<String> = stmt_nc
                .query_map([], |row| row.get::<_, String>(1))?
                .filter_map(|r| r.ok())
                .collect();
            drop(stmt_nc);
            if !nc_cols.contains("text_hash") {
                self.conn.execute(
                    "ALTER TABLE note_chunks ADD COLUMN text_hash TEXT NOT NULL DEFAULT ''",
                    [],
                )?;
            }
            if !nc_cols.contains("region") {
                self.conn.execute(
                    "ALTER TABLE note_chunks ADD COLUMN region TEXT NOT NULL DEFAULT ''",
                    [],
                )?;
            }
            self.conn.execute_batch(
                "
                CREATE INDEX IF NOT EXISTS idx_note_chunks_note_region
                    ON note_chunks(note_id, region);
                CREATE TABLE IF NOT EXISTS note_region_fingerprints (
                    note_id TEXT NOT NULL,
                    region TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (note_id, region, model_id)
                );
                ",
            )?;
        }

        // note_topics 反范式覆盖列迁移（确保 created_at_ms / in_trash / flags / is_user_src 完整且幂等）
        let mut need_nt_backfill = false;
        {
            let mut stmt_nt = self.conn.prepare("PRAGMA table_info(note_topics)")?;
            let nt_cols: HashSet<String> = stmt_nt
                .query_map([], |row| row.get::<_, String>(1))?
                .filter_map(|r| r.ok())
                .collect();
            drop(stmt_nt);

            if !nt_cols.contains("created_at_ms") {
                self.conn.execute(
                    "ALTER TABLE note_topics ADD COLUMN created_at_ms INTEGER NOT NULL DEFAULT 0",
                    [],
                )?;
                need_nt_backfill = true;
            }
            if !nt_cols.contains("in_trash") {
                self.conn.execute(
                    "ALTER TABLE note_topics ADD COLUMN in_trash INTEGER NOT NULL DEFAULT 0",
                    [],
                )?;
                need_nt_backfill = true;
            }
            if !nt_cols.contains("flags") {
                self.conn.execute(
                    "ALTER TABLE note_topics ADD COLUMN flags INTEGER NOT NULL DEFAULT 0",
                    [],
                )?;
                need_nt_backfill = true;
            }
            if !nt_cols.contains("is_user_src") {
                self.conn.execute(
                    "ALTER TABLE note_topics ADD COLUMN is_user_src INTEGER NOT NULL DEFAULT 0",
                    [],
                )?;
                need_nt_backfill = true;
            }
            self.conn.execute_batch(
                "
                CREATE INDEX IF NOT EXISTS idx_note_topics_stream
                    ON note_topics(topic, in_trash, created_at_ms DESC, note_id DESC, flags);
                ",
            )?;
        }

        // 回填 note_topics 与 note_tags 关联表（老库首次迁移时一并写齐反范式覆盖列，彻底消除全 0 覆盖列缺陷）
        let assoc_migrated: i64 = self
            .conn
            .query_row(
                "SELECT val FROM index_meta WHERE key = 'assoc_migrated'",
                [],
                |r| r.get(0),
            )
            .optional()?
            .unwrap_or(0);

        if assoc_migrated == 0 {
            let meta_count: i64 =
                self.conn
                    .query_row("SELECT COUNT(*) FROM notes_meta", [], |r| r.get(0))?;
            if meta_count > 0 {
                let rows: Vec<(String, String, String, String, i64, i64, i64, i64)> = {
                    let mut s = self.conn.prepare(
                        "SELECT id, topics_json, topic_sources_json, tags_json,
                                created_at_ms, in_trash, topics_locked,
                                (has_image | (has_code << 1) | (has_todo << 2) | (has_link << 3) | (has_audio << 4))
                         FROM notes_meta",
                    )?;
                    let iter = s.query_map([], |r| {
                        Ok((
                            r.get(0)?,
                            r.get(1)?,
                            r.get(2)?,
                            r.get(3)?,
                            r.get(4)?,
                            r.get(5)?,
                            r.get(6)?,
                            r.get(7)?,
                        ))
                    })?;
                    iter.filter_map(|r| r.ok()).collect()
                };
                self.conn.execute_batch("BEGIN IMMEDIATE;")?;
                let tx_res = (|| -> Result<()> {
                    let mut ins_topic = self.conn.prepare(
                        "INSERT OR IGNORE INTO note_topics
                         (note_id, topic, created_at_ms, in_trash, flags, is_user_src)
                         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                    )?;
                    let mut ins_tag = self.conn.prepare(
                        "INSERT OR IGNORE INTO note_tags (note_id, tag_lc, tag_raw) VALUES (?1, ?2, ?3)",
                    )?;
                    for (
                        id,
                        topics_json,
                        topic_sources_json,
                        tags_json,
                        created_at_ms,
                        in_trash,
                        topics_locked,
                        flags,
                    ) in rows
                    {
                        let topics: Vec<String> =
                            serde_json::from_str(&topics_json).unwrap_or_default();
                        let topic_sources: BTreeMap<String, TopicSource> =
                            serde_json::from_str(&topic_sources_json).unwrap_or_default();
                        let locked = topics_locked != 0;
                        for topic in topics {
                            let t = topic.trim();
                            if !t.is_empty() {
                                let is_user = is_user_managed_topic(t, &topic_sources, locked);
                                ins_topic.execute(params![
                                    id,
                                    t,
                                    created_at_ms,
                                    in_trash,
                                    flags,
                                    is_user
                                ])?;
                            }
                        }
                        let tags: Vec<String> =
                            serde_json::from_str(&tags_json).unwrap_or_default();
                        for tag in tags {
                            let t = tag.trim();
                            if !t.is_empty() {
                                ins_tag.execute(params![id, t.to_lowercase(), t])?;
                            }
                        }
                    }
                    self.conn.execute(
                        "INSERT OR REPLACE INTO index_meta (key, val) VALUES ('assoc_migrated', 1)",
                        [],
                    )?;
                    self.conn.execute(
                        "INSERT OR REPLACE INTO index_meta (key, val) VALUES ('nt_denorm_v2', 1)",
                        [],
                    )?;
                    Ok(())
                })();
                match tx_res {
                    Ok(()) => self.conn.execute_batch("COMMIT;")?,
                    Err(e) => {
                        let _ = self.conn.execute_batch("ROLLBACK;");
                        return Err(e);
                    }
                }
            } else {
                self.conn.execute(
                    "INSERT OR REPLACE INTO index_meta (key, val) VALUES ('assoc_migrated', 1)",
                    [],
                )?;
                self.conn.execute(
                    "INSERT OR REPLACE INTO index_meta (key, val) VALUES ('nt_denorm_v2', 1)",
                    [],
                )?;
            }
        }

        // 幂等回填旧库 note_topics 覆盖列（含 Rust 层安全解析 topic_sources_json 写入 is_user_src，彻底避免 json_extract 崩溃）
        let nt_denorm_v2: i64 = self
            .conn
            .query_row(
                "SELECT val FROM index_meta WHERE key = 'nt_denorm_v2'",
                [],
                |r| r.get(0),
            )
            .optional()?
            .unwrap_or(0);
        if need_nt_backfill || nt_denorm_v2 == 0 {
            let nt_count: i64 =
                self.conn
                    .query_row("SELECT COUNT(*) FROM note_topics", [], |r| r.get(0))?;
            if nt_count > 0 {
                let rows_src: Vec<(String, String, i64, String)> = {
                    let mut s = self.conn.prepare(
                        "SELECT nt.note_id, nt.topic, m.topics_locked, m.topic_sources_json
                         FROM note_topics nt
                         JOIN notes_meta m ON m.id = nt.note_id",
                    )?;
                    let iter = s.query_map([], |r| {
                        Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
                    })?;
                    iter.filter_map(|r| r.ok()).collect()
                };
                self.conn.execute_batch("BEGIN IMMEDIATE;")?;
                let tx_res = (|| -> Result<()> {
                    self.conn.execute(
                        "UPDATE note_topics
                         SET created_at_ms = COALESCE((SELECT m.created_at_ms FROM notes_meta m WHERE m.id = note_topics.note_id), 0),
                             in_trash = COALESCE((SELECT m.in_trash FROM notes_meta m WHERE m.id = note_topics.note_id), 0),
                             flags = COALESCE((SELECT (m.has_image | (m.has_code << 1) | (m.has_todo << 2) | (m.has_link << 3) | (m.has_audio << 4)) FROM notes_meta m WHERE m.id = note_topics.note_id), 0)",
                        [],
                    )?;
                    let mut upd_src = self.conn.prepare(
                        "UPDATE note_topics SET is_user_src = ?3 WHERE note_id = ?1 AND topic = ?2",
                    )?;
                    let mut parsed_cache: HashMap<String, BTreeMap<String, TopicSource>> =
                        HashMap::new();
                    for (note_id, topic, locked_i, sources_json) in rows_src {
                        let sources = parsed_cache.entry(note_id.clone()).or_insert_with(|| {
                            serde_json::from_str(&sources_json).unwrap_or_default()
                        });
                        let is_user = is_user_managed_topic(&topic, sources, locked_i != 0);
                        upd_src.execute(params![note_id, topic, is_user])?;
                    }
                    self.conn.execute(
                        "INSERT OR REPLACE INTO index_meta (key, val) VALUES ('nt_denorm_v2', 1)",
                        [],
                    )?;
                    Ok(())
                })();
                match tx_res {
                    Ok(()) => self.conn.execute_batch("COMMIT;")?,
                    Err(e) => {
                        let _ = self.conn.execute_batch("ROLLBACK;");
                        return Err(e);
                    }
                }
            } else {
                self.conn.execute(
                    "INSERT OR REPLACE INTO index_meta (key, val) VALUES ('nt_denorm_v2', 1)",
                    [],
                )?;
            }
        }

        // vec_changelog v2 幂等迁移：升级为复合主键 (rev, note_id)，彻底消除批量更新同 rev 覆盖丢变更
        let vec_changelog_v2: i64 = self
            .conn
            .query_row(
                "SELECT val FROM index_meta WHERE key = 'vec_changelog_v2'",
                [],
                |r| r.get(0),
            )
            .optional()?
            .unwrap_or(0);
        if vec_changelog_v2 == 0 {
            self.conn.execute_batch("BEGIN IMMEDIATE;")?;
            let tx_res = (|| -> Result<()> {
                self.conn.execute_batch(
                    "
                    DROP TABLE IF EXISTS vec_changelog;
                    CREATE TABLE vec_changelog (
                        rev INTEGER NOT NULL,
                        note_id TEXT NOT NULL,
                        op TEXT NOT NULL,
                        PRIMARY KEY (rev, note_id)
                    );
                    CREATE INDEX IF NOT EXISTS idx_vec_changelog_rev ON vec_changelog(rev);
                    INSERT OR REPLACE INTO index_meta (key, val) VALUES ('vec_changelog_v2', 1);
                    ",
                )?;
                Ok(())
            })();
            match tx_res {
                Ok(()) => self.conn.execute_batch("COMMIT;")?,
                Err(e) => {
                    let _ = self.conn.execute_batch("ROLLBACK;");
                    return Err(e);
                }
            }
        }

        // FTS v2 迁移：将 notes_fts / notes_topics_fts / notes_trigram 严格对齐到 notes_meta.rowid（仅老库执行一次）
        let fts_v2_migrated: i64 = self
            .conn
            .query_row(
                "SELECT val FROM index_meta WHERE key = 'fts_v2_migrated'",
                [],
                |r| r.get(0),
            )
            .optional()?
            .unwrap_or(0);

        if fts_v2_migrated == 0 {
            let active_count: i64 = self.conn.query_row(
                "SELECT COUNT(*) FROM notes_meta WHERE in_trash = 0",
                [],
                |r| r.get(0),
            )?;
            if active_count > 0 {
                let rows: Vec<(i64, String, String, String, String, String, String, String)> = {
                    let mut s = self.conn.prepare(
                        "SELECT rowid, id, title, summary, topics_json, tags_json, body_raw, transcript_text
                         FROM notes_meta WHERE in_trash = 0",
                    )?;
                    let iter = s.query_map([], |r| {
                        Ok((
                            r.get(0)?,
                            r.get(1)?,
                            r.get(2)?,
                            r.get(3)?,
                            r.get(4)?,
                            r.get(5)?,
                            r.get(6)?,
                            r.get(7)?,
                        ))
                    })?;
                    iter.filter_map(|r| r.ok()).collect()
                };
                self.conn.execute_batch("BEGIN IMMEDIATE;")?;
                let tx_res = (|| -> Result<()> {
                    self.conn.execute_batch(
                        "
                        DELETE FROM notes_fts;
                        DELETE FROM notes_topics_fts;
                        DELETE FROM notes_trigram;
                        ",
                    )?;
                    let mut ins_fts = self.conn.prepare(
                        "INSERT INTO notes_fts (rowid, note_id, title_tok, summary_tok, topics_tok, tags_tok, body_tok)
                         VALUES (?1, ?2, ?3, ?4, '', ?5, ?6)",
                    )?;
                    let mut ins_topics_fts = self.conn.prepare(
                        "INSERT INTO notes_topics_fts (rowid, note_id, topics_tok) VALUES (?1, ?2, ?3)",
                    )?;
                    let mut ins_tri = self.conn.prepare(
                        "INSERT INTO notes_trigram (rowid, title, body_text) VALUES (?1, ?2, ?3)",
                    )?;
                    for (rowid, id, title, summary, topics_json, tags_json, body, transcript) in rows {
                        let topics: Vec<String> =
                            serde_json::from_str(&topics_json).unwrap_or_default();
                        let tags: Vec<String> =
                            serde_json::from_str(&tags_json).unwrap_or_default();
                        let title_tok = tokenize_for_index(&title);
                        let summary_tok = tokenize_for_index(&summary);
                        let topics_tok = tokenize_for_index(&topics.join(" "));
                        let tags_tok = tokenize_for_index(&tags.join(" "));
                        let body_for_fts = if transcript.trim().is_empty() {
                            body.clone()
                        } else {
                            format!("{}\n{}", body, transcript)
                        };
                        let body_tok = tokenize_for_index(&body_for_fts);
                        ins_fts.execute(params![
                            rowid,
                            id,
                            title_tok,
                            summary_tok,
                            tags_tok,
                            body_tok
                        ])?;
                        if !topics_tok.is_empty() {
                            ins_topics_fts.execute(params![rowid, id, topics_tok])?;
                        }
                        ins_tri.execute(params![rowid, title, body_for_fts])?;
                    }
                    self.conn.execute(
                        "INSERT OR REPLACE INTO index_meta (key, val) VALUES ('fts_v2_migrated', 1)",
                        [],
                    )?;
                    Ok(())
                })();
                match tx_res {
                    Ok(()) => self.conn.execute_batch("COMMIT;")?,
                    Err(e) => {
                        let _ = self.conn.execute_batch("ROLLBACK;");
                        return Err(e);
                    }
                }
            } else {
                self.conn.execute(
                    "INSERT OR REPLACE INTO index_meta (key, val) VALUES ('fts_v2_migrated', 1)",
                    [],
                )?;
            }
        }

        // 写路径按需禁用 FTS5 自动大合并（SQLite 写 1 篇时若触发 FTS5 后台全量段合并会导致偶发 15~25ms 尖刺，
        // 统一在 reindex / 批量重洗后显式 optimize）
        let _ = self.conn.execute_batch(
            "
            INSERT INTO notes_fts(notes_fts, rank) VALUES('automerge', 0);
            INSERT INTO notes_topics_fts(notes_topics_fts, rank) VALUES('automerge', 0);
            INSERT INTO notes_trigram(notes_trigram, rank) VALUES('automerge', 0);
            ",
        );
        Ok(())
    }

    fn current_db_rev(&self) -> i64 {
        self.conn
            .prepare_cached("SELECT val FROM index_meta WHERE key = 'vec_rev'")
            .and_then(|mut s| s.query_row([], |r| r.get::<_, i64>(0)))
            .unwrap_or(0)
    }

    fn bump_db_rev(&self) -> Result<i64> {
        self.conn.execute(
            "INSERT INTO index_meta (key, val) VALUES ('vec_rev', 1)
             ON CONFLICT(key) DO UPDATE SET val = val + 1",
            [],
        )?;
        Ok(self.current_db_rev())
    }

    fn record_vec_changelog(&self, rev: i64, note_id: &str, op: &str) -> Result<()> {
        let mut stmt = self.conn.prepare_cached(
            "INSERT OR REPLACE INTO vec_changelog (rev, note_id, op) VALUES (?1, ?2, ?3)",
        )?;
        stmt.execute(params![rev, note_id, op])?;
        if rev % 128 == 0 {
            let mut prune = self
                .conn
                .prepare_cached("DELETE FROM vec_changelog WHERE rev < ?1")?;
            let _ = prune.execute(params![rev - 1024]);
        }
        Ok(())
    }

    fn run_in_immediate_tx<T, F>(&self, f: F) -> Result<T>
    where
        F: FnOnce() -> Result<T>,
    {
        if self.conn.is_autocommit() {
            self.conn.execute_batch("BEGIN IMMEDIATE;")?;
            match f() {
                Ok(v) => {
                    self.conn.execute_batch("COMMIT;")?;
                    Ok(v)
                }
                Err(e) => {
                    let _ = self.conn.execute_batch("ROLLBACK;");
                    Err(e)
                }
            }
        } else {
            self.conn.execute_batch("SAVEPOINT mote_inner;")?;
            match f() {
                Ok(v) => {
                    self.conn.execute_batch("RELEASE SAVEPOINT mote_inner;")?;
                    Ok(v)
                }
                Err(e) => {
                    let _ = self.conn.execute_batch(
                        "ROLLBACK TO SAVEPOINT mote_inner; RELEASE SAVEPOINT mote_inner;",
                    );
                    Err(e)
                }
            }
        }
    }

    /// 确保常驻向量矩阵缓存已针对当前 `model_id` 与数据库版本号就绪：
    /// - 单飞互斥避免并发只读池缓存击穿；
    /// - 跨进程小步增量更新走 `vec_changelog` O(Δ) 同步，无需全量重载；
    /// - 全量加载使用单一读事务 + `as_blob()` 零拷贝解码 + 精确预分配，并防止 `db_rev` 倒退。
    pub fn ensure_vector_cache_loaded(&self, model_id: &str) -> Result<()> {
        let fast_rev = self.current_db_rev();
        {
            let guard = self.vector_cache.read().unwrap_or_else(|e| e.into_inner());
            if guard.loaded && guard.model_id == model_id && guard.db_rev == fast_rev {
                return Ok(());
            }
        }

        // 单飞互斥锁：防止多个并发只读连接同时触发全表重载
        let _load_guard = vector_cache_load_lock()
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        // 二次检查（可能已被前一个拿到锁的线程加载完毕）
        let (cached_loaded, cached_same_model, cached_rev) = {
            let guard = self.vector_cache.read().unwrap_or_else(|e| e.into_inner());
            (guard.loaded, guard.model_id == model_id, guard.db_rev)
        };

        // 在单一读事务中同时读取 db_rev 与数据，保证快照完全一致
        let started_read_tx = self.conn.is_autocommit();
        if started_read_tx {
            self.conn.execute_batch("BEGIN DEFERRED;")?;
        }
        let load_res = (|| -> Result<()> {
            let db_rev = self.current_db_rev();
            if cached_loaded && cached_same_model && cached_rev == db_rev {
                return Ok(());
            }

            // 尝试 O(Δ) 增量追平（同模型、缓存已加载且版本差在阈值内）
            if cached_loaded
                && cached_same_model
                && cached_rev > 0
                && db_rev > cached_rev
                && (db_rev - cached_rev) <= MAX_INCREMENTAL_VEC_REV_GAP
            {
                let mut stmt = self.conn.prepare_cached(
                    "SELECT note_id, op FROM vec_changelog WHERE rev > ?1 AND rev <= ?2 ORDER BY rev ASC",
                )?;
                let changes: Vec<(String, String)> = stmt
                    .query_map(params![cached_rev, db_rev], |r| {
                        Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
                    })?
                    .filter_map(|r| r.ok())
                    .collect();

                let needs_full = changes.is_empty()
                    || changes.iter().any(|(_, op)| op == "R" || op == "MR")
                    || changes.len() > MAX_INCREMENTAL_VEC_REV_GAP as usize;

                if !needs_full {
                    let mut touched_ids: HashSet<String> = HashSet::with_capacity(changes.len());
                    for (nid, op) in &changes {
                        // op == "C" 仅代表长文子块变更，不影响整篇向量缓存
                        if op != "C" && !nid.is_empty() {
                            touched_ids.insert(nid.clone());
                        }
                    }

                    if touched_ids.is_empty() {
                        let mut guard = self.vector_cache.write().unwrap_or_else(|e| e.into_inner());
                        if guard.loaded && guard.model_id == model_id && db_rev >= guard.db_rev {
                            guard.db_rev = db_rev;
                        }
                        return Ok(());
                    }

                    let mut latest_rows: HashMap<
                        String,
                        (
                            Vec<String>,
                            bool,
                            u8,
                            NoteKind,
                            i64,
                            i64,
                            Vec<String>,
                            Option<Vec<f32>>,
                        ),
                    > = HashMap::with_capacity(touched_ids.len());
                    let mut fetch_stmt = self.conn.prepare_cached(
                        "SELECT m.topics_json, m.topics_locked, m.in_trash,
                                m.has_image, m.has_code, m.has_todo, m.has_link, m.has_audio,
                                m.note_kind,
                                m.created_at_ms, m.updated_at_ms, m.tags_json, e.vector
                         FROM notes_meta m
                         LEFT JOIN note_embeddings e ON e.note_id = m.id AND e.model_id = ?2
                         WHERE m.id = ?1",
                    )?;
                    for nid in &touched_ids {
                        let row_opt = fetch_stmt
                            .query_row(params![nid, model_id], |r| {
                                let topics_json: String = r.get(0)?;
                                let locked: i64 = r.get(1)?;
                                let in_trash: i64 = r.get(2)?;
                                let flags = pack_note_flags(
                                    r.get::<_, i64>(3)? != 0,
                                    r.get::<_, i64>(4)? != 0,
                                    r.get::<_, i64>(5)? != 0,
                                    r.get::<_, i64>(6)? != 0,
                                    r.get::<_, i64>(7)? != 0,
                                );
                                let note_kind_str: String = r.get(8)?;
                                let note_kind = NoteKind::from_str_lossy(&note_kind_str);
                                let created_at_ms: i64 = r.get(9)?;
                                let updated_at_ms: i64 = r.get(10)?;
                                let tags_json: String = r.get(11)?;
                                let blob_opt: Option<Vec<u8>> = r.get(12)?;
                                Ok((
                                    topics_json,
                                    locked != 0,
                                    in_trash != 0,
                                    flags,
                                    note_kind,
                                    created_at_ms,
                                    updated_at_ms,
                                    tags_json,
                                    blob_opt,
                                ))
                            })
                            .optional()?;
                        if let Some((
                            topics_json,
                            locked,
                            in_trash,
                            flags,
                            note_kind,
                            created_at_ms,
                            updated_at_ms,
                            tags_json,
                            blob_opt,
                        )) = row_opt
                        {
                            if !in_trash {
                                let topics: Vec<String> =
                                    serde_json::from_str(&topics_json).unwrap_or_default();
                                let tags_lc: Vec<String> =
                                    serde_json::from_str::<Vec<String>>(&tags_json)
                                        .unwrap_or_default()
                                        .into_iter()
                                        .map(|t| t.to_lowercase())
                                        .collect();
                                let vec_opt = blob_opt.map(|b| decode_vector_le(&b));
                                latest_rows.insert(
                                    nid.clone(),
                                    (
                                        topics,
                                        locked,
                                        flags,
                                        note_kind,
                                        created_at_ms,
                                        updated_at_ms,
                                        tags_lc,
                                        vec_opt,
                                    ),
                                );
                            }
                        }
                    }

                    let mut guard = self.vector_cache.write().unwrap_or_else(|e| e.into_inner());
                    if guard.loaded && guard.model_id == model_id && db_rev >= guard.db_rev {
                        for nid in touched_ids {
                            if let Some((
                                topics,
                                locked,
                                flags,
                                note_kind,
                                created_at_ms,
                                updated_at_ms,
                                tags_lc,
                                Some(vec),
                            )) = latest_rows.remove(&nid)
                            {
                                if !vec.is_empty() {
                                    guard.upsert_row_full(
                                        &nid,
                                        &vec,
                                        topics,
                                        locked,
                                        flags,
                                        note_kind,
                                        created_at_ms,
                                        updated_at_ms,
                                        tags_lc,
                                    );
                                } else {
                                    guard.remove_row(&nid);
                                }
                            } else {
                                guard.remove_row(&nid);
                            }
                        }
                        guard.db_rev = db_rev;
                        return Ok(());
                    }
                }
            }

            // 全量加载：先查行数与维度精确预分配，再使用 get_ref().as_blob() 零拷贝直写扁平矩阵
            let (est_rows, est_dims): (i64, i64) = self
                .conn
                .prepare_cached(
                    "SELECT COUNT(*), COALESCE(MAX(e.dims), 0)
                     FROM notes_meta m
                     JOIN note_embeddings e ON e.note_id = m.id
                     WHERE m.in_trash = 0 AND e.model_id = ?1",
                )?
                .query_row(params![model_id], |r| Ok((r.get(0)?, r.get(1)?)))?;
            let est_rows = est_rows.max(0) as usize;
            let est_dims = est_dims.max(0) as usize;

            let mut stmt = self.conn.prepare_cached(
                "
                SELECT m.id, m.topics_json, m.topics_locked, e.dims, e.vector,
                       m.has_image, m.has_code, m.has_todo, m.has_link, m.has_audio,
                       m.note_kind,
                       m.created_at_ms, m.updated_at_ms, m.tags_json
                FROM notes_meta m
                JOIN note_embeddings e ON e.note_id = m.id
                WHERE m.in_trash = 0 AND e.model_id = ?1
                ",
            )?;

            let mut ids = Vec::with_capacity(est_rows);
            let mut id_to_row = HashMap::with_capacity(est_rows);
            let mut q_data = Vec::with_capacity(est_rows.saturating_mul(est_dims));
            let mut scales = Vec::with_capacity(est_rows);
            let mut topics_by_row = Vec::with_capacity(est_rows);
            let mut locked_by_row = Vec::with_capacity(est_rows);
            let mut flags_by_row = Vec::with_capacity(est_rows);
            let mut note_kind_by_row = Vec::with_capacity(est_rows);
            let mut created_at_ms_by_row = Vec::with_capacity(est_rows);
            let mut updated_at_ms_by_row = Vec::with_capacity(est_rows);
            let mut tags_lc_by_row = Vec::with_capacity(est_rows);
            let mut matrix_dims = 0usize;

            let mut rows = stmt.query(params![model_id])?;
            while let Some(row) = rows.next()? {
                let blob = row
                    .get_ref(4)?
                    .as_blob()
                    .map_err(|e| rusqlite::Error::FromSqlConversionFailure(4, rusqlite::types::Type::Blob, Box::new(e)))?;
                let expected = (matrix_dims > 0).then_some(matrix_dims);
                let Some((vec_len, scale)) = decode_vector_i8_into(blob, expected, &mut q_data) else {
                    continue;
                };
                if matrix_dims == 0 {
                    let dims_hint = row.get::<_, i64>(3)?.max(0) as usize;
                    matrix_dims = if dims_hint > 0 && dims_hint == vec_len {
                        dims_hint
                    } else {
                        vec_len
                    };
                }

                let id: String = row.get(0)?;
                let topics_json: String = row.get(1)?;
                let locked = row.get::<_, i64>(2)? != 0;
                let flags = pack_note_flags(
                    row.get::<_, i64>(5)? != 0,
                    row.get::<_, i64>(6)? != 0,
                    row.get::<_, i64>(7)? != 0,
                    row.get::<_, i64>(8)? != 0,
                    row.get::<_, i64>(9)? != 0,
                );
                let note_kind_str: String = row.get(10)?;
                let note_kind = NoteKind::from_str_lossy(&note_kind_str);
                let created_at_ms: i64 = row.get(11)?;
                let updated_at_ms: i64 = row.get(12)?;
                let tags_json: String = row.get(13)?;

                let row_idx = ids.len();
                ids.push(id.clone());
                id_to_row.insert(id, row_idx);
                scales.push(scale);
                let topics: Vec<String> = serde_json::from_str(&topics_json).unwrap_or_default();
                let tags_lc: Vec<String> = serde_json::from_str::<Vec<String>>(&tags_json)
                    .unwrap_or_default()
                    .into_iter()
                    .map(|t| t.to_lowercase())
                    .collect();
                topics_by_row.push(topics);
                locked_by_row.push(locked);
                flags_by_row.push(flags);
                note_kind_by_row.push(note_kind);
                created_at_ms_by_row.push(created_at_ms);
                updated_at_ms_by_row.push(updated_at_ms);
                tags_lc_by_row.push(tags_lc);
            }

            let mut guard = self.vector_cache.write().unwrap_or_else(|e| e.into_inner());
            // 防止并发写已完成更高版本号时被旧快照倒退覆盖
            if !guard.loaded || guard.model_id != model_id || db_rev >= guard.db_rev {
                guard.model_id = model_id.to_string();
                guard.dims = matrix_dims;
                guard.q_data = q_data;
                guard.scales = scales;
                guard.ids = ids;
                guard.id_to_row = id_to_row;
                guard.topics_by_row = topics_by_row;
                guard.locked_by_row = locked_by_row;
                guard.flags_by_row = flags_by_row;
                guard.note_kind_by_row = note_kind_by_row;
                guard.created_at_ms_by_row = created_at_ms_by_row;
                guard.updated_at_ms_by_row = updated_at_ms_by_row;
                guard.tags_lc_by_row = tags_lc_by_row;
                guard.centroids.clear();
                guard.centroid_sums.clear();
                guard.centroids_arc = Arc::new(HashMap::new());
                guard.centroids_dirty = true;
                guard.loaded = true;
                guard.db_rev = db_rev;
            }
            Ok(())
        })();

        if started_read_tx {
            let _ = self.conn.execute_batch("COMMIT;");
        }
        load_res
    }

    /// 确保常驻长文子块向量矩阵缓存已针对当前 `model_id` 与数据库版本号就绪：
    /// - 独立单飞锁防并发击穿；
    /// - 纯元数据改流（`"M"` / `"MR"`）零回表、零重载，直接推进 `db_rev`；
    /// - 跨进程小步增量更新走 `vec_changelog` O(Δ) 同步；全量加载使用 `as_blob()` 零拷贝直写。
    pub fn ensure_chunk_vector_cache_loaded(&self, model_id: &str) -> Result<()> {
        let fast_rev = self.current_db_rev();
        {
            let guard = self
                .chunk_vector_cache
                .read()
                .unwrap_or_else(|e| e.into_inner());
            if guard.loaded && guard.model_id == model_id && guard.db_rev == fast_rev {
                return Ok(());
            }
        }

        let _load_guard = chunk_vector_cache_load_lock()
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        let (cached_loaded, cached_same_model, cached_rev) = {
            let guard = self
                .chunk_vector_cache
                .read()
                .unwrap_or_else(|e| e.into_inner());
            (guard.loaded, guard.model_id == model_id, guard.db_rev)
        };

        let started_read_tx = self.conn.is_autocommit();
        if started_read_tx {
            self.conn.execute_batch("BEGIN DEFERRED;")?;
        }
        let load_res = (|| -> Result<()> {
            let db_rev = self.current_db_rev();
            if cached_loaded && cached_same_model && cached_rev == db_rev {
                return Ok(());
            }

            // 尝试 O(Δ) 增量追平
            if cached_loaded
                && cached_same_model
                && cached_rev > 0
                && db_rev > cached_rev
                && (db_rev - cached_rev) <= MAX_INCREMENTAL_VEC_REV_GAP
            {
                let mut stmt = self.conn.prepare_cached(
                    "SELECT note_id, op FROM vec_changelog WHERE rev > ?1 AND rev <= ?2 ORDER BY rev ASC",
                )?;
                let changes: Vec<(String, String)> = stmt
                    .query_map(params![cached_rev, db_rev], |r| {
                        Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
                    })?
                    .filter_map(|r| r.ok())
                    .collect();

                let needs_full = changes.is_empty()
                    || changes.iter().any(|(_, op)| op == "R")
                    || changes.len() > MAX_INCREMENTAL_VEC_REV_GAP as usize;

                if !needs_full {
                    let mut touched_ids: HashSet<String> = HashSet::with_capacity(changes.len());
                    for (nid, op) in &changes {
                        // 纯改流/元数据变更（"M" / "MR"）绝不触碰子块向量
                        if op != "M" && op != "MR" && !nid.is_empty() {
                            touched_ids.insert(nid.clone());
                        }
                    }

                    if touched_ids.is_empty() {
                        let mut guard = self
                            .chunk_vector_cache
                            .write()
                            .unwrap_or_else(|e| e.into_inner());
                        if guard.loaded && guard.model_id == model_id && db_rev >= guard.db_rev {
                            guard.db_rev = db_rev;
                        }
                        return Ok(());
                    }

                    let mut latest_by_note: HashMap<String, Vec<(ChunkMetaRow, Vec<f32>)>> =
                        HashMap::with_capacity(touched_ids.len());
                    let mut fetch_stmt = self.conn.prepare_cached(
                        "SELECT c.chunk_id, c.note_id, c.region, c.source_kind, c.seq, c.heading_path,
                                c.parent_idx, c.parent_start, c.parent_end, c.child_start, c.child_end,
                                c.vector
                         FROM note_chunks c
                         JOIN notes_meta m ON m.id = c.note_id
                         WHERE c.note_id = ?1 AND c.model_id = ?2 AND m.in_trash = 0
                         ORDER BY c.region ASC, c.seq ASC",
                    )?;
                    for nid in &touched_ids {
                        let mut rows = fetch_stmt.query(params![nid, model_id])?;
                        let mut list = Vec::new();
                        while let Some(r) = rows.next()? {
                            let blob = r.get_ref(11)?.as_blob().map_err(|e| {
                                rusqlite::Error::FromSqlConversionFailure(
                                    11,
                                    rusqlite::types::Type::Blob,
                                    Box::new(e),
                                )
                            })?;
                            if blob.is_empty() {
                                continue;
                            }
                            let vec = decode_vector_le(blob);
                            if vec.is_empty() {
                                continue;
                            }
                            let meta = ChunkMetaRow {
                                chunk_id: r.get(0)?,
                                note_id: r.get(1)?,
                                region: r.get(2)?,
                                source_kind: r.get(3)?,
                                seq: r.get::<_, i64>(4)?.max(0) as usize,
                                heading_path: r.get(5)?,
                                parent_idx: r.get::<_, i64>(6)?.max(0) as usize,
                                parent_start: r.get::<_, i64>(7)?.max(0) as usize,
                                parent_end: r.get::<_, i64>(8)?.max(0) as usize,
                                child_start: r.get::<_, i64>(9)?.max(0) as usize,
                                child_end: r.get::<_, i64>(10)?.max(0) as usize,
                            };
                            list.push((meta, vec));
                        }
                        latest_by_note.insert(nid.clone(), list);
                    }

                    let mut guard = self
                        .chunk_vector_cache
                        .write()
                        .unwrap_or_else(|e| e.into_inner());
                    if guard.loaded && guard.model_id == model_id && db_rev >= guard.db_rev {
                        for nid in touched_ids {
                            let list = latest_by_note.remove(&nid).unwrap_or_default();
                            guard.replace_note(&nid, list);
                        }
                        if guard.loaded {
                            guard.db_rev = db_rev;
                            return Ok(());
                        }
                    }
                }
            }

            // 全量加载：若同模型下混存老库高维子块（如 512d f32）与新库 MRL 低维子块（如 256d i8），
            // 统一以 MIN(dims) 作为矩阵维度，老库高维行加载时自动按 MRL 前缀截断并重新归一化，零丢行零重算。
            let (est_rows, min_dims): (i64, i64) = self
                .conn
                .prepare_cached(
                    "SELECT COUNT(*), COALESCE(MIN(CASE WHEN c.dims > 0 THEN c.dims END), 0)
                     FROM note_chunks c
                     JOIN notes_meta m ON m.id = c.note_id
                     WHERE m.in_trash = 0 AND c.model_id = ?1",
                )?
                .query_row(params![model_id], |r| Ok((r.get(0)?, r.get(1)?)))?;
            let est_rows = est_rows.max(0) as usize;
            let min_dims = min_dims.max(0) as usize;

            let mut stmt = self.conn.prepare_cached(
                "SELECT c.chunk_id, c.note_id, c.region, c.source_kind, c.seq, c.heading_path,
                        c.parent_idx, c.parent_start, c.parent_end, c.child_start, c.child_end,
                        c.dims, c.vector
                 FROM note_chunks c
                 JOIN notes_meta m ON m.id = c.note_id
                 WHERE m.in_trash = 0 AND c.model_id = ?1",
            )?;

            let mut metas = Vec::with_capacity(est_rows);
            let mut note_to_rows: HashMap<String, Vec<usize>> = HashMap::new();
            let mut q_data = Vec::with_capacity(est_rows.saturating_mul(min_dims));
            let mut scales = Vec::with_capacity(est_rows);
            let mut matrix_dims = min_dims;

            let mut rows = stmt.query(params![model_id])?;
            while let Some(row) = rows.next()? {
                let blob = row.get_ref(12)?.as_blob().map_err(|e| {
                    rusqlite::Error::FromSqlConversionFailure(
                        12,
                        rusqlite::types::Type::Blob,
                        Box::new(e),
                    )
                })?;
                let expected = (matrix_dims > 0).then_some(matrix_dims);
                let Some((vec_len, scale)) = decode_vector_i8_mrl_into(blob, expected, &mut q_data) else {
                    continue;
                };
                if matrix_dims == 0 {
                    let dims_hint = row.get::<_, i64>(11)?.max(0) as usize;
                    matrix_dims = if dims_hint > 0 && dims_hint == vec_len {
                        dims_hint
                    } else {
                        vec_len
                    };
                }

                let note_id: String = row.get(1)?;
                let meta = ChunkMetaRow {
                    chunk_id: row.get(0)?,
                    note_id: note_id.clone(),
                    region: row.get(2)?,
                    source_kind: row.get(3)?,
                    seq: row.get::<_, i64>(4)?.max(0) as usize,
                    heading_path: row.get(5)?,
                    parent_idx: row.get::<_, i64>(6)?.max(0) as usize,
                    parent_start: row.get::<_, i64>(7)?.max(0) as usize,
                    parent_end: row.get::<_, i64>(8)?.max(0) as usize,
                    child_start: row.get::<_, i64>(9)?.max(0) as usize,
                    child_end: row.get::<_, i64>(10)?.max(0) as usize,
                };
                let row_idx = metas.len();
                metas.push(meta);
                scales.push(scale);
                note_to_rows.entry(note_id).or_default().push(row_idx);
            }

            let mut guard = self
                .chunk_vector_cache
                .write()
                .unwrap_or_else(|e| e.into_inner());
            if !guard.loaded || guard.model_id != model_id || db_rev >= guard.db_rev {
                guard.model_id = model_id.to_string();
                guard.dims = matrix_dims;
                guard.q_data = q_data;
                guard.scales = scales;
                guard.metas = metas;
                guard.note_to_rows = note_to_rows;
                guard.loaded = true;
                guard.db_rev = db_rev;
            }
            Ok(())
        })();

        if started_read_tx {
            let _ = self.conn.execute_batch("COMMIT;");
        }
        load_res
    }

    /// 读取单篇笔记当前 `model_id` 已缓存的子块向量映射（`text_hash -> vector`），
    /// 供长笔记局部编辑时零推理复用未变更的正文与逐字稿子块。
    pub fn load_note_chunk_vectors_by_hash(
        &self,
        note_id: &str,
        model_id: &str,
    ) -> Result<HashMap<String, Vec<f32>>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT text_hash, dims, vector
             FROM note_chunks
             WHERE note_id = ?1 AND model_id = ?2 AND text_hash != ''",
        )?;
        let rows = stmt.query_map(params![note_id, model_id], |r| {
            let hash: String = r.get(0)?;
            let dims: i64 = r.get(1)?;
            let blob: Vec<u8> = r.get(2)?;
            Ok((hash, dims, blob))
        })?;
        let mut out = HashMap::new();
        for row in rows {
            let (hash, dims, blob) = row?;
            if dims > 0 {
                let vec = decode_vector_le(&blob);
                if vec.len() == dims as usize {
                    out.insert(hash, vec);
                }
            }
        }
        Ok(out)
    }

    /// 读取单篇笔记指定 `region` 在当前 `model_id` 下的既有子块行（供分区局部 Diff 与旧向量复用）：
    /// - `region == "transcript"`：同时包含老库 `region == '' AND source_kind == 'transcript'` 行；
    /// - `region == "notes"` 或 `"summary"`：同时包含老库 `region == '' AND source_kind == 'body'` 行，
    ///   以便首次同步老库笔记时零推理复用旧正文向量；
    /// - 其他自定义 `region`：严格匹配 `region = ?3`。
    pub fn load_note_chunks_for_region(
        &self,
        note_id: &str,
        region: &str,
        model_id: &str,
    ) -> Result<Vec<ExistingChunkRow>> {
        let mut out = Vec::new();
        let map_row = |r: &rusqlite::Row<'_>| -> rusqlite::Result<ExistingChunkRow> {
            Ok(ExistingChunkRow {
                chunk_id: r.get(0)?,
                region: r.get(1)?,
                source_kind: r.get(2)?,
                parent_idx: r.get(3)?,
                child_idx: r.get(4)?,
                parent_start: r.get(5)?,
                parent_end: r.get(6)?,
                child_start: r.get(7)?,
                child_end: r.get(8)?,
                heading_path: r.get(9)?,
                text_hash: r.get(10)?,
                vector_bytes: r.get(11)?,
            })
        };

        if region == "transcript" {
            let mut stmt = self.conn.prepare_cached(
                "SELECT chunk_id, region, source_kind, parent_idx, seq,
                        parent_start, parent_end, child_start, child_end,
                        heading_path, text_hash, vector
                 FROM note_chunks
                 WHERE note_id = ?1 AND model_id = ?2
                   AND (region = 'transcript' OR (region = '' AND source_kind = 'transcript'))
                 ORDER BY seq ASC, chunk_id ASC",
            )?;
            let rows = stmt.query_map(params![note_id, model_id], map_row)?;
            for row in rows {
                out.push(row?);
            }
        } else if region == "notes" || region == "summary" {
            let mut stmt = self.conn.prepare_cached(
                "SELECT chunk_id, region, source_kind, parent_idx, seq,
                        parent_start, parent_end, child_start, child_end,
                        heading_path, text_hash, vector
                 FROM note_chunks
                 WHERE note_id = ?1 AND model_id = ?2
                   AND (region = ?3 OR (region = '' AND source_kind = 'body'))
                 ORDER BY seq ASC, chunk_id ASC",
            )?;
            let rows = stmt.query_map(params![note_id, model_id, region], map_row)?;
            for row in rows {
                out.push(row?);
            }
        } else {
            let mut stmt = self.conn.prepare_cached(
                "SELECT chunk_id, region, source_kind, parent_idx, seq,
                        parent_start, parent_end, child_start, child_end,
                        heading_path, text_hash, vector
                 FROM note_chunks
                 WHERE note_id = ?1 AND model_id = ?2 AND region = ?3
                 ORDER BY seq ASC, chunk_id ASC",
            )?;
            let rows = stmt.query_map(params![note_id, model_id, region], map_row)?;
            for row in rows {
                out.push(row?);
            }
        }
        Ok(out)
    }

    /// 单事务执行分区行级三态 Diff 并增量更新 `ChunkVectorCache`：
    /// - 状态 1（`unchanged`）：`chunk_id`/`region`/`model_id`/`source_kind`/`seq`/`heading_path`/偏移/`text_hash` 均一致 -> **0 SQL 写**；
    /// - 状态 2（`offset_only_updated`）：`text_hash` 与 `model_id` 一致仅偏移/序号/`chunk_id` 变化 -> 轻量 `UPDATE` 元数据，绝不重写向量 BLOB（采用临时 `chunk_id` 两步重排避免 PRIMARY KEY 冲突）；
    /// - 状态 3（`upserted`）：真正新增或内容变更的行 -> 写入新向量 BLOB；
    /// - 删除该 `region` 多余旧行（`transcript` 同步清理残留 `region='' AND source_kind='transcript'`，`notes` 同步清理残留 `region='' AND source_kind='body'`，`summary` 在 `notes` 已迁移或已存在时一并清理残留 `region='' AND source_kind='body'`，否则仅迁移被本 `summary` 复用的老行以免误删待同步的 `notes` 向量）；
    /// - 内存 `ChunkVectorCache` 仅替换该 `(note_id, region)` 条目，绝不触碰其他 `region` 的磁盘行或内存缓存。
    pub fn sync_region_chunks_diff(
        &self,
        note_id: &str,
        region: &str,
        model_id: &str,
        items: &[ChunkInsertItem],
    ) -> Result<RegionSyncStats> {
        #[derive(Debug)]
        struct ExistingMeta {
            chunk_id: String,
            region: String,
            source_kind: String,
            seq: i64,
            heading_path: String,
            parent_idx: i64,
            parent_start: i64,
            parent_end: i64,
            child_start: i64,
            child_end: i64,
            text_hash: String,
            model_id: String,
            dims: i64,
            /// 当此行未被匹配时，是否应由本次 `sync_region_chunks_diff` 删除
            deletable_if_unused: bool,
        }

        enum ItemPlan {
            Unchanged,
            OffsetOnly { existing_idx: usize },
            Upsert,
        }

        let updated_at = Local::now().to_rfc3339();
        let (rev_opt, stats, cache_items, legacy_sk_for_cache, extra_removed_ids) =
            self.run_in_immediate_tx(|| {
                let in_trash_opt: Option<i64> = self
                    .conn
                    .prepare_cached("SELECT in_trash FROM notes_meta WHERE id = ?1")?
                    .query_row(params![note_id], |r| r.get(0))
                    .optional()?;
                let Some(in_trash) = in_trash_opt else {
                    return Ok((
                        None,
                        RegionSyncStats::default(),
                        Vec::new(),
                        None,
                        HashSet::new(),
                    ));
                };

                let mut has_notes_migrated = false;
                if region == "summary" {
                    let exists_flag: i64 = self
                        .conn
                        .prepare_cached(
                            "SELECT CASE WHEN EXISTS (
                                 SELECT 1 FROM note_chunks WHERE note_id = ?1 AND region = 'notes'
                             ) OR EXISTS (
                                 SELECT 1 FROM note_region_fingerprints
                                 WHERE note_id = ?1 AND region = 'notes' AND model_id = ?2
                             ) THEN 1 ELSE 0 END",
                        )?
                        .query_row(params![note_id, model_id], |r| r.get(0))?;
                    has_notes_migrated = exists_flag != 0;
                }

                // 拉取该分区作用域内的所有既有行（含不同 model_id 以防换模型时撞 chunk_id 主键）
                let mut existing: Vec<ExistingMeta> = Vec::new();
                let map_ex = |r: &rusqlite::Row<'_>,
                              deletable_fn: &dyn Fn(&str) -> bool|
                 -> rusqlite::Result<ExistingMeta> {
                    let row_region: String = r.get(1)?;
                    let deletable_if_unused = deletable_fn(&row_region);
                    Ok(ExistingMeta {
                        chunk_id: r.get(0)?,
                        region: row_region,
                        source_kind: r.get(2)?,
                        seq: r.get(3)?,
                        heading_path: r.get(4)?,
                        parent_idx: r.get(5)?,
                        parent_start: r.get(6)?,
                        parent_end: r.get(7)?,
                        child_start: r.get(8)?,
                        child_end: r.get(9)?,
                        text_hash: r.get(10)?,
                        model_id: r.get(11)?,
                        dims: r.get(12)?,
                        deletable_if_unused,
                    })
                };

                let legacy_sk_for_cache: Option<&'static str> = if region == "transcript" {
                    let mut stmt = self.conn.prepare_cached(
                        "SELECT chunk_id, region, source_kind, seq, heading_path,
                                parent_idx, parent_start, parent_end, child_start, child_end,
                                text_hash, model_id, dims
                         FROM note_chunks
                         WHERE note_id = ?1
                           AND (region = 'transcript' OR (region = '' AND source_kind = 'transcript'))
                         ORDER BY seq ASC, chunk_id ASC",
                    )?;
                    let rows = stmt.query_map(params![note_id], |r| map_ex(r, &|_| true))?;
                    for r in rows {
                        existing.push(r?);
                    }
                    Some("transcript")
                } else if region == "notes" {
                    let mut stmt = self.conn.prepare_cached(
                        "SELECT chunk_id, region, source_kind, seq, heading_path,
                                parent_idx, parent_start, parent_end, child_start, child_end,
                                text_hash, model_id, dims
                         FROM note_chunks
                         WHERE note_id = ?1
                           AND (region = 'notes' OR (region = '' AND source_kind = 'body'))
                         ORDER BY seq ASC, chunk_id ASC",
                    )?;
                    let rows = stmt.query_map(params![note_id], |r| map_ex(r, &|_| true))?;
                    for r in rows {
                        existing.push(r?);
                    }
                    Some("body")
                } else if region == "summary" {
                    let mut stmt = self.conn.prepare_cached(
                        "SELECT chunk_id, region, source_kind, seq, heading_path,
                                parent_idx, parent_start, parent_end, child_start, child_end,
                                text_hash, model_id, dims
                         FROM note_chunks
                         WHERE note_id = ?1
                           AND (region = 'summary' OR (region = '' AND source_kind = 'body'))
                         ORDER BY seq ASC, chunk_id ASC",
                    )?;
                    let rows = stmt.query_map(params![note_id], |r| {
                        map_ex(r, &|row_reg| row_reg == "summary" || has_notes_migrated)
                    })?;
                    for r in rows {
                        existing.push(r?);
                    }
                    if has_notes_migrated {
                        Some("body")
                    } else {
                        None
                    }
                } else {
                    let mut stmt = self.conn.prepare_cached(
                        "SELECT chunk_id, region, source_kind, seq, heading_path,
                                parent_idx, parent_start, parent_end, child_start, child_end,
                                text_hash, model_id, dims
                         FROM note_chunks
                         WHERE note_id = ?1 AND region = ?2
                         ORDER BY seq ASC, chunk_id ASC",
                    )?;
                    let rows = stmt.query_map(params![note_id, region], |r| map_ex(r, &|_| true))?;
                    for r in rows {
                        existing.push(r?);
                    }
                    None
                };

                // 回收站笔记不允许保留有效子块，仅清理既有行
                let active_items: &[ChunkInsertItem] = if in_trash == 0 { items } else { &[] };

                // 建索引加速 Pass 1 / Pass 2 匹配
                let mut ex_by_chunk_id: HashMap<&str, usize> =
                    HashMap::with_capacity(existing.len());
                let mut ex_by_hash: HashMap<&str, Vec<usize>> = HashMap::new();
                for (idx, ex) in existing.iter().enumerate() {
                    ex_by_chunk_id.insert(ex.chunk_id.as_str(), idx);
                    if ex.model_id == model_id && !ex.text_hash.is_empty() && ex.dims > 0 {
                        ex_by_hash.entry(ex.text_hash.as_str()).or_default().push(idx);
                    }
                }
                // 每个 text_hash 桶内优先选择已属于目标 region 的行，其次老行，保证稳定性
                for bucket in ex_by_hash.values_mut() {
                    bucket.sort_by_key(|&idx| if existing[idx].region == region { 0u8 } else { 1u8 });
                }

                let mut used_existing = vec![false; existing.len()];
                let mut plans: Vec<Option<ItemPlan>> = Vec::with_capacity(active_items.len());
                for _ in 0..active_items.len() {
                    plans.push(None);
                }

                // Pass 1: 精确匹配（所有元数据 + text_hash + model_id + region 完全一致 -> 0 SQL 写）
                for (i, item) in active_items.iter().enumerate() {
                    if item.text_hash.is_empty() {
                        continue;
                    }
                    if let Some(&ex_idx) = ex_by_chunk_id.get(item.chunk_id.as_str()) {
                        if used_existing[ex_idx] {
                            continue;
                        }
                        let ex = &existing[ex_idx];
                        let dims_ok = if item.vector.is_empty() {
                            ex.dims > 0
                        } else {
                            ex.dims == item.vector.len() as i64
                        };
                        if ex.region == region
                            && ex.model_id == model_id
                            && ex.source_kind == item.source_kind
                            && ex.seq == item.seq as i64
                            && ex.heading_path == item.heading_path
                            && ex.parent_idx == item.parent_idx as i64
                            && ex.parent_start == item.parent_start as i64
                            && ex.parent_end == item.parent_end as i64
                            && ex.child_start == item.child_start as i64
                            && ex.child_end == item.child_end as i64
                            && ex.text_hash == item.text_hash
                            && dims_ok
                        {
                            used_existing[ex_idx] = true;
                            plans[i] = Some(ItemPlan::Unchanged);
                        }
                    }
                }

                // Pass 2: 同 text_hash 复用旧向量 BLOB（仅偏移/序号/heading/region/chunk_id 变化）
                for (i, item) in active_items.iter().enumerate() {
                    if plans[i].is_some() || item.text_hash.is_empty() {
                        continue;
                    }
                    // 优先复用相同 chunk_id 的行（免重命名）
                    let mut chosen: Option<usize> = None;
                    if let Some(&ex_idx) = ex_by_chunk_id.get(item.chunk_id.as_str()) {
                        if !used_existing[ex_idx] {
                            let ex = &existing[ex_idx];
                            let dims_ok = if item.vector.is_empty() {
                                ex.dims > 0
                            } else {
                                ex.dims == item.vector.len() as i64
                            };
                            if ex.model_id == model_id
                                && ex.text_hash == item.text_hash
                                && dims_ok
                            {
                                chosen = Some(ex_idx);
                            }
                        }
                    }
                    if chosen.is_none() {
                        if let Some(bucket) = ex_by_hash.get(item.text_hash.as_str()) {
                            for &ex_idx in bucket {
                                if used_existing[ex_idx] {
                                    continue;
                                }
                                let ex = &existing[ex_idx];
                                let dims_ok = if item.vector.is_empty() {
                                    ex.dims > 0
                                } else {
                                    ex.dims == item.vector.len() as i64
                                };
                                if dims_ok {
                                    chosen = Some(ex_idx);
                                    break;
                                }
                            }
                        }
                    }
                    if let Some(ex_idx) = chosen {
                        used_existing[ex_idx] = true;
                        plans[i] = Some(ItemPlan::OffsetOnly {
                            existing_idx: ex_idx,
                        });
                    }
                }

                // Pass 3: 剩余有效项（vector 非空）归为 Upsert
                for (i, item) in active_items.iter().enumerate() {
                    if plans[i].is_none() && !item.vector.is_empty() {
                        plans[i] = Some(ItemPlan::Upsert);
                    }
                }

                let mut stats = RegionSyncStats::default();
                let mut offset_updates: Vec<(usize, usize)> = Vec::new(); // (item_idx, existing_idx)
                let mut upserts: Vec<usize> = Vec::new();
                let mut deletes: Vec<usize> = Vec::new();
                let mut extra_removed_ids: HashSet<String> = HashSet::new();

                for (i, plan) in plans.iter().enumerate() {
                    match plan {
                        Some(ItemPlan::Unchanged) => stats.unchanged += 1,
                        Some(ItemPlan::OffsetOnly { existing_idx }) => {
                            stats.offset_only_updated += 1;
                            offset_updates.push((i, *existing_idx));
                            let ex = &existing[*existing_idx];
                            if ex.region != region {
                                extra_removed_ids.insert(ex.chunk_id.clone());
                            }
                        }
                        Some(ItemPlan::Upsert) => {
                            stats.upserted += 1;
                            upserts.push(i);
                        }
                        None => {}
                    }
                }

                for (ex_idx, ex) in existing.iter().enumerate() {
                    if !used_existing[ex_idx] && ex.deletable_if_unused {
                        stats.deleted += 1;
                        deletes.push(ex_idx);
                        if ex.region != region {
                            extra_removed_ids.insert(ex.chunk_id.clone());
                        }
                    }
                }

                // 完全 0 变更：0 SQL 写直接短路返回！
                if stats.offset_only_updated == 0 && stats.upserted == 0 && stats.deleted == 0 {
                    return Ok((None, stats, Vec::new(), None, HashSet::new()));
                }

                // Step 1: 删除所有多余旧行，释放 chunk_id 主键空间
                if !deletes.is_empty() {
                    let mut del_stmt = self
                        .conn
                        .prepare_cached("DELETE FROM note_chunks WHERE chunk_id = ?1")?;
                    for ex_idx in &deletes {
                        del_stmt.execute(params![existing[*ex_idx].chunk_id])?;
                    }
                }

                // Step 2: 对需要变更 chunk_id 的 OffsetOnly 行先改名为临时 ID，彻底消除重排 PRIMARY KEY 冲突
                let mut temp_ids: Vec<(usize, String)> = Vec::new();
                if !offset_updates.is_empty() {
                    let mut rename_stmt = self
                        .conn
                        .prepare_cached("UPDATE note_chunks SET chunk_id = ?2 WHERE chunk_id = ?1")?;
                    for (seq_n, &(item_idx, ex_idx)) in offset_updates.iter().enumerate() {
                        let old_id = &existing[ex_idx].chunk_id;
                        let new_id = &active_items[item_idx].chunk_id;
                        if old_id != new_id {
                            let tmp_id = format!("__mote_tmp__{note_id}__{seq_n}__{old_id}");
                            rename_stmt.execute(params![old_id, tmp_id])?;
                            temp_ids.push((item_idx, tmp_id));
                        }
                    }
                }

                // Step 3: 轻量 UPDATE 元数据列（绝不碰 vector / dims BLOB）
                if !offset_updates.is_empty() {
                    let temp_map: HashMap<usize, &str> = temp_ids
                        .iter()
                        .map(|(item_idx, tmp)| (*item_idx, tmp.as_str()))
                        .collect();
                    let mut upd_same_id = self.conn.prepare_cached(
                        "UPDATE note_chunks
                         SET region = ?2, source_kind = ?3, seq = ?4, heading_path = ?5,
                             parent_idx = ?6, parent_start = ?7, parent_end = ?8,
                             child_start = ?9, child_end = ?10, updated_at = ?11
                         WHERE chunk_id = ?1",
                    )?;
                    let mut upd_new_id = self.conn.prepare_cached(
                        "UPDATE note_chunks
                         SET chunk_id = ?2, region = ?3, source_kind = ?4, seq = ?5,
                             heading_path = ?6, parent_idx = ?7, parent_start = ?8,
                             parent_end = ?9, child_start = ?10, child_end = ?11, updated_at = ?12
                         WHERE chunk_id = ?1",
                    )?;
                    for &(item_idx, _) in &offset_updates {
                        let item = &active_items[item_idx];
                        if let Some(&tmp_id) = temp_map.get(&item_idx) {
                            upd_new_id.execute(params![
                                tmp_id,
                                item.chunk_id,
                                region,
                                item.source_kind,
                                item.seq as i64,
                                item.heading_path,
                                item.parent_idx as i64,
                                item.parent_start as i64,
                                item.parent_end as i64,
                                item.child_start as i64,
                                item.child_end as i64,
                                updated_at,
                            ])?;
                        } else {
                            upd_same_id.execute(params![
                                item.chunk_id,
                                region,
                                item.source_kind,
                                item.seq as i64,
                                item.heading_path,
                                item.parent_idx as i64,
                                item.parent_start as i64,
                                item.parent_end as i64,
                                item.child_start as i64,
                                item.child_end as i64,
                                updated_at,
                            ])?;
                        }
                    }
                }

                // Step 4: 写入真正新增/变更的子块与新向量 BLOB
                if !upserts.is_empty() {
                    let mut ins = self.conn.prepare_cached(
                        "INSERT OR REPLACE INTO note_chunks (
                            chunk_id, note_id, region, source_kind, seq, heading_path,
                            parent_idx, parent_start, parent_end, child_start, child_end,
                            text_hash, model_id, dims, vector, updated_at
                        ) VALUES (
                            ?1, ?2, ?3, ?4, ?5, ?6,
                            ?7, ?8, ?9, ?10, ?11,
                            ?12, ?13, ?14, ?15, ?16
                        )",
                    )?;
                    for &item_idx in &upserts {
                        let item = &active_items[item_idx];
                        let blob = encode_vector_i8(&item.vector);
                        ins.execute(params![
                            item.chunk_id,
                            note_id,
                            region,
                            item.source_kind,
                            item.seq as i64,
                            item.heading_path,
                            item.parent_idx as i64,
                            item.parent_start as i64,
                            item.parent_end as i64,
                            item.child_start as i64,
                            item.child_end as i64,
                            item.text_hash,
                            model_id,
                            item.vector.len() as i64,
                            blob,
                            updated_at,
                        ])?;
                    }
                }

                // 准备内存 ChunkVectorCache 的分区增量条目（仅当某复用项调用方传空 vec 时按需读回 DB BLOB）
                let mut cache_items: Vec<(ChunkMetaRow, Vec<f32>)> =
                    Vec::with_capacity(active_items.len());
                let mut vec_fetch_stmt: Option<rusqlite::CachedStatement<'_>> = None;
                for (i, plan) in plans.iter().enumerate() {
                    if plan.is_none() {
                        continue;
                    }
                    let item = &active_items[i];
                    let vec = if !item.vector.is_empty() {
                        item.vector.clone()
                    } else {
                        let stmt = match vec_fetch_stmt.as_mut() {
                            Some(s) => s,
                            None => {
                                vec_fetch_stmt = Some(self.conn.prepare_cached(
                                    "SELECT vector FROM note_chunks WHERE chunk_id = ?1",
                                )?);
                                vec_fetch_stmt.as_mut().unwrap()
                            }
                        };
                        let blob_opt: Option<Vec<u8>> = stmt
                            .query_row(params![item.chunk_id], |r| r.get(0))
                            .optional()?;
                        let Some(blob) = blob_opt else {
                            continue;
                        };
                        decode_vector_le(&blob)
                    };
                    if vec.is_empty() {
                        continue;
                    }
                    cache_items.push((
                        ChunkMetaRow {
                            chunk_id: item.chunk_id.clone(),
                            note_id: note_id.to_string(),
                            region: region.to_string(),
                            source_kind: item.source_kind.clone(),
                            seq: item.seq,
                            heading_path: item.heading_path.clone(),
                            parent_idx: item.parent_idx,
                            parent_start: item.parent_start,
                            parent_end: item.parent_end,
                            child_start: item.child_start,
                            child_end: item.child_end,
                        },
                        vec,
                    ));
                }

                let rev = self.bump_db_rev()?;
                self.record_vec_changelog(rev, note_id, "C")?;
                Ok((
                    Some(rev),
                    stats,
                    cache_items,
                    legacy_sk_for_cache,
                    extra_removed_ids,
                ))
            })?;

        if let Some(rev) = rev_opt {
            // 同步推进整篇缓存 db_rev（无需重载整篇矩阵）
            {
                let mut doc_guard = self.vector_cache.write().unwrap_or_else(|e| e.into_inner());
                if doc_guard.loaded && (doc_guard.db_rev + 1 == rev || doc_guard.db_rev == rev) {
                    doc_guard.db_rev = rev;
                }
            }
            // 增量更新内存 ChunkVectorCache：只替换该 (note_id, region)，绝不触碰其他 region
            {
                let mut guard = self
                    .chunk_vector_cache
                    .write()
                    .unwrap_or_else(|e| e.into_inner());
                if guard.loaded && guard.model_id == model_id {
                    let rev_contiguous = guard.db_rev + 1 == rev || guard.db_rev == rev;
                    guard.replace_note_region(
                        note_id,
                        region,
                        legacy_sk_for_cache,
                        if extra_removed_ids.is_empty() {
                            None
                        } else {
                            Some(&extra_removed_ids)
                        },
                        cache_items,
                    );
                    if guard.loaded && rev_contiguous {
                        guard.db_rev = rev;
                    }
                }
            }
        }

        Ok(stats)
    }

    /// 删除单篇笔记指定 `region` 的子块向量与对应 `note_region_fingerprints`，
    /// 并仅从内存 `ChunkVectorCache` 中移除该分区条目（绝不触碰其他分区）。
    pub fn delete_note_chunks_for_region(&self, note_id: &str, region: &str) -> Result<()> {
        let (rev_opt, legacy_sk_for_cache) = self.run_in_immediate_tx(|| {
            let (deleted, legacy_sk): (usize, Option<&'static str>) = if region == "transcript" {
                let d = self
                    .conn
                    .prepare_cached(
                        "DELETE FROM note_chunks
                         WHERE note_id = ?1
                           AND (region = 'transcript' OR (region = '' AND source_kind = 'transcript'))",
                    )?
                    .execute(params![note_id])?;
                (d, Some("transcript"))
            } else if region == "notes" {
                let d = self
                    .conn
                    .prepare_cached(
                        "DELETE FROM note_chunks
                         WHERE note_id = ?1
                           AND (region = 'notes' OR (region = '' AND source_kind = 'body'))",
                    )?
                    .execute(params![note_id])?;
                (d, Some("body"))
            } else {
                let d = self
                    .conn
                    .prepare_cached(
                        "DELETE FROM note_chunks WHERE note_id = ?1 AND region = ?2",
                    )?
                    .execute(params![note_id, region])?;
                (d, None)
            };

            self.conn
                .prepare_cached(
                    "DELETE FROM note_region_fingerprints WHERE note_id = ?1 AND region = ?2",
                )?
                .execute(params![note_id, region])?;

            if deleted > 0 {
                let rev = self.bump_db_rev()?;
                self.record_vec_changelog(rev, note_id, "C")?;
                Ok((Some(rev), legacy_sk))
            } else {
                Ok((None, legacy_sk))
            }
        })?;

        if let Some(rev) = rev_opt {
            {
                let mut doc_guard = self.vector_cache.write().unwrap_or_else(|e| e.into_inner());
                if doc_guard.loaded && (doc_guard.db_rev + 1 == rev || doc_guard.db_rev == rev) {
                    doc_guard.db_rev = rev;
                }
            }
            {
                let mut guard = self
                    .chunk_vector_cache
                    .write()
                    .unwrap_or_else(|e| e.into_inner());
                if guard.loaded {
                    let rev_contiguous = guard.db_rev + 1 == rev || guard.db_rev == rev;
                    guard.remove_note_region(note_id, region, legacy_sk_for_cache, None);
                    if rev_contiguous {
                        guard.db_rev = rev;
                    }
                }
            }
        }
        Ok(())
    }

    /// 读取单篇笔记指定 `(region, model_id)` 的已落盘内容指纹
    pub fn get_region_fingerprint(
        &self,
        note_id: &str,
        region: &str,
        model_id: &str,
    ) -> Result<Option<String>> {
        let hash: Option<String> = self
            .conn
            .prepare_cached(
                "SELECT content_hash
                 FROM note_region_fingerprints
                 WHERE note_id = ?1 AND region = ?2 AND model_id = ?3",
            )?
            .query_row(params![note_id, region, model_id], |r| r.get(0))
            .optional()?;
        Ok(hash)
    }

    /// 写入或更新单篇笔记指定 `(region, model_id)` 的内容指纹
    pub fn upsert_region_fingerprint(
        &self,
        note_id: &str,
        region: &str,
        model_id: &str,
        content_hash: &str,
    ) -> Result<()> {
        let updated_at = Local::now().to_rfc3339();
        self.conn
            .prepare_cached(
                "INSERT INTO note_region_fingerprints (note_id, region, model_id, content_hash, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5)
                 ON CONFLICT(note_id, region, model_id) DO UPDATE SET
                     content_hash = excluded.content_hash,
                     updated_at = excluded.updated_at",
            )?
            .execute(params![note_id, region, model_id, content_hash, updated_at])?;
        Ok(())
    }

    /// 删除单篇笔记的全部区域指纹记录
    pub fn delete_note_region_fingerprints(&self, note_id: &str) -> Result<()> {
        self.conn
            .prepare_cached("DELETE FROM note_region_fingerprints WHERE note_id = ?1")?
            .execute(params![note_id])?;
        Ok(())
    }

    /// 读取单篇笔记当前 `model_id` 的整篇向量有效输入哈希（用于 `embed_hash` 短路零推理跳过）；
    /// 老库未写入 `embed_hash`（空串）或模型不匹配时返回 `Ok(None)`。
    pub fn get_note_embedding_hash(
        &self,
        note_id: &str,
        model_id: &str,
    ) -> Result<Option<String>> {
        let hash: Option<String> = self
            .conn
            .prepare_cached(
                "SELECT embed_hash FROM note_embeddings WHERE note_id = ?1 AND model_id = ?2",
            )?
            .query_row(params![note_id, model_id], |r| r.get(0))
            .optional()?;
        Ok(hash.filter(|h| !h.is_empty()))
    }

    /// 写入单篇笔记整篇向量并记录 `embed_hash`，同时增量同步常驻 `VectorMatrixCache`
    pub fn upsert_note_embedding_with_hash(
        &self,
        note_id: &str,
        model_id: &str,
        vector: &[f32],
        embed_hash: &str,
    ) -> Result<()> {
        if vector.is_empty() {
            return Ok(());
        }
        let blob = encode_vector_i8(vector);
        let updated_str = Local::now().to_rfc3339();

        let (rev, meta_info) = self.run_in_immediate_tx(|| {
            let meta_row: Option<(String, i64, i64, u8, NoteKind, i64, i64, String)> = self
                .conn
                .prepare_cached(
                    "SELECT topics_json, topics_locked, in_trash,
                            has_image, has_code, has_todo, has_link, has_audio,
                            note_kind,
                            created_at_ms, updated_at_ms, tags_json
                     FROM notes_meta WHERE id = ?1",
                )?
                .query_row(params![note_id], |r| {
                    let flags = pack_note_flags(
                        r.get::<_, i64>(3)? != 0,
                        r.get::<_, i64>(4)? != 0,
                        r.get::<_, i64>(5)? != 0,
                        r.get::<_, i64>(6)? != 0,
                        r.get::<_, i64>(7)? != 0,
                    );
                    let note_kind_str: String = r.get(8)?;
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        flags,
                        NoteKind::from_str_lossy(&note_kind_str),
                        r.get(9)?,
                        r.get(10)?,
                        r.get(11)?,
                    ))
                })
                .optional()?;

            let Some((
                topics_json,
                locked,
                in_trash,
                flags,
                note_kind,
                created_at_ms,
                updated_at_ms,
                tags_json,
            )) = meta_row
            else {
                let rev = self.current_db_rev();
                return Ok((rev, None));
            };
            if in_trash != 0 {
                let rev = self.current_db_rev();
                return Ok((
                    rev,
                    Some((
                        topics_json,
                        locked != 0,
                        true,
                        flags,
                        note_kind,
                        created_at_ms,
                        updated_at_ms,
                        tags_json,
                    )),
                ));
            }

            self.conn
                .prepare_cached(
                    "
                    INSERT INTO note_embeddings (note_id, model_id, dims, vector, embed_hash, updated_at)
                    VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                    ON CONFLICT(note_id) DO UPDATE SET
                        model_id = excluded.model_id,
                        dims = excluded.dims,
                        vector = excluded.vector,
                        embed_hash = excluded.embed_hash,
                        updated_at = excluded.updated_at
                    ",
                )?
                .execute(params![
                    note_id,
                    model_id,
                    vector.len() as i64,
                    blob,
                    embed_hash,
                    updated_str
                ])?;
            let rev = self.bump_db_rev()?;
            self.record_vec_changelog(rev, note_id, "U")?;
            Ok((
                rev,
                Some((
                    topics_json,
                    locked != 0,
                    false,
                    flags,
                    note_kind,
                    created_at_ms,
                    updated_at_ms,
                    tags_json,
                )),
            ))
        })?;

        if let Some((
            topics_json,
            locked,
            in_trash,
            flags,
            note_kind,
            created_at_ms,
            updated_at_ms,
            tags_json,
        )) = meta_info
        {
            if !in_trash {
                let topics: Vec<String> = serde_json::from_str(&topics_json).unwrap_or_default();
                let tags_lc: Vec<String> = serde_json::from_str::<Vec<String>>(&tags_json)
                    .unwrap_or_default()
                    .into_iter()
                    .map(|t| t.to_lowercase())
                    .collect();
                {
                    let mut guard = self.vector_cache.write().unwrap_or_else(|e| e.into_inner());
                    if guard.loaded && guard.model_id == model_id {
                        guard.upsert_row_full(
                            note_id,
                            vector,
                            topics,
                            locked,
                            flags,
                            note_kind,
                            created_at_ms,
                            updated_at_ms,
                            tags_lc,
                        );
                        if rev >= guard.db_rev {
                            guard.db_rev = rev;
                        }
                    }
                }
                // 仅写入整篇向量不触碰 note_chunks，若子块缓存连续则推进 db_rev 避免无谓回表
                {
                    let mut cguard = self
                        .chunk_vector_cache
                        .write()
                        .unwrap_or_else(|e| e.into_inner());
                    if cguard.loaded && (cguard.db_rev + 1 == rev || cguard.db_rev == rev) {
                        cguard.db_rev = rev;
                    }
                }
            }
        }
        Ok(())
    }

    /// 列出仍存在老库未标注子块（`text_hash = '' OR region = ''`）的活跃笔记 `note_id`（按最近更新优先）
    pub fn list_notes_with_legacy_chunks(
        &self,
        model_id: &str,
        limit: usize,
    ) -> Result<Vec<String>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut stmt = self.conn.prepare_cached(
            "SELECT m.id
             FROM notes_meta m
             WHERE m.in_trash = 0
               AND EXISTS (
                   SELECT 1 FROM note_chunks c
                   WHERE c.note_id = m.id
                     AND c.model_id = ?1
                     AND (c.text_hash = '' OR c.region = '')
               )
             ORDER BY m.updated_at_ms DESC
             LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![model_id, limit as i64], |r| r.get::<_, String>(0))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// 原始加载单篇笔记当前 `model_id` 下的全部 `note_chunks` 行（供老库零推理预热使用）
    pub fn load_all_note_chunks_raw(
        &self,
        note_id: &str,
        model_id: &str,
    ) -> Result<Vec<ExistingChunkRow>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT chunk_id, region, source_kind, parent_idx, seq,
                    parent_start, parent_end, child_start, child_end,
                    heading_path, text_hash, vector
             FROM note_chunks
             WHERE note_id = ?1 AND model_id = ?2
             ORDER BY region ASC, seq ASC, chunk_id ASC",
        )?;
        let rows = stmt.query_map(params![note_id, model_id], |r| {
            Ok(ExistingChunkRow {
                chunk_id: r.get(0)?,
                region: r.get(1)?,
                source_kind: r.get(2)?,
                parent_idx: r.get(3)?,
                child_idx: r.get(4)?,
                parent_start: r.get(5)?,
                parent_end: r.get(6)?,
                child_start: r.get(7)?,
                child_end: r.get(8)?,
                heading_path: r.get(9)?,
                text_hash: r.get(10)?,
                vector_bytes: r.get(11)?,
            })
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// 事务原地更新老库子块的 `(chunk_id, region, text_hash)` 元数据：
    /// 绝不触碰向量 BLOB，并同步原地更新常驻 `ChunkVectorCache` 中对应的 `region`。
    pub fn update_legacy_chunk_metadata(
        &self,
        updates: &[(String, String, String)],
    ) -> Result<usize> {
        if updates.is_empty() {
            return Ok(0);
        }
        let (updated_count, rev_opt) = self.run_in_immediate_tx(|| {
            let mut note_stmt = self
                .conn
                .prepare_cached("SELECT note_id FROM note_chunks WHERE chunk_id = ?1")?;
            let mut upd_stmt = self.conn.prepare_cached(
                "UPDATE note_chunks SET region = ?2, text_hash = ?3 WHERE chunk_id = ?1",
            )?;
            let mut total = 0usize;
            let mut touched_notes: HashSet<String> = HashSet::new();
            for (chunk_id, region, text_hash) in updates {
                if let Some(nid) = note_stmt
                    .query_row(params![chunk_id], |r| r.get::<_, String>(0))
                    .optional()?
                {
                    let changed = upd_stmt.execute(params![chunk_id, region, text_hash])?;
                    if changed > 0 {
                        total += changed;
                        touched_notes.insert(nid);
                    }
                }
            }
            if total > 0 {
                let rev = self.bump_db_rev()?;
                if touched_notes.len() <= 32 {
                    for nid in &touched_notes {
                        self.record_vec_changelog(rev, nid, "C")?;
                    }
                } else {
                    self.record_vec_changelog(rev, "", "R")?;
                }
                Ok((total, Some(rev)))
            } else {
                Ok((0, None))
            }
        })?;

        if let Some(rev) = rev_opt {
            {
                let mut doc_guard = self.vector_cache.write().unwrap_or_else(|e| e.into_inner());
                if doc_guard.loaded && (doc_guard.db_rev + 1 == rev || doc_guard.db_rev == rev) {
                    doc_guard.db_rev = rev;
                }
            }
            {
                let region_map: HashMap<&str, &str> = updates
                    .iter()
                    .map(|(cid, reg, _)| (cid.as_str(), reg.as_str()))
                    .collect();
                let mut cguard = self
                    .chunk_vector_cache
                    .write()
                    .unwrap_or_else(|e| e.into_inner());
                if cguard.loaded {
                    let rev_contiguous = cguard.db_rev + 1 == rev || cguard.db_rev == rev;
                    cguard.update_chunk_regions(&region_map);
                    if rev_contiguous {
                        cguard.db_rev = rev;
                    }
                }
            }
        }
        Ok(updated_count)
    }

    /// 原子替换单篇笔记在 `note_chunks` 中的所有长文子块向量，并增量同步常驻 `ChunkVectorCache`
    pub fn replace_note_chunks(
        &self,
        note_id: &str,
        model_id: &str,
        chunks: &[ChunkInsertItem],
        updated_at: &str,
    ) -> Result<()> {
        let rev = self.run_in_immediate_tx(|| {
            // 确认该笔记存在且未进回收站，防止并发删除/软删后写入孤儿子块
            let in_trash_opt: Option<i64> = self
                .conn
                .prepare_cached("SELECT in_trash FROM notes_meta WHERE id = ?1")?
                .query_row(params![note_id], |r| r.get(0))
                .optional()?;
            let Some(in_trash) = in_trash_opt else {
                return Ok(self.current_db_rev());
            };
            self.conn
                .prepare_cached("DELETE FROM note_chunks WHERE note_id = ?1")?
                .execute(params![note_id])?;
            self.conn
                .prepare_cached("DELETE FROM note_region_fingerprints WHERE note_id = ?1")?
                .execute(params![note_id])?;
            if in_trash == 0 && !chunks.is_empty() {
                let mut ins = self.conn.prepare_cached(
                    "INSERT INTO note_chunks (
                        chunk_id, note_id, region, source_kind, seq, heading_path,
                        parent_idx, parent_start, parent_end, child_start, child_end,
                        text_hash, model_id, dims, vector, updated_at
                    ) VALUES (
                        ?1, ?2, ?3, ?4, ?5, ?6,
                        ?7, ?8, ?9, ?10, ?11,
                        ?12, ?13, ?14, ?15, ?16
                    )",
                )?;
                for item in chunks {
                    if item.vector.is_empty() {
                        continue;
                    }
                    let blob = encode_vector_i8(&item.vector);
                    ins.execute(params![
                        item.chunk_id,
                        note_id,
                        item.region,
                        item.source_kind,
                        item.seq as i64,
                        item.heading_path,
                        item.parent_idx as i64,
                        item.parent_start as i64,
                        item.parent_end as i64,
                        item.child_start as i64,
                        item.child_end as i64,
                        item.text_hash,
                        model_id,
                        item.vector.len() as i64,
                        blob,
                        updated_at,
                    ])?;
                }
            }
            let rev = self.bump_db_rev()?;
            self.record_vec_changelog(rev, note_id, "C")?;
            Ok(rev)
        })?;

        // 同步推进整篇缓存 db_rev（无需重载整篇矩阵）
        {
            let mut doc_guard = self.vector_cache.write().unwrap_or_else(|e| e.into_inner());
            if doc_guard.loaded && rev >= doc_guard.db_rev {
                doc_guard.db_rev = rev;
            }
        }

        // 增量同步常驻子块缓存
        {
            let mut guard = self
                .chunk_vector_cache
                .write()
                .unwrap_or_else(|e| e.into_inner());
            if guard.loaded && guard.model_id == model_id {
                let cache_items: Vec<(ChunkMetaRow, Vec<f32>)> = chunks
                    .iter()
                    .filter(|c| !c.vector.is_empty())
                    .map(|c| {
                        (
                            ChunkMetaRow {
                                chunk_id: c.chunk_id.clone(),
                                note_id: note_id.to_string(),
                                region: c.region.clone(),
                                source_kind: c.source_kind.clone(),
                                seq: c.seq,
                                heading_path: c.heading_path.clone(),
                                parent_idx: c.parent_idx,
                                parent_start: c.parent_start,
                                parent_end: c.parent_end,
                                child_start: c.child_start,
                                child_end: c.child_end,
                            },
                            c.vector.clone(),
                        )
                    })
                    .collect();
                guard.replace_note(note_id, cache_items);
                if guard.loaded && rev >= guard.db_rev {
                    guard.db_rev = rev;
                }
            }
        }
        Ok(())
    }

    /// 删除单篇笔记的全部子块向量与区域指纹，并增量同步常驻 `ChunkVectorCache`
    pub fn delete_note_chunks(&self, note_id: &str) -> Result<()> {
        let rev_opt = self.run_in_immediate_tx(|| {
            let deleted = self
                .conn
                .prepare_cached("DELETE FROM note_chunks WHERE note_id = ?1")?
                .execute(params![note_id])?;
            self.conn
                .prepare_cached("DELETE FROM note_region_fingerprints WHERE note_id = ?1")?
                .execute(params![note_id])?;
            if deleted > 0 {
                let rev = self.bump_db_rev()?;
                self.record_vec_changelog(rev, note_id, "C")?;
                Ok(Some(rev))
            } else {
                Ok(None)
            }
        })?;

        if let Some(rev) = rev_opt {
            {
                let mut doc_guard = self.vector_cache.write().unwrap_or_else(|e| e.into_inner());
                if doc_guard.loaded && rev >= doc_guard.db_rev {
                    doc_guard.db_rev = rev;
                }
            }
            let mut guard = self
                .chunk_vector_cache
                .write()
                .unwrap_or_else(|e| e.into_inner());
            if guard.loaded {
                guard.remove_note(note_id);
                if rev >= guard.db_rev {
                    guard.db_rev = rev;
                }
            }
        }
        Ok(())
    }

    /// 查出尚未拥有当前 `model_id` 子块向量的活跃长笔记（`length(body_raw) + length(transcript_text) > threshold_chars`），
    /// 供后台幂等增量补算调用（按最近更新优先，零磁盘读）
    pub fn list_notes_needing_chunk_backfill(
        &self,
        model_id: &str,
        threshold_chars: usize,
        limit: usize,
    ) -> Result<Vec<ChunkBackfillCandidate>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut stmt = self.conn.prepare_cached(
            "SELECT m.id, m.title, m.body_raw, m.transcript_text, m.updated_at
             FROM notes_meta m
             WHERE m.in_trash = 0
               AND (length(m.body_raw) + length(m.transcript_text)) > ?1
               AND NOT EXISTS (
                   SELECT 1 FROM note_chunks c
                   WHERE c.note_id = m.id AND c.model_id = ?2
               )
             ORDER BY m.updated_at_ms DESC
             LIMIT ?3",
        )?;
        let rows = stmt.query_map(
            params![threshold_chars as i64, model_id, limit as i64],
            |r| {
                Ok(ChunkBackfillCandidate {
                    note_id: r.get(0)?,
                    title: r.get(1)?,
                    body_raw: r.get(2)?,
                    transcript_text: r.get::<_, Option<String>>(3)?.unwrap_or_default(),
                    updated_at: r.get(4)?,
                })
            },
        )?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// 在常驻 `ChunkVectorCache` 上执行 NEON SIMD 子块语义检索，并复用 `VectorMatrixCache` 行级 `note_id` 元数据零 SQL 过滤
    pub fn search_chunks_semantic_filtered(
        &self,
        q_vec: &[f32],
        model_id: &str,
        threshold: f64,
        search_filter: Option<&SearchQuery>,
        top_k: usize,
    ) -> Result<Vec<ChunkSearchHit>> {
        if q_vec.is_empty() || top_k == 0 {
            return Ok(Vec::new());
        }
        if search_filter.is_some() {
            self.ensure_vector_cache_loaded(model_id)?;
        }
        self.ensure_chunk_vector_cache_loaded(model_id)?;

        // 固定锁序：始终先读 vector_cache，再读 chunk_vector_cache
        let doc_guard_opt = search_filter.map(|_| {
            self.vector_cache
                .read()
                .unwrap_or_else(|e| e.into_inner())
        });
        let chunk_guard = self
            .chunk_vector_cache
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let dims = chunk_guard.dims;
        if dims == 0 || q_vec.len() < dims || chunk_guard.metas.is_empty() {
            return Ok(Vec::new());
        }
        // MRL 前缀自适应：若整篇查询为 512d 而子块缓存为 256d，自动切片前缀并重新 L2 归一化后量化扫描
        let (q_i8, q_scale) = if q_vec.len() > dims {
            let q_mrl = truncate_mrl_and_normalize(q_vec, dims);
            quantize_vector_i8(&q_mrl)
        } else {
            quantize_vector_i8(q_vec)
        };

        let mut scored: Vec<(usize, f64)> = Vec::new();
        for row in 0..chunk_guard.metas.len() {
            if let (Some(q), Some(ref doc_guard)) = (search_filter, &doc_guard_opt) {
                let nid = &chunk_guard.metas[row].note_id;
                match doc_guard.id_to_row.get(nid) {
                    Some(&doc_row) => {
                        if !doc_guard.row_matches_search_filter(doc_row, q) {
                            continue;
                        }
                    }
                    None => continue,
                }
            }
            let (row_q, row_scale) = chunk_guard.row_q_slice(row);
            let sim = dot_product_i8_scaled(&q_i8, q_scale, row_q, row_scale);
            if sim >= threshold {
                scored.push((row, sim));
            }
        }

        if scored.len() > top_k {
            scored.select_nth_unstable_by(top_k, |a, b| {
                b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
            });
            scored.truncate(top_k);
        }
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let hits = scored
            .into_iter()
            .map(|(row, sim)| {
                let m = &chunk_guard.metas[row];
                ChunkSearchHit {
                    chunk_id: m.chunk_id.clone(),
                    note_id: m.note_id.clone(),
                    region: m.region.clone(),
                    source_kind: m.source_kind.clone(),
                    seq: m.seq,
                    heading_path: m.heading_path.clone(),
                    parent_idx: m.parent_idx,
                    parent_start: m.parent_start,
                    parent_end: m.parent_end,
                    child_start: m.child_start,
                    child_end: m.child_end,
                    sim,
                }
            })
            .collect();
        Ok(hits)
    }

    pub fn invalidate_vector_cache(&self) {
        {
            let mut guard = self.vector_cache.write().unwrap_or_else(|e| e.into_inner());
            guard.clear_matrix();
        }
        {
            let mut cguard = self
                .chunk_vector_cache
                .write()
                .unwrap_or_else(|e| e.into_inner());
            cguard.clear();
        }
    }

    pub fn clear_all(&self) -> Result<()> {
        let rev = self.run_in_immediate_tx(|| {
            self.conn.execute_batch(
                "
                DELETE FROM note_region_fingerprints;
                DELETE FROM note_chunks;
                DELETE FROM note_embeddings;
                DELETE FROM note_topics;
                DELETE FROM note_tags;
                DELETE FROM notes_fts;
                DELETE FROM notes_topics_fts;
                DELETE FROM notes_trigram;
                DELETE FROM notes_meta;
                ",
            )?;
            let rev = self.bump_db_rev()?;
            self.record_vec_changelog(rev, "", "R")?;
            Ok(rev)
        })?;
        {
            let mut guard = self.vector_cache.write().unwrap_or_else(|e| e.into_inner());
            guard.clear_matrix();
            guard.db_rev = rev;
        }
        {
            let mut cguard = self
                .chunk_vector_cache
                .write()
                .unwrap_or_else(|e| e.into_inner());
            cguard.clear();
            cguard.db_rev = rev;
        }
        Ok(())
    }

    pub fn upsert_note(
        &self,
        meta: &NoteMeta,
        body: &str,
        content_hash: &str,
        in_trash: bool,
        embedder: &dyn Embedder,
    ) -> Result<()> {
        self.upsert_note_with_precomputed_vector(
            meta,
            body,
            "",
            content_hash,
            in_trash,
            embedder,
            None,
            false,
        )
    }

    pub fn upsert_note_with_transcript(
        &self,
        meta: &NoteMeta,
        body: &str,
        transcript_text: &str,
        content_hash: &str,
        in_trash: bool,
        embedder: &dyn Embedder,
    ) -> Result<()> {
        self.upsert_note_with_precomputed_vector(
            meta,
            body,
            transcript_text,
            content_hash,
            in_trash,
            embedder,
            None,
            false,
        )
    }

    /// 写入单篇笔记全量索引：支持传入预计算向量（一算两用）或跳过向量计算（远端异步补算）
    pub fn upsert_note_with_precomputed_vector(
        &self,
        meta: &NoteMeta,
        body: &str,
        transcript_text: &str,
        content_hash: &str,
        in_trash: bool,
        embedder: &dyn Embedder,
        precomputed_vec: Option<Vec<f32>>,
        skip_embedding: bool,
    ) -> Result<()> {
        let topics_json = serde_json::to_string(&meta.topics)?;
        let topic_sources_json = serde_json::to_string(&meta.topic_sources)?;
        let tags_json = serde_json::to_string(&meta.tags)?;
        let title_source = match meta.title_source {
            TitleSource::User => "user",
            TitleSource::Auto => "auto",
        };
        let created_at = meta.created_at.to_rfc3339();
        let updated_at = meta.updated_at.to_rfc3339();
        let created_at_ms = meta.created_at.timestamp_millis();
        let updated_at_ms = meta.updated_at.timestamp_millis();
        let created_ym = created_ym_from_ms(created_at_ms, &created_at);
        let deleted_at = meta.deleted_at.map(|d| d.to_rfc3339());
        let has_audio = meta.has_audio || !meta.recordings.is_empty();
        let recording_count = meta.recordings.len() as i64;
        let note_kind_str = meta.note_kind.as_str();
        let note_flags = pack_note_flags(
            meta.has_image,
            meta.has_code,
            meta.has_todo,
            meta.has_link,
            has_audio,
        );
        let cache_flags = note_flags;

        // 向量计算与 FTS 分词均放在 SQLite 事务之外，最大限度缩短写锁持有时间
        let computed_vec: Option<Vec<f32>> = if in_trash || skip_embedding {
            None
        } else {
            match precomputed_vec {
                Some(v) if !v.is_empty() => Some(v),
                _ => {
                    let embed_text = build_embed_text(meta, body, transcript_text);
                    embedder.try_embed_document(&embed_text)
                }
            }
        };

        let fts_tokens = if !in_trash {
            let title_tok = tokenize_for_index(&meta.title);
            let summary_tok = tokenize_for_index(&meta.summary);
            let topics_tok = tokenize_for_index(&meta.topics.join(" "));
            let tags_tok = tokenize_for_index(&meta.tags.join(" "));
            let body_for_fts = if transcript_text.trim().is_empty() {
                body.to_string()
            } else {
                format!("{}\n{}", body, transcript_text)
            };
            let body_tok = tokenize_for_index(&body_for_fts);
            Some((
                title_tok,
                summary_tok,
                topics_tok,
                tags_tok,
                body_tok,
                body_for_fts,
            ))
        } else {
            None
        };

        let (rev, should_drop_chunks) = self.run_in_immediate_tx(|| {
            let mut stmt_meta = self.conn.prepare_cached(
                "
                INSERT INTO notes_meta (
                    id, title, title_source, summary, created_at, updated_at,
                    created_at_ms, updated_at_ms, created_ym, deleted_at,
                    version, topics_json, topics_locked, topic_sources_json, tags_json,
                    has_image, has_code, has_todo, has_link, has_audio, recording_count,
                    note_kind,
                    body_raw, transcript_text, content_hash, in_trash, last_touched_at, touch_count
                ) VALUES (
                    ?1, ?2, ?3, ?4, ?5, ?6,
                    ?7, ?8, ?9, ?10,
                    ?11, ?12, ?13, ?14, ?15,
                    ?16, ?17, ?18, ?19, ?20, ?21,
                    ?22,
                    ?23, ?24, ?25, ?26, ?27, 0
                )
                ON CONFLICT(id) DO UPDATE SET
                    title = excluded.title,
                    title_source = excluded.title_source,
                    summary = excluded.summary,
                    created_at = excluded.created_at,
                    updated_at = excluded.updated_at,
                    created_at_ms = excluded.created_at_ms,
                    updated_at_ms = excluded.updated_at_ms,
                    created_ym = excluded.created_ym,
                    deleted_at = excluded.deleted_at,
                    version = excluded.version,
                    topics_json = excluded.topics_json,
                    topics_locked = excluded.topics_locked,
                    topic_sources_json = excluded.topic_sources_json,
                    tags_json = excluded.tags_json,
                    has_image = excluded.has_image,
                    has_code = excluded.has_code,
                    has_todo = excluded.has_todo,
                    has_link = excluded.has_link,
                    has_audio = excluded.has_audio,
                    recording_count = excluded.recording_count,
                    note_kind = excluded.note_kind,
                    body_raw = excluded.body_raw,
                    transcript_text = excluded.transcript_text,
                    content_hash = excluded.content_hash,
                    in_trash = excluded.in_trash,
                    last_touched_at = CASE
                        WHEN notes_meta.content_hash != excluded.content_hash THEN excluded.updated_at
                        ELSE COALESCE(notes_meta.last_touched_at, excluded.updated_at)
                    END
                ",
            )?;
            let existed_rowid: Option<i64> = self
                .conn
                .prepare_cached("SELECT rowid FROM notes_meta WHERE id = ?1")?
                .query_row(params![meta.id], |r| r.get(0))
                .optional()?;

            stmt_meta.execute(params![
                meta.id,
                meta.title,
                title_source,
                meta.summary,
                created_at,
                updated_at,
                created_at_ms,
                updated_at_ms,
                created_ym,
                deleted_at,
                meta.version as i64,
                topics_json,
                meta.topics_locked as i64,
                topic_sources_json,
                tags_json,
                meta.has_image as i64,
                meta.has_code as i64,
                meta.has_todo as i64,
                meta.has_link as i64,
                has_audio as i64,
                recording_count,
                note_kind_str,
                body,
                transcript_text,
                content_hash,
                in_trash as i64,
                updated_at,
            ])?;

            let meta_rowid: i64 = match existed_rowid {
                Some(r) => r,
                None => self.conn.last_insert_rowid(),
            };

            // 同步关联表 note_topics / note_tags（新建笔记跳过无谓 DELETE，直接 INSERT）
            if existed_rowid.is_some() {
                self.conn
                    .prepare_cached("DELETE FROM note_topics WHERE note_id = ?1")?
                    .execute(params![meta.id])?;
                self.conn
                    .prepare_cached("DELETE FROM note_tags WHERE note_id = ?1")?
                    .execute(params![meta.id])?;
                // O(log N) 按 rowid 精准清理旧 FTS5 记录（彻底消除 UNINDEXED 全表扫描）
                self.conn
                    .prepare_cached("DELETE FROM notes_fts WHERE rowid = ?1")?
                    .execute(params![meta_rowid])?;
                self.conn
                    .prepare_cached("DELETE FROM notes_topics_fts WHERE rowid = ?1")?
                    .execute(params![meta_rowid])?;
                self.conn
                    .prepare_cached("DELETE FROM notes_trigram WHERE rowid = ?1")?
                    .execute(params![meta_rowid])?;
            }
            {
                let mut ins_topic = self.conn.prepare_cached(
                    "INSERT OR IGNORE INTO note_topics (note_id, topic, created_at_ms, in_trash, flags, is_user_src)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                )?;
                for topic in &meta.topics {
                    let t = topic.trim();
                    if !t.is_empty() {
                        let is_user =
                            is_user_managed_topic(t, &meta.topic_sources, meta.topics_locked);
                        ins_topic.execute(params![
                            meta.id,
                            t,
                            created_at_ms,
                            in_trash as i64,
                            note_flags as i64,
                            is_user
                        ])?;
                    }
                }
            }
            {
                let mut ins_tag = self.conn.prepare_cached(
                    "INSERT OR IGNORE INTO note_tags (note_id, tag_lc, tag_raw) VALUES (?1, ?2, ?3)",
                )?;
                for tag in &meta.tags {
                    let t = tag.trim();
                    if !t.is_empty() {
                        ins_tag.execute(params![meta.id, t.to_lowercase(), t])?;
                    }
                }
            }

            if let Some((title_tok, summary_tok, topics_tok, tags_tok, body_tok, body_for_fts)) =
                fts_tokens
            {
                self.conn
                    .prepare_cached(
                        "INSERT INTO notes_fts (rowid, note_id, title_tok, summary_tok, topics_tok, tags_tok, body_tok)
                         VALUES (?1, ?2, ?3, ?4, '', ?5, ?6)",
                    )?
                    .execute(params![
                        meta_rowid,
                        meta.id,
                        title_tok,
                        summary_tok,
                        tags_tok,
                        body_tok
                    ])?;
                if !topics_tok.is_empty() {
                    self.conn
                        .prepare_cached(
                            "INSERT INTO notes_topics_fts (rowid, note_id, topics_tok) VALUES (?1, ?2, ?3)",
                        )?
                        .execute(params![meta_rowid, meta.id, topics_tok])?;
                }
                self.conn
                    .prepare_cached(
                        "INSERT INTO notes_trigram (rowid, title, body_text) VALUES (?1, ?2, ?3)",
                    )?
                    .execute(params![meta_rowid, meta.title, body_for_fts])?;

                if let Some(ref vec) = computed_vec {
                    let blob = encode_vector_i8(vec);
                    self.conn
                        .prepare_cached(
                            "
                            INSERT INTO note_embeddings (note_id, model_id, dims, vector, embed_hash, updated_at)
                            VALUES (?1, ?2, ?3, ?4, '', ?5)
                            ON CONFLICT(note_id) DO UPDATE SET
                                model_id = excluded.model_id,
                                dims = excluded.dims,
                                vector = excluded.vector,
                                embed_hash = '',
                                updated_at = excluded.updated_at
                            ",
                        )?
                        .execute(params![
                            meta.id,
                            embedder.model_id(),
                            vec.len() as i64,
                            blob,
                            updated_at
                        ])?;
                } else if !skip_embedding {
                    // 非远端跳过模式下若本次未产出有效向量，清理陈旧向量避免按旧正文误召回
                    self.conn
                        .prepare_cached("DELETE FROM note_embeddings WHERE note_id = ?1")?
                        .execute(params![meta.id])?;
                }
            } else {
                self.conn
                    .prepare_cached("DELETE FROM note_embeddings WHERE note_id = ?1")?
                    .execute(params![meta.id])?;
            }

            // 仅当进回收站或正文与逐字稿均明确清零时清理 note_chunks 与指纹；
            // 常规活跃笔记编辑（无论 skip_embedding 是 true 还是 false）绝不盲目清空既有子块缓存，
            // 子块生命周期由分区增量 sync_region_chunks_diff 维护。
            let should_drop_chunks =
                in_trash || (body.trim().is_empty() && transcript_text.trim().is_empty());
            if should_drop_chunks {
                self.conn
                    .prepare_cached("DELETE FROM note_chunks WHERE note_id = ?1")?
                    .execute(params![meta.id])?;
                self.conn
                    .prepare_cached("DELETE FROM note_region_fingerprints WHERE note_id = ?1")?
                    .execute(params![meta.id])?;
            }

            let rev = self.bump_db_rev()?;
            let changelog_op = if in_trash {
                "D"
            } else if skip_embedding && !should_drop_chunks {
                "M"
            } else {
                "U"
            };
            self.record_vec_changelog(rev, &meta.id, changelog_op)?;
            Ok((rev, should_drop_chunks))
        })?;

        // 增量同步常驻向量矩阵缓存（O(1) 质心维护 + 元数据位标志同步）
        {
            let mut guard = self.vector_cache.write().unwrap_or_else(|e| e.into_inner());
            if guard.loaded && guard.model_id == embedder.model_id() {
                if in_trash {
                    guard.remove_row(&meta.id);
                } else if let Some(ref vec) = computed_vec {
                    let tags_lc: Vec<String> = meta.tags.iter().map(|t| t.to_lowercase()).collect();
                    guard.upsert_row_full(
                        &meta.id,
                        vec,
                        meta.topics.clone(),
                        meta.topics_locked,
                        cache_flags,
                        meta.note_kind,
                        created_at_ms,
                        updated_at_ms,
                        tags_lc,
                    );
                } else if skip_embedding {
                    let tags_lc: Vec<String> = meta.tags.iter().map(|t| t.to_lowercase()).collect();
                    guard.update_row_meta_full(
                        &meta.id,
                        meta.topics.clone(),
                        meta.topics_locked,
                        cache_flags,
                        meta.note_kind,
                        updated_at_ms,
                        tags_lc,
                    );
                } else {
                    guard.remove_row(&meta.id);
                }
                if rev >= guard.db_rev {
                    guard.db_rev = rev;
                }
            }
        }
        // 同步常驻子块缓存：进回收站或正文变更清理陈旧子块；纯元数据改流仅推进 db_rev
        {
            let mut cguard = self
                .chunk_vector_cache
                .write()
                .unwrap_or_else(|e| e.into_inner());
            if cguard.loaded {
                if should_drop_chunks {
                    cguard.remove_note(&meta.id);
                }
                if rev >= cguard.db_rev {
                    cguard.db_rev = rev;
                }
            }
        }
        Ok(())
    }

    /// 仅更新单篇笔记的向量（供远端 HTTP Embedding 后台异步补算调用）
    pub fn update_note_embedding_only(
        &self,
        note_id: &str,
        model_id: &str,
        vec: &[f32],
        updated_at: DateTime<Local>,
    ) -> Result<()> {
        if vec.is_empty() {
            return Ok(());
        }
        let blob = encode_vector_i8(vec);
        let updated_str = updated_at.to_rfc3339();

        let (rev, meta_info) = self.run_in_immediate_tx(|| {
            let meta_row: Option<(String, i64, i64, u8, NoteKind, i64, i64, String)> = self
                .conn
                .prepare_cached(
                    "SELECT topics_json, topics_locked, in_trash,
                            has_image, has_code, has_todo, has_link, has_audio,
                            note_kind,
                            created_at_ms, updated_at_ms, tags_json
                     FROM notes_meta WHERE id = ?1",
                )?
                .query_row(params![note_id], |r| {
                    let flags = pack_note_flags(
                        r.get::<_, i64>(3)? != 0,
                        r.get::<_, i64>(4)? != 0,
                        r.get::<_, i64>(5)? != 0,
                        r.get::<_, i64>(6)? != 0,
                        r.get::<_, i64>(7)? != 0,
                    );
                    let note_kind_str: String = r.get(8)?;
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        flags,
                        NoteKind::from_str_lossy(&note_kind_str),
                        r.get(9)?,
                        r.get(10)?,
                        r.get(11)?,
                    ))
                })
                .optional()?;

            let Some((
                topics_json,
                locked,
                in_trash,
                flags,
                note_kind,
                created_at_ms,
                updated_at_ms,
                tags_json,
            )) = meta_row
            else {
                let rev = self.current_db_rev();
                return Ok((rev, None));
            };
            if in_trash != 0 {
                let rev = self.current_db_rev();
                return Ok((
                    rev,
                    Some((
                        topics_json,
                        locked != 0,
                        true,
                        flags,
                        note_kind,
                        created_at_ms,
                        updated_at_ms,
                        tags_json,
                    )),
                ));
            }

            self.conn
                .prepare_cached(
                    "
                    INSERT INTO note_embeddings (note_id, model_id, dims, vector, embed_hash, updated_at)
                    VALUES (?1, ?2, ?3, ?4, '', ?5)
                    ON CONFLICT(note_id) DO UPDATE SET
                        model_id = excluded.model_id,
                        dims = excluded.dims,
                        vector = excluded.vector,
                        embed_hash = '',
                        updated_at = excluded.updated_at
                    ",
                )?
                .execute(params![
                    note_id,
                    model_id,
                    vec.len() as i64,
                    blob,
                    updated_str
                ])?;
            let rev = self.bump_db_rev()?;
            self.record_vec_changelog(rev, note_id, "U")?;
            Ok((
                rev,
                Some((
                    topics_json,
                    locked != 0,
                    false,
                    flags,
                    note_kind,
                    created_at_ms,
                    updated_at_ms,
                    tags_json,
                )),
            ))
        })?;

        if let Some((
            topics_json,
            locked,
            in_trash,
            flags,
            note_kind,
            created_at_ms,
            updated_at_ms,
            tags_json,
        )) = meta_info
        {
            if !in_trash {
                let topics: Vec<String> =
                    serde_json::from_str(&topics_json).unwrap_or_default();
                let tags_lc: Vec<String> = serde_json::from_str::<Vec<String>>(&tags_json)
                    .unwrap_or_default()
                    .into_iter()
                    .map(|t| t.to_lowercase())
                    .collect();
                let mut guard = self.vector_cache.write().unwrap_or_else(|e| e.into_inner());
                if guard.loaded && guard.model_id == model_id {
                    guard.upsert_row_full(
                        note_id,
                        vec,
                        topics,
                        locked,
                        flags,
                        note_kind,
                        created_at_ms,
                        updated_at_ms,
                        tags_lc,
                    );
                    if rev >= guard.db_rev {
                        guard.db_rev = rev;
                    }
                }
            }
        }
        Ok(())
    }

    /// 批量写入一批笔记（向后兼容接口：在事务外先完成分词再委托 `upsert_pretokenized_batch`）
    pub fn upsert_notes_batch(&self, items: &[BatchNoteItem<'_>], model_id: &str) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        let pretokenized: Vec<PreTokenizedBatchItem<'_>> = items
            .iter()
            .map(|item| {
                if item.in_trash {
                    PreTokenizedBatchItem {
                        meta: item.meta,
                        body: item.body,
                        transcript_text: item.transcript_text,
                        content_hash: item.content_hash,
                        in_trash: true,
                        embedding: item.embedding,
                        embed_hash: String::new(),
                        title_tok: String::new(),
                        summary_tok: String::new(),
                        topics_tok: String::new(),
                        tags_tok: String::new(),
                        body_tok: String::new(),
                    }
                } else {
                    let body_for_fts = if item.transcript_text.trim().is_empty() {
                        item.body.to_string()
                    } else {
                        format!("{}\n{}", item.body, item.transcript_text)
                    };
                    PreTokenizedBatchItem {
                        meta: item.meta,
                        body: item.body,
                        transcript_text: item.transcript_text,
                        content_hash: item.content_hash,
                        in_trash: false,
                        embedding: item.embedding,
                        embed_hash: String::new(),
                        title_tok: tokenize_for_index(&item.meta.title),
                        summary_tok: tokenize_for_index(&item.meta.summary),
                        topics_tok: tokenize_for_index(&item.meta.topics.join(" ")),
                        tags_tok: tokenize_for_index(&item.meta.tags.join(" ")),
                        body_tok: tokenize_for_index(&body_for_fts),
                    }
                }
            })
            .collect();
        self.upsert_pretokenized_batch(&pretokenized, model_id, false)
    }

    fn insert_pretokenized_items_in_tx(
        &self,
        items: &[PreTokenizedBatchItem<'_>],
        model_id: &str,
        skip_delete_existing: bool,
    ) -> Result<()> {
        let mut stmt_meta = self.conn.prepare_cached(
            "
            INSERT INTO notes_meta (
                id, title, title_source, summary, created_at, updated_at,
                created_at_ms, updated_at_ms, created_ym, deleted_at,
                version, topics_json, topics_locked, topic_sources_json, tags_json,
                has_image, has_code, has_todo, has_link, has_audio, recording_count,
                note_kind,
                body_raw, transcript_text, content_hash, in_trash, last_touched_at, touch_count
            ) VALUES (
                ?1, ?2, ?3, ?4, ?5, ?6,
                ?7, ?8, ?9, ?10,
                ?11, ?12, ?13, ?14, ?15,
                ?16, ?17, ?18, ?19, ?20, ?21,
                ?22,
                ?23, ?24, ?25, ?26, ?27, 0
            )
            ON CONFLICT(id) DO UPDATE SET
                title = excluded.title,
                title_source = excluded.title_source,
                summary = excluded.summary,
                created_at = excluded.created_at,
                updated_at = excluded.updated_at,
                created_at_ms = excluded.created_at_ms,
                updated_at_ms = excluded.updated_at_ms,
                created_ym = excluded.created_ym,
                deleted_at = excluded.deleted_at,
                version = excluded.version,
                topics_json = excluded.topics_json,
                topics_locked = excluded.topics_locked,
                topic_sources_json = excluded.topic_sources_json,
                tags_json = excluded.tags_json,
                has_image = excluded.has_image,
                has_code = excluded.has_code,
                has_todo = excluded.has_todo,
                has_link = excluded.has_link,
                has_audio = excluded.has_audio,
                recording_count = excluded.recording_count,
                note_kind = excluded.note_kind,
                body_raw = excluded.body_raw,
                transcript_text = excluded.transcript_text,
                content_hash = excluded.content_hash,
                in_trash = excluded.in_trash
            ",
        )?;
        let mut stmt_rowid = self
            .conn
            .prepare_cached("SELECT rowid FROM notes_meta WHERE id = ?1")?;
        let mut stmt_del_topics = self
            .conn
            .prepare_cached("DELETE FROM note_topics WHERE note_id = ?1")?;
        let mut stmt_ins_topic = self.conn.prepare_cached(
            "INSERT OR IGNORE INTO note_topics (note_id, topic, created_at_ms, in_trash, flags, is_user_src)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        )?;
        let mut stmt_del_tags = self
            .conn
            .prepare_cached("DELETE FROM note_tags WHERE note_id = ?1")?;
        let mut stmt_ins_tag = self.conn.prepare_cached(
            "INSERT OR IGNORE INTO note_tags (note_id, tag_lc, tag_raw) VALUES (?1, ?2, ?3)",
        )?;
        let mut stmt_del_fts = self
            .conn
            .prepare_cached("DELETE FROM notes_fts WHERE rowid = ?1")?;
        let mut stmt_ins_fts = self.conn.prepare_cached(
            "INSERT INTO notes_fts (rowid, note_id, title_tok, summary_tok, topics_tok, tags_tok, body_tok)
             VALUES (?1, ?2, ?3, ?4, '', ?5, ?6)",
        )?;
        let mut stmt_del_topics_fts = self
            .conn
            .prepare_cached("DELETE FROM notes_topics_fts WHERE rowid = ?1")?;
        let mut stmt_ins_topics_fts = self.conn.prepare_cached(
            "INSERT INTO notes_topics_fts (rowid, note_id, topics_tok) VALUES (?1, ?2, ?3)",
        )?;
        let mut stmt_del_tri = self
            .conn
            .prepare_cached("DELETE FROM notes_trigram WHERE rowid = ?1")?;
        let mut stmt_ins_tri = self.conn.prepare_cached(
            "INSERT INTO notes_trigram (rowid, title, body_text) VALUES (?1, ?2, ?3)",
        )?;
        let mut stmt_del_emb = self
            .conn
            .prepare_cached("DELETE FROM note_embeddings WHERE note_id = ?1")?;
        let mut stmt_del_chunks = self
            .conn
            .prepare_cached("DELETE FROM note_chunks WHERE note_id = ?1")?;
        let mut stmt_del_fps = self
            .conn
            .prepare_cached("DELETE FROM note_region_fingerprints WHERE note_id = ?1")?;
        let mut stmt_ins_emb = self.conn.prepare_cached(
            "INSERT INTO note_embeddings (note_id, model_id, dims, vector, embed_hash, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(note_id) DO UPDATE SET
                model_id = excluded.model_id,
                dims = excluded.dims,
                vector = excluded.vector,
                embed_hash = excluded.embed_hash,
                updated_at = excluded.updated_at",
        )?;

        for item in items {
            let meta = item.meta;
            let topics_json = serde_json::to_string(&meta.topics)?;
            let topic_sources_json = serde_json::to_string(&meta.topic_sources)?;
            let tags_json = serde_json::to_string(&meta.tags)?;
            let title_source = match meta.title_source {
                TitleSource::User => "user",
                TitleSource::Auto => "auto",
            };
            let created_at = meta.created_at.to_rfc3339();
            let updated_at = meta.updated_at.to_rfc3339();
            let created_at_ms = meta.created_at.timestamp_millis();
            let updated_at_ms = meta.updated_at.timestamp_millis();
            let created_ym = created_ym_from_ms(created_at_ms, &created_at);
            let deleted_at = meta.deleted_at.map(|d| d.to_rfc3339());
            let has_audio = meta.has_audio || !meta.recordings.is_empty();
            let recording_count = meta.recordings.len() as i64;
            let note_kind_str = meta.note_kind.as_str();

            stmt_meta.execute(params![
                meta.id,
                meta.title,
                title_source,
                meta.summary,
                created_at,
                updated_at,
                created_at_ms,
                updated_at_ms,
                created_ym,
                deleted_at,
                meta.version as i64,
                topics_json,
                meta.topics_locked as i64,
                topic_sources_json,
                tags_json,
                meta.has_image as i64,
                meta.has_code as i64,
                meta.has_todo as i64,
                meta.has_link as i64,
                has_audio as i64,
                recording_count,
                note_kind_str,
                item.body,
                item.transcript_text,
                item.content_hash,
                item.in_trash as i64,
                updated_at,
            ])?;

            let meta_rowid: i64 = stmt_rowid.query_row(params![meta.id], |r| r.get(0))?;

            if !skip_delete_existing {
                stmt_del_topics.execute(params![meta.id])?;
                stmt_del_tags.execute(params![meta.id])?;
                stmt_del_fts.execute(params![meta_rowid])?;
                stmt_del_topics_fts.execute(params![meta_rowid])?;
                stmt_del_tri.execute(params![meta_rowid])?;
            }

            let note_flags = pack_note_flags(
                meta.has_image,
                meta.has_code,
                meta.has_todo,
                meta.has_link,
                has_audio,
            );
            for topic in &meta.topics {
                let t = topic.trim();
                if !t.is_empty() {
                    let is_user =
                        is_user_managed_topic(t, &meta.topic_sources, meta.topics_locked);
                    stmt_ins_topic.execute(params![
                        meta.id,
                        t,
                        created_at_ms,
                        item.in_trash as i64,
                        note_flags as i64,
                        is_user
                    ])?;
                }
            }
            for tag in &meta.tags {
                let t = tag.trim();
                if !t.is_empty() {
                    stmt_ins_tag.execute(params![meta.id, t.to_lowercase(), t])?;
                }
            }

            if !item.in_trash {
                stmt_ins_fts.execute(params![
                    meta_rowid,
                    meta.id,
                    item.title_tok,
                    item.summary_tok,
                    item.tags_tok,
                    item.body_tok,
                ])?;
                if !item.topics_tok.is_empty() {
                    stmt_ins_topics_fts.execute(params![meta_rowid, meta.id, item.topics_tok])?;
                }
                if item.transcript_text.trim().is_empty() {
                    stmt_ins_tri.execute(params![meta_rowid, meta.title, item.body])?;
                } else {
                    let combined = format!("{}\n{}", item.body, item.transcript_text);
                    stmt_ins_tri.execute(params![meta_rowid, meta.title, combined])?;
                }

                if let Some(vec) = item.embedding {
                    if !vec.is_empty() {
                        let blob = encode_vector_i8(vec);
                        stmt_ins_emb.execute(params![
                            meta.id,
                            model_id,
                            vec.len() as i64,
                            blob,
                            item.embed_hash,
                            updated_at,
                        ])?;
                    }
                }
            } else if !skip_delete_existing {
                stmt_del_emb.execute(params![meta.id])?;
                stmt_del_chunks.execute(params![meta.id])?;
                stmt_del_fps.execute(params![meta.id])?;
            }
        }
        Ok(())
    }

    /// 预分词批量写入（单事务，支持增量更新或纯插入）
    pub fn upsert_pretokenized_batch(
        &self,
        items: &[PreTokenizedBatchItem<'_>],
        model_id: &str,
        skip_delete_existing: bool,
    ) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        let rev = self.run_in_immediate_tx(|| {
            self.insert_pretokenized_items_in_tx(items, model_id, skip_delete_existing)?;
            let rev = self.bump_db_rev()?;
            if items.len() <= 32 {
                for item in items {
                    self.record_vec_changelog(
                        rev,
                        &item.meta.id,
                        if item.in_trash { "D" } else { "U" },
                    )?;
                }
            } else {
                self.record_vec_changelog(rev, "", "R")?;
            }
            Ok(rev)
        })?;

        {
            let mut guard = self.vector_cache.write().unwrap_or_else(|e| e.into_inner());
            if guard.loaded && guard.model_id == model_id {
                if items.len() <= 64 {
                    for item in items {
                        if item.in_trash {
                            guard.remove_row(&item.meta.id);
                        } else if let Some(vec) = item.embedding {
                            if !vec.is_empty() {
                                let flags = pack_note_flags(
                                    item.meta.has_image,
                                    item.meta.has_code,
                                    item.meta.has_todo,
                                    item.meta.has_link,
                                    item.meta.has_audio || !item.meta.recordings.is_empty(),
                                );
                                let tags_lc: Vec<String> =
                                    item.meta.tags.iter().map(|t| t.to_lowercase()).collect();
                                guard.upsert_row_full(
                                    &item.meta.id,
                                    vec,
                                    item.meta.topics.clone(),
                                    item.meta.topics_locked,
                                    flags,
                                    item.meta.note_kind,
                                    item.meta.created_at.timestamp_millis(),
                                    item.meta.updated_at.timestamp_millis(),
                                    tags_lc,
                                );
                            }
                        }
                    }
                    if rev >= guard.db_rev {
                        guard.db_rev = rev;
                    }
                } else {
                    guard.clear_matrix();
                }
            }
        }
        {
            let mut cguard = self
                .chunk_vector_cache
                .write()
                .unwrap_or_else(|e| e.into_inner());
            if cguard.loaded && cguard.model_id == model_id {
                if items.len() <= 64 {
                    for item in items {
                        if item.in_trash {
                            cguard.remove_note(&item.meta.id);
                        }
                    }
                    if rev >= cguard.db_rev {
                        cguard.db_rev = rev;
                    }
                } else {
                    cguard.clear();
                }
            }
        }
        Ok(())
    }

    /// 原子全量重建索引：在单一 `BEGIN IMMEDIATE ... COMMIT` 事务内完成清空、批量纯插入与 FTS5 优化，
    /// WAL 模式下只读连接在 COMMIT 前始终看到完整旧快照，彻底消除重建期间的归零闪屏，且失败/取消时自动回滚。
    pub fn replace_all_pretokenized(
        &self,
        items: &[PreTokenizedBatchItem<'_>],
        model_id: &str,
    ) -> Result<()> {
        let rev = self.run_in_immediate_tx(|| {
            self.conn.execute_batch(
                "
                DELETE FROM note_region_fingerprints;
                DELETE FROM note_chunks;
                DELETE FROM note_embeddings;
                DELETE FROM note_topics;
                DELETE FROM note_tags;
                DELETE FROM notes_fts;
                DELETE FROM notes_topics_fts;
                DELETE FROM notes_trigram;
                DELETE FROM notes_meta;
                ",
            )?;
            if !items.is_empty() {
                // 避免同批次中同时存在 notes/ 与 .trash/ 同 ID 撞主键，skip_delete_existing 按是否有重复决定
                let mut seen_ids = HashSet::with_capacity(items.len());
                let has_dup = items.iter().any(|it| !seen_ids.insert(it.meta.id.as_str()));
                self.insert_pretokenized_items_in_tx(items, model_id, !has_dup)?;
                let _ = self.conn.execute_batch(
                    "
                    INSERT INTO notes_fts(notes_fts) VALUES('optimize');
                    INSERT INTO notes_topics_fts(notes_topics_fts) VALUES('optimize');
                    INSERT INTO notes_trigram(notes_trigram) VALUES('optimize');
                    ANALYZE;
                    ",
                );
            }
            let rev = self.bump_db_rev()?;
            self.record_vec_changelog(rev, "", "R")?;
            Ok(rev)
        })?;

        // 直接用内存中的预计算向量热填充常驻 VectorMatrixCache，省去重建后再全表读 SQLite BLOB！
        let mut active_count = 0usize;
        let mut matrix_dims = 0usize;
        for item in items {
            if !item.in_trash {
                if let Some(vec) = item.embedding {
                    if !vec.is_empty() {
                        if matrix_dims == 0 {
                            matrix_dims = vec.len();
                        }
                        if vec.len() == matrix_dims {
                            active_count += 1;
                        }
                    }
                }
            }
        }

        let mut ids = Vec::with_capacity(active_count);
        let mut id_to_row = HashMap::with_capacity(active_count);
        let mut q_data = Vec::with_capacity(active_count.saturating_mul(matrix_dims));
        let mut scales = Vec::with_capacity(active_count);
        let mut topics_by_row = Vec::with_capacity(active_count);
        let mut locked_by_row = Vec::with_capacity(active_count);
        let mut flags_by_row = Vec::with_capacity(active_count);
        let mut note_kind_by_row = Vec::with_capacity(active_count);
        let mut created_at_ms_by_row = Vec::with_capacity(active_count);
        let mut updated_at_ms_by_row = Vec::with_capacity(active_count);
        let mut tags_lc_by_row = Vec::with_capacity(active_count);

        if matrix_dims > 0 {
            for item in items {
                if item.in_trash {
                    continue;
                }
                let Some(vec) = item.embedding else {
                    continue;
                };
                if vec.len() != matrix_dims {
                    continue;
                }
                let flags = pack_note_flags(
                    item.meta.has_image,
                    item.meta.has_code,
                    item.meta.has_todo,
                    item.meta.has_link,
                    item.meta.has_audio || !item.meta.recordings.is_empty(),
                );
                let created_at_ms = item.meta.created_at.timestamp_millis();
                let updated_at_ms = item.meta.updated_at.timestamp_millis();
                let tags_lc: Vec<String> =
                    item.meta.tags.iter().map(|t| t.to_lowercase()).collect();
                if let Some(&existing_row) = id_to_row.get(&item.meta.id) {
                    let start = existing_row * matrix_dims;
                    let (q_row, scale) = quantize_vector_i8(vec);
                    q_data[start..start + matrix_dims].copy_from_slice(&q_row);
                    scales[existing_row] = scale;
                    topics_by_row[existing_row] = item.meta.topics.clone();
                    locked_by_row[existing_row] = item.meta.topics_locked;
                    flags_by_row[existing_row] = flags;
                    note_kind_by_row[existing_row] = item.meta.note_kind;
                    created_at_ms_by_row[existing_row] = created_at_ms;
                    updated_at_ms_by_row[existing_row] = updated_at_ms;
                    tags_lc_by_row[existing_row] = tags_lc;
                } else {
                    let row = ids.len();
                    ids.push(item.meta.id.clone());
                    id_to_row.insert(item.meta.id.clone(), row);
                    let scale = quantize_vector_i8_into(vec, &mut q_data);
                    scales.push(scale);
                    topics_by_row.push(item.meta.topics.clone());
                    locked_by_row.push(item.meta.topics_locked);
                    flags_by_row.push(flags);
                    note_kind_by_row.push(item.meta.note_kind);
                    created_at_ms_by_row.push(created_at_ms);
                    updated_at_ms_by_row.push(updated_at_ms);
                    tags_lc_by_row.push(tags_lc);
                }
            }
        }

        let mut guard = self.vector_cache.write().unwrap_or_else(|e| e.into_inner());
        guard.model_id = model_id.to_string();
        guard.dims = matrix_dims;
        guard.q_data = q_data;
        guard.scales = scales;
        guard.ids = ids;
        guard.id_to_row = id_to_row;
        guard.topics_by_row = topics_by_row;
        guard.locked_by_row = locked_by_row;
        guard.flags_by_row = flags_by_row;
        guard.note_kind_by_row = note_kind_by_row;
        guard.created_at_ms_by_row = created_at_ms_by_row;
        guard.updated_at_ms_by_row = updated_at_ms_by_row;
        guard.tags_lc_by_row = tags_lc_by_row;
        guard.centroids.clear();
        guard.centroid_sums.clear();
        guard.centroids_arc = Arc::new(HashMap::new());
        guard.centroids_dirty = true;
        guard.loaded = true;
        guard.db_rev = rev;
        drop(guard);
        {
            let mut cguard = self
                .chunk_vector_cache
                .write()
                .unwrap_or_else(|e| e.into_inner());
            cguard.clear();
            cguard.model_id = model_id.to_string();
            cguard.loaded = true;
            cguard.db_rev = rev;
        }
        let _ = self.conn.execute_batch("PRAGMA wal_checkpoint(PASSIVE);");
        Ok(())
    }

    /// 纯元数据批处理（供体检应用 / 撤销 / 删流 / 改名流 / 批量标记来源）：
    /// - 事务外按唯一主题集合缓存 JSON 序列化与 jieba 分词；
    /// - 事务内同步更新 `notes_meta`（含 `topic_sources_json`）、`note_topics`（含 `is_user_src`）与轻量 `notes_topics_fts`（不触碰重型 `notes_fts` 正文倒排表）；
    /// - 所有 rowid 查询均在 `BEGIN IMMEDIATE` 事务内执行，杜绝并发漂移。
    pub fn update_notes_topics_batch(&self, updates: &[NoteTopicBatchUpdate]) -> Result<()> {
        if updates.is_empty() {
            return Ok(());
        }

        // 在事务外按唯一主题集合缓存 JSON 与分词结果，消除 99%+ 重复分词与序列化
        let mut topic_cache: HashMap<&[String], (String, String)> = HashMap::new();
        let mut sources_json_list: Vec<String> = Vec::with_capacity(updates.len());
        for u in updates {
            let key = u.topics.as_slice();
            if !topic_cache.contains_key(key) {
                let topics_json = serde_json::to_string(&u.topics)?;
                let topics_tok = if u.topics.is_empty() {
                    String::new()
                } else {
                    tokenize_for_index(&u.topics.join(" "))
                };
                topic_cache.insert(key, (topics_json, topics_tok));
            }
            sources_json_list.push(serde_json::to_string(&u.topic_sources)?);
        }

        let rev = self.run_in_immediate_tx(|| {
            let mut stmt_rowid = self.conn.prepare_cached(
                "SELECT rowid, created_at_ms, in_trash,
                        (has_image | (has_code << 1) | (has_todo << 2) | (has_link << 3) | (has_audio << 4))
                 FROM notes_meta WHERE id = ?1",
            )?;
            let mut stmt_meta = self.conn.prepare_cached(
                "UPDATE notes_meta
                 SET topics_json = ?2, topic_sources_json = ?3, topics_locked = ?4, version = ?5, content_hash = ?6
                 WHERE id = ?1",
            )?;
            let mut stmt_del_topics = self
                .conn
                .prepare_cached("DELETE FROM note_topics WHERE note_id = ?1")?;
            let mut stmt_ins_topic = self.conn.prepare_cached(
                "INSERT OR IGNORE INTO note_topics (note_id, topic, created_at_ms, in_trash, flags, is_user_src)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            )?;
            let mut stmt_del_topics_fts = self
                .conn
                .prepare_cached("DELETE FROM notes_topics_fts WHERE rowid = ?1")?;
            let mut stmt_ins_topics_fts = self.conn.prepare_cached(
                "INSERT INTO notes_topics_fts (rowid, note_id, topics_tok) VALUES (?1, ?2, ?3)",
            )?;

            for (u, topic_sources_json) in updates.iter().zip(sources_json_list.iter()) {
                let (topics_json, topics_tok) = &topic_cache[u.topics.as_slice()];
                stmt_meta.execute(params![
                    u.id,
                    topics_json,
                    topic_sources_json,
                    u.topics_locked as i64,
                    u.version as i64,
                    u.content_hash,
                ])?;
                stmt_del_topics.execute(params![u.id])?;
                if let Some((rowid, created_at_ms, in_trash, flags)) = stmt_rowid
                    .query_row(params![u.id], |r| {
                        Ok((
                            r.get::<_, i64>(0)?,
                            r.get::<_, i64>(1)?,
                            r.get::<_, i64>(2)?,
                            r.get::<_, i64>(3)?,
                        ))
                    })
                    .optional()?
                {
                    for topic in &u.topics {
                        let t = topic.trim();
                        if !t.is_empty() {
                            let is_user =
                                is_user_managed_topic(t, &u.topic_sources, u.topics_locked);
                            stmt_ins_topic.execute(params![
                                u.id,
                                t,
                                created_at_ms,
                                in_trash,
                                flags,
                                is_user
                            ])?;
                        }
                    }
                    stmt_del_topics_fts.execute(params![rowid])?;
                    if !topics_tok.is_empty() {
                        stmt_ins_topics_fts.execute(params![rowid, u.id, topics_tok])?;
                    }
                }
            }

            let rev = self.bump_db_rev()?;
            if updates.len() <= 32 {
                for u in updates {
                    self.record_vec_changelog(rev, &u.id, "M")?;
                }
            } else {
                self.record_vec_changelog(rev, "", "MR")?;
            }
            Ok(rev)
        })?;

        {
            let mut guard = self.vector_cache.write().unwrap_or_else(|e| e.into_inner());
            if guard.loaded {
                if updates.len() <= 64 {
                    for u in updates {
                        guard.update_row_meta(&u.id, u.topics.clone(), u.topics_locked);
                    }
                } else {
                    for u in updates {
                        guard.update_row_meta_deferred(&u.id, u.topics.clone(), u.topics_locked);
                    }
                }
                if rev >= guard.db_rev {
                    guard.db_rev = rev;
                }
            }
        }
        // 批量改流/重洗绝不触碰 note_chunks，同步推进 chunk_vector_cache 的 db_rev 避免误重载
        {
            let mut cguard = self
                .chunk_vector_cache
                .write()
                .unwrap_or_else(|e| e.into_inner());
            if cguard.loaded && rev >= cguard.db_rev {
                cguard.db_rev = rev;
            }
        }
        if updates.len() >= 500 {
            let _ = self.conn.execute_batch("ANALYZE; PRAGMA wal_checkpoint(PASSIVE);");
        }
        Ok(())
    }

    pub fn remove_note(&self, id: &str) -> Result<()> {
        let rev = self.run_in_immediate_tx(|| {
            if let Some(rowid) = self
                .conn
                .prepare_cached("SELECT rowid FROM notes_meta WHERE id = ?1")?
                .query_row(params![id], |r| r.get::<_, i64>(0))
                .optional()?
            {
                self.conn
                    .prepare_cached("DELETE FROM notes_fts WHERE rowid = ?1")?
                    .execute(params![rowid])?;
                self.conn
                    .prepare_cached("DELETE FROM notes_topics_fts WHERE rowid = ?1")?
                    .execute(params![rowid])?;
                self.conn
                    .prepare_cached("DELETE FROM notes_trigram WHERE rowid = ?1")?
                    .execute(params![rowid])?;
            }
            self.conn
                .prepare_cached("DELETE FROM note_region_fingerprints WHERE note_id = ?1")?
                .execute(params![id])?;
            self.conn
                .prepare_cached("DELETE FROM note_chunks WHERE note_id = ?1")?
                .execute(params![id])?;
            self.conn
                .prepare_cached("DELETE FROM note_embeddings WHERE note_id = ?1")?
                .execute(params![id])?;
            self.conn
                .prepare_cached("DELETE FROM note_topics WHERE note_id = ?1")?
                .execute(params![id])?;
            self.conn
                .prepare_cached("DELETE FROM note_tags WHERE note_id = ?1")?
                .execute(params![id])?;
            self.conn
                .prepare_cached("DELETE FROM notes_meta WHERE id = ?1")?
                .execute(params![id])?;
            let rev = self.bump_db_rev()?;
            self.record_vec_changelog(rev, id, "D")?;
            Ok(rev)
        })?;

        {
            let mut guard = self.vector_cache.write().unwrap_or_else(|e| e.into_inner());
            if guard.loaded {
                guard.remove_row(id);
                if rev >= guard.db_rev {
                    guard.db_rev = rev;
                }
            }
        }
        {
            let mut cguard = self
                .chunk_vector_cache
                .write()
                .unwrap_or_else(|e| e.into_inner());
            if cguard.loaded {
                cguard.remove_note(id);
                if rev >= cguard.db_rev {
                    cguard.db_rev = rev;
                }
            }
        }
        Ok(())
    }

    /// 刷新卡片活跃度（仅更新 SQLite 索引，绝不改动磁盘 Markdown 文件），用于“纸张氧化”重新点亮
    pub fn touch_note(&self, id: &str) -> Result<()> {
        let now = Local::now().to_rfc3339();
        self.conn
            .prepare_cached(
                "UPDATE notes_meta SET last_touched_at = ?2, touch_count = COALESCE(touch_count, 0) + 1 WHERE id = ?1",
            )?
            .execute(params![id, now])?;
        Ok(())
    }

    /// 快速统计回收站笔记数量（O(1) 索引计数，避免为角标数字拉取整份回收站列表）
    pub fn count_trash(&self) -> Result<usize> {
        let cnt: i64 = self
            .conn
            .prepare_cached("SELECT COUNT(*) FROM notes_meta WHERE in_trash = 1")?
            .query_row([], |r| r.get(0))?;
        Ok(cnt.max(0) as usize)
    }

    /// 轻量查询当前所有活跃主题去重列表（供 `collect_candidate_streams` 替代重型 `taxonomy_overview`）
    pub fn list_distinct_topics(&self) -> Result<Vec<String>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT DISTINCT nt.topic
             FROM note_topics nt
             JOIN notes_meta m ON m.id = nt.note_id
             WHERE m.in_trash = 0
             ORDER BY nt.topic ASC",
        )?;
        let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn get_content_hash(&self, id: &str) -> Result<Option<String>> {
        let res = self
            .conn
            .prepare_cached("SELECT content_hash FROM notes_meta WHERE id = ?1")?
            .query_row(params![id], |row| row.get(0))
            .optional()?;
        Ok(res)
    }

    pub fn get_note_created_at(&self, id: &str) -> Result<Option<DateTime<Local>>> {
        let raw: Option<String> = self
            .conn
            .prepare_cached("SELECT created_at FROM notes_meta WHERE id = ?1")?
            .query_row(params![id], |row| row.get(0))
            .optional()?;
        Ok(raw.and_then(|s| {
            DateTime::parse_from_rfc3339(&s)
                .map(|d| d.with_timezone(&Local))
                .ok()
        }))
    }

    /// 按 IDs 批量读取 StreamCard（不含 transcript_text），供前端精准局部刷新
    pub fn get_stream_cards_by_ids(&self, ids: &[String]) -> Result<Vec<StreamCard>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut unique_ids = Vec::with_capacity(ids.len());
        let mut seen = HashSet::new();
        for id in ids {
            if seen.insert(id.as_str()) {
                unique_ids.push(id.clone());
            }
        }

        let now = Local::now();
        let mut by_id: HashMap<String, StreamCard> = HashMap::with_capacity(unique_ids.len());

        for chunk in unique_ids.chunks(200) {
            let placeholders = vec!["?"; chunk.len()].join(", ");
            let sql = format!(
                "
                SELECT id, title, title_source, summary, created_at, updated_at, deleted_at,
                       version, topics_json, topics_locked, tags_json,
                       has_image, has_code, has_todo, has_link, has_audio, recording_count,
                       note_kind,
                       body_raw, last_touched_at, touch_count
                FROM notes_meta
                WHERE id IN ({})
                ",
                placeholders
            );
            let mut stmt = self.conn.prepare(&sql)?;
            let params: Vec<Value> = chunk.iter().cloned().map(Value::Text).collect();
            let rows = stmt.query_map(params_from_iter(params.iter()), |row| {
                row_to_stream_card(row, now)
            })?;
            for r in rows {
                let card = r?;
                by_id.insert(card.note.id.clone(), card);
            }
        }

        let mut out = Vec::with_capacity(unique_ids.len());
        for id in unique_ids {
            if let Some(card) = by_id.remove(&id) {
                out.push(card);
            }
        }
        Ok(out)
    }

    /// 从 SQLite 直接按主题列表查找受影响的活跃笔记 ID（供删流 / 改名流 / 映射重洗精准定位）
    pub fn find_note_ids_by_topics(
        &self,
        topics: &[String],
        unlocked_only: bool,
    ) -> Result<Vec<String>> {
        if topics.is_empty() {
            return Ok(Vec::new());
        }
        let mut unique = Vec::new();
        let mut seen = HashSet::new();
        for t in topics {
            let trimmed = t.trim();
            if !trimmed.is_empty() && seen.insert(trimmed.to_string()) {
                unique.push(trimmed.to_string());
            }
        }
        if unique.is_empty() {
            return Ok(Vec::new());
        }

        let mut out_set = HashSet::new();
        let mut out = Vec::new();
        for chunk in unique.chunks(200) {
            let placeholders = vec!["?"; chunk.len()].join(", ");
            let lock_clause = if unlocked_only {
                " AND m.topics_locked = 0"
            } else {
                ""
            };
            let sql = format!(
                "
                SELECT DISTINCT nt.note_id
                FROM note_topics nt
                JOIN notes_meta m ON m.id = nt.note_id
                WHERE m.in_trash = 0{} AND nt.topic IN ({})
                ",
                lock_clause, placeholders
            );
            let mut stmt = self.conn.prepare(&sql)?;
            let params: Vec<Value> = chunk.iter().cloned().map(Value::Text).collect();
            let rows = stmt.query_map(params_from_iter(params.iter()), |r| r.get::<_, String>(0))?;
            for r in rows {
                let id = r?;
                if out_set.insert(id.clone()) {
                    out.push(id);
                }
            }
        }
        Ok(out)
    }

    /// 统计活跃笔记总数与已锁定笔记数（避免重洗全盘扫目录）
    pub fn count_active_and_locked(&self) -> Result<(usize, usize)> {
        let (total, locked): (i64, i64) = self.conn.query_row(
            "SELECT COUNT(*), COALESCE(SUM(CASE WHEN topics_locked != 0 THEN 1 ELSE 0 END), 0)
             FROM notes_meta WHERE in_trash = 0",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        Ok((total.max(0) as usize, locked.max(0) as usize))
    }

    /// 经验相似度阈值校准：从当前向量矩阵中确定性抽样异类对，自动适配任意本地 ONNX / 云端 / 词项 Embedding 的余弦分布
    pub fn estimate_similarity_calibration(&self, embedder: &dyn Embedder) -> SimilarityCalibration {
        let is_dense = embedder.is_dense_semantic();
        let default_cal = SimilarityCalibration::default_for(is_dense);
        if self.ensure_vector_cache_loaded(embedder.model_id()).is_err() {
            return default_cal;
        }
        let guard = self.vector_cache.read().unwrap_or_else(|e| e.into_inner());
        let n = guard.ids.len();
        let dims = guard.dims;
        if dims == 0 || n < 12 {
            return default_cal;
        }

        // 确定性抽样最多 160 对跨流/非同流笔记余弦相似度作为背景噪声分布
        let mut bg_sims: Vec<f64> = Vec::with_capacity(160);
        let stride_i = (n / 20).max(1);
        let stride_j = (n / 13).max(1);
        let mut i = 0usize;
        while i < n && bg_sims.len() < 160 {
            let (vi_q, vi_scale) = guard.row_q_slice(i);
            let ti = &guard.topics_by_row[i];
            let mut j = (i + stride_j) % n;
            let mut probes = 0usize;
            while probes < 8 && bg_sims.len() < 160 {
                if j != i {
                    let tj = &guard.topics_by_row[j];
                    let shares_topic = !ti.is_empty()
                        && !tj.is_empty()
                        && ti.iter().any(|t| tj.iter().any(|u| u == t));
                    if !shares_topic {
                        let (vj_q, vj_scale) = guard.row_q_slice(j);
                        let sim = dot_product_i8_scaled(vi_q, vi_scale, vj_q, vj_scale);
                        if sim.is_finite() {
                            bg_sims.push(sim);
                        }
                    }
                }
                j = (j + stride_j + 1) % n;
                probes += 1;
            }
            i += stride_i;
        }

        if bg_sims.len() < 16 {
            return default_cal;
        }

        bg_sims.sort_by(|a, b| a.total_cmp(b));
        let mean = bg_sims.iter().sum::<f64>() / (bg_sims.len() as f64);
        let var = bg_sims
            .iter()
            .map(|&x| (x - mean) * (x - mean))
            .sum::<f64>()
            / (bg_sims.len() as f64);
        let std = var.sqrt().max(0.03);
        let p95 = bg_sims[((bg_sims.len() as f64 * 0.95) as usize).min(bg_sims.len() - 1)];

        if is_dense {
            // 稠密模型：stay 宽松护老流，assign 严格保精度，suspect 明确低于背景噪声线才判疑错配
            let assign = (p95 + 0.08).max(mean + 1.8 * std).clamp(0.46, 0.78);
            let stay = (mean + 0.9 * std).clamp(0.32, assign - 0.06);
            let suspect = (mean + 0.35 * std).clamp(0.22, stay - 0.05);
            let margin = (std * 0.9).clamp(0.06, 0.14);
            SimilarityCalibration {
                assign_threshold: assign,
                stay_threshold: stay,
                suspect_threshold: suspect,
                margin,
                bg_mean: mean,
                bg_p95: p95,
            }
        } else {
            let assign = (p95 + 0.06).max(mean + 1.8 * std).clamp(0.18, 0.45);
            let stay = (mean + 0.8 * std).clamp(0.10, assign - 0.04);
            let suspect = (mean + 0.25 * std).clamp(0.06, stay - 0.03);
            let margin = (std * 0.8).clamp(0.05, 0.12);
            SimilarityCalibration {
                assign_threshold: assign,
                stay_threshold: stay,
                suspect_threshold: suspect,
                margin,
                bg_mean: mean,
                bg_p95: p95,
            }
        }
    }

    /// 一次性从常驻矩阵提取全部活跃笔记（含锁定与未锁定）快照，供老文件分类体检毫秒级计算黄金质心与逐篇体检
    pub fn extract_all_active_vectors_snapshot(
        &self,
        embedder: &dyn Embedder,
    ) -> Result<ActiveVectorSnapshot> {
        self.ensure_vector_cache_loaded(embedder.model_id())?;
        let guard = self.vector_cache.read().unwrap_or_else(|e| e.into_inner());
        let dims = guard.dims;
        let mut data = Vec::with_capacity(guard.q_data.len());
        if dims > 0 {
            for row in 0..guard.ids.len() {
                let (q, scale) = guard.row_q_slice(row);
                for &qv in q {
                    data.push((qv as f32) * scale);
                }
            }
        }
        Ok(ActiveVectorSnapshot {
            ids: guard.ids.clone(),
            topics_by_row: guard.topics_by_row.clone(),
            locked_by_row: guard.locked_by_row.clone(),
            data,
            dims,
        })
    }

    /// 为给定瀑布流集合加载代表性标题（优先已锁定黄金样本 + 名称匹配 + 避开无意义标题，每流最多 `per_topic` 条），
    /// 供 LLM 精准区分同形/多义流名，零正文读取。
    pub fn load_topic_representative_titles(
        &self,
        topics: &[String],
        per_topic: usize,
    ) -> Result<HashMap<String, Vec<String>>> {
        let mut out: HashMap<String, Vec<String>> = HashMap::new();
        if topics.is_empty() || per_topic == 0 {
            return Ok(out);
        }
        let mut stmt = self.conn.prepare_cached(
            "
            SELECT m.title, m.topics_locked
            FROM note_topics nt
            JOIN notes_meta m ON m.id = nt.note_id
            WHERE nt.topic = ?1 AND m.in_trash = 0
            ORDER BY m.topics_locked DESC, m.updated_at_ms DESC
            LIMIT 24
            ",
        )?;
        for topic in topics {
            let clean = topic.trim();
            if clean.is_empty() || out.contains_key(clean) {
                continue;
            }
            let topic_lc = clean.to_lowercase();
            let rows = stmt.query_map(params![clean], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? != 0))
            })?;
            let mut candidates: Vec<(i32, String)> = Vec::new();
            for r in rows {
                let (title, locked) = r?;
                let trimmed = title.trim();
                if trimmed.is_empty() || trimmed == "未命名" || trimmed == "随手记" {
                    continue;
                }
                let t_lc = trimmed.to_lowercase();
                let mut score: i32 = 0;
                if locked {
                    score += 40;
                }
                if t_lc.contains(&topic_lc) {
                    score += 30;
                }
                // 纯日期/短编号标题信息量低，降权
                if trimmed
                    .chars()
                    .all(|c| c.is_ascii_digit() || matches!(c, '.' | '-' | '/' | '\'' | ' '))
                {
                    score -= 20;
                }
                candidates.push((score, trimmed.to_string()));
            }
            // 稳定排序：保持同分时原有的最近更新顺序
            candidates.sort_by(|a, b| b.0.cmp(&a.0));
            let titles: Vec<String> = candidates
                .into_iter()
                .map(|(_, t)| t)
                .take(per_topic)
                .collect();
            if !titles.is_empty() {
                out.insert(clean.to_string(), titles);
            }
        }
        Ok(out)
    }

    /// 加载单篇活跃笔记的已缓存向量（供语义召回与纠偏匹配复用，零重算）
    pub fn load_note_vector(&self, note_id: &str, model_id: &str) -> Option<Vec<f32>> {
        if self.ensure_vector_cache_loaded(model_id).is_err() {
            return None;
        }
        let guard = self.vector_cache.read().unwrap_or_else(|e| e.into_inner());
        let &row = guard.id_to_row.get(note_id)?;
        if guard.dims == 0 {
            return None;
        }
        Some(guard.dequantize_row(row))
    }

    /// 一次性查询全部活跃笔记的基础元数据（含 `has_audio`），供分类体检零磁盘扫描
    pub fn list_active_notes_for_audit(&self) -> Result<Vec<AuditNoteRow>> {
        let mut stmt = self.conn.prepare_cached(
            "
            SELECT
                id,
                title,
                summary,
                COALESCE(
                    NULLIF(TRIM(substr(body_raw, 1, 320)), ''),
                    NULLIF(TRIM(substr(transcript_text, 1, 320)), ''),
                    summary
                ) AS excerpt,
                topics_json,
                topic_sources_json,
                topics_locked,
                (has_audio != 0 OR recording_count > 0) AS has_audio
            FROM notes_meta
            WHERE in_trash = 0
            ORDER BY updated_at_ms DESC, id DESC
            ",
        )?;
        let rows = stmt.query_map([], |r| {
            let id: String = r.get(0)?;
            let title: String = r.get(1)?;
            let summary: String = r.get(2)?;
            let excerpt: String = r.get(3)?;
            let topics_json: String = r.get(4)?;
            let sources_json: String = r.get(5)?;
            let locked: i64 = r.get(6)?;
            let has_audio: i64 = r.get(7)?;
            Ok((
                id,
                title,
                summary,
                excerpt,
                topics_json,
                sources_json,
                locked != 0,
                has_audio != 0,
            ))
        })?;
        let mut out = Vec::new();
        for r in rows {
            let (id, title, summary, excerpt, topics_json, sources_json, topics_locked, has_audio) =
                r?;
            let topics: Vec<String> = serde_json::from_str(&topics_json).unwrap_or_default();
            let topic_sources: BTreeMap<String, TopicSource> =
                serde_json::from_str(&sources_json).unwrap_or_default();
            out.push(AuditNoteRow {
                id,
                title,
                summary,
                excerpt,
                topics,
                topic_sources,
                topics_locked,
                has_audio,
            });
        }
        Ok(out)
    }

    /// 查询挂有指定瀑布流的全部活跃笔记 ID（供按流批量标记标签来源使用）
    pub fn list_active_note_ids_by_topic(&self, topic: &str) -> Result<Vec<String>> {
        let mut stmt = self.conn.prepare_cached(
            "
            SELECT nt.note_id
            FROM note_topics nt
            JOIN notes_meta m ON m.id = nt.note_id
            WHERE nt.topic = ?1 AND m.in_trash = 0
            ",
        )?;
        let rows = stmt.query_map(params![topic], |r| r.get::<_, String>(0))?;
        let mut ids = Vec::new();
        for r in rows {
            ids.push(r?);
        }
        Ok(ids)
    }

    /// 轻量查询单篇笔记当前在索引里的 topics 列表（供 Watcher 检测外部编辑器手改 frontmatter）
    pub fn get_note_topics(&self, id: &str) -> Result<Option<Vec<String>>> {
        let opt: Option<String> = self
            .conn
            .prepare_cached("SELECT topics_json FROM notes_meta WHERE id = ?1")?
            .query_row(params![id], |r| r.get(0))
            .optional()?;
        Ok(opt.map(|s| serde_json::from_str(&s).unwrap_or_default()))
    }

    /// 按 IDs 仅查询 title 与 summary（供聚类命名代表样本使用，零正文读取）
    pub fn load_titles_and_summaries(&self, ids: &[String]) -> Result<HashMap<String, (String, String)>> {
        let mut map = HashMap::with_capacity(ids.len());
        if ids.is_empty() {
            return Ok(map);
        }
        for chunk in ids.chunks(200) {
            let placeholders = vec!["?"; chunk.len()].join(", ");
            let sql = format!(
                "SELECT id, title, summary FROM notes_meta WHERE id IN ({})",
                placeholders
            );
            let mut stmt = self.conn.prepare(&sql)?;
            let params: Vec<Value> = chunk.iter().cloned().map(Value::Text).collect();
            let rows = stmt.query_map(params_from_iter(params.iter()), |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?))
            })?;
            for r in rows {
                let (id, title, summary) = r?;
                map.insert(id, (title, summary));
            }
        }
        Ok(map)
    }

    /// 按 IDs 查询当前 topics（供重洗筛出真正发生变化的笔记，未变化的连磁盘都不读）
    pub fn load_topics_by_ids(&self, ids: &[String]) -> Result<HashMap<String, Vec<String>>> {
        let mut map = HashMap::with_capacity(ids.len());
        if ids.is_empty() {
            return Ok(map);
        }
        for chunk in ids.chunks(200) {
            let placeholders = vec!["?"; chunk.len()].join(", ");
            let sql = format!(
                "SELECT id, topics_json FROM notes_meta WHERE id IN ({})",
                placeholders
            );
            let mut stmt = self.conn.prepare(&sql)?;
            let params: Vec<Value> = chunk.iter().cloned().map(Value::Text).collect();
            let rows = stmt.query_map(params_from_iter(params.iter()), |r| {
                let id: String = r.get(0)?;
                let topics_json: String = r.get(1)?;
                Ok((id, topics_json))
            })?;
            for r in rows {
                let (id, topics_json) = r?;
                let topics: Vec<String> = serde_json::from_str(&topics_json).unwrap_or_default();
                map.insert(id, topics);
            }
        }
        Ok(map)
    }

    /// 直接从常驻 `VectorMatrixCache` 提取全部未锁定活跃笔记的扁平向量矩阵
    /// 返回 `(ids, flat_vectors, dims)`，完全避免 SQLite BLOB 解码与正文加载。
    pub fn extract_unlocked_vectors_for_clustering(
        &self,
        embedder: &dyn Embedder,
    ) -> Result<(Vec<String>, Vec<f32>, usize)> {
        self.ensure_vector_cache_loaded(embedder.model_id())?;
        let guard = self.vector_cache.read().unwrap_or_else(|e| e.into_inner());
        let dims = guard.dims;
        if dims == 0 || guard.ids.is_empty() {
            return Ok((Vec::new(), Vec::new(), 0));
        }

        let mut ids = Vec::with_capacity(guard.ids.len());
        let mut flat = Vec::with_capacity(guard.q_data.len());
        for row in 0..guard.ids.len() {
            if guard.locked_by_row[row] {
                continue;
            }
            ids.push(guard.ids[row].clone());
            let (q, scale) = guard.row_q_slice(row);
            for &qv in q {
                flat.push((qv as f32) * scale);
            }
        }
        Ok((ids, flat, dims))
    }

    /// 读取或批量计算辅助向量（纠偏样本 / 候选流名），双层缓存（内存 + `auxiliary_embeddings` 表）按 `text_hash` 自动失效
    pub fn load_or_compute_auxiliary_vectors(
        &self,
        items: &[(String, String)], // (cache_key, text)
        embedder: &dyn Embedder,
        as_query: bool,
    ) -> Result<HashMap<String, Vec<f32>>> {
        let mut result = HashMap::with_capacity(items.len());
        if items.is_empty() {
            return Ok(result);
        }
        let model_id = embedder.model_id();

        // 1. 先查内存缓存
        let mut mem_misses: Vec<(&str, &str, String)> = Vec::new();
        {
            let guard = self.vector_cache.read().unwrap_or_else(|e| e.into_inner());
            for (key, text) in items {
                let text_hash = sha256_hex(text);
                if let Some((cached_hash, vec)) =
                    guard.aux_vectors.get(&(model_id.to_string(), key.clone()))
                {
                    if *cached_hash == text_hash {
                        result.insert(key.clone(), vec.clone());
                        continue;
                    }
                }
                mem_misses.push((key.as_str(), text.as_str(), text_hash));
            }
        }
        if mem_misses.is_empty() {
            return Ok(result);
        }

        // 2. 查 SQLite `auxiliary_embeddings`
        let mut db_hits: Vec<(String, String, Vec<f32>)> = Vec::new();
        let mut db_misses: Vec<(String, String, String)> = Vec::new();
        let mut db_found: HashMap<String, (String, Vec<u8>)> = HashMap::new();

        for chunk in mem_misses.chunks(200) {
            let placeholders = vec!["?"; chunk.len()].join(", ");
            let sql = format!(
                "SELECT cache_key, text_hash, vector FROM auxiliary_embeddings
                 WHERE model_id = ? AND cache_key IN ({})",
                placeholders
            );
            if let Ok(mut stmt) = self.conn.prepare(&sql) {
                let mut p = Vec::with_capacity(chunk.len() + 1);
                p.push(Value::Text(model_id.to_string()));
                for (k, _, _) in chunk {
                    p.push(Value::Text((*k).to_string()));
                }
                if let Ok(rows) = stmt.query_map(params_from_iter(p.iter()), |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, Vec<u8>>(2)?,
                    ))
                }) {
                    for r in rows.flatten() {
                        db_found.insert(r.0, (r.1, r.2));
                    }
                }
            }
        }

        for (key, text, text_hash) in mem_misses {
            if let Some((stored_hash, blob)) = db_found.get(key) {
                if *stored_hash == text_hash {
                    let vec = decode_vector_le(blob);
                    if !vec.is_empty() {
                        result.insert(key.to_string(), vec.clone());
                        db_hits.push((key.to_string(), text_hash, vec));
                        continue;
                    }
                }
            }
            db_misses.push((key.to_string(), text.to_string(), text_hash));
        }

        // 3. 批量计算未命中项
        let mut newly_computed: Vec<(String, String, Vec<f32>)> = Vec::new();
        if !db_misses.is_empty() {
            let computed_vecs: Vec<Option<Vec<f32>>> = if as_query {
                db_misses
                    .iter()
                    .map(|(_, text, _)| embedder.try_embed_query(text))
                    .collect()
            } else {
                let texts: Vec<String> = db_misses.iter().map(|(_, t, _)| t.clone()).collect();
                embedder.try_embed_documents_batch(&texts)
            };

            for ((key, _, text_hash), maybe_vec) in db_misses.into_iter().zip(computed_vecs) {
                if let Some(vec) = maybe_vec {
                    if !vec.is_empty() {
                        result.insert(key.clone(), vec.clone());
                        newly_computed.push((key, text_hash, vec));
                    }
                }
            }
        }

        // 4. 回写 SQLite（仅读写连接）
        if !self.read_only && !newly_computed.is_empty() {
            if self.conn.execute_batch("BEGIN IMMEDIATE;").is_ok() {
                let ok = (|| -> Result<()> {
                    let mut stmt = self.conn.prepare(
                        "INSERT INTO auxiliary_embeddings (cache_key, model_id, text_hash, vector)
                         VALUES (?1, ?2, ?3, ?4)
                         ON CONFLICT(cache_key, model_id) DO UPDATE SET
                            text_hash = excluded.text_hash,
                            vector = excluded.vector",
                    )?;
                    for (key, text_hash, vec) in &newly_computed {
                        let blob = encode_vector_i8(vec);
                        stmt.execute(params![key, model_id, text_hash, blob])?;
                    }
                    Ok(())
                })();
                if ok.is_ok() {
                    let _ = self.conn.execute_batch("COMMIT;");
                } else {
                    let _ = self.conn.execute_batch("ROLLBACK;");
                }
            }
        }

        // 5. 回填内存缓存（带容量上限保护防无限增长）
        if !db_hits.is_empty() || !newly_computed.is_empty() {
            let mut guard = self.vector_cache.write().unwrap_or_else(|e| e.into_inner());
            if guard.aux_vectors.len() + db_hits.len() + newly_computed.len()
                > MAX_AUX_VECTOR_CACHE_ENTRIES
            {
                guard.aux_vectors.clear();
            }
            for (key, text_hash, vec) in db_hits.into_iter().chain(newly_computed.into_iter()) {
                guard
                    .aux_vectors
                    .insert((model_id.to_string(), key), (text_hash, vec));
            }
        }

        Ok(result)
    }

    pub fn list_notes(&self, filter: &ListNotesFilter, in_trash: bool) -> Result<Vec<NoteSummary>> {
        let mut conditions = vec!["m.in_trash = ?".to_string()];
        let mut params: Vec<Value> = vec![Value::Integer(in_trash as i64)];

        for topic in filter.required_topics() {
            conditions.push(
                "EXISTS (SELECT 1 FROM note_topics nt WHERE nt.note_id = m.id AND nt.topic = ?)"
                    .to_string(),
            );
            params.push(Value::Text(topic));
        }
        if let Some(ref tag) = filter.tag {
            conditions.push(
                "EXISTS (SELECT 1 FROM note_tags tg WHERE tg.note_id = m.id AND tg.tag_lc = ?)"
                    .to_string(),
            );
            params.push(Value::Text(tag.to_lowercase()));
        }
        if filter.uncategorized_only {
            conditions
                .push("NOT EXISTS (SELECT 1 FROM note_topics nt WHERE nt.note_id = m.id)".to_string());
        }
        if let Some(kind) = filter.note_kind {
            conditions.push("m.note_kind = ?".to_string());
            params.push(Value::Text(kind.as_str().to_string()));
        }

        let limit = filter.limit.unwrap_or(100) as i64;
        let offset = filter.offset.unwrap_or(0) as i64;
        params.push(Value::Integer(limit));
        params.push(Value::Integer(offset));

        let sql = format!(
            "
            SELECT m.id, m.title, m.title_source, m.summary, m.created_at, m.updated_at, m.deleted_at,
                   m.version, m.topics_json, m.topics_locked, m.tags_json,
                   m.has_image, m.has_code, m.has_todo, m.has_link, m.has_audio, m.recording_count,
                   m.note_kind
            FROM notes_meta m
            WHERE {}
            ORDER BY m.updated_at_ms DESC, m.id DESC
            LIMIT ? OFFSET ?
            ",
            conditions.join(" AND ")
        );

        let mut stmt = self.conn.prepare_cached(&sql)?;
        let rows = stmt.query_map(params_from_iter(params.iter()), row_to_summary)?;
        let mut results = Vec::new();
        for row in rows {
            results.push(row?);
        }
        Ok(results)
    }

    /// 列出回收站中全部笔记（不设 100 条截断，供回收站展示、全量清空与过期清理使用）
    pub fn list_notes_all_trash(&self) -> Result<Vec<NoteSummary>> {
        let mut stmt = self.conn.prepare_cached(
            "
            SELECT m.id, m.title, m.title_source, m.summary, m.created_at, m.updated_at, m.deleted_at,
                   m.version, m.topics_json, m.topics_locked, m.tags_json,
                   m.has_image, m.has_code, m.has_todo, m.has_link, m.has_audio, m.recording_count,
                   m.note_kind
            FROM notes_meta m
            WHERE m.in_trash = 1
            ORDER BY m.updated_at_ms DESC, m.id DESC
            ",
        )?;
        let rows = stmt.query_map([], row_to_summary)?;
        let mut results = Vec::new();
        for row in rows {
            results.push(row?);
        }
        Ok(results)
    }

    /// 构造 `SearchQuery` 的结构化过滤 WHERE 子句（不含关键词条件）
    fn build_search_structured_where(q: &SearchQuery) -> (String, Vec<Value>, bool) {
        let mut conditions = vec!["m.in_trash = 0".to_string()];
        let mut params: Vec<Value> = Vec::new();
        let mut has_extra_filter = false;

        if q.uncategorized_only {
            conditions.push(
                "NOT EXISTS (SELECT 1 FROM note_topics nt WHERE nt.note_id = m.id)".to_string(),
            );
            has_extra_filter = true;
        }
        for topic in q.required_topics() {
            conditions.push(
                "EXISTS (SELECT 1 FROM note_topics nt WHERE nt.note_id = m.id AND nt.topic = ?)"
                    .to_string(),
            );
            params.push(Value::Text(topic));
            has_extra_filter = true;
        }
        if let Some(ref tag) = q.tag {
            conditions.push(
                "EXISTS (SELECT 1 FROM note_tags tg WHERE tg.note_id = m.id AND tg.tag_lc = ?)"
                    .to_string(),
            );
            params.push(Value::Text(tag.to_lowercase()));
            has_extra_filter = true;
        }
        if let Some(v) = q.has_image {
            conditions.push("m.has_image = ?".to_string());
            params.push(Value::Integer(v as i64));
            has_extra_filter = true;
        }
        if let Some(v) = q.has_code {
            conditions.push("m.has_code = ?".to_string());
            params.push(Value::Integer(v as i64));
            has_extra_filter = true;
        }
        if let Some(v) = q.has_todo {
            conditions.push("m.has_todo = ?".to_string());
            params.push(Value::Integer(v as i64));
            has_extra_filter = true;
        }
        if let Some(v) = q.has_link {
            conditions.push("m.has_link = ?".to_string());
            params.push(Value::Integer(v as i64));
            has_extra_filter = true;
        }
        if let Some(kind) = q.note_kind {
            conditions.push("m.note_kind = ?".to_string());
            params.push(Value::Text(kind.as_str().to_string()));
            has_extra_filter = true;
        }
        if let Some(since) = q.since {
            conditions.push("m.updated_at_ms >= ?".to_string());
            params.push(Value::Integer(since.timestamp_millis()));
            has_extra_filter = true;
        }
        if let Some(until) = q.until {
            conditions.push("m.updated_at_ms <= ?".to_string());
            params.push(Value::Integer(until.timestamp_millis()));
            has_extra_filter = true;
        }

        (conditions.join(" AND "), params, has_extra_filter)
    }

    /// 混合检索（FTS5 下推 + 常驻连续向量矩阵点积 + 仅按 Top-K IDs 回表生成高亮片段）
    ///
    /// 当 `q.soft_topics == true` 且指定了目标流（`topic`/`topics`）时，标签作为相关性「线索」而非硬门槛：
    /// 1. 先按原逻辑查出精确命中目标流的强线索结果（`soft_matched = false`）；
    /// 2. 若数量不足当前页需求，再去掉 `topic`/`topics` 限制（严格保留时间区间/回收站/其他确定性条件），
    ///    以关键词（若空则拼接目标流名）执行 FTS5 + 语义混合检索，过滤精确命中后标记 `soft_matched = true` 排在后面。
    pub fn search(&self, q: &SearchQuery, embedder: &dyn Embedder) -> Result<Vec<SearchHit>> {
        let required_topics = q.required_topics();
        if !q.soft_topics || required_topics.is_empty() {
            return self.search_strict(q, embedder);
        }

        let limit = q.limit.unwrap_or(20);
        let offset = q.offset.unwrap_or(0);
        if limit == 0 {
            return Ok(Vec::new());
        }
        let needed = offset.saturating_add(limit);

        let mut exact_q = q.clone();
        exact_q.soft_topics = false;
        exact_q.offset = Some(0);
        exact_q.limit = Some(needed);
        let exact_hits = self.search_strict(&exact_q, embedder)?;

        if exact_hits.len() >= needed {
            return Ok(exact_hits.into_iter().skip(offset).take(limit).collect());
        }

        let exact_ids: HashSet<String> = exact_hits.iter().map(|h| h.note.id.clone()).collect();
        let remaining = needed.saturating_sub(exact_hits.len());

        let soft_query_text = if q.query.trim().is_empty() {
            required_topics.join(" ")
        } else {
            q.query.trim().to_string()
        };

        let mut soft_q = q.clone();
        soft_q.query = soft_query_text;
        soft_q.topic = None;
        soft_q.topics = Vec::new();
        soft_q.soft_topics = false;
        soft_q.mode = SearchMode::Hybrid;
        soft_q.offset = Some(0);
        soft_q.limit = Some(remaining.saturating_add(exact_ids.len()).max(20));

        let raw_soft_hits = self.search_strict(&soft_q, embedder)?;
        let mut combined = exact_hits;
        for mut hit in raw_soft_hits {
            if exact_ids.contains(&hit.note.id) {
                continue;
            }
            hit.soft_matched = true;
            combined.push(hit);
            if combined.len() >= needed {
                break;
            }
        }

        Ok(combined.into_iter().skip(offset).take(limit).collect())
    }

    fn search_strict(&self, q: &SearchQuery, embedder: &dyn Embedder) -> Result<Vec<SearchHit>> {
        let limit = q.limit.unwrap_or(20);
        let offset = q.offset.unwrap_or(0);
        let (where_sql, base_params, has_extra_filter) = Self::build_search_structured_where(q);

        let query_trimmed = q.query.trim();
        // 空关键词时，直接 SQL 按结构化过滤 + 最近更新时间分页返回，不碰 body_raw/transcript_text
        if query_trimmed.is_empty() {
            let mut params = base_params;
            params.push(Value::Integer(limit as i64));
            params.push(Value::Integer(offset as i64));
            let sql = format!(
                "
                SELECT m.id, m.title, m.title_source, m.summary, m.created_at, m.updated_at, m.deleted_at,
                       m.version, m.topics_json, m.topics_locked, m.tags_json,
                       m.has_image, m.has_code, m.has_todo, m.has_link, m.has_audio, m.recording_count,
                       m.note_kind
                FROM notes_meta m
                WHERE {}
                ORDER BY m.updated_at_ms DESC, m.id DESC
                LIMIT ? OFFSET ?
                ",
                where_sql
            );
            let mut stmt = self.conn.prepare(&sql)?;
            let rows = stmt.query_map(params_from_iter(params.iter()), row_to_summary)?;
            let mut hits = Vec::new();
            for r in rows {
                let note = r?;
                let snippet = note.summary.clone();
                hits.push(SearchHit {
                    note,
                    snippet,
                    match_line: None,
                    score: 1.0,
                    match_kind: MatchKind::Keyword,
                    soft_matched: false,
                });
            }
            return Ok(hits);
        }

        let query_tokens = tokenize_for_query(query_trimmed);

        // 1. 关键词 FTS5 检索（下推结构化过滤 + 不足 20 条时 SQL 子串兜底）
        let keyword_ranked = if q.mode != SearchMode::Semantic {
            self.run_fts_search_sql(&query_tokens, query_trimmed, &where_sql, &base_params)?
        } else {
            Vec::new()
        };

        // 2. 语义检索：只算一次查询向量，同时扫描整篇 VectorMatrixCache 与长文子块 ChunkVectorCache，
        //    按 note_id 聚合取 max(doc_sim, best_chunk_sim) 并记录最佳命中子块偏移区间
        let mut best_chunk_by_note: HashMap<String, ChunkSearchHit> = HashMap::new();
        let mut doc_sim_by_note: HashMap<String, f64> = HashMap::new();
        let semantic_ranked = if q.mode != SearchMode::Keyword {
            if let Some(q_vec) = embedder.try_embed_query(query_trimmed) {
                let threshold = embedder.semantic_search_threshold();
                let filter_opt = has_extra_filter.then_some(q);
                let doc_sem = self.run_semantic_search_with_vec(
                    &q_vec,
                    embedder.model_id(),
                    threshold,
                    filter_opt,
                    50,
                )?;
                let chunk_sem = self.search_chunks_semantic_filtered(
                    &q_vec,
                    embedder.model_id(),
                    threshold,
                    filter_opt,
                    80,
                )?;

                let mut combined_sem: HashMap<String, f64> =
                    HashMap::with_capacity(doc_sem.len() + chunk_sem.len());
                for (nid, sim) in doc_sem {
                    doc_sim_by_note.insert(nid.clone(), sim);
                    combined_sem.insert(nid, sim);
                }
                for hit in chunk_sem {
                    let nid = hit.note_id.clone();
                    let sim = hit.sim;
                    combined_sem
                        .entry(nid.clone())
                        .and_modify(|e| {
                            if sim > *e {
                                *e = sim;
                            }
                        })
                        .or_insert(sim);
                    best_chunk_by_note
                        .entry(nid)
                        .and_modify(|existing| {
                            if sim > existing.sim {
                                *existing = hit.clone();
                            }
                        })
                        .or_insert(hit);
                }

                let mut ranked: Vec<(String, f64)> = combined_sem.into_iter().collect();
                const SEM_TOP_K: usize = 50;
                if ranked.len() > SEM_TOP_K {
                    ranked.select_nth_unstable_by(SEM_TOP_K, |a, b| {
                        b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
                    });
                    ranked.truncate(SEM_TOP_K);
                }
                ranked.sort_by(|a, b| {
                    b.1.partial_cmp(&a.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.0.cmp(&b.0))
                });
                ranked
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        // 3. 排序融合（Hybrid 升级为置信度门控融合 hybrid_fuse_gated）
        let kw_set: HashSet<&str> = keyword_ranked.iter().map(|(id, _)| id.as_str()).collect();
        let sem_set: HashSet<&str> = semantic_ranked.iter().map(|(id, _)| id.as_str()).collect();

        let merged: Vec<(String, f64, MatchKind)> = match q.mode {
            SearchMode::Keyword => keyword_ranked
                .iter()
                .map(|(id, sc)| (id.clone(), *sc, MatchKind::Keyword))
                .collect(),
            SearchMode::Semantic => semantic_ranked
                .iter()
                .map(|(id, sc)| (id.clone(), *sc, MatchKind::Semantic))
                .collect(),
            SearchMode::Hybrid => hybrid_fuse_gated(
                &keyword_ranked,
                &semantic_ranked,
                embedder.is_dense_semantic(),
                60.0,
            )
            .into_iter()
            .map(|(id, sc)| {
                let kind = match (
                    kw_set.contains(id.as_str()),
                    sem_set.contains(id.as_str()),
                ) {
                    (true, true) => MatchKind::Hybrid,
                    (true, false) => MatchKind::Keyword,
                    _ => MatchKind::Semantic,
                };
                (id, sc, kind)
            })
            .collect(),
        };

        let page_items: Vec<(String, f64, MatchKind)> =
            merged.into_iter().skip(offset).take(limit).collect();
        if page_items.is_empty() {
            return Ok(Vec::new());
        }

        // 4. 仅按最终 Top-K IDs 分批回表读取 body_raw 和 transcript_text 生成高亮片段（防大 limit 超 SQLite 变量数上限）
        let top_ids: Vec<String> = page_items.iter().map(|(id, _, _)| id.clone()).collect();
        let mut fetched_map: HashMap<String, (NoteSummary, String, String)> =
            HashMap::with_capacity(top_ids.len());
        for chunk in top_ids.chunks(200) {
            let placeholders = vec!["?"; chunk.len()].join(", ");
            let fetch_sql = format!(
                "
                SELECT id, title, title_source, summary, created_at, updated_at, deleted_at,
                       version, topics_json, topics_locked, tags_json,
                       has_image, has_code, has_todo, has_link, has_audio, recording_count,
                       note_kind,
                       body_raw, transcript_text
                FROM notes_meta
                WHERE id IN ({})
                ",
                placeholders
            );
            let mut stmt = self.conn.prepare_cached(&fetch_sql)?;
            let fetch_params: Vec<Value> = chunk.iter().cloned().map(Value::Text).collect();
            let rows = stmt.query_map(params_from_iter(fetch_params.iter()), |row| {
                let summary = row_to_summary(row)?;
                let body: String = row.get(18)?;
                let transcript: String = row.get::<_, Option<String>>(19)?.unwrap_or_default();
                Ok((summary, body, transcript))
            })?;
            for r in rows {
                let (s, body, transcript) = r?;
                fetched_map.insert(s.id.clone(), (s, body, transcript));
            }
        }

        let mut hits = Vec::with_capacity(page_items.len());
        for (id, score, match_kind) in page_items {
            if let Some((note, body, transcript)) = fetched_map.remove(&id) {
                let mut resolved: Option<(String, Option<usize>)> = None;

                // 若该笔记由长文子块命中（含逐字稿子块），优先在命中子块区间内提取高亮片段
                if let Some(chunk_hit) = best_chunk_by_note.get(&id) {
                    let doc_sim = doc_sim_by_note.get(&id).copied().unwrap_or(0.0);
                    let chunk_dominant = match_kind == MatchKind::Semantic
                        || chunk_hit.sim >= doc_sim - 0.03;
                    if chunk_dominant {
                        let is_transcript =
                            chunk_hit.source_kind.eq_ignore_ascii_case("transcript");
                        let src_text = if is_transcript { &transcript } else { &body };
                        let mut slice = slice_chars_range(
                            src_text,
                            chunk_hit.child_start,
                            chunk_hit.child_end,
                        );
                        let mut base_char_offset = chunk_hit.child_start;
                        if slice.trim().is_empty() {
                            slice = slice_chars_range(
                                src_text,
                                chunk_hit.parent_start,
                                chunk_hit.parent_end,
                            );
                            base_char_offset = chunk_hit.parent_start;
                        }
                        if !slice.trim().is_empty() {
                            let (c_snippet, c_local_line) = build_highlighted_snippet(
                                &note.title,
                                slice,
                                &query_tokens,
                                query_trimmed,
                            );
                            let line_no = if is_transcript {
                                None
                            } else {
                                let base_lines =
                                    count_newlines_before_char(src_text, base_char_offset);
                                Some(base_lines + c_local_line.unwrap_or(1))
                            };
                            let final_snippet = if is_transcript {
                                format!("[逐字稿] {}", c_snippet)
                            } else {
                                c_snippet
                            };
                            resolved = Some((final_snippet, line_no));
                        }
                    }
                }

                let (snippet, match_line) = if let Some(pair) = resolved {
                    pair
                } else {
                    let (mut snippet, match_line) =
                        build_highlighted_snippet(&note.title, &body, &query_tokens, query_trimmed);
                    if match_line.is_none() && !transcript.trim().is_empty() {
                        let (t_snippet, t_line) = build_highlighted_snippet(
                            &note.title,
                            &transcript,
                            &query_tokens,
                            query_trimmed,
                        );
                        if t_line.is_some() {
                            snippet = format!("[逐字稿] {}", t_snippet);
                        }
                    }
                    (snippet, match_line)
                };

                hits.push(SearchHit {
                    note,
                    snippet,
                    match_line,
                    score,
                    match_kind,
                    soft_matched: false,
                });
            }
        }

        Ok(hits)
    }

    /// 问答专用宽召回接口：
    /// - 分别接受净化后的 `fts_query`（关键词路）与原始 `semantic_query`（整篇 + 长文子块语义路）；
    /// - 支持传入外部 `precomputed_query_vec`（便于桌面端三模型协调器在重排前阶段接力卸载 Embedder）；
    /// - 返回 Top-20~25 候选（含整篇短笔记与长文命中的子块，单篇最多保留 2 个不同 `parent_idx` 父块），
    ///   并带齐 `body_raw` / `transcript_text` / `dense_sim` / `tags` / `updated_at_ms` 供重排与父块回溯。
    #[allow(clippy::too_many_arguments)]
    pub fn search_for_ask(
        &self,
        fts_query: &str,
        semantic_query: &str,
        filter: &SearchQuery,
        embedder: &dyn Embedder,
        precomputed_query_vec: Option<&[f32]>,
        recall_limit: usize,
    ) -> Result<Vec<AskRecallCandidate>> {
        let recall_limit = recall_limit.clamp(1, 50);
        let (where_sql, base_params, has_extra_filter) = Self::build_search_structured_where(filter);

        let fts_trimmed = fts_query.trim();
        let sem_trimmed = semantic_query.trim();

        // 若问句无检索词（如纯结构化过滤“上周全部待办”），直接按结构化条件返回最近更新候选
        if fts_trimmed.is_empty() && sem_trimmed.is_empty() {
            let mut params = base_params;
            params.push(Value::Integer(recall_limit as i64));
            let sql = format!(
                "
                SELECT m.id, m.title, m.title_source, m.summary, m.created_at, m.updated_at, m.deleted_at,
                       m.version, m.topics_json, m.topics_locked, m.tags_json,
                       m.has_image, m.has_code, m.has_todo, m.has_link, m.has_audio, m.recording_count,
                       m.note_kind,
                       m.body_raw, m.transcript_text, m.updated_at_ms
                FROM notes_meta m
                WHERE {}
                ORDER BY m.updated_at_ms DESC, m.id DESC
                LIMIT ?
                ",
                where_sql
            );
            let mut stmt = self.conn.prepare(&sql)?;
            let rows = stmt.query_map(params_from_iter(params.iter()), |row| {
                let summary = row_to_summary(row)?;
                let body: String = row.get(18)?;
                let transcript: String = row.get::<_, Option<String>>(19)?.unwrap_or_default();
                let updated_at_ms: i64 = row.get(20)?;
                Ok((summary, body, transcript, updated_at_ms))
            })?;
            let mut out = Vec::new();
            for r in rows {
                let (note, body_raw, transcript_text, updated_at_ms) = r?;
                let tags = note.tags.clone();
                let candidate_id = note.id.clone();
                out.push(AskRecallCandidate {
                    candidate_id,
                    note,
                    body_raw,
                    transcript_text,
                    tags,
                    updated_at_ms,
                    keyword_score: 0.0,
                    dense_sim: 0.0,
                    recall_score: 1.0,
                    match_kind: MatchKind::Keyword,
                    chunk: None,
                });
            }
            return Ok(out);
        }

        // 1. 关键词路：使用净化后的 FTS query；若净化后命中为空且与原始问句不同，自动回退原始问句兜底
        let mut keyword_ranked = if !fts_trimmed.is_empty() {
            let fts_tokens = tokenize_for_query(fts_trimmed);
            self.run_fts_search_sql(&fts_tokens, fts_trimmed, &where_sql, &base_params)?
        } else {
            Vec::new()
        };
        if keyword_ranked.is_empty() && !sem_trimmed.is_empty() && sem_trimmed != fts_trimmed {
            let sem_tokens = tokenize_for_query(sem_trimmed);
            keyword_ranked =
                self.run_fts_search_sql(&sem_tokens, sem_trimmed, &where_sql, &base_params)?;
        }

        // 2. 语义路（整篇 + 长文子块）：宽松阈值以保证宽召回覆盖率，交给下游 Reranker 精排
        let owned_q_vec: Option<Vec<f32>> = if precomputed_query_vec.is_some() {
            None
        } else if !sem_trimmed.is_empty() {
            embedder.try_embed_query(sem_trimmed)
        } else if !fts_trimmed.is_empty() {
            embedder.try_embed_query(fts_trimmed)
        } else {
            None
        };
        let q_vec_opt: Option<&[f32]> = precomputed_query_vec.or(owned_q_vec.as_deref());

        let mut doc_sim_map: HashMap<String, f64> = HashMap::new();
        let mut chunks_by_note: HashMap<String, Vec<ChunkSearchHit>> = HashMap::new();
        let mut note_best_sem: HashMap<String, f64> = HashMap::new();

        if let Some(q_vec) = q_vec_opt {
            let ask_threshold = (embedder.semantic_search_threshold() - 0.05).max(0.10);
            let filter_opt = has_extra_filter.then_some(filter);
            let doc_sem = self.run_semantic_search_with_vec(
                q_vec,
                embedder.model_id(),
                ask_threshold,
                filter_opt,
                60,
            )?;
            let chunk_sem = self.search_chunks_semantic_filtered(
                q_vec,
                embedder.model_id(),
                ask_threshold,
                filter_opt,
                100,
            )?;

            for (nid, sim) in doc_sem {
                doc_sim_map.insert(nid.clone(), sim);
                note_best_sem.insert(nid, sim);
            }
            for hit in chunk_sem {
                let nid = hit.note_id.clone();
                let sim = hit.sim;
                note_best_sem
                    .entry(nid.clone())
                    .and_modify(|e| {
                        if sim > *e {
                            *e = sim;
                        }
                    })
                    .or_insert(sim);
                chunks_by_note.entry(nid).or_default().push(hit);
            }
        }

        let mut semantic_ranked: Vec<(String, f64)> = note_best_sem.into_iter().collect();
        semantic_ranked.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        semantic_ranked.truncate(60);

        // 3. 笔记级置信度门控融合，再展开长文子块（每篇最多保留 2 个不同 parent_idx）
        let kw_map: HashMap<&str, f64> = keyword_ranked
            .iter()
            .map(|(id, sc)| (id.as_str(), *sc))
            .collect();
        let sem_set: HashSet<&str> = semantic_ranked.iter().map(|(id, _)| id.as_str()).collect();

        let fused_notes = hybrid_fuse_gated(
            &keyword_ranked,
            &semantic_ranked,
            embedder.is_dense_semantic(),
            60.0,
        );
        if fused_notes.is_empty() {
            return Ok(Vec::new());
        }

        struct PendingCandidate {
            candidate_id: String,
            note_id: String,
            keyword_score: f64,
            dense_sim: f64,
            recall_score: f64,
            match_kind: MatchKind,
            chunk: Option<ChunkSearchHit>,
        }

        let mut pending: Vec<PendingCandidate> = Vec::with_capacity(recall_limit * 2);
        for (note_id, fused_score) in fused_notes.into_iter().take(recall_limit * 2) {
            let kw_sc = kw_map.get(note_id.as_str()).copied().unwrap_or(0.0);
            let in_kw = kw_sc > 0.0;
            let in_sem = sem_set.contains(note_id.as_str());
            let match_kind = match (in_kw, in_sem) {
                (true, true) => MatchKind::Hybrid,
                (true, false) => MatchKind::Keyword,
                _ => MatchKind::Semantic,
            };

            if let Some(mut note_chunks) = chunks_by_note.remove(&note_id) {
                note_chunks.sort_by(|a, b| {
                    b.sim
                        .partial_cmp(&a.sim)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.seq.cmp(&b.seq))
                });
                let mut seen_parents: HashSet<(String, usize)> = HashSet::new();
                let mut kept = 0usize;
                let top_chunk_sim = note_chunks.first().map(|c| c.sim).unwrap_or(0.0);
                for ch in note_chunks {
                    let pkey = (ch.effective_region().to_string(), ch.parent_idx);
                    if !seen_parents.insert(pkey) {
                        continue;
                    }
                    // 第二父块给予轻微衰减（保留同篇另一相关章节，同时避免压过多篇独立相关笔记）
                    let slot_factor = if kept == 0 {
                        1.0
                    } else {
                        let rel = if top_chunk_sim > 1e-6 {
                            (ch.sim / top_chunk_sim).clamp(0.5, 1.0)
                        } else {
                            0.85
                        };
                        0.88 * rel
                    };
                    pending.push(PendingCandidate {
                        candidate_id: ch.chunk_id.clone(),
                        note_id: note_id.clone(),
                        keyword_score: kw_sc,
                        dense_sim: ch.sim,
                        recall_score: fused_score * slot_factor,
                        match_kind,
                        chunk: Some(ch),
                    });
                    kept += 1;
                    if kept >= 2 {
                        break;
                    }
                }
            } else {
                let doc_sim = doc_sim_map.get(&note_id).copied().unwrap_or(0.0);
                pending.push(PendingCandidate {
                    candidate_id: note_id.clone(),
                    note_id,
                    keyword_score: kw_sc,
                    dense_sim: doc_sim,
                    recall_score: fused_score,
                    match_kind,
                    chunk: None,
                });
            }
        }

        pending.sort_by(|a, b| {
            b.recall_score
                .partial_cmp(&a.recall_score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.candidate_id.cmp(&b.candidate_id))
        });
        pending.truncate(recall_limit);

        if pending.is_empty() {
            return Ok(Vec::new());
        }

        // 4. 一次性回表拉取去重后的 notes_meta（含 body_raw / transcript_text / updated_at_ms）
        let mut unique_note_ids: Vec<String> = Vec::with_capacity(pending.len());
        let mut seen_ids: HashSet<String> = HashSet::with_capacity(pending.len());
        for p in &pending {
            if seen_ids.insert(p.note_id.clone()) {
                unique_note_ids.push(p.note_id.clone());
            }
        }

        let mut fetched_map: HashMap<String, (NoteSummary, String, String, i64)> =
            HashMap::with_capacity(unique_note_ids.len());
        for batch in unique_note_ids.chunks(200) {
            let placeholders = vec!["?"; batch.len()].join(", ");
            let fetch_sql = format!(
                "
                SELECT id, title, title_source, summary, created_at, updated_at, deleted_at,
                       version, topics_json, topics_locked, tags_json,
                       has_image, has_code, has_todo, has_link, has_audio, recording_count,
                       note_kind,
                       body_raw, transcript_text, updated_at_ms
                FROM notes_meta
                WHERE in_trash = 0 AND id IN ({})
                ",
                placeholders
            );
            let mut stmt = self.conn.prepare_cached(&fetch_sql)?;
            let fetch_params: Vec<Value> = batch.iter().cloned().map(Value::Text).collect();
            let rows = stmt.query_map(params_from_iter(fetch_params.iter()), |row| {
                let summary = row_to_summary(row)?;
                let body: String = row.get(18)?;
                let transcript: String = row.get::<_, Option<String>>(19)?.unwrap_or_default();
                let updated_at_ms: i64 = row.get(20)?;
                Ok((summary, body, transcript, updated_at_ms))
            })?;
            for r in rows {
                let (s, body, transcript, updated_at_ms) = r?;
                fetched_map.insert(s.id.clone(), (s, body, transcript, updated_at_ms));
            }
        }

        let mut out = Vec::with_capacity(pending.len());
        for p in pending {
            if let Some((note, body_raw, transcript_text, updated_at_ms)) =
                fetched_map.get(&p.note_id)
            {
                out.push(AskRecallCandidate {
                    candidate_id: p.candidate_id,
                    note: note.clone(),
                    body_raw: body_raw.clone(),
                    transcript_text: transcript_text.clone(),
                    tags: note.tags.clone(),
                    updated_at_ms: *updated_at_ms,
                    keyword_score: p.keyword_score,
                    dense_sim: p.dense_sim,
                    recall_score: p.recall_score,
                    match_kind: p.match_kind,
                    chunk: p.chunk,
                });
            }
        }
        Ok(out)
    }

    fn run_fts_search_sql(
        &self,
        tokens: &[String],
        raw_query: &str,
        where_sql: &str,
        base_params: &[Value],
    ) -> Result<Vec<(String, f64)>> {
        let mut scores: HashMap<String, f64> = HashMap::new();

        // 去重、过滤空串/双引号/NUL 并限制最大词项数，防超长查询触发 FTS5 表达式溢出或卡死
        let mut unique_tokens: Vec<String> = Vec::with_capacity(tokens.len().min(MAX_FTS_QUERY_TOKENS));
        let mut seen_tok: HashSet<String> = HashSet::new();
        for t in tokens {
            let cleaned: String = t
                .chars()
                .filter(|&c| c != '"' && c != '\0')
                .collect();
            if cleaned.is_empty() {
                continue;
            }
            if seen_tok.insert(cleaned.clone()) {
                unique_tokens.push(cleaned);
                if unique_tokens.len() >= MAX_FTS_QUERY_TOKENS {
                    break;
                }
            }
        }

        if !unique_tokens.is_empty() {
            // 多词查询优先按 AND 精确缩小候选集（速度通常比 OR 快 5~20x，且相关度更高）；
            // 若 AND 命中不足 40 条，再回退 OR 保证召回率 100% 不降！
            let and_expr = if unique_tokens.len() >= 2 {
                Some(
                    unique_tokens
                        .iter()
                        .map(|t| format!("\"{}\"*", t))
                        .collect::<Vec<_>>()
                        .join(" AND "),
                )
            } else {
                None
            };
            let or_expr = unique_tokens
                .iter()
                .map(|t| format!("\"{}\"*", t))
                .collect::<Vec<_>>()
                .join(" OR ");

            let sql = format!(
                "
                SELECT m.id, bm25(notes_fts, 0.0, 4.0, 2.0, 3.0, 2.5, 1.0) AS rank
                FROM notes_fts f
                JOIN notes_meta m ON m.rowid = f.rowid
                WHERE notes_fts MATCH ? AND {}
                ORDER BY rank ASC
                LIMIT 150
                ",
                where_sql
            );

            let run_fts_query = |expr: &str, out: &mut HashMap<String, f64>, boost: f64| -> Result<()> {
                let mut params = Vec::with_capacity(base_params.len() + 1);
                params.push(Value::Text(expr.to_string()));
                params.extend(base_params.iter().cloned());
                let mut stmt = self.conn.prepare_cached(&sql)?;
                let rows = stmt.query_map(params_from_iter(params.iter()), |row| {
                    let id: String = row.get(0)?;
                    let bm25_rank: f64 = row.get(1)?;
                    Ok((id, -bm25_rank))
                })?;
                for r in rows {
                    let (id, sc) = r?;
                    let val = (sc.max(0.01)) * boost;
                    out.entry(id)
                        .and_modify(|e| {
                            if val > *e {
                                *e = val;
                            }
                        })
                        .or_insert(val);
                }
                Ok(())
            };

            if let Some(ref expr) = and_expr {
                run_fts_query(expr, &mut scores, 1.25)?;
            }
            if scores.len() < 40 {
                run_fts_query(&or_expr, &mut scores, 1.0)?;
            }

            // 2. 独立主题 FTS5：仅当存在匹配该词项的主题名时查询
            let topics_expr = if scores.len() >= 40 {
                and_expr.as_deref().unwrap_or(or_expr.as_str())
            } else {
                or_expr.as_str()
            };
            let topics_sql = format!(
                "
                SELECT m.id, bm25(notes_topics_fts, 0.0, 3.0) AS rank
                FROM notes_topics_fts tf
                JOIN notes_meta m ON m.rowid = tf.rowid
                WHERE notes_topics_fts MATCH ? AND {}
                ORDER BY rank ASC
                LIMIT 100
                ",
                where_sql
            );
            let mut t_params = Vec::with_capacity(base_params.len() + 1);
            t_params.push(Value::Text(topics_expr.to_string()));
            t_params.extend(base_params.iter().cloned());

            if let Ok(mut t_stmt) = self.conn.prepare_cached(&topics_sql) {
                if let Ok(rows) = t_stmt.query_map(params_from_iter(t_params.iter()), |row| {
                    let id: String = row.get(0)?;
                    let bm25_rank: f64 = row.get(1)?;
                    Ok((id, (-bm25_rank).max(0.01)))
                }) {
                    for r in rows.flatten() {
                        *scores.entry(r.0).or_insert(0.0) += r.1;
                    }
                }
            }
        }

        // 3. 当 FTS5 命中不足 20 条时，用 FTS5 trigram 索引进行 O(log N) 子串兜底，彻底消灭 INSTR 全表扫描！
        let clean_raw: String = raw_query
            .chars()
            .filter(|&c| c != '\0')
            .take(128)
            .collect();
        let char_len = clean_raw.chars().count();
        if scores.len() < 20 && char_len >= 3 {
            let tri_expr = format!("\"{}\"", clean_raw.replace('"', "\"\""));
            let sql = format!(
                "
                SELECT m.id, bm25(notes_trigram, 5.0, 2.0) AS rank
                FROM notes_trigram t
                JOIN notes_meta m ON m.rowid = t.rowid
                WHERE notes_trigram MATCH ? AND {}
                ORDER BY rank ASC
                LIMIT 50
                ",
                where_sql
            );
            let mut params = Vec::with_capacity(base_params.len() + 1);
            params.push(Value::Text(tri_expr));
            params.extend(base_params.iter().cloned());

            if let Ok(mut stmt) = self.conn.prepare_cached(&sql) {
                if let Ok(rows) = stmt.query_map(params_from_iter(params.iter()), |row| {
                    let id: String = row.get(0)?;
                    let bm25_rank: f64 = row.get(1)?;
                    Ok((id, (-bm25_rank).max(0.5)))
                }) {
                    for r in rows.flatten() {
                        *scores.entry(r.0).or_insert(0.0) += r.1;
                    }
                }
            }
        } else if scores.is_empty() && !clean_raw.is_empty() && char_len < 3 && unique_tokens.is_empty() {
            // 极罕见的 1~2 字符纯符号查询：仅扫描轻量 title 列，绝不全表扫描 body_raw / transcript_text
            let raw_l = clean_raw.to_lowercase();
            let sql = format!(
                "
                SELECT m.id
                FROM notes_meta m
                WHERE {} AND instr(lower(m.title), ?) > 0
                LIMIT 30
                ",
                where_sql
            );
            let mut params = Vec::with_capacity(base_params.len() + 1);
            params.extend(base_params.iter().cloned());
            params.push(Value::Text(raw_l));
            if let Ok(mut stmt) = self.conn.prepare_cached(&sql) {
                if let Ok(rows) = stmt.query_map(params_from_iter(params.iter()), |r| {
                    r.get::<_, String>(0)
                }) {
                    for r in rows.flatten() {
                        *scores.entry(r).or_insert(0.0) += 3.0;
                    }
                }
            }
        }

        let mut ranked: Vec<(String, f64)> = scores.into_iter().collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        Ok(ranked)
    }

    fn run_semantic_search_with_vec(
        &self,
        q_vec: &[f32],
        model_id: &str,
        threshold: f64,
        search_filter: Option<&SearchQuery>,
        top_k: usize,
    ) -> Result<Vec<(String, f64)>> {
        if q_vec.is_empty() || top_k == 0 {
            return Ok(Vec::new());
        }
        self.ensure_vector_cache_loaded(model_id)?;

        let guard = self.vector_cache.read().unwrap_or_else(|e| e.into_inner());
        let dims = guard.dims;
        if dims == 0 || q_vec.len() != dims || guard.ids.is_empty() {
            return Ok(Vec::new());
        }

        let (q_i8, q_scale) = quantize_vector_i8(q_vec);
        // 零 SQL 过滤 + 零 HashSet 分配：直接用常驻缓存的位标志/主题/标签/时间戳内联过滤，仅对 Top-K 克隆 ID
        let mut scored: Vec<(usize, f64)> = Vec::new();
        for row in 0..guard.ids.len() {
            if let Some(q) = search_filter {
                if !guard.row_matches_search_filter(row, q) {
                    continue;
                }
            }
            let (row_q, row_scale) = guard.row_q_slice(row);
            let sim = dot_product_i8_scaled(&q_i8, q_scale, row_q, row_scale);
            if sim >= threshold {
                scored.push((row, sim));
            }
        }

        if scored.len() > top_k {
            scored.select_nth_unstable_by(top_k, |a, b| {
                b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
            });
            scored.truncate(top_k);
        }
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let ranked: Vec<(String, f64)> = scored
            .into_iter()
            .map(|(row, sim)| (guard.ids[row].clone(), sim))
            .collect();
        Ok(ranked)
    }

    fn run_semantic_search_stream_filtered(
        &self,
        raw_query: &str,
        stream_filter: Option<&StreamQuery>,
        embedder: &dyn Embedder,
    ) -> Result<Vec<(String, f64)>> {
        let Some(q_vec) = embedder.try_embed_query(raw_query) else {
            return Ok(Vec::new());
        };
        self.ensure_vector_cache_loaded(embedder.model_id())?;
        let threshold = embedder.semantic_search_threshold();

        let guard = self.vector_cache.read().unwrap_or_else(|e| e.into_inner());
        let dims = guard.dims;
        if dims == 0 || q_vec.len() != dims || guard.ids.is_empty() {
            return Ok(Vec::new());
        }

        let (q_i8, q_scale) = quantize_vector_i8(&q_vec);
        let mut scored: Vec<(usize, f64)> = Vec::new();
        for row in 0..guard.ids.len() {
            if let Some(q) = stream_filter {
                if !guard.row_matches_stream_filter(row, q) {
                    continue;
                }
            }
            let (row_q, row_scale) = guard.row_q_slice(row);
            let sim = dot_product_i8_scaled(&q_i8, q_scale, row_q, row_scale);
            if sim >= threshold {
                scored.push((row, sim));
            }
        }

        const TOP_K: usize = 50;
        if scored.len() > TOP_K {
            scored.select_nth_unstable_by(TOP_K, |a, b| {
                b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
            });
            scored.truncate(TOP_K);
        }
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let ranked: Vec<(String, f64)> = scored
            .into_iter()
            .map(|(row, sim)| (guard.ids[row].clone(), sim))
            .collect();
        Ok(ranked)
    }

    /// 语义相关笔记推荐（直接基于常驻连续向量矩阵高速点积 + 仅按 Top-K IDs 回表查摘要）
    pub fn related_notes(
        &self,
        note_id: &str,
        limit: usize,
        embedder: &dyn Embedder,
    ) -> Result<Vec<RelatedNote>> {
        Ok(self
            .related_notes_with_total(note_id, limit, embedder)?
            .items)
    }

    /// 语义相关笔记推荐（带真实命中总数与是否有更多标记）：
    /// 融合语义向量相似度与时间相邻轻量加权（低于相似度阈值的噪声严格过滤）
    pub fn related_notes_with_total(
        &self,
        note_id: &str,
        limit: usize,
        embedder: &dyn Embedder,
    ) -> Result<RelatedNotesResult> {
        if limit == 0 {
            return Ok(RelatedNotesResult {
                items: Vec::new(),
                total: 0,
                has_more: false,
            });
        }
        self.ensure_vector_cache_loaded(embedder.model_id())?;
        let threshold = embedder.related_threshold();

        const DAY_MS: i64 = 24 * 60 * 60 * 1000;
        const WEEK_MS: i64 = 7 * DAY_MS;

        let (top_entries, total_matched): (Vec<(String, f64)>, usize) = {
            let guard = self.vector_cache.read().unwrap_or_else(|e| e.into_inner());
            let dims = guard.dims;
            if dims == 0 {
                return Ok(RelatedNotesResult {
                    items: Vec::new(),
                    total: 0,
                    has_more: false,
                });
            }
            let Some(&target_row) = guard.id_to_row.get(note_id) else {
                return Ok(RelatedNotesResult {
                    items: Vec::new(),
                    total: 0,
                    has_more: false,
                });
            };
            let (target_q, target_scale) = guard.row_q_slice(target_row);
            let target_created_ms = guard
                .created_at_ms_by_row
                .get(target_row)
                .copied()
                .unwrap_or(0);

            // (row, rank_score, raw_sim)
            let mut scored: Vec<(usize, f64, f64)> = Vec::new();
            for row in 0..guard.ids.len() {
                if row == target_row {
                    continue;
                }
                let (row_q, row_scale) = guard.row_q_slice(row);
                let sim = dot_product_i8_scaled(target_q, target_scale, row_q, row_scale);
                if sim < threshold {
                    continue;
                }

                let row_created_ms = guard.created_at_ms_by_row.get(row).copied().unwrap_or(0);
                let dt_ms = if target_created_ms > 0 && row_created_ms > 0 {
                    (target_created_ms - row_created_ms).abs()
                } else {
                    i64::MAX
                };
                let temporal_boost = if dt_ms <= DAY_MS {
                    0.04
                } else if dt_ms <= WEEK_MS {
                    0.02
                } else {
                    0.0
                };

                let rank_score = sim + temporal_boost;
                scored.push((row, rank_score, sim));
            }
            let total_matched = scored.len();
            if scored.len() > limit {
                scored.select_nth_unstable_by(limit, |a, b| {
                    b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
                });
                scored.truncate(limit);
            }
            scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let top_entries: Vec<(String, f64)> = scored
                .into_iter()
                .map(|(row, _rank, sim)| (guard.ids[row].clone(), sim))
                .collect();
            (top_entries, total_matched)
        };

        if top_entries.is_empty() {
            return Ok(RelatedNotesResult {
                items: Vec::new(),
                total: 0,
                has_more: false,
            });
        }

        let placeholders = vec!["?"; top_entries.len()].join(", ");
        let sql = format!(
            "
            SELECT id, title, title_source, summary, created_at, updated_at, deleted_at,
                   version, topics_json, topics_locked, tags_json,
                   has_image, has_code, has_todo, has_link, has_audio, recording_count,
                   note_kind
            FROM notes_meta
            WHERE in_trash = 0 AND id IN ({})
            ",
            placeholders
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let params: Vec<Value> = top_entries
            .iter()
            .map(|(id, _)| Value::Text(id.clone()))
            .collect();
        let rows = stmt.query_map(params_from_iter(params.iter()), row_to_summary)?;

        let mut summary_map: HashMap<String, NoteSummary> = HashMap::with_capacity(top_entries.len());
        for r in rows {
            let s = r?;
            summary_map.insert(s.id.clone(), s);
        }

        let requested_count = top_entries.len();
        let mut out = Vec::with_capacity(requested_count);
        for (id, sim) in top_entries {
            if let Some(note) = summary_map.remove(&id) {
                let reason = format!("语义相似度 {:.0}%", sim * 100.0);
                out.push(RelatedNote {
                    note,
                    similarity: sim,
                    reason,
                });
            }
        }
        let missing = requested_count.saturating_sub(out.len());
        let total = total_matched.saturating_sub(missing).max(out.len());
        let has_more = total > out.len();
        Ok(RelatedNotesResult {
            items: out,
            total,
            has_more,
        })
    }

    /// 返回每个已有主题的 L2 归一化质心向量（零拷贝共享 Arc，配合增量质心实现 O(1) 热点读取）
    pub fn load_topic_centroids_arc(
        &self,
        embedder: &dyn Embedder,
    ) -> Result<Arc<HashMap<String, Vec<f32>>>> {
        self.ensure_vector_cache_loaded(embedder.model_id())?;
        {
            let guard = self.vector_cache.read().unwrap_or_else(|e| e.into_inner());
            if !guard.centroids_dirty {
                return Ok(Arc::clone(&guard.centroids_arc));
            }
        }
        let mut guard = self.vector_cache.write().unwrap_or_else(|e| e.into_inner());
        guard.rebuild_centroids_if_dirty();
        Ok(Arc::clone(&guard.centroids_arc))
    }

    /// 返回每个已有主题的 L2 归一化质心向量（优先复用常驻 `VectorMatrixCache` 质心缓存，零 SQL 全表扫描）
    pub fn load_topic_centroids(&self, embedder: &dyn Embedder) -> Result<HashMap<String, Vec<f32>>> {
        let arc = self.load_topic_centroids_arc(embedder)?;
        Ok((*arc).clone())
    }

    /// 分类与标签总览：全量走 `note_topics` / `note_tags` SQL 聚合，零全表 JSON 反序列化
    pub fn taxonomy_overview(
        &self,
        active_days: u32,
        correction_count: usize,
    ) -> Result<TaxonomyOverview> {
        let total_notes: i64 = self
            .conn
            .prepare_cached("SELECT COUNT(*) FROM notes_meta WHERE in_trash = 0")?
            .query_row([], |r| r.get(0))?;
        let uncategorized_count: i64 = self
            .conn
            .prepare_cached(
                "SELECT COUNT(*) FROM notes_meta m
                 WHERE m.in_trash = 0
                   AND NOT EXISTS (SELECT 1 FROM note_topics nt WHERE nt.note_id = m.id)",
            )?
            .query_row([], |r| r.get(0))?;

        let cutoff_ms = (Local::now() - Duration::days(active_days as i64)).timestamp_millis();

        let mut stmt_topics = self.conn.prepare_cached(
            "
            SELECT
                nt.topic,
                COUNT(*) AS cnt,
                MAX(m.updated_at_ms) AS max_u_ms,
                MAX(CASE WHEN m.topics_locked = 1 OR nt.is_user_src != 0 THEN 1 ELSE 0 END) AS has_user_src
            FROM note_topics nt
            JOIN notes_meta m ON m.id = nt.note_id
            WHERE m.in_trash = 0
            GROUP BY nt.topic
            ORDER BY cnt DESC, nt.topic ASC
            ",
        )?;
        let topic_rows = stmt_topics.query_map([], |row| {
            let name: String = row.get(0)?;
            let count: i64 = row.get(1)?;
            let max_u_ms: Option<i64> = row.get(2)?;
            let has_user_src: i64 = row.get(3)?;
            Ok((name, count.max(0) as usize, max_u_ms, has_user_src != 0))
        })?;

        let mut active_topics = Vec::new();
        let mut archived_topics = Vec::new();
        for r in topic_rows {
            let (name, note_count, max_u_ms, has_manual_or_imported) = r?;
            let last_updated = max_u_ms.and_then(|ms| {
                DateTime::from_timestamp_millis(ms).map(|dt| dt.with_timezone(&Local))
            });
            let active = max_u_ms.map(|ms| ms >= cutoff_ms).unwrap_or(false);
            let info = TopicInfo {
                name,
                note_count,
                last_updated,
                active,
                has_manual_or_imported,
            };
            if active {
                active_topics.push(info);
            } else {
                archived_topics.push(info);
            }
        }

        let mut stmt_tags = self.conn.prepare_cached(
            "
            SELECT tg.tag_raw, COUNT(*) AS cnt
            FROM note_tags tg
            JOIN notes_meta m ON m.id = tg.note_id
            WHERE m.in_trash = 0
            GROUP BY tg.tag_raw
            ORDER BY cnt DESC, tg.tag_raw ASC
            LIMIT 30
            ",
        )?;
        let tag_rows = stmt_tags.query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?.max(0) as usize))
        })?;
        let mut top_tags = Vec::new();
        for r in tag_rows {
            top_tags.push(r?);
        }

        Ok(TaxonomyOverview {
            active_topics,
            archived_topics,
            top_tags,
            total_notes: total_notes.max(0) as usize,
            uncategorized_count: uncategorized_count.max(0) as usize,
            correction_count,
        })
    }

    /// 仅返回被用户显式锁定（`topics_locked != 0`）且未进回收站的高频主题名，
    /// 供一键重洗作为锚定主题参考，避免上一轮 AI 自动生成的冗余旧主题自我延续。
    pub fn list_locked_topics(&self) -> Result<Vec<String>> {
        let mut stmt = self.conn.prepare_cached(
            "
            SELECT nt.topic, COUNT(*) AS cnt
            FROM note_topics nt
            JOIN notes_meta m ON m.id = nt.note_id
            WHERE m.in_trash = 0 AND m.topics_locked != 0
            GROUP BY nt.topic
            ORDER BY cnt DESC, nt.topic ASC
            ",
        )?;
        let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
        let mut topics = Vec::new();
        for r in rows {
            topics.push(r?);
        }
        Ok(topics)
    }

    /// 瀑布流全景台聚合引擎（方案 B：星海总览 / 单星预览 / 时光回放；纯 SQLite 高效聚合，零磁盘 `.md` 读取）
    #[allow(clippy::too_many_arguments)]
    pub fn get_stream_explorer(
        &self,
        query: Option<&str>,
        selected_topics: &[String],
        include_archived: bool,
        active_topic_days: u32,
        pinned_streams: &[String],
        embedder: &dyn Embedder,
        since: Option<&str>,
        until: Option<&str>,
    ) -> Result<StreamExplorerData> {
        let query_clean = query.unwrap_or("").trim().to_string();
        // 方案 B 单星预览：最多只选 1 个瀑布流
        let mut selected_clean = crate::model::collect_required_topics(&None, selected_topics);
        selected_clean.truncate(1);
        let selected_set: HashSet<String> = selected_clean.iter().cloned().collect();
        let pinned_set: HashSet<String> = pinned_streams
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .collect();

        let since_ms = parse_explorer_time_bound(since, false)?;
        let until_ms = parse_explorer_time_bound(until, true)?;
        let has_time_filter = since_ms.is_some() || until_ms.is_some();

        let now = Local::now();
        let now_ms = now.timestamp_millis();
        const DAY_MS: i64 = 24 * 60 * 60 * 1000;
        let archive_cutoff_ms = (now - Duration::days(active_topic_days as i64)).timestamp_millis();
        let spark_window_start_ms = now_ms - 30 * DAY_MS;

        // 1. 全库活跃笔记总数
        let total_notes: usize = self
            .conn
            .prepare_cached("SELECT COUNT(*) FROM notes_meta WHERE in_trash = 0")?
            .query_row([], |r| r.get::<_, i64>(0))?
            .max(0) as usize;

        // 2. 全库各瀑布流基础指标聚合（单次 SQL，含最早笔记创建时间 first_seen_at）
        struct RawStreamStat {
            note_count: usize,
            todo_count: usize,
            meeting_count: usize,
            max_updated_ms: Option<i64>,
            min_created_ms: Option<i64>,
        }
        let mut stats_map: HashMap<String, RawStreamStat> = HashMap::new();
        {
            let mut stmt = self.conn.prepare_cached(
                "
                SELECT nt.topic,
                       COUNT(*) AS cnt,
                       COALESCE(SUM(CASE WHEN m.has_todo != 0 THEN 1 ELSE 0 END), 0) AS todo_cnt,
                       COALESCE(SUM(CASE WHEN m.note_kind = 'meeting' THEN 1 ELSE 0 END), 0) AS meeting_cnt,
                       MAX(m.updated_at_ms) AS max_u_ms,
                       MIN(m.created_at_ms) AS min_c_ms
                FROM note_topics nt
                JOIN notes_meta m ON m.id = nt.note_id
                WHERE m.in_trash = 0
                GROUP BY nt.topic
                ",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, i64>(1)?.max(0) as usize,
                    r.get::<_, i64>(2)?.max(0) as usize,
                    r.get::<_, i64>(3)?.max(0) as usize,
                    r.get::<_, Option<i64>>(4)?,
                    r.get::<_, Option<i64>>(5)?,
                ))
            })?;
            for r in rows {
                let (name, note_count, todo_count, meeting_count, max_updated_ms, min_created_ms) =
                    r?;
                stats_map.insert(
                    name,
                    RawStreamStat {
                        note_count,
                        todo_count,
                        meeting_count,
                        max_updated_ms,
                        min_created_ms,
                    },
                );
            }
        }
        // 确保用户置顶空流与当前选中的流均出现在节点表中
        for name in pinned_set.iter().chain(selected_clean.iter()) {
            stats_map.entry(name.clone()).or_insert(RawStreamStat {
                note_count: 0,
                todo_count: 0,
                meeting_count: 0,
                max_updated_ms: None,
                min_created_ms: None,
            });
        }

        // 3. 近 30 天 6 桶（每 5 天一桶，旧→新）sparkline（仅扫近 30 天活跃记录）
        let mut sparklines: HashMap<String, [u32; 6]> = HashMap::new();
        {
            let mut stmt = self.conn.prepare_cached(
                "
                SELECT nt.topic, m.created_at_ms
                FROM note_topics nt
                JOIN notes_meta m ON m.id = nt.note_id
                WHERE m.in_trash = 0 AND m.created_at_ms >= ?1
                ",
            )?;
            let rows = stmt.query_map(params![spark_window_start_ms], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?))
            })?;
            let bucket_span_ms = 5 * DAY_MS;
            for r in rows {
                let (topic, ts_ms) = r?;
                let bucket = ((ts_ms - spark_window_start_ms) / bucket_span_ms).clamp(0, 5) as usize;
                let arr = sparklines.entry(topic).or_insert([0u32; 6]);
                arr[bucket] = arr[bucket].saturating_add(1);
            }
        }

        // 确定每个流的 archived 状态与可见集合
        let mut visible_stream_set: HashSet<String> = HashSet::with_capacity(stats_map.len());
        for (name, st) in &stats_map {
            let pinned = pinned_set.contains(name);
            let archived = !pinned
                && st
                    .max_updated_ms
                    .map(|ms| ms < archive_cutoff_ms)
                    .unwrap_or(false);
            if include_archived || !archived || selected_set.contains(name) {
                visible_stream_set.insert(name.clone());
            }
        }

        // 4. 计算当前筛选集合的 matched_notes / matched_count / preview_notes（方案 B 不再计算双流共现）
        const PREVIEW_LIMIT: usize = 24;
        let has_filter = !selected_clean.is_empty() || !query_clean.is_empty() || has_time_filter;
        let (matched_notes, matched_count_map, preview_notes, exact_ids_opt) = if !has_filter {
            (total_notes, HashMap::new(), Vec::new(), None)
        } else if query_clean.is_empty() {
            // 纯单流 / 时间区间筛选（全走 SQL CTE）
            let mut cte_params: Vec<Value> = Vec::new();
            let cte = if let Some(topic) = selected_clean.first() {
                let mut cte_conds = vec![
                    "m.in_trash = 0".to_string(),
                    "nt0.in_trash = 0".to_string(),
                    "nt0.topic = ?".to_string(),
                ];
                cte_params.push(Value::Text(topic.clone()));
                append_created_time_conds(
                    &mut cte_conds,
                    &mut cte_params,
                    "m.created_at_ms",
                    since_ms,
                    until_ms,
                );
                format!(
                    "WITH matched AS (SELECT m.id AS note_id FROM notes_meta m JOIN note_topics nt0 ON nt0.note_id = m.id WHERE {})",
                    cte_conds.join(" AND ")
                )
            } else {
                let mut cte_conds = vec!["m.in_trash = 0".to_string()];
                append_created_time_conds(
                    &mut cte_conds,
                    &mut cte_params,
                    "m.created_at_ms",
                    since_ms,
                    until_ms,
                );
                format!(
                    "WITH matched AS (SELECT m.id AS note_id FROM notes_meta m WHERE {})",
                    cte_conds.join(" AND ")
                )
            };

            let matched_cnt: usize = {
                let sql = format!("{} SELECT COUNT(*) FROM matched", cte);
                self.conn
                    .prepare(&sql)?
                    .query_row(params_from_iter(cte_params.iter()), |r| r.get::<_, i64>(0))?
                    .max(0) as usize
            };

            let mut m_counts: HashMap<String, usize> = HashMap::new();
            if matched_cnt > 0 {
                let sql = format!(
                    "{} SELECT nt.topic, COUNT(*) FROM note_topics nt JOIN matched mt ON mt.note_id = nt.note_id WHERE nt.in_trash = 0 GROUP BY nt.topic",
                    cte
                );
                let mut stmt = self.conn.prepare(&sql)?;
                let rows = stmt.query_map(params_from_iter(cte_params.iter()), |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?.max(0) as usize))
                })?;
                for r in rows {
                    let (t, c) = r?;
                    m_counts.insert(t, c);
                }
            }

            let mut previews: Vec<NoteSummary> = Vec::new();
            if matched_cnt > 0 {
                let sql = format!(
                    "{} SELECT m.id, m.title, m.title_source, m.summary, m.created_at, m.updated_at, m.deleted_at,
                               m.version, m.topics_json, m.topics_locked, m.tags_json,
                               m.has_image, m.has_code, m.has_todo, m.has_link, m.has_audio, m.recording_count,
                               m.note_kind
                        FROM notes_meta m
                        JOIN matched mt ON mt.note_id = m.id
                        ORDER BY m.created_at_ms DESC, m.id DESC
                        LIMIT {}",
                    cte, PREVIEW_LIMIT
                );
                let mut stmt = self.conn.prepare(&sql)?;
                let rows = stmt.query_map(params_from_iter(cte_params.iter()), row_to_summary)?;
                for r in rows {
                    previews.push(r?);
                }
            }

            (matched_cnt, m_counts, previews, None)
        } else {
            // 带搜索词（可叠加单流与时间区间）：结合 FTS5 + 语义检索 + 流名子串匹配
            let mut base_conds = vec!["m.in_trash = 0".to_string()];
            let mut base_params: Vec<Value> = Vec::new();
            for topic in &selected_clean {
                base_conds.push(
                    "EXISTS (SELECT 1 FROM note_topics nt WHERE nt.note_id = m.id AND nt.topic = ?)"
                        .to_string(),
                );
                base_params.push(Value::Text(topic.clone()));
            }
            append_created_time_conds(
                &mut base_conds,
                &mut base_params,
                "m.created_at_ms",
                since_ms,
                until_ms,
            );
            let base_where = base_conds.join(" AND ");
            let tokens = tokenize_for_query(&query_clean);
            let kw = self.run_fts_search_sql(&tokens, &query_clean, &base_where, &base_params)?;

            let stream_filter = StreamQuery {
                topics: selected_clean.clone(),
                ..Default::default()
            };
            let mut sem = self.run_semantic_search_stream_filtered(
                &query_clean,
                (!selected_clean.is_empty()).then_some(&stream_filter),
                embedder,
            )?;
            if has_time_filter && !sem.is_empty() {
                let sem_ids: Vec<String> = sem.iter().map(|(id, _)| id.clone()).collect();
                let allowed = self.filter_ids_by_created_range(&sem_ids, since_ms, until_ms)?;
                sem.retain(|(id, _)| allowed.contains(id));
            }

            // 补充直接命中流名子串的笔记（如输入「销售」命中「销售流程需求」）
            let mut matched_ids: Vec<String> = Vec::new();
            let mut seen_ids: HashSet<String> = HashSet::new();
            for (id, _) in kw.into_iter().chain(sem) {
                if seen_ids.insert(id.clone()) {
                    matched_ids.push(id);
                }
            }
            {
                let ql = query_clean.to_lowercase();
                let mut topic_conds = vec![
                    "m.in_trash = 0".to_string(),
                    "nt.in_trash = 0".to_string(),
                    "instr(lower(nt.topic), ?) > 0".to_string(),
                ];
                let mut topic_params: Vec<Value> = vec![Value::Text(ql)];
                for req in &selected_clean {
                    topic_conds.push(
                        "EXISTS (SELECT 1 FROM note_topics ntx WHERE ntx.note_id = nt.note_id AND ntx.topic = ?)"
                            .to_string(),
                    );
                    topic_params.push(Value::Text(req.clone()));
                }
                append_created_time_conds(
                    &mut topic_conds,
                    &mut topic_params,
                    "m.created_at_ms",
                    since_ms,
                    until_ms,
                );
                let sql = format!(
                    "SELECT DISTINCT nt.note_id FROM note_topics nt JOIN notes_meta m ON m.id = nt.note_id WHERE {}",
                    topic_conds.join(" AND ")
                );
                let mut stmt = self.conn.prepare(&sql)?;
                let rows = stmt
                    .query_map(params_from_iter(topic_params.iter()), |r| r.get::<_, String>(0))?;
                for r in rows {
                    let id = r?;
                    if seen_ids.insert(id.clone()) {
                        matched_ids.push(id);
                    }
                }
            }

            let matched_cnt = matched_ids.len();
            let mut m_counts: HashMap<String, usize> = HashMap::new();
            let mut preview_candidates: Vec<(i64, String)> = Vec::new();

            if !matched_ids.is_empty() {
                for chunk in matched_ids.chunks(400) {
                    let placeholders = vec!["?"; chunk.len()].join(", ");
                    let params_chunk: Vec<Value> =
                        chunk.iter().cloned().map(Value::Text).collect();

                    let sql_topics = format!(
                        "SELECT topic FROM note_topics WHERE in_trash = 0 AND note_id IN ({})",
                        placeholders
                    );
                    let mut stmt_t = self.conn.prepare(&sql_topics)?;
                    let rows_t =
                        stmt_t.query_map(params_from_iter(params_chunk.iter()), |r| {
                            r.get::<_, String>(0)
                        })?;
                    for r in rows_t {
                        let topic = r?;
                        *m_counts.entry(topic).or_insert(0) += 1;
                    }

                    // 收集 (created_at_ms, id) 用于选出最新前 24 条预览
                    let sql_ts = format!(
                        "SELECT id, created_at_ms FROM notes_meta WHERE in_trash = 0 AND id IN ({})",
                        placeholders
                    );
                    let mut stmt_ts = self.conn.prepare(&sql_ts)?;
                    let rows_ts =
                        stmt_ts.query_map(params_from_iter(params_chunk.iter()), |r| {
                            Ok((r.get::<_, i64>(1)?, r.get::<_, String>(0)?))
                        })?;
                    for r in rows_ts {
                        preview_candidates.push(r?);
                    }
                }
            }

            preview_candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
            preview_candidates.truncate(PREVIEW_LIMIT);

            let mut previews: Vec<NoteSummary> = Vec::new();
            if !preview_candidates.is_empty() {
                let top_ids: Vec<String> =
                    preview_candidates.into_iter().map(|(_, id)| id).collect();
                let placeholders = vec!["?"; top_ids.len()].join(", ");
                let sql_prev = format!(
                    "SELECT id, title, title_source, summary, created_at, updated_at, deleted_at,
                            version, topics_json, topics_locked, tags_json,
                            has_image, has_code, has_todo, has_link, has_audio, recording_count,
                            note_kind
                     FROM notes_meta
                     WHERE in_trash = 0 AND id IN ({})",
                    placeholders
                );
                let mut stmt_p = self.conn.prepare(&sql_prev)?;
                let p_vals: Vec<Value> = top_ids.iter().cloned().map(Value::Text).collect();
                let rows_p = stmt_p.query_map(params_from_iter(p_vals.iter()), row_to_summary)?;
                let mut by_id: HashMap<String, NoteSummary> =
                    HashMap::with_capacity(top_ids.len());
                for r in rows_p {
                    let s = r?;
                    by_id.insert(s.id.clone(), s);
                }
                for id in top_ids {
                    if let Some(s) = by_id.remove(&id) {
                        previews.push(s);
                    }
                }
            }

            (matched_cnt, m_counts, previews, Some(seen_ids))
        };

        // 5. 按月聚合全库真实登山海拔走势（升序，最多保留最近 36 个月）
        let timeline_elevation = self.build_timeline_elevation()?;

        // 6. 当选中了目标流时，计算语义/全文兜底相关笔记（最多 8 篇，排除精确命中，严格尊重时间区间与非回收站）
        let related_notes = if !selected_clean.is_empty() {
            self.compute_explorer_related_notes(
                &selected_clean,
                &query_clean,
                since_ms,
                until_ms,
                &preview_notes,
                exact_ids_opt.as_ref(),
                embedder,
            )?
        } else {
            Vec::new()
        };

        // 7. 组装 StreamExplorerNode 列表
        let mut streams: Vec<StreamExplorerNode> = Vec::with_capacity(visible_stream_set.len());
        for (name, st) in stats_map {
            if !visible_stream_set.contains(&name) {
                continue;
            }
            let pinned = pinned_set.contains(&name);
            let archived = !pinned
                && st
                    .max_updated_ms
                    .map(|ms| ms < archive_cutoff_ms)
                    .unwrap_or(false);
            let last_updated_at = st
                .max_updated_ms
                .and_then(|ms| {
                    DateTime::from_timestamp_millis(ms)
                        .map(|dt| dt.with_timezone(&Local).to_rfc3339())
                })
                .unwrap_or_default();
            let first_seen_at = st.min_created_ms.and_then(|ms| {
                DateTime::from_timestamp_millis(ms)
                    .map(|dt| dt.with_timezone(&Local).to_rfc3339())
            });
            let sparkline = sparklines
                .remove(&name)
                .map(|a| a.to_vec())
                .unwrap_or_else(|| vec![0u32; 6]);
            let matched_count = if !has_filter {
                st.note_count
            } else {
                matched_count_map.get(&name).copied().unwrap_or(0)
            };
            streams.push(StreamExplorerNode {
                name,
                note_count: st.note_count,
                matched_count,
                todo_count: st.todo_count,
                meeting_count: st.meeting_count,
                last_updated_at,
                first_seen_at,
                sparkline,
                pinned,
                archived,
            });
        }
        streams.sort_by(|a, b| {
            b.pinned
                .cmp(&a.pinned)
                .then_with(|| b.matched_count.cmp(&a.matched_count))
                .then_with(|| b.note_count.cmp(&a.note_count))
                .then_with(|| b.last_updated_at.cmp(&a.last_updated_at))
                .then_with(|| a.name.cmp(&b.name))
        });

        Ok(StreamExplorerData {
            total_notes,
            matched_notes,
            selected_topics: selected_clean,
            query: query_clean,
            streams,
            preview_notes,
            related_notes,
            timeline_elevation,
        })
    }

    fn filter_ids_by_created_range(
        &self,
        ids: &[String],
        since_ms: Option<i64>,
        until_ms: Option<i64>,
    ) -> Result<HashSet<String>> {
        let mut allowed = HashSet::new();
        if ids.is_empty() {
            return Ok(allowed);
        }
        for chunk in ids.chunks(400) {
            let placeholders = vec!["?"; chunk.len()].join(", ");
            let mut conds = vec![
                "in_trash = 0".to_string(),
                format!("id IN ({})", placeholders),
            ];
            let mut params_v: Vec<Value> = chunk.iter().cloned().map(Value::Text).collect();
            append_created_time_conds(&mut conds, &mut params_v, "created_at_ms", since_ms, until_ms);
            let sql = format!("SELECT id FROM notes_meta WHERE {}", conds.join(" AND "));
            let mut stmt = self.conn.prepare(&sql)?;
            let rows = stmt.query_map(params_from_iter(params_v.iter()), |r| r.get::<_, String>(0))?;
            for r in rows {
                allowed.insert(r?);
            }
        }
        Ok(allowed)
    }

    /// 按月（`YYYY.MM`）聚合全库活跃笔记的新增与累计数量（走 `idx_notes_created_ym` 覆盖索引，升序，最多保留最近 36 个月）
    fn build_timeline_elevation(&self) -> Result<Vec<TimelineElevationPoint>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT created_ym, COUNT(*)
             FROM notes_meta
             WHERE in_trash = 0 AND created_ym != ''
             GROUP BY created_ym
             ORDER BY created_ym ASC",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?.max(0) as usize))
        })?;

        let mut cumulative = 0usize;
        let mut points = Vec::new();
        for r in rows {
            let (ym, new_count) = r?;
            let Some((y_str, m_str)) = ym.split_once('-') else {
                continue;
            };
            let (Ok(y), Ok(m)) = (y_str.parse::<i32>(), m_str.parse::<u32>()) else {
                continue;
            };
            if !(1..=12).contains(&m) {
                continue;
            }
            cumulative += new_count;
            let (next_y, next_m) = if m == 12 { (y + 1, 1) } else { (y, m + 1) };
            let last_day = NaiveDate::from_ymd_opt(next_y, next_m, 1)
                .and_then(|d| d.pred_opt())
                .map(|d| d.day())
                .unwrap_or(28);
            points.push(TimelineElevationPoint {
                label: format!("{:04}.{:02}", y, m),
                start_date: format!("{:04}-{:02}-01", y, m),
                end_date: format!("{:04}-{:02}-{:02}", y, m, last_day),
                new_count,
                cumulative_count: cumulative,
            });
        }

        const MAX_MONTHS: usize = 36;
        if points.len() > MAX_MONTHS {
            let drop_count = points.len() - MAX_MONTHS;
            points.drain(0..drop_count);
        }

        Ok(points)
    }

    /// 计算瀑布流全景台的语义/全文兜底相关笔记（最多 8 篇，排除精确命中，严格尊重时间区间与非回收站）
    #[allow(clippy::too_many_arguments)]
    fn compute_explorer_related_notes(
        &self,
        selected_topics: &[String],
        query_clean: &str,
        since_ms: Option<i64>,
        until_ms: Option<i64>,
        preview_notes: &[NoteSummary],
        exact_ids_opt: Option<&HashSet<String>>,
        embedder: &dyn Embedder,
    ) -> Result<Vec<NoteSummary>> {
        if selected_topics.is_empty() {
            return Ok(Vec::new());
        }

        let fallback_query = if query_clean.is_empty() {
            selected_topics.join(" ")
        } else {
            format!("{} {}", selected_topics.join(" "), query_clean)
        };

        // 1. FTS5 + 子串检索（不限 topics，严格保留时间区间与非回收站）
        let mut time_conds = vec!["m.in_trash = 0".to_string()];
        let mut time_params: Vec<Value> = Vec::new();
        append_created_time_conds(
            &mut time_conds,
            &mut time_params,
            "m.created_at_ms",
            since_ms,
            until_ms,
        );
        let time_where = time_conds.join(" AND ");
        let fts_tokens = tokenize_for_query(&fallback_query);
        let fts_ranked =
            self.run_fts_search_sql(&fts_tokens, &fallback_query, &time_where, &time_params)?;

        // 2. 语义检索（查询文本向量 + 若有精确命中则结合精确命中笔记质心向量）
        let q_vec = embedder.try_embed_query(&fallback_query);
        let mut sem_q_ids: Vec<String> = Vec::new();
        let mut sem_c_ids: Vec<String> = Vec::new();

        if self.ensure_vector_cache_loaded(embedder.model_id()).is_ok() {
            let threshold = embedder.semantic_search_threshold();
            let guard = self.vector_cache.read().unwrap_or_else(|e| e.into_inner());
            let dims = guard.dims;
            if dims > 0 && !guard.ids.is_empty() {
                // 从已精确命中的预览笔记构造语义质心向量
                let centroid_vec: Option<Vec<f32>> = if !preview_notes.is_empty() {
                    let mut sum = vec![0.0f32; dims];
                    let mut cnt = 0usize;
                    for p in preview_notes.iter().take(12) {
                        if let Some(&row) = guard.id_to_row.get(&p.id) {
                            let (row_q, row_scale) = guard.row_q_slice(row);
                            for (acc, &qv) in sum.iter_mut().zip(row_q.iter()) {
                                *acc += (qv as f32) * row_scale;
                            }
                            cnt += 1;
                        }
                    }
                    if cnt > 0 {
                        l2_normalize(&mut sum);
                        Some(sum)
                    } else {
                        None
                    }
                } else {
                    None
                };

                let q_quant = q_vec
                    .as_deref()
                    .filter(|v| v.len() == dims)
                    .map(quantize_vector_i8);
                let c_quant = centroid_vec
                    .as_deref()
                    .filter(|v| v.len() == dims)
                    .map(quantize_vector_i8);

                if q_quant.is_some() || c_quant.is_some() {
                    let mut q_scored: Vec<(usize, f64)> = Vec::new();
                    let mut c_scored: Vec<(usize, f64)> = Vec::new();

                    for row in 0..guard.ids.len() {
                        if let Some(s_ms) = since_ms {
                            let c_ms = guard.created_at_ms_by_row.get(row).copied().unwrap_or(0);
                            if c_ms < s_ms {
                                continue;
                            }
                        }
                        if let Some(u_ms) = until_ms {
                            let c_ms = guard.created_at_ms_by_row.get(row).copied().unwrap_or(0);
                            if c_ms > u_ms {
                                continue;
                            }
                        }
                        let id = &guard.ids[row];
                        if let Some(exact_set) = exact_ids_opt {
                            if exact_set.contains(id) {
                                continue;
                            }
                        }
                        // 排除已打满全部目标流的精确命中笔记
                        let row_topics = &guard.topics_by_row[row];
                        if selected_topics
                            .iter()
                            .all(|req| row_topics.iter().any(|t| t == req))
                        {
                            continue;
                        }

                        let (row_q, row_scale) = guard.row_q_slice(row);
                        if let Some((ref qi, qs)) = q_quant {
                            let sim = dot_product_i8_scaled(qi, qs, row_q, row_scale);
                            if sim >= threshold {
                                q_scored.push((row, sim));
                            }
                        }
                        if let Some((ref ci, cs)) = c_quant {
                            let sim = dot_product_i8_scaled(ci, cs, row_q, row_scale);
                            if sim >= threshold {
                                c_scored.push((row, sim));
                            }
                        }
                    }

                    const SEM_TOP_K: usize = 30;
                    if q_scored.len() > SEM_TOP_K {
                        q_scored.select_nth_unstable_by(SEM_TOP_K, |a, b| {
                            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
                        });
                        q_scored.truncate(SEM_TOP_K);
                    }
                    q_scored
                        .sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                    sem_q_ids = q_scored
                        .into_iter()
                        .map(|(row, _)| guard.ids[row].clone())
                        .collect();

                    if c_scored.len() > SEM_TOP_K {
                        c_scored.select_nth_unstable_by(SEM_TOP_K, |a, b| {
                            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
                        });
                        c_scored.truncate(SEM_TOP_K);
                    }
                    c_scored
                        .sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                    sem_c_ids = c_scored
                        .into_iter()
                        .map(|(row, _)| guard.ids[row].clone())
                        .collect();
                }
            }
        }

        // 3. 三路 RRF 融合排序
        let mut rrf_scores: HashMap<String, f64> = HashMap::new();
        let k = 60.0f64;
        let mut fts_rank = 0usize;
        for (id, _) in fts_ranked {
            if let Some(exact_set) = exact_ids_opt {
                if exact_set.contains(&id) {
                    continue;
                }
            }
            fts_rank += 1;
            *rrf_scores.entry(id).or_insert(0.0) += 1.0 / (k + fts_rank as f64);
            if fts_rank >= 40 {
                break;
            }
        }
        for (idx, id) in sem_q_ids.into_iter().enumerate() {
            *rrf_scores.entry(id).or_insert(0.0) += 1.0 / (k + (idx + 1) as f64);
        }
        for (idx, id) in sem_c_ids.into_iter().enumerate() {
            *rrf_scores.entry(id).or_insert(0.0) += 1.0 / (k + (idx + 1) as f64);
        }

        if rrf_scores.is_empty() {
            return Ok(Vec::new());
        }

        let mut ranked_candidates: Vec<(String, f64)> = rrf_scores.into_iter().collect();
        ranked_candidates.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        ranked_candidates.truncate(32);

        // 4. 回表验证非回收站、时间区间，并剔除已打满全部目标流的笔记，保留前 8 篇
        let cand_ids: Vec<String> = ranked_candidates.into_iter().map(|(id, _)| id).collect();
        let placeholders = vec!["?"; cand_ids.len()].join(", ");
        let mut sql_conds = vec![
            "m.in_trash = 0".to_string(),
            format!("m.id IN ({})", placeholders),
        ];
        let mut sql_params: Vec<Value> = cand_ids.iter().cloned().map(Value::Text).collect();
        if let Some(s_ms) = since_ms {
            sql_conds.push("m.created_at_ms >= ?".to_string());
            sql_params.push(Value::Integer(s_ms));
        }
        if let Some(u_ms) = until_ms {
            sql_conds.push("m.created_at_ms <= ?".to_string());
            sql_params.push(Value::Integer(u_ms));
        }

        // 排除已经同时拥有全部 selected_topics 的精确命中笔记
        let all_selected_exists: Vec<String> = selected_topics
            .iter()
            .map(|_| {
                "EXISTS (SELECT 1 FROM note_topics nt WHERE nt.note_id = m.id AND nt.in_trash = 0 AND nt.topic = ?)"
                    .to_string()
            })
            .collect();
        sql_conds.push(format!("NOT ({})", all_selected_exists.join(" AND ")));
        for t in selected_topics {
            sql_params.push(Value::Text(t.clone()));
        }

        let sql = format!(
            "SELECT m.id, m.title, m.title_source, m.summary, m.created_at, m.updated_at, m.deleted_at,
                    m.version, m.topics_json, m.topics_locked, m.tags_json,
                    m.has_image, m.has_code, m.has_todo, m.has_link, m.has_audio, m.recording_count,
                    m.note_kind
             FROM notes_meta m
             WHERE {}",
            sql_conds.join(" AND ")
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map(params_from_iter(sql_params.iter()), row_to_summary)?;
        let mut by_id: HashMap<String, NoteSummary> = HashMap::with_capacity(cand_ids.len());
        for r in rows {
            let summary = r?;
            by_id.insert(summary.id.clone(), summary);
        }

        const MAX_RELATED: usize = 8;
        let mut out = Vec::with_capacity(MAX_RELATED);
        for id in cand_ids {
            if let Some(summary) = by_id.remove(&id) {
                out.push(summary);
                if out.len() >= MAX_RELATED {
                    break;
                }
            }
        }
        Ok(out)
    }

    /// 构造无限流 SQL 基础过滤条件（不含游标与锚点，支持多瀑布流 AND 交集与内嵌关键词收窄）
    /// 返回 `Ok(None)` 表示关键词命中集为空，调用方可直接短路返回空页。
    fn build_stream_base_where(
        &self,
        q: &StreamQuery,
        embedder: &dyn Embedder,
    ) -> Result<Option<(String, Vec<Value>)>> {
        let mut conditions = vec!["m.in_trash = ?".to_string()];
        let mut params: Vec<Value> = vec![Value::Integer(q.in_trash as i64)];
        let mut has_extra_filter = false;

        for topic in q.required_topics() {
            conditions.push(
                "EXISTS (SELECT 1 FROM note_topics nt WHERE nt.note_id = m.id AND nt.topic = ?)"
                    .to_string(),
            );
            params.push(Value::Text(topic));
            has_extra_filter = true;
        }
        if let Some(ref tag) = q.tag {
            conditions.push(
                "EXISTS (SELECT 1 FROM note_tags tg WHERE tg.note_id = m.id AND tg.tag_lc = ?)"
                    .to_string(),
            );
            params.push(Value::Text(tag.to_lowercase()));
            has_extra_filter = true;
        }
        if q.uncategorized_only {
            conditions
                .push("NOT EXISTS (SELECT 1 FROM note_topics nt WHERE nt.note_id = m.id)".to_string());
            has_extra_filter = true;
        }
        if let Some(v) = q.has_image {
            conditions.push("m.has_image = ?".to_string());
            params.push(Value::Integer(v as i64));
            has_extra_filter = true;
        }
        if let Some(v) = q.has_code {
            conditions.push("m.has_code = ?".to_string());
            params.push(Value::Integer(v as i64));
            has_extra_filter = true;
        }
        if let Some(v) = q.has_todo {
            conditions.push("m.has_todo = ?".to_string());
            params.push(Value::Integer(v as i64));
            has_extra_filter = true;
        }
        if let Some(v) = q.has_link {
            conditions.push("m.has_link = ?".to_string());
            params.push(Value::Integer(v as i64));
            has_extra_filter = true;
        }
        if let Some(kind) = q.note_kind {
            conditions.push("m.note_kind = ?".to_string());
            params.push(Value::Text(kind.as_str().to_string()));
            has_extra_filter = true;
        }

        let query_trimmed = q.query.as_deref().map(str::trim).unwrap_or("");
        if !query_trimmed.is_empty() {
            if q.in_trash {
                let ql = query_trimmed.to_lowercase();
                conditions.push(
                    "(instr(lower(m.title), ?) > 0 OR instr(lower(m.body_raw), ?) > 0 OR (m.transcript_text != '' AND instr(lower(m.transcript_text), ?) > 0) OR instr(lower(m.topics_json), ?) > 0 OR instr(lower(m.tags_json), ?) > 0)".to_string(),
                );
                for _ in 0..5 {
                    params.push(Value::Text(ql.clone()));
                }
            } else {
                let base_where = conditions.join(" AND ");
                let tokens = tokenize_for_query(query_trimmed);
                let kw = self.run_fts_search_sql(&tokens, query_trimmed, &base_where, &params)?;
                let sem = self.run_semantic_search_stream_filtered(
                    query_trimmed,
                    has_extra_filter.then_some(q),
                    embedder,
                )?;

                let mut matched_ids: Vec<String> = Vec::new();
                let mut seen = HashSet::new();
                for (id, _) in kw.into_iter().chain(sem.into_iter()) {
                    if seen.insert(id.clone()) {
                        matched_ids.push(id);
                    }
                }
                if matched_ids.is_empty() {
                    return Ok(None);
                }
                // 控制 IN 列表在 SQLite 变量上限内
                matched_ids.truncate(500);
                let placeholders = vec!["?"; matched_ids.len()].join(", ");
                conditions.push(format!("m.id IN ({})", placeholders));
                for id in matched_ids {
                    params.push(Value::Text(id));
                }
            }
        }

        Ok(Some((conditions.join(" AND "), params)))
    }

    fn count_stream_matches(&self, base_where: &str, base_params: &[Value]) -> Result<usize> {
        let sql = format!("SELECT COUNT(*) FROM notes_meta m WHERE {}", base_where);
        let cnt: i64 = self
            .conn
            .prepare_cached(&sql)?
            .query_row(params_from_iter(base_params.iter()), |r| r.get(0))?;
        Ok(cnt.max(0) as usize)
    }

    fn exists_newer_than(
        &self,
        base_where: &str,
        base_params: &[Value],
        ts_ms: i64,
        id: Option<&str>,
    ) -> Result<bool> {
        let mut params = base_params.to_vec();
        let extra = if let Some(cid) = id {
            params.push(Value::Integer(ts_ms));
            params.push(Value::Integer(ts_ms));
            params.push(Value::Text(cid.to_string()));
            "(m.created_at_ms > ? OR (m.created_at_ms = ? AND m.id > ?))"
        } else {
            params.push(Value::Integer(ts_ms));
            "m.created_at_ms >= ?"
        };
        let sql = format!(
            "SELECT 1 FROM notes_meta m WHERE {} AND {} LIMIT 1",
            base_where, extra
        );
        let exists = self
            .conn
            .prepare_cached(&sql)?
            .query_row(params_from_iter(params.iter()), |r| r.get::<_, i64>(0))
            .optional()?
            .is_some();
        Ok(exists)
    }

    fn exists_older_than(
        &self,
        base_where: &str,
        base_params: &[Value],
        ts_ms: i64,
        id: &str,
    ) -> Result<bool> {
        let mut params = base_params.to_vec();
        params.push(Value::Integer(ts_ms));
        params.push(Value::Integer(ts_ms));
        params.push(Value::Text(id.to_string()));
        let sql = format!(
            "SELECT 1 FROM notes_meta m
             WHERE {} AND (m.created_at_ms < ? OR (m.created_at_ms = ? AND m.id < ?))
             LIMIT 1",
            base_where
        );
        let exists = self
            .conn
            .prepare_cached(&sql)?
            .query_row(params_from_iter(params.iter()), |r| r.get::<_, i64>(0))
            .optional()?
            .is_some();
        Ok(exists)
    }

    /// 面向「单主题（可叠加 has_image/code/todo/link 位标志）无 query/tag」的高频瀑布流极速路径：
    /// 直接在 `idx_note_topics_stream(topic, in_trash, created_at_ms DESC, note_id DESC, flags)` 覆盖索引上完成
    /// 分页 ID 定位、`COUNT(*)` 与 `EXISTS`，完全免去对 `notes_meta` 大行的扫描与回表排序！
    fn list_stream_topic_fast(&self, q: &StreamQuery, topic: &str, limit: usize) -> Result<StreamPage> {
        let now = Local::now();
        let mut required_mask: i64 = 0;
        let mut required_val: i64 = 0;
        if let Some(v) = q.has_image {
            required_mask |= NOTE_FLAG_IMAGE as i64;
            if v {
                required_val |= NOTE_FLAG_IMAGE as i64;
            }
        }
        if let Some(v) = q.has_code {
            required_mask |= NOTE_FLAG_CODE as i64;
            if v {
                required_val |= NOTE_FLAG_CODE as i64;
            }
        }
        if let Some(v) = q.has_todo {
            required_mask |= NOTE_FLAG_TODO as i64;
            if v {
                required_val |= NOTE_FLAG_TODO as i64;
            }
        }
        if let Some(v) = q.has_link {
            required_mask |= NOTE_FLAG_LINK as i64;
            if v {
                required_val |= NOTE_FLAG_LINK as i64;
            }
        }

        let flag_clause = if required_mask != 0 {
            " AND (nt.flags & ?) = ?"
        } else {
            ""
        };

        let build_base_params = || -> Vec<Value> {
            let mut p = Vec::with_capacity(6);
            p.push(Value::Text(topic.to_string()));
            p.push(Value::Integer(q.in_trash as i64));
            if required_mask != 0 {
                p.push(Value::Integer(required_mask));
                p.push(Value::Integer(required_val));
            }
            p
        };

        let fetch_cards_ordered = |ids: &[String]| -> Result<Vec<StreamCard>> {
            if ids.is_empty() {
                return Ok(Vec::new());
            }
            let placeholders = vec!["?"; ids.len()].join(", ");
            let sql = format!(
                "
                SELECT id, title, title_source, summary, created_at, updated_at, deleted_at,
                       version, topics_json, topics_locked, tags_json,
                       has_image, has_code, has_todo, has_link, has_audio, recording_count,
                       note_kind,
                       body_raw, last_touched_at, touch_count
                FROM notes_meta
                WHERE id IN ({})
                ",
                placeholders
            );
            let mut stmt = self.conn.prepare_cached(&sql)?;
            let p: Vec<Value> = ids.iter().cloned().map(Value::Text).collect();
            let rows = stmt.query_map(params_from_iter(p.iter()), |row| {
                row_to_stream_card(row, now)
            })?;
            let mut map: HashMap<String, StreamCard> = HashMap::with_capacity(ids.len());
            for r in rows {
                let card = r?;
                map.insert(card.note.id.clone(), card);
            }
            let mut out = Vec::with_capacity(ids.len());
            for id in ids {
                if let Some(c) = map.remove(id) {
                    out.push(c);
                }
            }
            Ok(out)
        };

        let count_covering = || -> Result<usize> {
            let sql = format!(
                "SELECT COUNT(*) FROM note_topics nt WHERE nt.topic = ? AND nt.in_trash = ?{}",
                flag_clause
            );
            let p = build_base_params();
            let cnt: i64 = self
                .conn
                .prepare_cached(&sql)?
                .query_row(params_from_iter(p.iter()), |r| r.get(0))?;
            Ok(cnt.max(0) as usize)
        };

        let exists_newer_covering = |ts_ms: i64, id: Option<&str>| -> Result<bool> {
            let mut p = build_base_params();
            let extra = if let Some(cid) = id {
                p.push(Value::Integer(ts_ms));
                p.push(Value::Integer(ts_ms));
                p.push(Value::Text(cid.to_string()));
                " AND (nt.created_at_ms > ? OR (nt.created_at_ms = ? AND nt.note_id > ?))"
            } else {
                p.push(Value::Integer(ts_ms));
                " AND nt.created_at_ms >= ?"
            };
            let sql = format!(
                "SELECT 1 FROM note_topics nt WHERE nt.topic = ? AND nt.in_trash = ?{}{} LIMIT 1",
                flag_clause, extra
            );
            Ok(self
                .conn
                .prepare_cached(&sql)?
                .query_row(params_from_iter(p.iter()), |r| r.get::<_, i64>(0))
                .optional()?
                .is_some())
        };

        let exists_older_covering = |ts_ms: i64, id: &str| -> Result<bool> {
            let mut p = build_base_params();
            p.push(Value::Integer(ts_ms));
            p.push(Value::Integer(ts_ms));
            p.push(Value::Text(id.to_string()));
            let sql = format!(
                "SELECT 1 FROM note_topics nt
                 WHERE nt.topic = ? AND nt.in_trash = ?{}
                   AND (nt.created_at_ms < ? OR (nt.created_at_ms = ? AND nt.note_id < ?))
                 LIMIT 1",
                flag_clause
            );
            Ok(self
                .conn
                .prepare_cached(&sql)?
                .query_row(params_from_iter(p.iter()), |r| r.get::<_, i64>(0))
                .optional()?
                .is_some())
        };

        // 模式 1：anchor_month
        if let Some(ref anchor_month) = q.anchor_month {
            if let Some(next_month_start_ms) = parse_anchor_month_next_start_ms(anchor_month) {
                let mut p = build_base_params();
                p.push(Value::Integer(next_month_start_ms));
                p.push(Value::Integer((limit + 1) as i64));
                let sql = format!(
                    "SELECT nt.note_id FROM note_topics nt
                     WHERE nt.topic = ? AND nt.in_trash = ?{} AND nt.created_at_ms < ?
                     ORDER BY nt.created_at_ms DESC, nt.note_id DESC
                     LIMIT ?",
                    flag_clause
                );
                let mut stmt = self.conn.prepare_cached(&sql)?;
                let mut page_ids: Vec<String> = stmt
                    .query_map(params_from_iter(p.iter()), |r| r.get::<_, String>(0))?
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let has_more = page_ids.len() > limit;
                page_ids.truncate(limit);
                let items = fetch_cards_ordered(&page_ids)?;
                let (next_cursor_created_at, next_cursor_id) = if has_more {
                    items
                        .last()
                        .map(|last| (Some(last.note.created_at), Some(last.note.id.clone())))
                        .unwrap_or((None, None))
                } else {
                    (None, None)
                };
                let has_newer = if let Some(first) = items.first() {
                    exists_newer_covering(
                        first.note.created_at.timestamp_millis(),
                        Some(&first.note.id),
                    )?
                } else {
                    exists_newer_covering(next_month_start_ms, None)?
                };
                let (prev_cursor_created_at, prev_cursor_id) = if has_newer {
                    items
                        .first()
                        .map(|first| (Some(first.note.created_at), Some(first.note.id.clone())))
                        .unwrap_or((None, None))
                } else {
                    (None, None)
                };
                let total_matched = count_covering()?;
                return Ok(StreamPage {
                    items,
                    has_more,
                    next_cursor_created_at,
                    next_cursor_id,
                    has_newer,
                    prev_cursor_created_at,
                    prev_cursor_id,
                    total_matched,
                });
            }
        }

        // 模式 2：after_created_at 向上翻页
        if let Some(after_ts) = q.after_created_at {
            let after_ms = after_ts.timestamp_millis();
            let mut p = build_base_params();
            let cursor_clause = if let Some(ref aid) = q.after_id {
                p.push(Value::Integer(after_ms));
                p.push(Value::Integer(after_ms));
                p.push(Value::Text(aid.clone()));
                " AND (nt.created_at_ms > ? OR (nt.created_at_ms = ? AND nt.note_id > ?))"
            } else {
                p.push(Value::Integer(after_ms));
                " AND nt.created_at_ms > ?"
            };
            p.push(Value::Integer((limit + 1) as i64));
            let sql = format!(
                "SELECT nt.note_id FROM note_topics nt
                 WHERE nt.topic = ? AND nt.in_trash = ?{}{}
                 ORDER BY nt.created_at_ms ASC, nt.note_id ASC
                 LIMIT ?",
                flag_clause, cursor_clause
            );
            let mut stmt = self.conn.prepare_cached(&sql)?;
            let mut page_ids: Vec<String> = stmt
                .query_map(params_from_iter(p.iter()), |r| r.get::<_, String>(0))?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let has_newer = page_ids.len() > limit;
            page_ids.truncate(limit);
            page_ids.reverse();
            let items = fetch_cards_ordered(&page_ids)?;
            let (prev_cursor_created_at, prev_cursor_id) = if has_newer {
                items
                    .first()
                    .map(|first| (Some(first.note.created_at), Some(first.note.id.clone())))
                    .unwrap_or((None, None))
            } else {
                (None, None)
            };
            let has_more = if let Some(last) = items.last() {
                exists_older_covering(last.note.created_at.timestamp_millis(), &last.note.id)?
            } else {
                false
            };
            let (next_cursor_created_at, next_cursor_id) = if has_more {
                items
                    .last()
                    .map(|last| (Some(last.note.created_at), Some(last.note.id.clone())))
                    .unwrap_or((None, None))
            } else {
                (None, None)
            };
            return Ok(StreamPage {
                items,
                has_more,
                next_cursor_created_at,
                next_cursor_id,
                has_newer,
                prev_cursor_created_at,
                prev_cursor_id,
                total_matched: 0,
            });
        }

        // 模式 3：默认首页或向下游标翻页
        let is_first_page = q.before_created_at.is_none();
        let mut p = build_base_params();
        let cursor_clause = if let Some(before_ts) = q.before_created_at {
            let before_ms = before_ts.timestamp_millis();
            if let Some(ref bid) = q.before_id {
                p.push(Value::Integer(before_ms));
                p.push(Value::Integer(before_ms));
                p.push(Value::Text(bid.clone()));
                " AND (nt.created_at_ms < ? OR (nt.created_at_ms = ? AND nt.note_id < ?))"
            } else {
                p.push(Value::Integer(before_ms));
                " AND nt.created_at_ms < ?"
            }
        } else {
            ""
        };
        p.push(Value::Integer((limit + 1) as i64));

        let sql = format!(
            "SELECT nt.note_id FROM note_topics nt
             WHERE nt.topic = ? AND nt.in_trash = ?{}{}
             ORDER BY nt.created_at_ms DESC, nt.note_id DESC
             LIMIT ?",
            flag_clause, cursor_clause
        );
        let mut stmt = self.conn.prepare_cached(&sql)?;
        let mut page_ids: Vec<String> = stmt
            .query_map(params_from_iter(p.iter()), |r| r.get::<_, String>(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let has_more = page_ids.len() > limit;
        page_ids.truncate(limit);
        let items = fetch_cards_ordered(&page_ids)?;

        let (next_cursor_created_at, next_cursor_id) = if has_more {
            items
                .last()
                .map(|last| (Some(last.note.created_at), Some(last.note.id.clone())))
                .unwrap_or((None, None))
        } else {
            (None, None)
        };
        let has_newer = if is_first_page {
            false
        } else if let Some(first) = items.first() {
            exists_newer_covering(
                first.note.created_at.timestamp_millis(),
                Some(&first.note.id),
            )?
        } else if let Some(before_ts) = q.before_created_at {
            exists_newer_covering(before_ts.timestamp_millis(), None)?
        } else {
            false
        };
        let (prev_cursor_created_at, prev_cursor_id) = if has_newer {
            items
                .first()
                .map(|first| (Some(first.note.created_at), Some(first.note.id.clone())))
                .unwrap_or((None, None))
        } else {
            (None, None)
        };
        let total_matched = if is_first_page {
            count_covering()?
        } else {
            0
        };

        Ok(StreamPage {
            items,
            has_more,
            next_cursor_created_at,
            next_cursor_id,
            has_newer,
            prev_cursor_created_at,
            prev_cursor_id,
            total_matched,
        })
    }

    /// 无限流真 SQL 游标分页与锚点窗口跳转：
    /// - 全部过滤条件与游标下推 SQLite（不查 `transcript_text`）
    /// - 支持向下翻页 (`before_*`)、向上补载 (`after_*`) 与月份锚点跳转 (`anchor_month`)
    /// - 仅在首页/锚点首跳统计 `COUNT(*)`
    pub fn list_stream(&self, q: &StreamQuery, embedder: &dyn Embedder) -> Result<StreamPage> {
        let limit = q.limit.unwrap_or(40).clamp(1, 200);

        // 单主题（可叠加特征位过滤、无 tag/query/note_kind/uncategorized）直走 note_topics 覆盖索引零回表极速路径；
        // 多主题 AND 交集走标准 SQL（高效走 note_topics 索引）
        let has_query = q
            .query
            .as_deref()
            .map(str::trim)
            .map(|s| !s.is_empty())
            .unwrap_or(false);
        let required_topics = q.required_topics();
        if required_topics.len() == 1
            && !has_query
            && q.tag.is_none()
            && q.note_kind.is_none()
            && !q.uncategorized_only
        {
            return self.list_stream_topic_fast(q, &required_topics[0], limit);
        }

        let Some((base_where, base_params)) = self.build_stream_base_where(q, embedder)? else {
            return Ok(StreamPage {
                items: Vec::new(),
                has_more: false,
                next_cursor_created_at: None,
                next_cursor_id: None,
                has_newer: false,
                prev_cursor_created_at: None,
                prev_cursor_id: None,
                total_matched: 0,
            });
        };

        let now = Local::now();

        // 模式 1：月份锚点跳转（如 "2024-03" -> 定位至该月月末向下取 limit 条）
        if let Some(ref anchor_month) = q.anchor_month {
            if let Some(next_month_start_ms) = parse_anchor_month_next_start_ms(anchor_month) {
                let mut params = base_params.clone();
                params.push(Value::Integer(next_month_start_ms));
                params.push(Value::Integer((limit + 1) as i64));

                let sql = format!(
                    "
                    SELECT m.id, m.title, m.title_source, m.summary, m.created_at, m.updated_at, m.deleted_at,
                           m.version, m.topics_json, m.topics_locked, m.tags_json,
                           m.has_image, m.has_code, m.has_todo, m.has_link, m.has_audio, m.recording_count,
                           m.note_kind,
                           m.body_raw, m.last_touched_at, m.touch_count
                    FROM notes_meta m
                    WHERE {} AND m.created_at_ms < ?
                    ORDER BY m.created_at_ms DESC, m.id DESC
                    LIMIT ?
                    ",
                    base_where
                );
                let mut stmt = self.conn.prepare_cached(&sql)?;
                let rows = stmt.query_map(params_from_iter(params.iter()), |row| {
                    row_to_stream_card(row, now)
                })?;
                let mut items = Vec::with_capacity(limit + 1);
                for r in rows {
                    items.push(r?);
                }

                let has_more = items.len() > limit;
                items.truncate(limit);

                let (next_cursor_created_at, next_cursor_id) = if has_more {
                    items
                        .last()
                        .map(|last| (Some(last.note.created_at), Some(last.note.id.clone())))
                        .unwrap_or((None, None))
                } else {
                    (None, None)
                };

                let has_newer = if let Some(first) = items.first() {
                    self.exists_newer_than(
                        &base_where,
                        &base_params,
                        first.note.created_at.timestamp_millis(),
                        Some(&first.note.id),
                    )?
                } else {
                    self.exists_newer_than(&base_where, &base_params, next_month_start_ms, None)?
                };
                let (prev_cursor_created_at, prev_cursor_id) = if has_newer {
                    items
                        .first()
                        .map(|first| (Some(first.note.created_at), Some(first.note.id.clone())))
                        .unwrap_or((None, None))
                } else {
                    (None, None)
                };

                let total_matched = self.count_stream_matches(&base_where, &base_params)?;

                return Ok(StreamPage {
                    items,
                    has_more,
                    next_cursor_created_at,
                    next_cursor_id,
                    has_newer,
                    prev_cursor_created_at,
                    prev_cursor_id,
                    total_matched,
                });
            }
        }

        // 模式 2：向上加载更新的卡片（after_created_at / after_id）
        if let Some(after_ts) = q.after_created_at {
            let after_ms = after_ts.timestamp_millis();
            let mut params = base_params.clone();
            let cursor_clause = if let Some(ref aid) = q.after_id {
                params.push(Value::Integer(after_ms));
                params.push(Value::Integer(after_ms));
                params.push(Value::Text(aid.clone()));
                "(m.created_at_ms > ? OR (m.created_at_ms = ? AND m.id > ?))"
            } else {
                params.push(Value::Integer(after_ms));
                "m.created_at_ms > ?"
            };
            params.push(Value::Integer((limit + 1) as i64));

            let sql = format!(
                "
                SELECT m.id, m.title, m.title_source, m.summary, m.created_at, m.updated_at, m.deleted_at,
                       m.version, m.topics_json, m.topics_locked, m.tags_json,
                       m.has_image, m.has_code, m.has_todo, m.has_link, m.has_audio, m.recording_count,
                       m.note_kind,
                       m.body_raw, m.last_touched_at, m.touch_count
                FROM notes_meta m
                WHERE {} AND {}
                ORDER BY m.created_at_ms ASC, m.id ASC
                LIMIT ?
                ",
                base_where, cursor_clause
            );
            let mut stmt = self.conn.prepare_cached(&sql)?;
            let rows = stmt.query_map(params_from_iter(params.iter()), |row| {
                row_to_stream_card(row, now)
            })?;
            let mut items = Vec::with_capacity(limit + 1);
            for r in rows {
                items.push(r?);
            }

            let has_newer = items.len() > limit;
            items.truncate(limit);
            // 恢复为最新的在前的倒序排列
            items.reverse();

            let (prev_cursor_created_at, prev_cursor_id) = if has_newer {
                items
                    .first()
                    .map(|first| (Some(first.note.created_at), Some(first.note.id.clone())))
                    .unwrap_or((None, None))
            } else {
                (None, None)
            };

            let has_more = if let Some(last) = items.last() {
                self.exists_older_than(
                    &base_where,
                    &base_params,
                    last.note.created_at.timestamp_millis(),
                    &last.note.id,
                )?
            } else {
                false
            };
            let (next_cursor_created_at, next_cursor_id) = if has_more {
                items
                    .last()
                    .map(|last| (Some(last.note.created_at), Some(last.note.id.clone())))
                    .unwrap_or((None, None))
            } else {
                (None, None)
            };

            return Ok(StreamPage {
                items,
                has_more,
                next_cursor_created_at,
                next_cursor_id,
                has_newer,
                prev_cursor_created_at,
                prev_cursor_id,
                total_matched: 0,
            });
        }

        // 模式 3：默认首页或向下游标翻页（before_created_at / before_id）
        let is_first_page = q.before_created_at.is_none();
        let mut params = base_params.clone();
        let cursor_sql = if let Some(before_ts) = q.before_created_at {
            let before_ms = before_ts.timestamp_millis();
            if let Some(ref bid) = q.before_id {
                params.push(Value::Integer(before_ms));
                params.push(Value::Integer(before_ms));
                params.push(Value::Text(bid.clone()));
                " AND (m.created_at_ms < ? OR (m.created_at_ms = ? AND m.id < ?))"
            } else {
                params.push(Value::Integer(before_ms));
                " AND m.created_at_ms < ?"
            }
        } else {
            ""
        };
        params.push(Value::Integer((limit + 1) as i64));

        let sql = format!(
            "
            SELECT m.id, m.title, m.title_source, m.summary, m.created_at, m.updated_at, m.deleted_at,
                   m.version, m.topics_json, m.topics_locked, m.tags_json,
                   m.has_image, m.has_code, m.has_todo, m.has_link, m.has_audio, m.recording_count,
                   m.note_kind,
                   m.body_raw, m.last_touched_at, m.touch_count
            FROM notes_meta m
            WHERE {}{}
            ORDER BY m.created_at_ms DESC, m.id DESC
            LIMIT ?
            ",
            base_where, cursor_sql
        );
        let mut stmt = self.conn.prepare_cached(&sql)?;
        let rows = stmt.query_map(params_from_iter(params.iter()), |row| {
            row_to_stream_card(row, now)
        })?;
        let mut items = Vec::with_capacity(limit + 1);
        for r in rows {
            items.push(r?);
        }

        let has_more = items.len() > limit;
        items.truncate(limit);

        let (next_cursor_created_at, next_cursor_id) = if has_more {
            items
                .last()
                .map(|last| (Some(last.note.created_at), Some(last.note.id.clone())))
                .unwrap_or((None, None))
        } else {
            (None, None)
        };

        let has_newer = if is_first_page {
            false
        } else if let Some(first) = items.first() {
            self.exists_newer_than(
                &base_where,
                &base_params,
                first.note.created_at.timestamp_millis(),
                Some(&first.note.id),
            )?
        } else if let Some(before_ts) = q.before_created_at {
            self.exists_newer_than(&base_where, &base_params, before_ts.timestamp_millis(), None)?
        } else {
            false
        };
        let (prev_cursor_created_at, prev_cursor_id) = if has_newer {
            items
                .first()
                .map(|first| (Some(first.note.created_at), Some(first.note.id.clone())))
                .unwrap_or((None, None))
        } else {
            (None, None)
        };

        let total_matched = if is_first_page {
            self.count_stream_matches(&base_where, &base_params)?
        } else {
            0
        };

        Ok(StreamPage {
            items,
            has_more,
            next_cursor_created_at,
            next_cursor_id,
            has_newer,
            prev_cursor_created_at,
            prev_cursor_id,
            total_matched,
        })
    }

    /// 右侧时间刻度条统计：直接 SQL 按 `YYYY-MM` 聚合，无 `query` 时完全不碰 `body_raw` 和 `transcript_text`
    pub fn list_timeline_months(
        &self,
        q: &StreamQuery,
        embedder: &dyn Embedder,
    ) -> Result<Vec<TimelineMonth>> {
        let Some((base_where, base_params)) = self.build_stream_base_where(q, embedder)? else {
            return Ok(Vec::new());
        };

        let sql = format!(
            "
            SELECT m.created_ym AS ym, COUNT(*) AS cnt, MAX(m.created_at_ms) AS max_ms
            FROM notes_meta m
            WHERE {}
            GROUP BY m.created_ym
            ORDER BY m.created_ym DESC
            ",
            base_where
        );
        let mut stmt = self.conn.prepare_cached(&sql)?;
        let rows = stmt.query_map(params_from_iter(base_params.iter()), |row| {
            let month: String = row.get(0)?;
            let count: i64 = row.get(1)?;
            let max_ms: i64 = row.get(2)?;
            Ok((month, count.max(0) as usize, max_ms))
        })?;

        let mut months = Vec::new();
        for r in rows {
            let (month, count, max_ms) = r?;
            let latest_created_at = DateTime::from_timestamp_millis(max_ms)
                .map(|dt| dt.with_timezone(&Local))
                .unwrap_or_else(Local::now);
            months.push(TimelineMonth {
                month,
                count,
                latest_created_at,
            });
        }
        Ok(months)
    }
}

/// 解析瀑布流全景台时间区间边界（支持 `YYYY-MM-DD` 与 RFC3339）：
/// - `is_end == false` 时，`YYYY-MM-DD` 映射为本地当日 `00:00:00.000`；
/// - `is_end == true` 时，`YYYY-MM-DD` 映射为本地当日 `23:59:59.999`；
/// - `None` 或空白字符串返回 `Ok(None)`。
fn parse_explorer_time_bound(raw: Option<&str>, is_end: bool) -> Result<Option<i64>> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    if let Ok(dt) = DateTime::parse_from_rfc3339(s) {
        return Ok(Some(dt.timestamp_millis()));
    }
    if let Ok(d) = NaiveDate::parse_from_str(s, "%Y-%m-%d") {
        let naive = if is_end {
            d.and_hms_milli_opt(23, 59, 59, 999)
        } else {
            d.and_hms_opt(0, 0, 0)
        };
        if let Some(naive_dt) = naive {
            let local_dt = Local
                .from_local_datetime(&naive_dt)
                .earliest()
                .or_else(|| Local.from_local_datetime(&naive_dt).latest())
                .or_else(|| {
                    let offset = *Local::now().offset();
                    offset
                        .from_local_datetime(&naive_dt)
                        .earliest()
                        .map(|dt| dt.with_timezone(&Local))
                });
            if let Some(dt) = local_dt {
                return Ok(Some(dt.timestamp_millis()));
            }
        }
    }
    Err(MoteError::Config(format!("invalid datetime format: {}", s)))
}

/// 向 SQL 条件与参数数组追加创建时间区间边界（`since_ms`/`until_ms`）
fn append_created_time_conds(
    conds: &mut Vec<String>,
    params: &mut Vec<Value>,
    col: &str,
    since_ms: Option<i64>,
    until_ms: Option<i64>,
) {
    if let Some(s_ms) = since_ms {
        conds.push(format!("{} >= ?", col));
        params.push(Value::Integer(s_ms));
    }
    if let Some(u_ms) = until_ms {
        conds.push(format!("{} <= ?", col));
        params.push(Value::Integer(u_ms));
    }
}

/// 将 `"YYYY-MM"` 解析为下个月 1 日 `00:00:00.000`（本地时区）对应的毫秒时间戳
fn parse_anchor_month_next_start_ms(month: &str) -> Option<i64> {
    let trimmed = month.trim();
    let (y_str, m_str) = trimmed.split_once('-')?;
    let year: i32 = y_str.parse().ok()?;
    let m: u32 = m_str.parse().ok()?;
    if !(1..=12).contains(&m) {
        return None;
    }
    let (next_year, next_month) = if m == 12 { (year + 1, 1) } else { (year, m + 1) };
    let naive = NaiveDate::from_ymd_opt(next_year, next_month, 1)?.and_hms_opt(0, 0, 0)?;
    let local_dt = Local
        .from_local_datetime(&naive)
        .earliest()
        .or_else(|| Local.from_local_datetime(&naive).latest())
        .or_else(|| {
            let offset = *Local::now().offset();
            offset
                .from_local_datetime(&naive)
                .earliest()
                .map(|dt| dt.with_timezone(&Local))
        })?;
    Some(local_dt.timestamp_millis())
}

/// 根据最近活跃时间计算纸张氧化阶梯（0=鲜活，1=微温，2=沉淀，3=氧化）
pub fn compute_patina_level(last_touched_at: DateTime<Local>, now: DateTime<Local>) -> u8 {
    let days = (now - last_touched_at).num_days();
    if days < 3 {
        0
    } else if days < 14 {
        1
    } else if days < 60 {
        2
    } else {
        3
    }
}

fn row_to_stream_card(
    row: &rusqlite::Row<'_>,
    now: DateTime<Local>,
) -> rusqlite::Result<StreamCard> {
    let note = row_to_summary(row)?;
    let body: String = row.get(18)?;
    let last_touched_str: Option<String> = row.get(19)?;
    let touch_count: i64 = row.get::<_, Option<i64>>(20)?.unwrap_or(0);
    let last_touched_at = last_touched_str
        .as_deref()
        .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
        .map(|d| d.with_timezone(&Local))
        .unwrap_or(note.updated_at);
    let patina_level = compute_patina_level(last_touched_at, now);
    Ok(StreamCard {
        note,
        body,
        last_touched_at,
        touch_count: touch_count.max(0) as u64,
        patina_level,
    })
}

fn row_to_summary(row: &rusqlite::Row<'_>) -> rusqlite::Result<NoteSummary> {
    let id: String = row.get(0)?;
    let title: String = row.get(1)?;
    let title_source_str: String = row.get(2)?;
    let summary: String = row.get(3)?;
    let created_str: String = row.get(4)?;
    let updated_str: String = row.get(5)?;
    let deleted_str: Option<String> = row.get(6)?;
    let version: i64 = row.get(7)?;
    let topics_json: String = row.get(8)?;
    let topics_locked: i64 = row.get(9)?;
    let tags_json: String = row.get(10)?;
    let has_image: i64 = row.get(11)?;
    let has_code: i64 = row.get(12)?;
    let has_todo: i64 = row.get(13)?;
    let has_link: i64 = row.get(14)?;
    let has_audio: i64 = row.get::<_, Option<i64>>(15)?.unwrap_or(0);
    let recording_count: i64 = row.get::<_, Option<i64>>(16)?.unwrap_or(0);
    let note_kind_str: String = row
        .get::<_, Option<String>>(17)?
        .unwrap_or_else(|| "note".to_string());

    let created_at = DateTime::parse_from_rfc3339(&created_str)
        .map(|d| d.with_timezone(&Local))
        .unwrap_or_else(|_| Local::now());
    let updated_at = DateTime::parse_from_rfc3339(&updated_str)
        .map(|d| d.with_timezone(&Local))
        .unwrap_or(created_at);
    let deleted_at = deleted_str.and_then(|s| {
        DateTime::parse_from_rfc3339(&s)
            .map(|d| d.with_timezone(&Local))
            .ok()
    });

    Ok(NoteSummary {
        id,
        title,
        title_source: if title_source_str == "user" {
            TitleSource::User
        } else {
            TitleSource::Auto
        },
        summary,
        created_at,
        updated_at,
        deleted_at,
        version: version.max(1) as u64,
        topics: serde_json::from_str(&topics_json).unwrap_or_default(),
        topics_locked: topics_locked != 0,
        note_kind: NoteKind::from_str_lossy(&note_kind_str),
        tags: serde_json::from_str(&tags_json).unwrap_or_default(),
        has_image: has_image != 0,
        has_code: has_code != 0,
        has_todo: has_todo != 0,
        has_link: has_link != 0,
        has_audio: has_audio != 0,
        recording_count: recording_count.max(0) as usize,
    })
}

/// 按 UTF-8 字符起止偏移安全截取子串（委托 `chunker::slice_chars`，保证全库偏移语义单一事实源）
pub fn slice_chars_range(text: &str, start_char: usize, end_char: usize) -> &str {
    crate::chunker::slice_chars(text, start_char, end_char)
}

fn count_newlines_before_char(text: &str, char_offset: usize) -> usize {
    text.chars()
        .take(char_offset)
        .filter(|&c| c == '\n')
        .count()
}

/// 定位真实正文中的首个命中行号（1-based），并生成带 `**关键词**` 高亮的上下文片段
fn build_highlighted_snippet(
    title: &str,
    body: &str,
    tokens: &[String],
    raw_query: &str,
) -> (String, Option<usize>) {
    let raw_l = raw_query.to_lowercase();
    let lines: Vec<&str> = body.lines().collect();

    let mut matched_idx: Option<usize> = None;
    for (idx, line) in lines.iter().enumerate() {
        let lower = line.to_lowercase();
        if (!raw_l.is_empty() && lower.contains(&raw_l))
            || tokens.iter().any(|t| !t.is_empty() && lower.contains(t))
        {
            matched_idx = Some(idx);
            break;
        }
    }

    let raw_snippet = if let Some(idx) = matched_idx {
        let start = idx.saturating_sub(1);
        let end = (idx + 2).min(lines.len());
        lines[start..end]
            .iter()
            .map(|l| l.trim())
            .filter(|l| !l.is_empty())
            .collect::<Vec<_>>()
            .join(" / ")
    } else {
        let fallback = lines
            .iter()
            .map(|l| l.trim())
            .filter(|l| !l.is_empty())
            .take(2)
            .collect::<Vec<_>>()
            .join(" ");
        if fallback.is_empty() {
            title.to_string()
        } else {
            fallback
        }
    };

    let mut snippet = truncate_chars(&raw_snippet, 160);
    let mut highlight_terms: Vec<String> = Vec::new();
    if !raw_query.trim().is_empty() {
        highlight_terms.push(raw_query.trim().to_string());
    }
    for t in tokens {
        if !highlight_terms.iter().any(|x| x.eq_ignore_ascii_case(t)) {
            highlight_terms.push(t.clone());
        }
    }
    highlight_terms.sort_by(|a, b| b.len().cmp(&a.len()));

    for term in highlight_terms {
        if term.is_empty() {
            continue;
        }
        snippet = highlight_case_insensitive(&snippet, &term);
    }

    (snippet, matched_idx.map(|i| i + 1))
}

fn highlight_case_insensitive(text: &str, term: &str) -> String {
    let term_lower: Vec<char> = term.chars().flat_map(|c| c.to_lowercase()).collect();
    if term_lower.is_empty() {
        return text.to_string();
    }

    // 构建「展开后的小写字符流 -> 原字符串字节起止范围」映射，彻底避免 Unicode 大小写字节长度变化导致的切片错位
    let mut lowered_chars: Vec<char> = Vec::with_capacity(text.len());
    let mut orig_byte_spans: Vec<(usize, usize)> = Vec::with_capacity(text.len());
    for (byte_pos, ch) in text.char_indices() {
        let next_pos = byte_pos + ch.len_utf8();
        for lc in ch.to_lowercase() {
            lowered_chars.push(lc);
            orig_byte_spans.push((byte_pos, next_pos));
        }
    }

    let tlen = term_lower.len();
    if lowered_chars.len() < tlen {
        return text.to_string();
    }

    let mut i = 0usize;
    while i + tlen <= lowered_chars.len() {
        if lowered_chars[i..i + tlen] == term_lower[..] {
            let start_byte = orig_byte_spans[i].0;
            let end_byte = orig_byte_spans[i + tlen - 1].1;
            if text.is_char_boundary(start_byte) && text.is_char_boundary(end_byte) {
                let before = &text[..start_byte];
                let matched = &text[start_byte..end_byte];
                let after = &text[end_byte..];
                let inside_bold = before.matches("**").count() % 2 == 1;
                if !inside_bold && !matched.contains("**") {
                    return format!("{}**{}**{}", before, matched, after);
                }
            }
            i += tlen;
        } else {
            i += 1;
        }
    }

    text.to_string()
}

#[cfg(test)]
mod chunk_tests {
    use super::*;
    use crate::embedder::LocalLexicalEmbedder;
    use tempfile::tempdir;

    fn make_meta(id: &str, title: &str, topics: Vec<&str>) -> NoteMeta {
        let now = Local::now();
        NoteMeta {
            id: id.to_string(),
            title: title.to_string(),
            title_source: TitleSource::User,
            created_at: now,
            updated_at: now,
            deleted_at: None,
            version: 1,
            topics: topics.into_iter().map(String::from).collect(),
            topics_locked: false,
            topic_sources: BTreeMap::new(),
            note_kind: NoteKind::Note,
            tags: vec!["测试标签".to_string()],
            summary: String::new(),
            has_image: false,
            has_code: false,
            has_todo: false,
            has_link: false,
            has_audio: false,
            recordings: Vec::new(),
        }
    }

    #[test]
    fn note_chunks_crud_backfill_and_metadata_only_preservation() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("index.db");
        let db = IndexDb::open(&db_path).unwrap();
        let emb = LocalLexicalEmbedder::default();

        // 写一篇长笔记 + 一篇短笔记
        let long_body = format!(
            "{}\n\n## 尾章：分布式一致性协议\n这里讨论 Raft 领导选举与日志复制细节。",
            "普通背景内容铺垫段落。".repeat(140)
        );
        let short_body = "一篇很短的随手记".to_string();

        let meta_long = make_meta("n-long", "长文架构笔记", vec!["系统架构"]);
        let meta_short = make_meta("n-short", "短笔记", vec!["随手记"]);

        db.upsert_note(&meta_long, &long_body, "hash-long", false, &emb)
            .unwrap();
        db.upsert_note(&meta_short, &short_body, "hash-short", false, &emb)
            .unwrap();

        // 1. list_notes_needing_chunk_backfill 仅选出长笔记（> 1200 字）
        let need = db
            .list_notes_needing_chunk_backfill(emb.model_id(), 1200, 10)
            .unwrap();
        assert_eq!(need.len(), 1);
        assert_eq!(need[0].note_id, "n-long");

        // 2. 写入长文子块
        let tail_keyword = "## 尾章：分布式一致性协议\n这里讨论 Raft 领导选举与日志复制细节。";
        let tail_start_chars = long_body
            .find("## 尾章")
            .map(|b| long_body[..b].chars().count())
            .unwrap();
        let tail_end_chars = long_body.chars().count();
        let chunk_vec = emb.embed_document(tail_keyword);
        let item = ChunkInsertItem {
            chunk_id: "n-long#c0".to_string(),
            region: "notes".to_string(),
            source_kind: "body".to_string(),
            seq: 0,
            heading_path: "尾章：分布式一致性协议".to_string(),
            parent_idx: 2,
            parent_start: tail_start_chars,
            parent_end: tail_end_chars,
            child_start: tail_start_chars,
            child_end: tail_end_chars,
            text_hash: String::new(),
            vector: chunk_vec,
        };
        db.replace_note_chunks(
            "n-long",
            emb.model_id(),
            &[item],
            &meta_long.updated_at.to_rfc3339(),
        )
        .unwrap();

        // 已补算的长笔记不再出现在待补算列表中
        assert!(db
            .list_notes_needing_chunk_backfill(emb.model_id(), 1200, 10)
            .unwrap()
            .is_empty());

        // 3. 批量改流（update_notes_topics_batch）与纯元数据更新（skip_embedding=true）绝不删除 note_chunks！
        db.update_notes_topics_batch(&[NoteTopicBatchUpdate {
            id: "n-long".to_string(),
            topics: vec!["分布式系统".to_string()],
            topic_sources: BTreeMap::new(),
            topics_locked: true,
            version: 2,
            content_hash: "hash-long-2".to_string(),
        }])
        .unwrap();

        let mut meta_long_v3 = meta_long.clone();
        meta_long_v3.topics = vec!["分布式系统".to_string()];
        meta_long_v3.version = 3;
        db.upsert_note_with_precomputed_vector(
            &meta_long_v3,
            &long_body,
            "",
            "hash-long-3",
            false,
            &emb,
            None,
            true,
        )
        .unwrap();

        let q_vec = emb.embed_query("Raft 领导选举与日志复制");
        let chunk_hits = db
            .search_chunks_semantic_filtered(&q_vec, emb.model_id(), 0.1, None, 10)
            .unwrap();
        assert_eq!(chunk_hits.len(), 1);
        assert_eq!(chunk_hits[0].note_id, "n-long");
        assert_eq!(chunk_hits[0].heading_path, "尾章：分布式一致性协议");

        // 4. 独立只读连接（无共享缓存）通过 vec_changelog 正确同步子块缓存
        let ro_cache = new_shared_vector_cache();
        let ro_db = IndexDb::open_read_only(&db_path, ro_cache).unwrap();
        let ro_hits = ro_db
            .search_chunks_semantic_filtered(&q_vec, emb.model_id(), 0.1, None, 10)
            .unwrap();
        assert_eq!(ro_hits.len(), 1);

        // 5. 进回收站同步清理 note_chunks，只读连接增量同步后也立刻不可见
        db.upsert_note(&meta_long_v3, &long_body, "hash-long-trash", true, &emb)
            .unwrap();
        let after_trash = ro_db
            .search_chunks_semantic_filtered(&q_vec, emb.model_id(), 0.1, None, 10)
            .unwrap();
        assert!(after_trash.is_empty());
    }

    #[test]
    fn search_strict_extracts_chunk_snippet_for_body_tail_and_transcript() {
        let dir = tempdir().unwrap();
        let db = IndexDb::open(&dir.path().join("index.db")).unwrap();
        let emb = LocalLexicalEmbedder::default();

        // 笔记 1：正文很长，末尾有一段关于“量子退火优化”的内容；用 Semantic 模式确保走子块提取
        let prefix = "日常会议安排与项目排期讨论。\n".repeat(120);
        let tail = "深入分析量子退火求解组合优化问题的能量收敛特性。";
        let body = format!("{}{}", prefix, tail);
        let tail_start = prefix.chars().count();
        let tail_end = body.chars().count();

        let m1 = make_meta("n-tail", "长文报告", vec!["研发"]);
        db.upsert_note(&m1, &body, "h1", false, &emb).unwrap();
        db.replace_note_chunks(
            "n-tail",
            emb.model_id(),
            &[ChunkInsertItem {
                chunk_id: "n-tail#c_tail".to_string(),
                region: "notes".to_string(),
                source_kind: "body".to_string(),
                seq: 0,
                heading_path: "附录".to_string(),
                parent_idx: 3,
                parent_start: tail_start,
                parent_end: tail_end,
                child_start: tail_start,
                child_end: tail_end,
                text_hash: String::new(),
                vector: emb.embed_document(tail),
            }],
            &m1.updated_at.to_rfc3339(),
        )
        .unwrap();

        let hits = db
            .search(
                &SearchQuery {
                    query: "量子退火组合优化".to_string(),
                    mode: SearchMode::Semantic,
                    limit: Some(5),
                    ..Default::default()
                },
                &emb,
            )
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].note.id, "n-tail");
        let plain_snippet = hits[0].snippet.replace("**", "");
        assert!(
            plain_snippet.contains("量子退火"),
            "snippet should come from matched tail chunk: {}",
            hits[0].snippet
        );
        assert!(hits[0].snippet.contains("**"));
        assert!(
            hits[0].match_line.unwrap_or(0) > 100,
            "match_line should reflect tail offset, got {:?}",
            hits[0].match_line
        );

        // 笔记 2：命中逐字稿子块，应带 [逐字稿] 标识
        let transcript = format!(
            "{}我们在第三季度决定把结算网关迁移到新加坡节点。",
            "开场寒暄与进度同步。".repeat(100)
        );
        let t_start = "开场寒暄与进度同步。".repeat(100).chars().count();
        let t_end = transcript.chars().count();
        let m2 = make_meta("n-meeting", "Q3 复盘会", vec!["会议纪要"]);
        db.upsert_note_with_transcript(&m2, "会议纪要框架", &transcript, "h2", false, &emb)
            .unwrap();
        db.replace_note_chunks(
            "n-meeting",
            emb.model_id(),
            &[ChunkInsertItem {
                chunk_id: "n-meeting#t0".to_string(),
                region: "transcript".to_string(),
                source_kind: "transcript".to_string(),
                seq: 0,
                heading_path: String::new(),
                parent_idx: 1,
                parent_start: t_start,
                parent_end: t_end,
                child_start: t_start,
                child_end: t_end,
                text_hash: String::new(),
                vector: emb.embed_document("结算网关迁移到新加坡节点"),
            }],
            &m2.updated_at.to_rfc3339(),
        )
        .unwrap();

        let thits = db
            .search(
                &SearchQuery {
                    query: "结算网关迁移新加坡".to_string(),
                    mode: SearchMode::Semantic,
                    limit: Some(5),
                    ..Default::default()
                },
                &emb,
            )
            .unwrap();
        assert!(!thits.is_empty());
        assert_eq!(thits[0].note.id, "n-meeting");
        assert!(
            thits[0].snippet.starts_with("[逐字稿] "),
            "expected transcript prefix, got: {}",
            thits[0].snippet
        );
        assert!(thits[0].snippet.contains("新加坡"));
    }

    #[test]
    fn search_for_ask_returns_short_notes_and_at_most_two_parents_per_long_note() {
        let dir = tempdir().unwrap();
        let db = IndexDb::open(&dir.path().join("index.db")).unwrap();
        let emb = LocalLexicalEmbedder::default();

        let long_body = "PostgreSQL 索引调优与查询计划分析。".repeat(80);
        let m_long = make_meta("n-pg-long", "PG 调优手册", vec!["数据库"]);
        db.upsert_note(&m_long, &long_body, "h-pg", false, &emb)
            .unwrap();

        // 同篇写入 3 个不同父块 + 1 个同父块重复子块
        let v = emb.embed_document("PostgreSQL B-Tree 索引调优查询计划");
        let chunks = vec![
            ChunkInsertItem {
                chunk_id: "n-pg-long#p0-c0".into(),
                region: "notes".into(),
                source_kind: "body".into(),
                seq: 0,
                heading_path: "一、B-Tree 索引".into(),
                parent_idx: 0,
                parent_start: 0,
                parent_end: 200,
                child_start: 0,
                child_end: 100,
                text_hash: String::new(),
                vector: v.clone(),
            },
            ChunkInsertItem {
                chunk_id: "n-pg-long#p0-c1".into(),
                region: "notes".into(),
                source_kind: "body".into(),
                seq: 1,
                heading_path: "一、B-Tree 索引".into(),
                parent_idx: 0,
                parent_start: 0,
                parent_end: 200,
                child_start: 80,
                child_end: 200,
                text_hash: String::new(),
                vector: v.clone(),
            },
            ChunkInsertItem {
                chunk_id: "n-pg-long#p1-c0".into(),
                region: "notes".into(),
                source_kind: "body".into(),
                seq: 2,
                heading_path: "二、GIN 倒排索引".into(),
                parent_idx: 1,
                parent_start: 200,
                parent_end: 400,
                child_start: 200,
                child_end: 320,
                text_hash: String::new(),
                vector: v.clone(),
            },
            ChunkInsertItem {
                chunk_id: "n-pg-long#p2-c0".into(),
                region: "notes".into(),
                source_kind: "body".into(),
                seq: 3,
                heading_path: "三、执行计划".into(),
                parent_idx: 2,
                parent_start: 400,
                parent_end: 600,
                child_start: 400,
                child_end: 520,
                text_hash: String::new(),
                vector: v,
            },
        ];
        db.replace_note_chunks(
            "n-pg-long",
            emb.model_id(),
            &chunks,
            &m_long.updated_at.to_rfc3339(),
        )
        .unwrap();

        let m_short = make_meta("n-pg-short", "PG 随手记", vec!["数据库"]);
        db.upsert_note(
            &m_short,
            "记录 PostgreSQL 查询计划慢 SQL 排查步骤",
            "h-pg-s",
            false,
            &emb,
        )
        .unwrap();

        let cands = db
            .search_for_ask(
                "PostgreSQL 索引 查询计划",
                "请问上次讨论的 PostgreSQL 索引和查询计划怎么调优？",
                &SearchQuery::default(),
                &emb,
                None,
                25,
            )
            .unwrap();

        let long_cands: Vec<&AskRecallCandidate> =
            cands.iter().filter(|c| c.note.id == "n-pg-long").collect();
        let short_cands: Vec<&AskRecallCandidate> =
            cands.iter().filter(|c| c.note.id == "n-pg-short").collect();

        // 长文最多保留 2 个不同 parent_idx
        assert_eq!(long_cands.len(), 2);
        let p0 = long_cands[0].chunk.as_ref().unwrap().parent_idx;
        let p1 = long_cands[1].chunk.as_ref().unwrap().parent_idx;
        assert_ne!(p0, p1);
        assert!(long_cands[0].dense_sim > 0.0);
        assert!(!long_cands[0].body_raw.is_empty());
        assert!(long_cands[0].updated_at_ms > 0);
        assert_eq!(long_cands[0].tags, vec!["测试标签"]);

        // 短笔记作为整篇候选返回（chunk = None）
        assert_eq!(short_cands.len(), 1);
        assert!(short_cands[0].chunk.is_none());
    }

    #[test]
    fn schema_migration_adds_region_embed_hash_and_fingerprints_idempotently() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("legacy.db");

        // 构造老库（无 note_chunks.region、无 note_chunks.text_hash、无 note_embeddings.embed_hash、无 note_region_fingerprints）
        {
            let conn = Connection::open(&db_path).unwrap();
            conn.execute_batch(
                "
                CREATE TABLE notes_meta (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    title_source TEXT NOT NULL DEFAULT 'auto',
                    summary TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    deleted_at TEXT,
                    version INTEGER NOT NULL DEFAULT 1,
                    topics_json TEXT NOT NULL DEFAULT '[]',
                    topics_locked INTEGER NOT NULL DEFAULT 0,
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    has_image INTEGER NOT NULL DEFAULT 0,
                    has_code INTEGER NOT NULL DEFAULT 0,
                    has_todo INTEGER NOT NULL DEFAULT 0,
                    has_link INTEGER NOT NULL DEFAULT 0,
                    body_raw TEXT NOT NULL DEFAULT '',
                    content_hash TEXT NOT NULL DEFAULT '',
                    in_trash INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE note_embeddings (
                    note_id TEXT PRIMARY KEY,
                    model_id TEXT NOT NULL,
                    dims INTEGER NOT NULL,
                    vector BLOB NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE note_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    note_id TEXT NOT NULL,
                    source_kind TEXT NOT NULL DEFAULT 'body',
                    seq INTEGER NOT NULL DEFAULT 0,
                    heading_path TEXT NOT NULL DEFAULT '',
                    parent_idx INTEGER NOT NULL DEFAULT 0,
                    parent_start INTEGER NOT NULL DEFAULT 0,
                    parent_end INTEGER NOT NULL DEFAULT 0,
                    child_start INTEGER NOT NULL DEFAULT 0,
                    child_end INTEGER NOT NULL DEFAULT 0,
                    model_id TEXT NOT NULL,
                    dims INTEGER NOT NULL,
                    vector BLOB NOT NULL,
                    updated_at TEXT NOT NULL
                );
                ",
            )
            .unwrap();
        }

        // 连续两次打开验证幂等迁移
        let db1 = IndexDb::open(&db_path).unwrap();
        drop(db1);
        let db2 = IndexDb::open(&db_path).unwrap();

        let nc_cols: HashSet<String> = db2
            .conn
            .prepare("PRAGMA table_info(note_chunks)")
            .unwrap()
            .query_map([], |r| r.get::<_, String>(1))
            .unwrap()
            .filter_map(|r| r.ok())
            .collect();
        assert!(nc_cols.contains("region"));
        assert!(nc_cols.contains("text_hash"));

        let ne_cols: HashSet<String> = db2
            .conn
            .prepare("PRAGMA table_info(note_embeddings)")
            .unwrap()
            .query_map([], |r| r.get::<_, String>(1))
            .unwrap()
            .filter_map(|r| r.ok())
            .collect();
        assert!(ne_cols.contains("embed_hash"));

        let idx_exists: i64 = db2
            .conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='index' AND name='idx_note_chunks_note_region'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(idx_exists, 1);

        let fp_exists: i64 = db2
            .conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='note_region_fingerprints'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(fp_exists, 1);
    }

    #[test]
    fn sync_region_chunks_diff_isolates_regions_and_handles_three_states() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("index.db");
        let db = IndexDb::open(&db_path).unwrap();
        let emb = LocalLexicalEmbedder::default();
        let model_id = emb.model_id();

        let meta = make_meta("n-region", "三区会议笔记", vec!["研发"]);
        db.upsert_note_with_transcript(
            &meta,
            "纪要与手记正文内容".repeat(120).as_str(),
            "逐字稿长文本内容".repeat(120).as_str(),
            "h-reg-1",
            false,
            &emb,
        )
        .unwrap();

        let v_sum0 = emb.embed_document("总结核心结论与排期里程碑");
        let v_note0 = emb.embed_document("手记第一段架构选型分析");
        let v_note1 = emb.embed_document("手记第二段数据库连接池调优");
        let v_tr0 = emb.embed_document("逐字稿讨论新加坡节点灰度和回滚预案");

        // 1. 分别同步 summary / notes / transcript 三个分区
        let s_sum = db
            .sync_region_chunks_diff(
                "n-region",
                "summary",
                model_id,
                &[ChunkInsertItem {
                    chunk_id: "n-region#summary#0".into(),
                    region: "summary".into(),
                    source_kind: "body".into(),
                    seq: 0,
                    heading_path: "AI 纪要".into(),
                    parent_idx: 0,
                    parent_start: 0,
                    parent_end: 100,
                    child_start: 0,
                    child_end: 100,
                    text_hash: "h_sum_0".into(),
                    vector: v_sum0.clone(),
                }],
            )
            .unwrap();
        assert_eq!(
            s_sum,
            RegionSyncStats {
                unchanged: 0,
                offset_only_updated: 0,
                upserted: 1,
                deleted: 0,
            }
        );

        let s_notes = db
            .sync_region_chunks_diff(
                "n-region",
                "notes",
                model_id,
                &[
                    ChunkInsertItem {
                        chunk_id: "n-region#notes#0".into(),
                        region: "notes".into(),
                        source_kind: "body".into(),
                        seq: 0,
                        heading_path: "手记".into(),
                        parent_idx: 0,
                        parent_start: 120,
                        parent_end: 300,
                        child_start: 120,
                        child_end: 200,
                        text_hash: "h_note_0".into(),
                        vector: v_note0.clone(),
                    },
                    ChunkInsertItem {
                        chunk_id: "n-region#notes#1".into(),
                        region: "notes".into(),
                        source_kind: "body".into(),
                        seq: 1,
                        heading_path: "手记".into(),
                        parent_idx: 1,
                        parent_start: 300,
                        parent_end: 500,
                        child_start: 300,
                        child_end: 420,
                        text_hash: "h_note_1".into(),
                        vector: v_note1.clone(),
                    },
                ],
            )
            .unwrap();
        assert_eq!(s_notes.upserted, 2);

        let s_tr = db
            .sync_region_chunks_diff(
                "n-region",
                "transcript",
                model_id,
                &[ChunkInsertItem {
                    chunk_id: "n-region#transcript#0".into(),
                    region: "transcript".into(),
                    source_kind: "transcript".into(),
                    seq: 0,
                    heading_path: String::new(),
                    parent_idx: 0,
                    parent_start: 0,
                    parent_end: 400,
                    child_start: 0,
                    child_end: 200,
                    text_hash: "h_tr_0".into(),
                    vector: v_tr0.clone(),
                }],
            )
            .unwrap();
        assert_eq!(s_tr.upserted, 1);

        // 写入分区指纹
        db.upsert_region_fingerprint("n-region", "summary", model_id, "fp_sum_1")
            .unwrap();
        db.upsert_region_fingerprint("n-region", "notes", model_id, "fp_notes_1")
            .unwrap();
        db.upsert_region_fingerprint("n-region", "transcript", model_id, "fp_tr_1")
            .unwrap();
        assert_eq!(
            db.get_region_fingerprint("n-region", "transcript", model_id)
                .unwrap()
                .as_deref(),
            Some("fp_tr_1")
        );

        // 预热 ChunkVectorCache
        db.ensure_chunk_vector_cache_loaded(model_id).unwrap();
        let rev_before_noop = db.current_db_rev();

        // 2. 完全一致再次同步 notes -> 全部 unchanged，0 SQL 写，db_rev 不推进
        let s_noop = db
            .sync_region_chunks_diff(
                "n-region",
                "notes",
                model_id,
                &[
                    ChunkInsertItem {
                        chunk_id: "n-region#notes#0".into(),
                        region: "notes".into(),
                        source_kind: "body".into(),
                        seq: 0,
                        heading_path: "手记".into(),
                        parent_idx: 0,
                        parent_start: 120,
                        parent_end: 300,
                        child_start: 120,
                        child_end: 200,
                        text_hash: "h_note_0".into(),
                        vector: v_note0.clone(),
                    },
                    ChunkInsertItem {
                        chunk_id: "n-region#notes#1".into(),
                        region: "notes".into(),
                        source_kind: "body".into(),
                        seq: 1,
                        heading_path: "手记".into(),
                        parent_idx: 1,
                        parent_start: 300,
                        parent_end: 500,
                        child_start: 300,
                        child_end: 420,
                        text_hash: "h_note_1".into(),
                        vector: v_note1.clone(),
                    },
                ],
            )
            .unwrap();
        assert_eq!(
            s_noop,
            RegionSyncStats {
                unchanged: 2,
                offset_only_updated: 0,
                upserted: 0,
                deleted: 0,
            }
        );
        assert_eq!(db.current_db_rev(), rev_before_noop);

        // 记录 transcript 原 updated_at，验证修改 notes 时 transcript 磁盘行纹丝不动
        let tr_updated_before: String = db
            .conn
            .query_row(
                "SELECT updated_at FROM note_chunks WHERE chunk_id = 'n-region#transcript#0'",
                [],
                |r| r.get(0),
            )
            .unwrap();

        // 3. 在 notes 开头插入新块：触发 chunk_id 重排移位（0->1, 1->2）且复用旧向量（不撞 PRIMARY KEY！）
        //    同时测试传空 vector 给 offset_only_updated 项，验证保留磁盘 BLOB 且内存缓存依然完整
        let v_note_new = emb.embed_document("手记开头新插入的零号段落告警阈值");
        let s_shift = db
            .sync_region_chunks_diff(
                "n-region",
                "notes",
                model_id,
                &[
                    ChunkInsertItem {
                        chunk_id: "n-region#notes#0".into(),
                        region: "notes".into(),
                        source_kind: "body".into(),
                        seq: 0,
                        heading_path: "手记".into(),
                        parent_idx: 0,
                        parent_start: 120,
                        parent_end: 200,
                        child_start: 120,
                        child_end: 200,
                        text_hash: "h_note_new".into(),
                        vector: v_note_new.clone(),
                    },
                    ChunkInsertItem {
                        chunk_id: "n-region#notes#1".into(),
                        region: "notes".into(),
                        source_kind: "body".into(),
                        seq: 1,
                        heading_path: "手记".into(),
                        parent_idx: 1,
                        parent_start: 200,
                        parent_end: 380,
                        child_start: 200,
                        child_end: 280,
                        text_hash: "h_note_0".into(),
                        vector: Vec::new(), // 故意留空，证明原地复用磁盘向量 BLOB
                    },
                    ChunkInsertItem {
                        chunk_id: "n-region#notes#2".into(),
                        region: "notes".into(),
                        source_kind: "body".into(),
                        seq: 2,
                        heading_path: "手记".into(),
                        parent_idx: 2,
                        parent_start: 380,
                        parent_end: 580,
                        child_start: 380,
                        child_end: 500,
                        text_hash: "h_note_1".into(),
                        vector: v_note1.clone(),
                    },
                ],
            )
            .unwrap();
        assert_eq!(
            s_shift,
            RegionSyncStats {
                unchanged: 0,
                offset_only_updated: 2,
                upserted: 1,
                deleted: 0,
            }
        );

        // 验证 transcript 和 summary 磁盘行完全未被触碰
        let tr_updated_after: String = db
            .conn
            .query_row(
                "SELECT updated_at FROM note_chunks WHERE chunk_id = 'n-region#transcript#0'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(tr_updated_before, tr_updated_after);
        assert_eq!(
            db.load_note_chunks_for_region("n-region", "summary", model_id)
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            db.load_note_chunks_for_region("n-region", "notes", model_id)
                .unwrap()
                .len(),
            3
        );
        assert_eq!(
            db.load_note_chunks_for_region("n-region", "transcript", model_id)
                .unwrap()
                .len(),
            1
        );

        // 验证内存 ChunkVectorCache 增量一致性：summary(1) + notes(3) + transcript(1) = 5 行，且均可检索命中
        {
            let guard = db.chunk_vector_cache.read().unwrap();
            assert_eq!(guard.metas.len(), 5);
            assert_eq!(guard.note_to_rows.get("n-region").unwrap().len(), 5);
        }
        let q_new = emb.embed_query("零号段落告警阈值");
        let hits_new = db
            .search_chunks_semantic_filtered(&q_new, model_id, 0.1, None, 5)
            .unwrap();
        assert_eq!(hits_new[0].chunk_id, "n-region#notes#0");
        assert_eq!(hits_new[0].region, "notes");

        let q_reused = emb.embed_query("架构选型分析");
        let hits_reused = db
            .search_chunks_semantic_filtered(&q_reused, model_id, 0.1, None, 5)
            .unwrap();
        assert_eq!(hits_reused[0].chunk_id, "n-region#notes#1");

        let q_tr = emb.embed_query("新加坡节点灰度回滚预案");
        let hits_tr = db
            .search_chunks_semantic_filtered(&q_tr, model_id, 0.1, None, 5)
            .unwrap();
        assert_eq!(hits_tr[0].chunk_id, "n-region#transcript#0");
        assert_eq!(hits_tr[0].region, "transcript");

        // 4. 删除 notes 分区：绝不触碰 summary 与 transcript，且清掉 notes 指纹
        db.delete_note_chunks_for_region("n-region", "notes")
            .unwrap();
        assert!(db
            .load_note_chunks_for_region("n-region", "notes", model_id)
            .unwrap()
            .is_empty());
        assert!(db
            .get_region_fingerprint("n-region", "notes", model_id)
            .unwrap()
            .is_none());
        assert_eq!(
            db.get_region_fingerprint("n-region", "transcript", model_id)
                .unwrap()
                .as_deref(),
            Some("fp_tr_1")
        );
        {
            let guard = db.chunk_vector_cache.read().unwrap();
            assert_eq!(guard.metas.len(), 2); // summary(1) + transcript(1)
        }
        let hits_tr_after_del = db
            .search_chunks_semantic_filtered(&q_tr, model_id, 0.1, None, 5)
            .unwrap();
        assert_eq!(hits_tr_after_del[0].chunk_id, "n-region#transcript#0");

        // 跨进程只读连接也同步一致
        let ro_db = IndexDb::open_read_only(&db_path, new_shared_vector_cache()).unwrap();
        let ro_hits = ro_db
            .search_chunks_semantic_filtered(&q_tr, model_id, 0.1, None, 5)
            .unwrap();
        assert_eq!(ro_hits.len(), 1);
        assert_eq!(ro_hits[0].chunk_id, "n-region#transcript#0");
    }

    #[test]
    fn search_for_ask_dedups_parents_by_effective_region_not_colliding_summary_and_notes() {
        let dir = tempdir().unwrap();
        let db = IndexDb::open(&dir.path().join("index.db")).unwrap();
        let emb = LocalLexicalEmbedder::default();
        let model_id = emb.model_id();

        let body = "分布式事务补偿机制与幂等设计细节。".repeat(80);
        let meta = make_meta("n-dedup", "分布式事务笔记", vec!["后端"]);
        db.upsert_note(&meta, &body, "h-dedup", false, &emb)
            .unwrap();

        let v = emb.embed_document("分布式事务补偿机制与幂等设计");
        // summary#0 与 notes#0 均是 source_kind="body" 且 parent_idx=0，必须互不吞掉！
        db.sync_region_chunks_diff(
            "n-dedup",
            "summary",
            model_id,
            &[ChunkInsertItem {
                chunk_id: "n-dedup#summary#0".into(),
                region: "summary".into(),
                source_kind: "body".into(),
                seq: 0,
                heading_path: "AI 纪要".into(),
                parent_idx: 0,
                parent_start: 0,
                parent_end: 150,
                child_start: 0,
                child_end: 150,
                text_hash: "hs0".into(),
                vector: v.clone(),
            }],
        )
        .unwrap();
        db.sync_region_chunks_diff(
            "n-dedup",
            "notes",
            model_id,
            &[ChunkInsertItem {
                chunk_id: "n-dedup#notes#0".into(),
                region: "notes".into(),
                source_kind: "body".into(),
                seq: 0,
                heading_path: "我的手记".into(),
                parent_idx: 0,
                parent_start: 160,
                parent_end: 360,
                child_start: 160,
                child_end: 360,
                text_hash: "hn0".into(),
                vector: v,
            }],
        )
        .unwrap();

        let cands = db
            .search_for_ask(
                "分布式事务 幂等",
                "分布式事务补偿机制与幂等设计",
                &SearchQuery::default(),
                &emb,
                None,
                10,
            )
            .unwrap();

        let note_cands: Vec<&AskRecallCandidate> =
            cands.iter().filter(|c| c.note.id == "n-dedup").collect();
        assert_eq!(
            note_cands.len(),
            2,
            "summary#0 and notes#0 must not collide on parent_idx=0"
        );
        let regions: HashSet<&str> = note_cands
            .iter()
            .map(|c| c.chunk.as_ref().unwrap().region.as_str())
            .collect();
        assert!(regions.contains("summary"));
        assert!(regions.contains("notes"));
    }

    #[test]
    fn note_embedding_hash_roundtrip_and_upsert_preserves_chunks() {
        let dir = tempdir().unwrap();
        let db = IndexDb::open(&dir.path().join("index.db")).unwrap();
        let emb = LocalLexicalEmbedder::default();
        let model_id = emb.model_id();

        let body = "长文正文内容用于验证增量保留。".repeat(120);
        let meta = make_meta("n-embhash", "整篇哈希笔记", vec!["工程"]);
        db.upsert_note(&meta, &body, "h1", false, &emb).unwrap();

        // 刚由 upsert_note 写入时无 embed_hash（返回 None）
        assert!(db
            .get_note_embedding_hash("n-embhash", model_id)
            .unwrap()
            .is_none());

        // 写入带 embed_hash 的整篇向量
        let v = emb.embed_document("整篇哈希笔记 分布式缓存策略");
        db.upsert_note_embedding_with_hash("n-embhash", model_id, &v, "sha256-doc-prefix-v1")
            .unwrap();
        assert_eq!(
            db.get_note_embedding_hash("n-embhash", model_id)
                .unwrap()
                .as_deref(),
            Some("sha256-doc-prefix-v1")
        );
        assert!(db
            .get_note_embedding_hash("n-embhash", "other-model")
            .unwrap()
            .is_none());

        // 写入子块与指纹
        db.sync_region_chunks_diff(
            "n-embhash",
            "notes",
            model_id,
            &[ChunkInsertItem {
                chunk_id: "n-embhash#notes#0".into(),
                region: "notes".into(),
                source_kind: "body".into(),
                seq: 0,
                heading_path: String::new(),
                parent_idx: 0,
                parent_start: 0,
                parent_end: 200,
                child_start: 0,
                child_end: 200,
                text_hash: "hn0".into(),
                vector: v.clone(),
            }],
        )
        .unwrap();
        db.upsert_region_fingerprint("n-embhash", "notes", model_id, "fp1")
            .unwrap();

        // skip_embedding = false 修改正文：绝不盲目清空既有 note_chunks！
        let updated_body = format!("{}\n末尾新增 11 个字。", body);
        let mut meta2 = meta.clone();
        meta2.version = 2;
        db.upsert_note_with_precomputed_vector(
            &meta2,
            &updated_body,
            "",
            "h2",
            false,
            &emb,
            None,
            false,
        )
        .unwrap();
        assert_eq!(
            db.load_note_chunks_for_region("n-embhash", "notes", model_id)
                .unwrap()
                .len(),
            1,
            "upsert_note_with_precomputed_vector(skip_embedding=false) must NOT drop existing note_chunks"
        );
        // 且覆盖了新向量但未传 embed_hash 时，旧 embed_hash 被清零防误短路
        assert!(db
            .get_note_embedding_hash("n-embhash", model_id)
            .unwrap()
            .is_none());

        // 进回收站才清理 note_chunks 与指纹
        db.upsert_note_with_precomputed_vector(
            &meta2,
            &updated_body,
            "",
            "h3",
            true,
            &emb,
            None,
            false,
        )
        .unwrap();
        assert!(db
            .load_note_chunks_for_region("n-embhash", "notes", model_id)
            .unwrap()
            .is_empty());
        assert!(db
            .get_region_fingerprint("n-embhash", "notes", model_id)
            .unwrap()
            .is_none());

        // 批量预分词重索引（replace_all_pretokenized）写入 embed_hash 后应立即支持短路读取
        db.replace_all_pretokenized(
            &[PreTokenizedBatchItem {
                meta: &meta2,
                body: &updated_body,
                transcript_text: "",
                content_hash: "h4",
                in_trash: false,
                embedding: Some(&v),
                embed_hash: "sha256-batch-reindex-v1".to_string(),
                title_tok: String::new(),
                summary_tok: String::new(),
                topics_tok: String::new(),
                tags_tok: String::new(),
                body_tok: String::new(),
            }],
            model_id,
        )
        .unwrap();
        assert_eq!(
            db.get_note_embedding_hash("n-embhash", model_id)
                .unwrap()
                .as_deref(),
            Some("sha256-batch-reindex-v1")
        );
    }

    #[test]
    fn legacy_chunk_metadata_warmup_updates_in_place_without_touching_vectors() {
        let dir = tempdir().unwrap();
        let db = IndexDb::open(&dir.path().join("index.db")).unwrap();
        let emb = LocalLexicalEmbedder::default();
        let model_id = emb.model_id();

        let body = "老库长文正文内容。".repeat(120);
        let transcript = "老库长逐字稿内容。".repeat(120);
        let meta = make_meta("n-legacy", "老库笔记", vec!["工作"]);
        db.upsert_note_with_transcript(&meta, &body, &transcript, "h-leg", false, &emb)
            .unwrap();

        let v_body = emb.embed_document("老库正文手记向量内容");
        let v_tr = emb.embed_document("老库逐字稿向量内容");

        // 插入老格式子块（region = '', text_hash = ''）
        db.replace_note_chunks(
            "n-legacy",
            model_id,
            &[
                ChunkInsertItem {
                    chunk_id: "n-legacy#c0".into(),
                    region: String::new(),
                    source_kind: "body".into(),
                    seq: 0,
                    heading_path: String::new(),
                    parent_idx: 0,
                    parent_start: 0,
                    parent_end: 200,
                    child_start: 0,
                    child_end: 200,
                    text_hash: String::new(),
                    vector: v_body.clone(),
                },
                ChunkInsertItem {
                    chunk_id: "n-legacy#t0".into(),
                    region: String::new(),
                    source_kind: "transcript".into(),
                    seq: 1,
                    heading_path: String::new(),
                    parent_idx: 0,
                    parent_start: 0,
                    parent_end: 200,
                    child_start: 0,
                    child_end: 200,
                    text_hash: String::new(),
                    vector: v_tr.clone(),
                },
            ],
            &meta.updated_at.to_rfc3339(),
        )
        .unwrap();

        // 兼容读取：未预热前按 region 加载仍可拿到老行
        let tr_legacy = db
            .load_note_chunks_for_region("n-legacy", "transcript", model_id)
            .unwrap();
        assert_eq!(tr_legacy.len(), 1);
        assert_eq!(tr_legacy[0].chunk_id, "n-legacy#t0");

        let notes_legacy = db
            .load_note_chunks_for_region("n-legacy", "notes", model_id)
            .unwrap();
        assert_eq!(notes_legacy.len(), 1);
        assert_eq!(notes_legacy[0].chunk_id, "n-legacy#c0");

        // 1. list_notes_with_legacy_chunks 识别到该老笔记
        let legacy_notes = db.list_notes_with_legacy_chunks(model_id, 10).unwrap();
        assert_eq!(legacy_notes, vec!["n-legacy".to_string()]);

        // 2. load_all_note_chunks_raw 读取全部老行并记录原向量字节
        let raw_before = db.load_all_note_chunks_raw("n-legacy", model_id).unwrap();
        assert_eq!(raw_before.len(), 2);
        let orig_body_blob = raw_before
            .iter()
            .find(|r| r.chunk_id == "n-legacy#c0")
            .unwrap()
            .vector_bytes
            .clone();
        let orig_tr_blob = raw_before
            .iter()
            .find(|r| r.chunk_id == "n-legacy#t0")
            .unwrap()
            .vector_bytes
            .clone();

        // 预热 ChunkVectorCache（此时两行 region 为空）
        db.ensure_chunk_vector_cache_loaded(model_id).unwrap();

        // 3. update_legacy_chunk_metadata 事务原地更新 region 与 text_hash，不碰向量 BLOB
        let updated = db
            .update_legacy_chunk_metadata(&[
                (
                    "n-legacy#c0".to_string(),
                    "notes".to_string(),
                    "hash_body_0".to_string(),
                ),
                (
                    "n-legacy#t0".to_string(),
                    "transcript".to_string(),
                    "hash_tr_0".to_string(),
                ),
            ])
            .unwrap();
        assert_eq!(updated, 2);

        // 预热完成后不再出现在 legacy 列表中
        assert!(db
            .list_notes_with_legacy_chunks(model_id, 10)
            .unwrap()
            .is_empty());

        // 校验向量 BLOB 字节级完全一致，且 region/text_hash 已落盘
        let raw_after = db.load_all_note_chunks_raw("n-legacy", model_id).unwrap();
        let body_row = raw_after
            .iter()
            .find(|r| r.chunk_id == "n-legacy#c0")
            .unwrap();
        assert_eq!(body_row.region, "notes");
        assert_eq!(body_row.text_hash, "hash_body_0");
        assert_eq!(body_row.vector_bytes, orig_body_blob);

        let tr_row = raw_after
            .iter()
            .find(|r| r.chunk_id == "n-legacy#t0")
            .unwrap();
        assert_eq!(tr_row.region, "transcript");
        assert_eq!(tr_row.text_hash, "hash_tr_0");
        assert_eq!(tr_row.vector_bytes, orig_tr_blob);

        // 校验常驻 ChunkVectorCache 的 region 已同步原地更新
        {
            let guard = db.chunk_vector_cache.read().unwrap();
            let reg_map: HashMap<&str, &str> = guard
                .metas
                .iter()
                .map(|m| (m.chunk_id.as_str(), m.region.as_str()))
                .collect();
            assert_eq!(reg_map.get("n-legacy#c0"), Some(&"notes"));
            assert_eq!(reg_map.get("n-legacy#t0"), Some(&"transcript"));
        }
    }

    #[test]
    fn quantized_i8_legacy_f32_coexistence_and_mrl_chunk_query_slicing() {
        use crate::embedder::{encode_vector_le, VECTOR_BLOB_MAGIC_I8};

        let tmp = tempfile::tempdir().unwrap();
        let db = IndexDb::open(&tmp.path().join("index.db")).unwrap();
        let model_id = "onnx-local:embeddinggemma-300m-q4:v1";

        let make_unit_vec = |dims: usize, seed: usize| -> Vec<f32> {
            let mut v: Vec<f32> = (0..dims)
                .map(|i| (((i * 17 + seed * 31) % 97) as f32 - 48.0) / 48.0)
                .collect();
            l2_normalize(&mut v);
            v
        };

        let doc_vec_legacy = make_unit_vec(512, 1);
        let doc_vec_new = make_unit_vec(512, 2);

        let now = Local::now();
        let make_meta = |id: &str, title: &str| NoteMeta {
            id: id.to_string(),
            title: title.to_string(),
            title_source: TitleSource::User,
            summary: title.to_string(),
            created_at: now,
            updated_at: now,
            deleted_at: None,
            version: 1,
            topics: vec!["测试".to_string()],
            topics_locked: false,
            topic_sources: BTreeMap::new(),
            tags: vec![],
            has_image: false,
            has_code: false,
            has_todo: false,
            has_link: false,
            has_audio: false,
            recordings: vec![],
            note_kind: NoteKind::Note,
        };

        let embedder = crate::embedder::LocalLexicalEmbedder::default();
        db.upsert_note_with_precomputed_vector(
            &make_meta("n-legacy-f32", "旧库 f32 笔记"),
            "legacy body",
            "",
            "h1",
            false,
            &embedder,
            None,
            true,
        )
        .unwrap();
        db.upsert_note_with_precomputed_vector(
            &make_meta("n-new-mq8", "新库 mq8 笔记"),
            "new body",
            "",
            "h2",
            false,
            &embedder,
            None,
            true,
        )
        .unwrap();

        // 1. 直接写入老库原始 f32 LE BLOB（2048 字节），再用新路径写入 MQ8\x01（520 字节）
        let legacy_blob = encode_vector_le(&doc_vec_legacy);
        assert_eq!(legacy_blob.len(), 512 * 4);
        db.conn
            .execute(
                "INSERT INTO note_embeddings (note_id, model_id, dims, vector, embed_hash, updated_at)
                 VALUES (?1, ?2, 512, ?3, 'eh1', ?4)",
                params!["n-legacy-f32", model_id, legacy_blob, now.to_rfc3339()],
            )
            .unwrap();
        db.upsert_note_embedding_with_hash("n-new-mq8", model_id, &doc_vec_new, "eh2")
            .unwrap();

        let stored_new_blob: Vec<u8> = db
            .conn
            .query_row(
                "SELECT vector FROM note_embeddings WHERE note_id = 'n-new-mq8'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(&stored_new_blob[..4], VECTOR_BLOB_MAGIC_I8);
        assert_eq!(stored_new_blob.len(), 8 + 512);

        // 强制冷加载验证 legacy f32 与新 MQ8 混合加载到 i8 矩阵
        db.invalidate_vector_cache();
        db.ensure_vector_cache_loaded(model_id).unwrap();
        {
            let guard = db.vector_cache.read().unwrap();
            assert_eq!(guard.dims, 512);
            assert_eq!(guard.ids.len(), 2);
            assert_eq!(guard.vector_memory_bytes(), 2 * (512 + 4));
        }

        // 用 doc_vec_legacy 查询应精准命中 n-legacy-f32，用 doc_vec_new 应精准命中 n-new-mq8
        let hits_legacy = db
            .run_semantic_search_with_vec(&doc_vec_legacy, model_id, 0.5, None, 5)
            .unwrap();
        assert_eq!(hits_legacy[0].0, "n-legacy-f32");
        assert!(hits_legacy[0].1 > 0.98, "sim={}", hits_legacy[0].1);

        let hits_new = db
            .run_semantic_search_with_vec(&doc_vec_new, model_id, 0.5, None, 5)
            .unwrap();
        assert_eq!(hits_new[0].0, "n-new-mq8");
        assert!(hits_new[0].1 > 0.98, "sim={}", hits_new[0].1);

        // 2. 验证 MRL 256d 子块（含老库 256d f32 与新库 256d MQ8 共存）+ 512d 查询自动切片
        let q_512 = make_unit_vec(512, 7);
        let chunk_mrl_256 = truncate_mrl_and_normalize(&q_512, 256);
        let other_mrl_256 = truncate_mrl_and_normalize(&doc_vec_new, 256);

        // 新路径写入 256d MQ8 子块（264 字节）
        db.sync_region_chunks_diff(
            "n-new-mq8",
            "notes",
            model_id,
            &[ChunkInsertItem {
                chunk_id: "n-new-mq8#c0".to_string(),
                region: "notes".to_string(),
                source_kind: "body".to_string(),
                seq: 0,
                heading_path: "目标章节".to_string(),
                parent_idx: 0,
                parent_start: 0,
                parent_end: 100,
                child_start: 0,
                child_end: 100,
                text_hash: "th_mrl_0".to_string(),
                vector: chunk_mrl_256.clone(),
            }],
        )
        .unwrap();

        // 老库直接插入 512d raw f32 LE 子块（模拟真实老库升级后与新 256d MRL 子块同模型共存）
        let _ = other_mrl_256;
        let legacy_chunk_blob = encode_vector_le(&doc_vec_new);
        assert_eq!(legacy_chunk_blob.len(), 512 * 4);
        db.conn
            .execute(
                "INSERT INTO note_chunks (
                    chunk_id, note_id, region, source_kind, seq, heading_path,
                    parent_idx, parent_start, parent_end, child_start, child_end,
                    text_hash, model_id, dims, vector, updated_at
                 ) VALUES (
                    'n-legacy-f32#c0', 'n-legacy-f32', 'notes', 'body', 0, '旧章节',
                    0, 0, 100, 0, 100, 'th_old_0', ?1, 512, ?2, ?3
                 )",
                params![model_id, legacy_chunk_blob, now.to_rfc3339()],
            )
            .unwrap();

        let stored_chunk_blob: Vec<u8> = db
            .conn
            .query_row(
                "SELECT vector FROM note_chunks WHERE chunk_id = 'n-new-mq8#c0'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(&stored_chunk_blob[..4], VECTOR_BLOB_MAGIC_I8);
        assert_eq!(stored_chunk_blob.len(), 8 + 256);

        db.invalidate_vector_cache();
        // 传入 512d 查询向量检索混合子块库，两条子块均应加载为 256d 且零丢行
        let chunk_hits = db
            .search_chunks_semantic_filtered(&q_512, model_id, 0.5, None, 5)
            .unwrap();
        {
            let cguard = db.chunk_vector_cache.read().unwrap();
            assert_eq!(cguard.dims, 256);
            assert_eq!(cguard.metas.len(), 2);
            assert_eq!(cguard.vector_memory_bytes(), 2 * (256 + 4));
        }
        assert!(!chunk_hits.is_empty());
        assert_eq!(chunk_hits[0].chunk_id, "n-new-mq8#c0");
        assert!(chunk_hits[0].sim > 0.98, "mrl chunk sim={}", chunk_hits[0].sim);

        // 查询老库 512d 子块（加载时已自动按 MRL 截断至 256d），同样应精准命中
        let legacy_chunk_hits = db
            .search_chunks_semantic_filtered(&doc_vec_new, model_id, 0.5, None, 5)
            .unwrap();
        assert!(!legacy_chunk_hits.is_empty());
        assert_eq!(legacy_chunk_hits[0].chunk_id, "n-legacy-f32#c0");
        assert!(
            legacy_chunk_hits[0].sim > 0.98,
            "legacy 512d->256d mrl chunk sim={}",
            legacy_chunk_hits[0].sim
        );
    }
}
