use std::collections::HashMap;

use crate::tokenizer::tokenize_vec;

/// 可插拔的向量化接口：
/// - 默认本地轻量词项兜底 (`LocalLexicalEmbedder`)
/// - 后续可直接挂载 `fastembed-rs` (`EmbeddingGemma300MQ4` / `BGESmallZHV15` / `Qwen3Embedding06B`)
/// - 或外部 OpenAI 兼容 / Ollama HTTP Embedding
pub trait Embedder: Send + Sync {
    fn model_id(&self) -> &str;
    fn dims(&self) -> usize;
    fn embed_document(&self, text: &str) -> Vec<f32>;
    fn embed_query(&self, query: &str) -> Vec<f32> {
        self.embed_document(query)
    }

    /// 安全向量化（文档）：底层模型加载或推理失败时返回 `None`，
    /// 避免把降级词项向量或全零向量错误地写入带有语义模型 ID 的索引表。
    fn try_embed_document(&self, text: &str) -> Option<Vec<f32>> {
        let v = self.embed_document(text);
        if is_valid_vector(&v) {
            Some(v)
        } else {
            None
        }
    }

    /// 安全向量化（查询）：失败时返回 `None`，由调用方优雅跳过语义召回。
    fn try_embed_query(&self, query: &str) -> Option<Vec<f32>> {
        let v = self.embed_query(query);
        if is_valid_vector(&v) {
            Some(v)
        } else {
            None
        }
    }

    /// 批量安全向量化（文档）：默认逐条调用 `try_embed_document`，
    /// 本地 ONNX 与远端 HTTP 模型应重写以启用批处理吞吐优化。
    fn try_embed_documents_batch(&self, texts: &[String]) -> Vec<Option<Vec<f32>>> {
        texts.iter().map(|t| self.try_embed_document(t)).collect()
    }

    /// 是否为远端网络 HTTP Embedding（新建笔记时据此走本地无阻塞落盘 + 后台异步补算）
    fn is_remote(&self) -> bool {
        false
    }

    /// 主动释放底层推理引擎内存（供端侧内存协调器在重负载前卸载闲置模型）
    fn force_unload(&self) {}

    /// 是否为真实稠密语义向量模型（ONNX / HTTP Embedding）；
    /// 稠密向量与词项哈希的余弦分布不同，系统据此自动调整检索与聚类阈值。
    fn is_dense_semantic(&self) -> bool {
        false
    }

    /// 若底层模型支持 Matryoshka (MRL) 前缀截断，返回长文子块推荐截断维度（如 EmbeddingGemma-300M -> Some(256)）；
    /// 不支持 MRL 的模型返回 `None`，子块保留全维度以免损失召回。
    fn chunk_mrl_dims(&self) -> Option<usize> {
        None
    }

    fn clustering_threshold(&self) -> f64 {
        if self.is_dense_semantic() {
            0.62
        } else {
            0.19
        }
    }

    fn semantic_search_threshold(&self) -> f64 {
        if self.is_dense_semantic() {
            0.42
        } else {
            0.14
        }
    }

    fn related_threshold(&self) -> f64 {
        if self.is_dense_semantic() {
            0.60
        } else {
            0.18
        }
    }

    fn topic_infer_threshold(&self) -> f64 {
        if self.is_dense_semantic() {
            0.56
        } else {
            0.22
        }
    }
}

/// 零外部权重依赖的本地 256 维 L2 归一化特征哈希向量器：
/// 结合中文 jieba 词项 + 2-gram 字符特征，保证无模型下载时即可离线计算笔记相似度与原型归类。
#[derive(Debug, Clone)]
pub struct LocalLexicalEmbedder {
    dims: usize,
}

impl Default for LocalLexicalEmbedder {
    fn default() -> Self {
        Self { dims: 512 }
    }
}

impl LocalLexicalEmbedder {
    pub fn new(dims: usize) -> Self {
        Self { dims: dims.max(32) }
    }

    fn hash_feature(feat: &str) -> (u64, f32) {
        // FNV-1a 64-bit hash
        let mut h: u64 = 0xcbf29ce484222325;
        for b in feat.as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
        (h, sign)
    }
}

impl Embedder for LocalLexicalEmbedder {
    fn model_id(&self) -> &str {
        "local-lexical-hash-v1"
    }

    fn dims(&self) -> usize {
        self.dims
    }

    fn embed_document(&self, text: &str) -> Vec<f32> {
        let mut vec = vec![0.0f32; self.dims];
        let tokens = tokenize_vec(text, true);
        if tokens.is_empty() {
            return vec;
        }

        // 先统计词频并用 sublinear TF (1 + ln(tf)) 防单个高频词拉歪向量
        let mut tf: HashMap<&str, usize> = HashMap::new();
        for tok in &tokens {
            if tok.chars().count() == 1
                && matches!(
                    tok.as_str(),
                    "的" | "了" | "是" | "在" | "和" | "与" | "我" | "你" | "他" | "这" | "那" | "有" | "不" | "就" | "都" | "也" | "很" | "要" | "一" | "个"
                )
            {
                continue;
            }
            *tf.entry(tok.as_str()).or_insert(0) += 1;
        }

        for (tok, count) in tf {
            let (h, sign) = Self::hash_feature(tok);
            let idx = (h as usize) % self.dims;
            let base = if tok.chars().count() >= 2 { 1.4 } else { 0.5 };
            let sublinear = 1.0 + (count as f32).ln();
            vec[idx] += base * sublinear * sign;
        }

        // 中文字符 2-gram 轻量辅助（去重后加权，防止稀释主词项）
        let cjk_chars: Vec<char> = text
            .chars()
            .filter(|c| ('\u{4e00}'..='\u{9fff}').contains(c))
            .collect();
        let mut seen_c2 = std::collections::HashSet::new();
        for win in cjk_chars.windows(2) {
            let mut s = String::with_capacity(8);
            s.push(win[0]);
            s.push(win[1]);
            if seen_c2.insert(s.clone()) {
                let (h, sign) = Self::hash_feature(&format!("c2:{}", s));
                let idx = (h as usize) % self.dims;
                vec[idx] += 0.22 * sign;
            }
        }

        l2_normalize(&mut vec);
        vec
    }
}

pub fn is_valid_vector(vec: &[f32]) -> bool {
    !vec.is_empty()
        && vec.iter().all(|v| v.is_finite())
        && vec.iter().any(|v| v.abs() > 1e-8)
}

pub fn l2_normalize(vec: &mut [f32]) {
    if vec.iter().any(|v| !v.is_finite()) {
        vec.fill(0.0);
        return;
    }
    let norm_sq: f64 = vec.iter().map(|&v| (v as f64) * (v as f64)).sum();
    if norm_sq.is_finite() && norm_sq > 1e-12 {
        let inv_norm = 1.0 / norm_sq.sqrt();
        for v in vec.iter_mut() {
            *v = ((*v as f64) * inv_norm) as f32;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn dot_product_neon(a: &[f32], b: &[f32]) -> f64 {
    use std::arch::aarch64::{vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32};

    let len = a.len();
    let mut i = 0usize;
    unsafe {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut acc2 = vdupq_n_f32(0.0);
        let mut acc3 = vdupq_n_f32(0.0);

        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        while i + 16 <= len {
            let va0 = vld1q_f32(a_ptr.add(i));
            let vb0 = vld1q_f32(b_ptr.add(i));
            let va1 = vld1q_f32(a_ptr.add(i + 4));
            let vb1 = vld1q_f32(b_ptr.add(i + 4));
            let va2 = vld1q_f32(a_ptr.add(i + 8));
            let vb2 = vld1q_f32(b_ptr.add(i + 8));
            let va3 = vld1q_f32(a_ptr.add(i + 12));
            let vb3 = vld1q_f32(b_ptr.add(i + 12));

            acc0 = vfmaq_f32(acc0, va0, vb0);
            acc1 = vfmaq_f32(acc1, va1, vb1);
            acc2 = vfmaq_f32(acc2, va2, vb2);
            acc3 = vfmaq_f32(acc3, va3, vb3);
            i += 16;
        }

        while i + 4 <= len {
            let va = vld1q_f32(a_ptr.add(i));
            let vb = vld1q_f32(b_ptr.add(i));
            acc0 = vfmaq_f32(acc0, va, vb);
            i += 4;
        }

        let sum_vec = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
        let mut total = vaddvq_f32(sum_vec) as f64;
        while i < len {
            total += (*a.get_unchecked(i) as f64) * (*b.get_unchecked(i) as f64);
            i += 1;
        }
        total
    }
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
#[inline]
fn dot_product_scalar_unrolled(a: &[f32], b: &[f32]) -> f64 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut s4 = 0.0f32;
    let mut s5 = 0.0f32;
    let mut s6 = 0.0f32;
    let mut s7 = 0.0f32;

    let mut a_chunks = a.chunks_exact(8);
    let mut b_chunks = b.chunks_exact(8);
    for (ac, bc) in a_chunks.by_ref().zip(b_chunks.by_ref()) {
        s0 += ac[0] * bc[0];
        s1 += ac[1] * bc[1];
        s2 += ac[2] * bc[2];
        s3 += ac[3] * bc[3];
        s4 += ac[4] * bc[4];
        s5 += ac[5] * bc[5];
        s6 += ac[6] * bc[6];
        s7 += ac[7] * bc[7];
    }
    let mut sum = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    for (&x, &y) in a_chunks.remainder().iter().zip(b_chunks.remainder().iter()) {
        sum += x * y;
    }
    sum as f64
}

/// 已 L2 归一化向量的高速纯点积（Apple Silicon / aarch64 走显式 4 路 NEON SIMD，其他架构走 8 路展开）
#[inline]
pub fn dot_product(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    #[cfg(target_arch = "aarch64")]
    {
        dot_product_neon(a, b)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        dot_product_scalar_unrolled(a, b)
    }
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return 0.0;
        }
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if !dot.is_finite() || !na.is_finite() || !nb.is_finite() || na <= 1e-12 || nb <= 1e-12 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

/// 对称标量量化 `i8` 向量 BLOB 魔数头（`MQ8\x01` + 4B `f32` LE scale + `dims`B `i8` payload）
pub const VECTOR_BLOB_MAGIC_I8: [u8; 4] = *b"MQ8\x01";

/// 将已归一化向量按 MRL 前缀维度截断并重新 L2 归一化（不满足截断条件时原样克隆返回）
pub fn truncate_mrl_and_normalize(vec: &[f32], target_dims: usize) -> Vec<f32> {
    if target_dims == 0 || vec.len() <= target_dims {
        return vec.to_vec();
    }
    let mut out = vec[..target_dims].to_vec();
    l2_normalize(&mut out);
    out
}

/// 对称标量量化：将 `f32` 向量直接追加写入扁平 `i8` 缓冲区，返回行级反量化系数 `scale = max_abs / 127.0`
#[inline]
pub fn quantize_vector_i8_into(vec: &[f32], out: &mut Vec<i8>) -> f32 {
    let mut max_abs = 0.0f32;
    for &v in vec {
        if v.is_finite() {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
    }
    out.reserve(vec.len());
    if max_abs <= 1e-12 {
        out.resize(out.len() + vec.len(), 0);
        return 0.0;
    }
    let scale = max_abs / 127.0;
    let inv_scale = 127.0 / max_abs;
    for &v in vec {
        let q = if v.is_finite() {
            (v * inv_scale).round().clamp(-127.0, 127.0) as i8
        } else {
            0
        };
        out.push(q);
    }
    scale
}

/// 对称标量量化：`f32` 向量 -> `(Vec<i8>, scale)`
#[inline]
pub fn quantize_vector_i8(vec: &[f32]) -> (Vec<i8>, f32) {
    let mut out = Vec::with_capacity(vec.len());
    let scale = quantize_vector_i8_into(vec, &mut out);
    (out, scale)
}

/// 反量化：`(&[i8], scale)` -> `Vec<f32>`
#[inline]
pub fn dequantize_vector_i8(q: &[i8], scale: f32) -> Vec<f32> {
    if scale == 0.0 || !scale.is_finite() {
        return vec![0.0; q.len()];
    }
    q.iter().map(|&v| (v as f32) * scale).collect()
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn dot_product_i8_neon(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::aarch64::{
        vaddq_s32, vaddvq_s32, vdupq_n_s32, vget_low_s8, vld1q_s8, vmull_high_s8, vmull_s8,
        vpadalq_s16,
    };

    let len = a.len();
    let mut i = 0usize;
    unsafe {
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        while i + 32 <= len {
            let va0 = vld1q_s8(a_ptr.add(i));
            let vb0 = vld1q_s8(b_ptr.add(i));
            let va1 = vld1q_s8(a_ptr.add(i + 16));
            let vb1 = vld1q_s8(b_ptr.add(i + 16));

            let p0_lo = vmull_s8(vget_low_s8(va0), vget_low_s8(vb0));
            let p0_hi = vmull_high_s8(va0, vb0);
            let p1_lo = vmull_s8(vget_low_s8(va1), vget_low_s8(vb1));
            let p1_hi = vmull_high_s8(va1, vb1);

            acc0 = vpadalq_s16(acc0, p0_lo);
            acc0 = vpadalq_s16(acc0, p0_hi);
            acc1 = vpadalq_s16(acc1, p1_lo);
            acc1 = vpadalq_s16(acc1, p1_hi);
            i += 32;
        }

        while i + 16 <= len {
            let va = vld1q_s8(a_ptr.add(i));
            let vb = vld1q_s8(b_ptr.add(i));
            let p_lo = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
            let p_hi = vmull_high_s8(va, vb);
            acc0 = vpadalq_s16(acc0, p_lo);
            acc0 = vpadalq_s16(acc0, p_hi);
            i += 16;
        }

        let mut total = vaddvq_s32(vaddq_s32(acc0, acc1));
        while i < len {
            total += (*a.get_unchecked(i) as i32) * (*b.get_unchecked(i) as i32);
            i += 1;
        }
        total
    }
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
#[inline]
fn dot_product_i8_scalar_unrolled(a: &[i8], b: &[i8]) -> i32 {
    let mut s0 = 0i32;
    let mut s1 = 0i32;
    let mut s2 = 0i32;
    let mut s3 = 0i32;
    let mut s4 = 0i32;
    let mut s5 = 0i32;
    let mut s6 = 0i32;
    let mut s7 = 0i32;

    let mut a_chunks = a.chunks_exact(8);
    let mut b_chunks = b.chunks_exact(8);
    for (ac, bc) in a_chunks.by_ref().zip(b_chunks.by_ref()) {
        s0 += (ac[0] as i32) * (bc[0] as i32);
        s1 += (ac[1] as i32) * (bc[1] as i32);
        s2 += (ac[2] as i32) * (bc[2] as i32);
        s3 += (ac[3] as i32) * (bc[3] as i32);
        s4 += (ac[4] as i32) * (bc[4] as i32);
        s5 += (ac[5] as i32) * (bc[5] as i32);
        s6 += (ac[6] as i32) * (bc[6] as i32);
        s7 += (ac[7] as i32) * (bc[7] as i32);
    }
    let mut sum = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    for (&x, &y) in a_chunks.remainder().iter().zip(b_chunks.remainder().iter()) {
        sum += (x as i32) * (y as i32);
    }
    sum
}

/// 量化 `i8` 向量高速点积（Apple Silicon / aarch64 走 baseline NEON 32B/iter，其他架构走 8 路展开）
#[inline]
pub fn dot_product_i8(a: &[i8], b: &[i8]) -> i32 {
    if a.len() != b.len() || a.is_empty() {
        return 0;
    }
    #[cfg(target_arch = "aarch64")]
    {
        dot_product_i8_neon(a, b)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        dot_product_i8_scalar_unrolled(a, b)
    }
}

/// 量化 `i8` 向量带缩放系数余弦点积
#[inline]
pub fn dot_product_i8_scaled(a: &[i8], a_scale: f32, b: &[i8], b_scale: f32) -> f64 {
    if a_scale == 0.0 || b_scale == 0.0 {
        return 0.0;
    }
    (dot_product_i8(a, b) as f64) * (a_scale as f64) * (b_scale as f64)
}

pub fn encode_vector_le(vec: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vec.len() * 4);
    for &v in vec {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

/// 编码为自描述 `i8` 标量量化 BLOB（体积约为 `f32` LE 的 1/4）
pub fn encode_vector_i8(vec: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(8 + vec.len());
    bytes.extend_from_slice(&VECTOR_BLOB_MAGIC_I8);
    let mut max_abs = 0.0f32;
    for &v in vec {
        if v.is_finite() {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
    }
    if max_abs <= 1e-12 {
        bytes.extend_from_slice(&0.0f32.to_le_bytes());
        bytes.resize(8 + vec.len(), 0);
        return bytes;
    }
    let scale = max_abs / 127.0;
    let inv_scale = 127.0 / max_abs;
    bytes.extend_from_slice(&scale.to_le_bytes());
    for &v in vec {
        let q = if v.is_finite() {
            (v * inv_scale).round().clamp(-127.0, 127.0) as i8
        } else {
            0
        };
        bytes.push(q as u8);
    }
    bytes
}

/// 自动识别新格式 `MQ8\x01` 与旧格式原始 `f32` LE BLOB，零中间分配直写扁平 `i8` 缓存矩阵
pub fn decode_vector_i8_into(
    bytes: &[u8],
    expected_dims: Option<usize>,
    out_q: &mut Vec<i8>,
) -> Option<(usize, f32)> {
    if bytes.len() >= 8 && bytes[..4] == VECTOR_BLOB_MAGIC_I8 {
        let dims = bytes.len() - 8;
        if dims == 0 || expected_dims.is_some_and(|e| e != dims) {
            return None;
        }
        let scale = f32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if !scale.is_finite() || scale < 0.0 {
            return None;
        }
        out_q.reserve(dims);
        for &b in &bytes[8..] {
            out_q.push(b as i8);
        }
        return Some((dims, scale));
    }
    if bytes.is_empty() || bytes.len() % 4 != 0 {
        return None;
    }
    let dims = bytes.len() / 4;
    if dims == 0 || expected_dims.is_some_and(|e| e != dims) {
        return None;
    }
    let mut max_abs = 0.0f32;
    for chunk in bytes.chunks_exact(4) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if v.is_finite() {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
    }
    out_q.reserve(dims);
    if max_abs <= 1e-12 {
        out_q.resize(out_q.len() + dims, 0);
        return Some((dims, 0.0));
    }
    let scale = max_abs / 127.0;
    let inv_scale = 127.0 / max_abs;
    for chunk in bytes.chunks_exact(4) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let q = if v.is_finite() {
            (v * inv_scale).round().clamp(-127.0, 127.0) as i8
        } else {
            0
        };
        out_q.push(q);
    }
    Some((dims, scale))
}

/// 兼容老库高维向量与新库 MRL 低维子块混存的 `i8` 解码入口：
/// - 维度完全匹配时走 `decode_vector_i8_into` 零分配快路径；
/// - 若行向量维度大于 `target_dims`（如老库 512d `f32` 子块与新库 256d MRL 子块同库共存），
///   自动按 MRL 切片前缀并重新 L2 归一化后量化直写，确保零丢行、零重算。
pub fn decode_vector_i8_mrl_into(
    bytes: &[u8],
    target_dims: Option<usize>,
    out_q: &mut Vec<i8>,
) -> Option<(usize, f32)> {
    if let Some(res) = decode_vector_i8_into(bytes, target_dims, out_q) {
        return Some(res);
    }
    let td = target_dims.filter(|&d| d > 0)?;
    let vec = decode_vector_le(bytes);
    if vec.len() <= td {
        return None;
    }
    let truncated = truncate_mrl_and_normalize(&vec, td);
    let scale = quantize_vector_i8_into(&truncated, out_q);
    Some((td, scale))
}

/// 自动兼容读取新格式 `MQ8\x01` 与旧格式原始 `f32` LE 向量 BLOB
pub fn decode_vector_le(bytes: &[u8]) -> Vec<f32> {
    if bytes.len() >= 8 && bytes[..4] == VECTOR_BLOB_MAGIC_I8 {
        let scale = f32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let payload = &bytes[8..];
        if !scale.is_finite() || scale <= 0.0 {
            return vec![0.0; payload.len()];
        }
        return payload.iter().map(|&b| ((b as i8) as f32) * scale).collect();
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    out
}

/// Reciprocal Rank Fusion (RRF)：把关键词排名与向量语义排名无量纲融合
pub fn rrf_fuse(keyword_ids: &[String], semantic_ids: &[String], k: f64) -> Vec<(String, f64)> {
    let mut scores: HashMap<String, f64> = HashMap::new();
    for (rank, id) in keyword_ids.iter().enumerate() {
        *scores.entry(id.clone()).or_insert(0.0) += 1.0 / (k + (rank as f64) + 1.0);
    }
    for (rank, id) in semantic_ids.iter().enumerate() {
        *scores.entry(id.clone()).or_insert(0.0) += 0.85 / (k + (rank as f64) + 1.0);
    }
    let mut pairs: Vec<(String, f64)> = scores.into_iter().collect();
    pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    pairs
}

/// 置信度门控混合融合（Confidence-Gated Hybrid Fusion）：
/// 融合关键词路（BM25 分数与排名）与语义路（余弦相似度与排名）：
/// 1. 双路共命中给予强保底加成（Consensus Boost），稳定排在最前列；
/// 2. 高相似度语义命中给予强保底，避免跨词同义高相关内容被弱关键词单路挤出；
/// 3. 单路低分擦边噪声（低 BM25 弱词项或刚过阈值的边缘语义命中）施加门控衰减。
pub fn hybrid_fuse_gated(
    keyword_ranked: &[(String, f64)],
    semantic_ranked: &[(String, f64)],
    is_dense_semantic: bool,
    k: f64,
) -> Vec<(String, f64)> {
    if keyword_ranked.is_empty() && semantic_ranked.is_empty() {
        return Vec::new();
    }

    let k = k.max(1.0);
    let unit = 1.0 / (k + 1.0);

    // 区分稠密语义模型（ONNX / HTTP）与词项哈希模型的余弦分布门控区间
    let (low_gate, high_floor, ceil, sem_base_weight) = if is_dense_semantic {
        (0.48_f64, 0.62_f64, 0.88_f64, 0.95_f64)
    } else {
        (0.20_f64, 0.36_f64, 0.65_f64, 0.80_f64)
    };

    let kw_max = keyword_ranked
        .iter()
        .map(|(_, sc)| if sc.is_finite() { sc.max(0.0) } else { 0.0 })
        .fold(0.0_f64, f64::max)
        .max(1e-6);

    // 每个候选收集关键词与语义双路信号：(rank, raw_score, rrf, confidence)
    struct ChannelSignals {
        kw: Option<(usize, f64, f64, f64)>,
        sem: Option<(usize, f64, f64, f64)>,
    }

    let mut signals: HashMap<&str, ChannelSignals> =
        HashMap::with_capacity(keyword_ranked.len() + semantic_ranked.len());

    for (rank, (id, raw_bm25)) in keyword_ranked.iter().enumerate() {
        let bm25 = if raw_bm25.is_finite() {
            raw_bm25.max(0.0)
        } else {
            0.0
        };
        let kw_rrf = 1.0 / (k + (rank as f64) + 1.0);
        let kw_rel = (bm25 / kw_max).clamp(0.0, 1.0);
        let kw_abs = bm25 / (bm25 + 2.0);
        let kw_conf = (0.55 * kw_rel + 0.45 * kw_abs).clamp(0.0, 1.0);
        let entry = signals.entry(id.as_str()).or_insert(ChannelSignals {
            kw: None,
            sem: None,
        });
        if entry.kw.is_none() {
            entry.kw = Some((rank, bm25, kw_rrf, kw_conf));
        }
    }

    for (rank, (id, raw_sim)) in semantic_ranked.iter().enumerate() {
        let sim = if raw_sim.is_finite() { *raw_sim } else { 0.0 };
        let sem_rrf = sem_base_weight / (k + (rank as f64) + 1.0);
        let sem_floor = (low_gate - 0.10).max(0.0);
        let sem_conf = ((sim - sem_floor) / (ceil - sem_floor).max(0.05)).clamp(0.0, 1.0);
        let entry = signals.entry(id.as_str()).or_insert(ChannelSignals {
            kw: None,
            sem: None,
        });
        if entry.sem.is_none() {
            entry.sem = Some((rank, sim, sem_rrf, sem_conf));
        }
    }

    let mut pairs: Vec<(String, f64)> = Vec::with_capacity(signals.len());
    for (id, sig) in signals {
        let score = match (sig.kw, sig.sem) {
            // 双路共命中：RRF 累加 + 强保底共识加成 + 高语义额外加权
            (Some((_, _, kw_rrf, kw_conf)), Some((_, sim, sem_rrf, sem_conf))) => {
                let consensus_bonus = unit * (0.55 + 0.35 * kw_conf + 0.35 * sem_conf);
                let high_sem_extra = if sim >= high_floor {
                    let excess = ((sim - high_floor) / (ceil - high_floor).max(0.05)).clamp(0.0, 1.0);
                    unit * 0.25 * excess
                } else {
                    0.0
                };
                kw_rrf + sem_rrf + consensus_bonus + high_sem_extra
            }
            // 仅关键词单路命中：强命中保持高权，低分擦边噪声门控衰减
            (Some((rank, bm25, kw_rrf, kw_conf)), None) => {
                let kw_rel = (bm25 / kw_max).clamp(0.0, 1.0);
                if kw_conf < 0.30 || (rank >= 10 && kw_rel < 0.25) {
                    let gate = 0.40 + 0.45 * (kw_conf / 0.30).clamp(0.0, 1.0);
                    kw_rrf * gate
                } else {
                    kw_rrf * (0.95 + 0.40 * kw_conf)
                }
            }
            // 仅语义单路命中：高相似度强保底，低分擦边噪声抑制
            (None, Some((_, sim, sem_rrf, _))) => {
                if sim >= high_floor {
                    let excess =
                        ((sim - high_floor) / (ceil - high_floor).max(0.05)).clamp(0.0, 1.0);
                    sem_rrf + unit * (0.28 + 0.42 * excess)
                } else if sim < low_gate {
                    let floor = (low_gate - 0.12).max(0.0);
                    let ratio = ((sim - floor) / (low_gate - floor).max(0.05)).clamp(0.15, 1.0);
                    sem_rrf * 0.40 * ratio
                } else {
                    let t = ((sim - low_gate) / (high_floor - low_gate).max(0.01)).clamp(0.0, 1.0);
                    sem_rrf * (0.68 + 0.38 * t)
                }
            }
            (None, None) => 0.0,
        };
        pairs.push((id.to_string(), score));
    }

    pairs.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexical_embedder_clusters_similar_notes() {
        let emb = LocalLexicalEmbedder::default();
        let v1 = emb.embed_document("Rust SQLite FTS5 中文搜索索引优化");
        let v2 = emb.embed_document("使用 SQLite FTS5 做本地笔记全文搜索");
        let v3 = emb.embed_document("周末去超市买牛奶鸡蛋和苹果");
        assert!(cosine_similarity(&v1, &v2) > cosine_similarity(&v1, &v3));
    }

    #[test]
    fn dot_product_matches_cosine_for_normalized_vectors() {
        let emb = LocalLexicalEmbedder::default();
        let v1 = emb.embed_document("Rust SQLite FTS5 中文搜索索引优化");
        let v2 = emb.embed_document("使用 SQLite FTS5 做本地笔记全文搜索");
        let dot = dot_product(&v1, &v2);
        let cos = cosine_similarity(&v1, &v2);
        assert!((dot - cos).abs() < 1e-5, "dot={} cos={}", dot, cos);
        assert_eq!(dot_product(&[], &[]), 0.0);
        assert_eq!(dot_product(&[1.0, 2.0], &[1.0]), 0.0);
        // 含非 4 倍数余数元素
        assert!((dot_product(&[1.0, 2.0, 3.0, 4.0, 5.0], &[2.0, 3.0, 4.0, 5.0, 6.0]) - 70.0).abs() < 1e-5);
    }

    #[test]
    fn default_embedder_batch_and_flags() {
        let emb = LocalLexicalEmbedder::default();
        assert!(!emb.is_remote());
        emb.force_unload();
        let texts = vec![
            "第一篇笔记内容".to_string(),
            "".to_string(),
            "第二篇笔记内容".to_string(),
        ];
        let batch = emb.try_embed_documents_batch(&texts);
        assert_eq!(batch.len(), 3);
        assert!(batch[0].is_some());
        assert!(batch[1].is_none());
        assert!(batch[2].is_some());
        assert_eq!(batch[0], emb.try_embed_document(&texts[0]));
        assert_eq!(batch[2], emb.try_embed_document(&texts[2]));
    }

    #[test]
    fn rejects_nan_inf_and_prevents_l2_overflow() {
        assert!(!is_valid_vector(&[]));
        assert!(!is_valid_vector(&[0.0, 0.0, 0.0]));
        assert!(!is_valid_vector(&[1.0, f32::NAN, 0.5]));
        assert!(!is_valid_vector(&[1.0, f32::INFINITY, 0.5]));
        assert!(!is_valid_vector(&[1.0, f32::NEG_INFINITY, 0.5]));
        assert!(is_valid_vector(&[0.0, 1e-4, 0.0]));

        // 含 NaN / Inf 的向量应被清零拒绝，不再静默保留
        let mut with_nan = vec![1.0, f32::NAN, 2.0];
        l2_normalize(&mut with_nan);
        assert!(with_nan.iter().all(|&v| v == 0.0));
        assert!(!is_valid_vector(&with_nan));

        let mut with_inf = vec![1.0, f32::INFINITY, 2.0];
        l2_normalize(&mut with_inf);
        assert!(with_inf.iter().all(|&v| v == 0.0));
        assert!(!is_valid_vector(&with_inf));

        // 超大 f32（> 1e19）平方在 f32 下会溢出，f64 累加应正确归一化
        let mut huge = vec![3e20_f32, 4e20_f32, 0.0];
        l2_normalize(&mut huge);
        assert!(is_valid_vector(&huge));
        assert!((huge[0] - 0.6).abs() < 1e-5);
        assert!((huge[1] - 0.8).abs() < 1e-5);
    }

    #[test]
    fn dot_product_simd_matches_scalar_across_lengths() {
        for len in [1usize, 3, 4, 7, 8, 15, 16, 17, 31, 64, 512, 1024] {
            let mut a: Vec<f32> = (0..len)
                .map(|i| ((i as f32 * 0.37).sin()) * 0.5)
                .collect();
            let mut b: Vec<f32> = (0..len)
                .map(|i| ((i as f32 * 0.73).cos()) * 0.5)
                .collect();
            l2_normalize(&mut a);
            l2_normalize(&mut b);

            let simd = dot_product(&a, &b);
            let scalar = dot_product_scalar_unrolled(&a, &b);
            let ref_f64: f64 = a
                .iter()
                .zip(b.iter())
                .map(|(&x, &y)| (x as f64) * (y as f64))
                .sum();
            assert!(
                (simd - ref_f64).abs() < 1e-5,
                "len={} simd={} ref={}",
                len,
                simd,
                ref_f64
            );
            assert!(
                (scalar - ref_f64).abs() < 1e-5,
                "len={} scalar={} ref={}",
                len,
                scalar,
                ref_f64
            );
        }
    }

    #[test]
    fn hybrid_fuse_gated_rewards_consensus_and_high_dense_and_suppresses_noise() {
        // 场景：稠密语义检索下，双路共命中 > 高相似度稠密语义强保底 > 弱关键词单路擦边 > 低相似度单路噪声
        let kw = vec![
            ("kw_strong".to_string(), 9.5),
            ("both_mid".to_string(), 4.2),
            ("kw_weak_noise".to_string(), 0.25),
        ];
        let sem = vec![
            ("sem_high".to_string(), 0.82),
            ("both_mid".to_string(), 0.66),
            ("sem_edge_noise".to_string(), 0.43),
        ];

        let fused = hybrid_fuse_gated(&kw, &sem, true, 60.0);
        let pos = |id: &str| fused.iter().position(|(x, _)| x == id).unwrap();
        let score = |id: &str| fused.iter().find(|(x, _)| x == id).unwrap().1;

        // 1. 双路共命中稳居第一
        assert_eq!(fused[0].0, "both_mid");
        // 2. 高相似度稠密语义强保底显著压过弱关键词单路擦边与边缘语义噪声
        assert!(
            score("sem_high") > score("kw_weak_noise"),
            "sem_high={} kw_weak_noise={}",
            score("sem_high"),
            score("kw_weak_noise")
        );
        assert!(
            score("sem_high") > score("sem_edge_noise"),
            "sem_high={} sem_edge_noise={}",
            score("sem_high"),
            score("sem_edge_noise")
        );
        // 3. 强关键词单路显著压过低分语义边缘噪声
        assert!(
            pos("kw_strong") < pos("sem_edge_noise"),
            "kw_strong should rank above sem_edge_noise: {:?}",
            fused
        );
        // 4. 边缘语义噪声排在末尾
        assert_eq!(fused.last().unwrap().0, "sem_edge_noise");
    }

    #[test]
    fn hybrid_fuse_gated_handles_empty_and_lexical_mode() {
        assert!(hybrid_fuse_gated(&[], &[], true, 60.0).is_empty());

        let kw = vec![("n1".to_string(), 3.0)];
        let sem = vec![
            ("n2".to_string(), 0.48), // lexical 强语义保底 (>= 0.36)
            ("n3".to_string(), 0.15), // lexical 擦边噪声 (< 0.20)
        ];
        let fused = hybrid_fuse_gated(&kw, &sem, false, 60.0);
        let score = |id: &str| fused.iter().find(|(x, _)| x == id).unwrap().1;
        assert!(score("n2") > score("n3"));
        assert!(score("n1") > score("n3"));
    }

    #[test]
    fn scalar_quantization_i8_roundtrip_and_simd_dot_accuracy() {
        for &dims in &[7usize, 16, 31, 64, 256, 512, 768] {
            let mut a: Vec<f32> = (0..dims)
                .map(|i| ((i as f32 * 0.37).sin() * 0.7) + ((i as f32 * 0.11).cos() * 0.3))
                .collect();
            let mut b: Vec<f32> = (0..dims)
                .map(|i| ((i as f32 * 0.23).cos() * 0.8) - ((i as f32 * 0.17).sin() * 0.2))
                .collect();
            l2_normalize(&mut a);
            l2_normalize(&mut b);

            let exact_dot = dot_product(&a, &b);
            let (qa, sa) = quantize_vector_i8(&a);
            let (qb, sb) = quantize_vector_i8(&b);

            assert_eq!(
                dot_product_i8(&qa, &qb),
                dot_product_i8_scalar_unrolled(&qa, &qb),
                "SIMD and scalar i8 dot_product must match bit-for-bit at dims={}",
                dims
            );

            let approx_dot = dot_product_i8_scaled(&qa, sa, &qb, sb);
            assert!(
                (exact_dot - approx_dot).abs() < 0.015,
                "dims={}: exact={} approx={} diff={}",
                dims,
                exact_dot,
                approx_dot,
                (exact_dot - approx_dot).abs()
            );

            // 验证自描述 MQ8 BLOB 编解码与体积压缩
            let blob_i8 = encode_vector_i8(&a);
            assert_eq!(blob_i8.len(), 8 + dims);
            let decoded_f32 = decode_vector_le(&blob_i8);
            assert_eq!(decoded_f32.len(), dims);
            assert!(
                (dot_product(&a, &decoded_f32) - 1.0).abs() < 0.01,
                "round-trip cosine should stay > 0.99"
            );

            // 验证直写 i8 缓存路径同时兼容新格式 MQ8 与旧格式原始 f32 LE
            let mut q_from_new = Vec::new();
            let (d_new, s_new) = decode_vector_i8_into(&blob_i8, Some(dims), &mut q_from_new)
                .expect("decode MQ8");
            assert_eq!(d_new, dims);
            assert_eq!(q_from_new, qa);
            assert!((s_new - sa).abs() < 1e-7);

            let blob_legacy = encode_vector_le(&a);
            let mut q_from_legacy = Vec::new();
            let (d_leg, s_leg) = decode_vector_i8_into(&blob_legacy, Some(dims), &mut q_from_legacy)
                .expect("decode legacy f32 LE");
            assert_eq!(d_leg, dims);
            assert_eq!(q_from_legacy, qa);
            assert!((s_leg - sa).abs() < 1e-7);
        }
    }

    #[test]
    fn truncate_mrl_and_normalize_produces_unit_prefix() {
        let mut v: Vec<f32> = (0..512).map(|i| ((i as f32) * 0.19).sin()).collect();
        l2_normalize(&mut v);
        let mrl = truncate_mrl_and_normalize(&v, 256);
        assert_eq!(mrl.len(), 256);
        let norm: f32 = mrl.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
        // 维度不大于目标时原样保留
        assert_eq!(truncate_mrl_and_normalize(&mrl, 512).len(), 256);
    }
}
