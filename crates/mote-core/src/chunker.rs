use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::storage::sha256_hex;

/// 触发父子分层切块的长笔记字符数阈值（正文字符数 + 逐字稿字符数严格大于该值才切块；短笔记零切块）
pub const LONG_NOTE_CHUNK_THRESHOLD_CHARS: usize = 1200;

/// 三区硬隔离分区常量：AI 摘要区（位于 `<!-- mote:summary:start --> ... <!-- mote:summary:end -->` 内）
pub const REGION_SUMMARY: &str = "summary";
/// 三区硬隔离分区常量：用户手记区（正文除去 AI 摘要区外的其余内容）
pub const REGION_NOTES: &str = "notes";
/// 三区硬隔离分区常量：会议录音逐字稿区
pub const REGION_TRANSCRIPT: &str = "transcript";

const SUMMARY_START_MARKER: &str = "<!-- mote:summary:start -->";
const SUMMARY_END_MARKER: &str = "<!-- mote:summary:end -->";

const PARENT_MIN_ANCHOR_CHARS: usize = 700;
const PARENT_TARGET_CHARS: usize = 1200;
const PARENT_MAX_CHARS: usize = 1500;
const PARENT_ANCHOR_MODULUS: u64 = 4;
const CHILD_TARGET_CHARS: usize = 420;
const CHILD_MIN_BREAK_CHARS: usize = 300;
const CHILD_MAX_CHARS: usize = 500;
const CHILD_OVERLAP_CHARS: usize = 70;
const SHORT_HEADING_MERGE_MAX_CHARS: usize = 60;
const DOC_EMBED_TRANSCRIPT_EXCERPT_CHARS: usize = 1500;
const CONTEXT_SLIDE_WINDOW_CHARS: usize = 300;
const CONTEXT_SLIDE_STEP_CHARS: usize = 220;
const SNIPPET_MAX_CHARS: usize = 160;

/// 正文双区（AI 摘要 / 我的手记）结构与规范化指纹摘要。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BodyRegionsSummary {
    /// AI 摘要分区规范化内容的 SHA-256（为空时为空串）
    pub summary_fingerprint: String,
    /// 用户手记分区规范化内容的 SHA-256（为空时为空串）
    pub notes_fingerprint: String,
    /// AI 摘要分区是否包含非空实质内容
    pub has_summary: bool,
    /// 用户手记分区是否包含非空实质内容
    pub has_notes: bool,
}

/// 长笔记父子分层切块描述（用于子块向量索引与父块回溯）。
///
/// 所有 `parent_start`、`parent_end`、`child_start`、`child_end` 均为相对于对应源文本
///（`source_kind == "body"` 时相对于完整 `body`，`source_kind == "transcript"` 时相对于完整 `transcript`）
/// 的 **UTF-8 字符偏移 `[start, end)`**。
/// 还原原文时统一使用 [`slice_chars`]，保证多字节中文/Emoji 零越界、零 panic。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NoteChunkSpec {
    /// 稳定唯一的分区局部子块 ID，格式：`<note_id>#<region>#<local_seq>`
    pub chunk_id: String,
    /// 三区硬隔离分区：`"summary"` | `"notes"` | `"transcript"`
    pub region: String,
    /// 子块来源（严格保留兼容语义）：`"body"` | `"transcript"`
    pub source_kind: String,
    /// 分区内局部递增子块序号（每个 `region` 内从 `0` 开始独立编号）
    pub seq: usize,
    /// 所属 Markdown 标题路径（如 `"架构评审 > 索引设计"`；无标题或逐字稿为空串）
    pub heading_path: String,
    /// 分区内局部递增父块索引（每个 `region` 内从 `0` 开始独立编号）
    pub parent_idx: usize,
    /// 父块在源文本中的起始 UTF-8 字符偏移（含）
    pub parent_start: usize,
    /// 父块在源文本中的结束 UTF-8 字符偏移（不含）
    pub parent_end: usize,
    /// 子块在源文本中的起始 UTF-8 字符偏移（含）
    pub child_start: usize,
    /// 子块在源文本中的结束 UTF-8 字符偏移（不含）
    pub child_end: usize,
    /// 用于向量编码的子块文本（决策 A1 标题解耦：仅保留 `[heading_path]`，不拼入 `title` 与 `topics`）
    pub embed_text: String,
}

/// 动态窗口上下文提取结果（供无子块回退或长文精排后注入 LLM 上下文与生成引用卡片）
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtractedContext {
    /// 提取出的高相关上下文文本（总字符数严格 ≤ `max_chars`）
    pub text: String,
    /// 主命中来源：`"body"` | `"transcript"`
    pub source_kind: String,
    /// 主命中段落所属 Markdown 标题路径（若存在）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heading_path: Option<String>,
    /// 主命中点附近的紧凑引用摘要
    pub snippet: String,
}

/// 将 UTF-8 字符偏移转换为精确字节偏移；若超出文本总字符数则返回 `text.len()`。
pub fn char_offset_to_byte(text: &str, char_idx: usize) -> usize {
    if char_idx == 0 {
        return 0;
    }
    text.char_indices()
        .nth(char_idx)
        .map(|(byte_idx, _)| byte_idx)
        .unwrap_or(text.len())
}

/// 按 UTF-8 字符偏移 `[start, end)` 安全截取字符串切片。
///
/// 越界自动夹紧到 `0..text.chars().count()`，当 `start >= end` 时返回 `""`，绝不 panic。
pub fn slice_chars(text: &str, start: usize, end: usize) -> &str {
    if start >= end || text.is_empty() {
        return "";
    }
    let mut start_byte = None;
    let mut end_byte = text.len();
    for (ci, (bi, _)) in text.char_indices().enumerate() {
        if ci == start {
            start_byte = Some(bi);
        }
        if ci == end {
            end_byte = bi;
            break;
        }
    }
    match start_byte {
        Some(sb) if sb < end_byte => &text[sb..end_byte],
        _ => "",
    }
}

/// 辅助结构：预计算的字符数组 + 每字符对应字节偏移，保证长文 O(N) 切块与 O(1) 切片定位
struct CharIndex<'a> {
    text: &'a str,
    chars: Vec<char>,
    /// 长度 = chars.len() + 1，offsets[i] 为第 i 个字符的字节起点，offsets[len] = text.len()
    byte_offsets: Vec<usize>,
}

impl<'a> CharIndex<'a> {
    fn new(text: &'a str) -> Self {
        let mut chars = Vec::new();
        let mut byte_offsets = Vec::new();
        for (bi, ch) in text.char_indices() {
            byte_offsets.push(bi);
            chars.push(ch);
        }
        byte_offsets.push(text.len());
        Self {
            text,
            chars,
            byte_offsets,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.chars.len()
    }

    #[inline]
    fn slice(&self, start: usize, end: usize) -> &'a str {
        let s = start.min(self.chars.len());
        let e = end.min(self.chars.len());
        if s >= e {
            return "";
        }
        &self.text[self.byte_offsets[s]..self.byte_offsets[e]]
    }

    /// 裁剪区间两端空白，返回精确的非空白 `[trimmed_start, trimmed_end)`
    fn trim_span(&self, mut start: usize, mut end: usize) -> Option<(usize, usize)> {
        end = end.min(self.chars.len());
        start = start.min(end);
        while start < end && self.chars[start].is_whitespace() {
            start += 1;
        }
        while end > start && self.chars[end - 1].is_whitespace() {
            end -= 1;
        }
        if start < end {
            Some((start, end))
        } else {
            None
        }
    }
}

#[derive(Debug, Clone)]
struct LineSpan {
    /// 行起点字符偏移（含）
    start: usize,
    /// 行终点字符偏移（不含换行符）
    end: usize,
    /// 含尾随换行符的终点字符偏移
    end_with_nl: usize,
}

fn scan_lines_in_range(ci: &CharIndex<'_>, start: usize, end: usize) -> Vec<LineSpan> {
    let mut lines = Vec::new();
    let n = end.min(ci.len());
    let mut i = start.min(n);
    while i < n {
        let line_start = i;
        while i < n && ci.chars[i] != '\n' {
            i += 1;
        }
        let mut line_end = i;
        if line_end > line_start && ci.chars[line_end - 1] == '\r' {
            line_end -= 1;
        }
        let end_with_nl = if i < n && ci.chars[i] == '\n' {
            i += 1;
            i
        } else {
            i
        };
        lines.push(LineSpan {
            start: line_start,
            end: line_end,
            end_with_nl,
        });
    }
    lines
}

fn scan_lines(ci: &CharIndex<'_>) -> Vec<LineSpan> {
    scan_lines_in_range(ci, 0, ci.len())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FenceState {
    ch: char,
    len: usize,
}

/// CommonMark 围栏代码块状态机（严格对齐 `apps/desktop/src/lib/noteSections.ts`）：
/// - 开始围栏：0~3 空格缩进 + 连续 ≥3 个 `` ` `` 或 `~`（反引号围栏 info string 中不能再含 `` ` ``）；
/// - 结束围栏：0~3 空格缩进 + 连续 ≥起始长度的同字符 + 仅允许尾随空格/制表符。
fn update_fence_state(line: &str, fence: Option<FenceState>) -> Option<FenceState> {
    let leading_spaces = line.bytes().take_while(|&b| b == b' ').count();
    if leading_spaces > 3 {
        return fence;
    }
    let after_spaces = &line[leading_spaces..];
    let first = match after_spaces.as_bytes().first().copied() {
        Some(b'`') => '`',
        Some(b'~') => '~',
        _ => return fence,
    };
    let run_len = after_spaces
        .bytes()
        .take_while(|&b| b == first as u8)
        .count();
    if run_len < 3 {
        return fence;
    }
    let rest = &after_spaces[run_len..];

    match fence {
        None => {
            if first == '`' && rest.contains('`') {
                return None;
            }
            Some(FenceState {
                ch: first,
                len: run_len,
            })
        }
        Some(active) => {
            if active.ch == first
                && run_len >= active.len
                && rest.bytes().all(|b| b == b' ' || b == b'\t')
            {
                None
            } else {
                Some(active)
            }
        }
    }
}

#[inline]
fn is_standalone_summary_marker(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed == SUMMARY_START_MARKER || trimmed == SUMMARY_END_MARKER
}

struct ParsedBodyRegions {
    summary_spans: Vec<(usize, usize)>,
    notes_spans: Vec<(usize, usize)>,
    summary_norm: String,
    notes_norm: String,
}

/// 收集指定行范围内的非标记连续字符区间与规范化文本（跳过代码块外独占一行的残留 summary 标记）。
fn collect_region_slice_without_markers(
    ci: &CharIndex<'_>,
    lines: &[LineSpan],
) -> (Vec<(usize, usize)>, String) {
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut norm_lines: Vec<&str> = Vec::with_capacity(lines.len());
    let mut fence: Option<FenceState> = None;
    let mut cur_start: Option<usize> = None;
    let mut cur_end: usize = 0;

    for line in lines {
        let raw_line = ci.slice(line.start, line.end);
        let next_fence = update_fence_state(raw_line, fence);
        let in_or_toggle_fence = fence.is_some() || next_fence != fence;
        fence = next_fence;

        if !in_or_toggle_fence && is_standalone_summary_marker(raw_line) {
            if let Some(cs) = cur_start.take() {
                if let Some(trimmed) = ci.trim_span(cs, cur_end) {
                    spans.push(trimmed);
                }
            }
            continue;
        }

        if cur_start.is_none() {
            cur_start = Some(line.start);
        }
        cur_end = line.end_with_nl;
        norm_lines.push(raw_line);
    }

    if let Some(cs) = cur_start {
        if let Some(trimmed) = ci.trim_span(cs, cur_end) {
            spans.push(trimmed);
        }
    }

    let joined = norm_lines.join("\n");
    let edge_trimmed = joined.trim_matches('\n');
    let norm = if edge_trimmed.trim().is_empty() {
        String::new()
    } else {
        edge_trimmed.to_string()
    };

    (spans, norm)
}

/// 按与 `apps/desktop/src/lib/noteSections.ts` 完全对齐的规则拆分正文为 `summary` 与 `notes` 两区：
/// - 跳过围栏代码块（`` ``` `` / `~~~`）内部内容；
/// - 仅识别代码块外独占一行的成对 `<!-- mote:summary:start -->` 与 `<!-- mote:summary:end -->`；
/// - 剥离注释标记行本身不进入任何分区区间与向量文本；
/// - 无成对标记时保守退化为整篇 `notes`，绝不丢字。
fn parse_body_regions(ci: &CharIndex<'_>) -> ParsedBodyRegions {
    let lines = scan_lines(ci);
    if lines.is_empty() {
        return ParsedBodyRegions {
            summary_spans: Vec::new(),
            notes_spans: Vec::new(),
            summary_norm: String::new(),
            notes_norm: String::new(),
        };
    }

    let mut fence: Option<FenceState> = None;
    let mut start_line_idx: Option<usize> = None;
    let mut end_line_idx: Option<usize> = None;

    for (i, line) in lines.iter().enumerate() {
        let raw_line = ci.slice(line.start, line.end);
        let next_fence = update_fence_state(raw_line, fence);
        if fence.is_some() || next_fence != fence {
            fence = next_fence;
            continue;
        }
        let trimmed = raw_line.trim();
        if start_line_idx.is_none() {
            if trimmed == SUMMARY_START_MARKER {
                start_line_idx = Some(i);
            }
        } else if trimmed == SUMMARY_END_MARKER {
            end_line_idx = Some(i);
            break;
        }
    }

    let (Some(start_idx), Some(end_idx)) = (start_line_idx, end_line_idx) else {
        let (notes_spans, notes_norm) = collect_region_slice_without_markers(ci, &lines);
        return ParsedBodyRegions {
            summary_spans: Vec::new(),
            notes_spans,
            summary_norm: String::new(),
            notes_norm: notes_norm.trim().to_string(),
        };
    };

    let (summary_spans, summary_norm_raw) =
        collect_region_slice_without_markers(ci, &lines[start_idx + 1..end_idx]);
    let (before_spans, before_norm) =
        collect_region_slice_without_markers(ci, &lines[..start_idx]);
    let (after_spans, after_norm) =
        collect_region_slice_without_markers(ci, &lines[end_idx + 1..]);

    let mut notes_spans = before_spans;
    notes_spans.extend(after_spans);

    let notes_norm = match (before_norm.is_empty(), after_norm.is_empty()) {
        (false, false) => format!("{}\n\n{}", before_norm.trim(), after_norm.trim()),
        (false, true) => before_norm.trim().to_string(),
        (true, false) => after_norm.trim().to_string(),
        (true, true) => String::new(),
    };

    ParsedBodyRegions {
        summary_spans,
        notes_spans,
        summary_norm: summary_norm_raw.trim().to_string(),
        notes_norm,
    }
}

/// 检视正文的 `summary` 与 `notes` 双区状态及规范化内容 SHA-256 指纹。
///
/// 某分区无实质内容时，对应 `has_*` 为 `false` 且指纹为空串 `""`。
pub fn inspect_body_regions(body: &str) -> BodyRegionsSummary {
    let ci = CharIndex::new(body);
    let parsed = parse_body_regions(&ci);
    let has_summary = !parsed.summary_norm.is_empty();
    let has_notes = !parsed.notes_norm.is_empty();
    BodyRegionsSummary {
        summary_fingerprint: if has_summary {
            sha256_hex(&parsed.summary_norm)
        } else {
            String::new()
        },
        notes_fingerprint: if has_notes {
            sha256_hex(&parsed.notes_norm)
        } else {
            String::new()
        },
        has_summary,
        has_notes,
    }
}

/// 解析标准 Markdown ATX 标题（`#` ~ `######` 后跟空白），返回 `(level, heading_text)`
fn parse_markdown_heading(line: &str) -> Option<(usize, String)> {
    let trimmed_start = line.trim_start_matches(' ');
    // 超过 3 空格缩进为代码块而非标题
    if line.len() - trimmed_start.len() > 3 {
        return None;
    }
    let hashes = trimmed_start.bytes().take_while(|&b| b == b'#').count();
    if !(1..=6).contains(&hashes) {
        return None;
    }
    let rest = &trimmed_start[hashes..];
    if !rest.is_empty() && !rest.starts_with(' ') && !rest.starts_with('\t') {
        return None;
    }
    let title = rest.trim().trim_end_matches('#').trim();
    if title.is_empty() {
        return None;
    }
    Some((hashes, title.to_string()))
}

#[derive(Debug, Clone)]
struct SectionBlock {
    heading_path: String,
    start: usize,
    end: usize,
}

/// 在 `[range_start, range_end)` 区间内按 Markdown 标题切分为逻辑章节，
/// 代码块内的 `#` 不会被误判为标题；所有输出偏移均相对于完整 `ci`。
fn split_markdown_sections_in_range(
    ci: &CharIndex<'_>,
    range_start: usize,
    range_end: usize,
) -> Vec<SectionBlock> {
    let lines = scan_lines_in_range(ci, range_start, range_end);
    if lines.is_empty() {
        return Vec::new();
    }

    let mut sections: Vec<SectionBlock> = Vec::new();
    let mut heading_stack: Vec<(usize, String)> = Vec::new();
    let mut current_heading_path = String::new();
    let mut current_start: Option<usize> = None;
    let mut current_end: usize = 0;
    let mut active_fence: Option<FenceState> = None;

    for line in &lines {
        let raw_line = ci.slice(line.start, line.end);
        let next_fence = update_fence_state(raw_line, active_fence);
        let in_or_toggle_fence = active_fence.is_some() || next_fence != active_fence;
        active_fence = next_fence;

        if !in_or_toggle_fence {
            if let Some((level, heading_text)) = parse_markdown_heading(raw_line) {
                if let Some(cs) = current_start {
                    if let Some((ts, te)) = ci.trim_span(cs, current_end) {
                        sections.push(SectionBlock {
                            heading_path: current_heading_path.clone(),
                            start: ts,
                            end: te,
                        });
                    }
                }
                while heading_stack
                    .last()
                    .map(|(l, _)| *l >= level)
                    .unwrap_or(false)
                {
                    heading_stack.pop();
                }
                heading_stack.push((level, heading_text));
                current_heading_path = heading_stack
                    .iter()
                    .map(|(_, t)| t.as_str())
                    .collect::<Vec<_>>()
                    .join(" > ");
                current_start = Some(line.start);
                current_end = line.end_with_nl;
                continue;
            }
        }

        if current_start.is_none() {
            if !raw_line.trim().is_empty() {
                current_start = Some(line.start);
                current_end = line.end_with_nl;
            }
        } else {
            current_end = line.end_with_nl;
        }
    }

    if let Some(cs) = current_start {
        if let Some((ts, te)) = ci.trim_span(cs, current_end) {
            sections.push(SectionBlock {
                heading_path: current_heading_path,
                start: ts,
                end: te,
            });
        }
    }

    sections
}

/// 按 Markdown 标题切分完整正文为逻辑章节，代码块内的 `#` 不会被误判为标题
fn split_markdown_sections(ci: &CharIndex<'_>) -> Vec<SectionBlock> {
    split_markdown_sections_in_range(ci, 0, ci.len())
}

/// 在 `[start, end)` 区间内按空行切分自然段落（返回非空白 `[para_start, para_end)`）
fn split_blank_line_paragraphs(ci: &CharIndex<'_>, start: usize, end: usize) -> Vec<(usize, usize)> {
    let mut paras = Vec::new();
    let mut i = start;
    let mut para_start: Option<usize> = None;
    let mut para_end = start;

    while i < end {
        let line_start = i;
        while i < end && ci.chars[i] != '\n' {
            i += 1;
        }
        let line_end = if i > line_start && ci.chars[i - 1] == '\r' {
            i - 1
        } else {
            i
        };
        let next_i = if i < end && ci.chars[i] == '\n' {
            i + 1
        } else {
            i
        };
        let is_blank = ci.slice(line_start, line_end).trim().is_empty();
        if is_blank {
            if let Some(ps) = para_start.take() {
                if let Some(trimmed) = ci.trim_span(ps, para_end) {
                    paras.push(trimmed);
                }
            }
        } else {
            if para_start.is_none() {
                para_start = Some(line_start);
            }
            para_end = line_end;
        }
        i = next_i;
    }

    if let Some(ps) = para_start {
        if let Some(trimmed) = ci.trim_span(ps, para_end) {
            paras.push(trimmed);
        }
    }

    paras
}

/// 在 `[start, end)` 区间内按单换行切分非空行（适用于逐字稿或单段超长文本）
fn split_non_empty_lines(ci: &CharIndex<'_>, start: usize, end: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut i = start;
    while i < end {
        let line_start = i;
        while i < end && ci.chars[i] != '\n' {
            i += 1;
        }
        let line_end = if i > line_start && ci.chars[i - 1] == '\r' {
            i - 1
        } else {
            i
        };
        let next_i = if i < end && ci.chars[i] == '\n' {
            i + 1
        } else {
            i
        };
        if let Some(trimmed) = ci.trim_span(line_start, line_end) {
            out.push(trimmed);
        }
        i = next_i;
    }
    out
}

/// 寻找 `[window_start, window_end]` 范围内靠近 `preferred` 的自然句/段断句位置（返回断句后的结束偏移）
fn find_natural_break(
    ci: &CharIndex<'_>,
    min_pos: usize,
    preferred: usize,
    max_pos: usize,
) -> usize {
    let hard_max = max_pos.min(ci.len());
    let hard_min = min_pos.min(hard_max);
    if hard_max <= hard_min {
        return hard_max;
    }

    let mut best_pos: Option<(u8, usize, usize)> = None; // (priority, dist, pos)

    let consider = |best: &mut Option<(u8, usize, usize)>, priority: u8, pos: usize| {
        if pos < hard_min || pos > hard_max {
            return;
        }
        let dist = pos.abs_diff(preferred);
        let replace = match *best {
            None => true,
            Some((bp, bd, _)) => priority > bp || (priority == bp && dist < bd),
        };
        if replace {
            *best = Some((priority, dist, pos));
        }
    };

    for idx in hard_min..hard_max {
        let ch = ci.chars[idx];
        let after = idx + 1;
        if ch == '\n' {
            // 空行优先级最高
            if idx + 1 < ci.len() && ci.chars[idx + 1] == '\n' {
                consider(&mut best_pos, 4, after);
            } else {
                consider(&mut best_pos, 3, after);
            }
        } else if matches!(ch, '。' | '！' | '？' | '；') {
            consider(&mut best_pos, 3, after);
        } else if matches!(ch, '.' | '!' | '?' | ';') {
            // 英文句末标点要求后接空白或到达上界，避免在 `v2.0` / `example.com` 中间切断
            let next_ok = after >= ci.len() || ci.chars[after].is_whitespace();
            if next_ok {
                consider(&mut best_pos, 3, after);
            }
        } else if matches!(ch, '，' | ',' | '、' | '：' | ':') {
            consider(&mut best_pos, 2, after);
        } else if ch.is_whitespace() {
            consider(&mut best_pos, 1, after);
        }
    }

    if let Some((_, _, pos)) = best_pos {
        return pos;
    }

    // 兜底：若目标处处于英文单词中间，尽量向左微调避开腰斩 ASCII 单词
    let mut fallback = preferred.clamp(hard_min, hard_max);
    if fallback < ci.len() && fallback > hard_min {
        let mut cursor = fallback;
        let back_limit = fallback.saturating_sub(24).max(hard_min);
        while cursor > back_limit
            && ci.chars[cursor - 1].is_ascii_alphanumeric()
            && ci.chars[cursor].is_ascii_alphanumeric()
        {
            cursor -= 1;
        }
        if cursor > back_limit {
            fallback = cursor;
        }
    }
    fallback
}

/// 轻量确定性段落内容哈希（FNV-1a 64-bit + SplitMix64 雪崩混合，跨平台/跨版本完全稳定），
/// 用于无标题超长段流与逐字稿的 Content-Defined Chunking (CDC) 父块 Re-sync 锚点判定。
#[inline]
fn deterministic_paragraph_hash(text: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in text.trim().as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

#[inline]
fn is_parent_anchor_paragraph(text: &str) -> bool {
    deterministic_paragraph_hash(text) % PARENT_ANCHOR_MODULUS == 0
}

/// 将任意区间 `[start, end)` 按抗漂移 CDC 规则切分为多个连续不重叠父块区间：
/// - 在 `[700, 1500]` 字符窗口内遇到确定性段落内容 hash 锚点即切父块，超过 1500 强制切；
/// - 切分决策仅依赖当前父块与当前段落内容，不依赖后文总长度，确保开头/中间插入后 1~2 个父块内自动 Re-sync，
///   尾部追加时前面已有父块 100% 稳定。
fn split_span_into_parent_ranges(
    ci: &CharIndex<'_>,
    start: usize,
    end: usize,
    prefer_blank_lines: bool,
) -> Vec<(usize, usize)> {
    let Some((ts, te)) = ci.trim_span(start, end) else {
        return Vec::new();
    };
    if te - ts <= PARENT_MIN_ANCHOR_CHARS {
        return vec![(ts, te)];
    }

    // 先按空行或单行切分为原子段
    let units = if prefer_blank_lines {
        let paras = split_blank_line_paragraphs(ci, ts, te);
        if paras.len() > 1 {
            paras
        } else {
            split_non_empty_lines(ci, ts, te)
        }
    } else {
        split_non_empty_lines(ci, ts, te)
    };

    // 将单个仍然超过 PARENT_MAX_CHARS 的超长段按句边界细分
    let mut atomic: Vec<(usize, usize)> = Vec::new();
    for (us, ue) in units {
        if ue - us <= PARENT_MAX_CHARS {
            atomic.push((us, ue));
        } else {
            let mut cur = us;
            while cur < ue {
                if ue - cur <= PARENT_MAX_CHARS {
                    if let Some(trimmed) = ci.trim_span(cur, ue) {
                        atomic.push(trimmed);
                    }
                    break;
                }
                let cut = find_natural_break(
                    ci,
                    cur + (PARENT_TARGET_CHARS * 2 / 3),
                    cur + PARENT_TARGET_CHARS,
                    (cur + PARENT_MAX_CHARS).min(ue),
                );
                let safe_cut = if cut <= cur {
                    (cur + PARENT_TARGET_CHARS).min(ue)
                } else {
                    cut
                };
                if let Some(trimmed) = ci.trim_span(cur, safe_cut) {
                    atomic.push(trimmed);
                }
                cur = safe_cut;
            }
        }
    }

    let mut parents: Vec<(usize, usize)> = Vec::new();
    let mut cur_start: Option<usize> = None;
    let mut cur_end: usize = 0;

    for (us, ue) in atomic {
        match cur_start {
            None => {
                cur_start = Some(us);
                cur_end = ue;
            }
            Some(cs) => {
                let cur_len = cur_end.saturating_sub(cs);
                let merged_len = ue.saturating_sub(cs);
                let hit_anchor = cur_len >= PARENT_MIN_ANCHOR_CHARS
                    && is_parent_anchor_paragraph(ci.slice(us, ue));
                if merged_len > PARENT_MAX_CHARS || hit_anchor {
                    if let Some(trimmed) = ci.trim_span(cs, cur_end) {
                        parents.push(trimmed);
                    }
                    cur_start = Some(us);
                    cur_end = ue;
                } else {
                    cur_end = ue;
                }
            }
        }
    }

    if let Some(cs) = cur_start {
        if let Some(trimmed) = ci.trim_span(cs, cur_end) {
            parents.push(trimmed);
        }
    }

    parents
}

/// 仅对单个超长自然段（> `CHILD_MAX_CHARS` = 500 字）内部按句边界拆分，并保留段内 70 字 overlap。
fn split_oversized_paragraph_with_overlap(
    ci: &CharIndex<'_>,
    seg_start: usize,
    seg_end: usize,
) -> Vec<(usize, usize)> {
    let Some((ps, pe)) = ci.trim_span(seg_start, seg_end) else {
        return Vec::new();
    };
    if pe - ps <= CHILD_MAX_CHARS {
        return vec![(ps, pe)];
    }

    let mut children: Vec<(usize, usize)> = Vec::new();
    let mut cur = ps;

    while cur < pe {
        // 跳过前导空白
        while cur < pe && ci.chars[cur].is_whitespace() {
            cur += 1;
        }
        if cur >= pe {
            break;
        }
        let remaining = pe - cur;
        if remaining <= CHILD_MAX_CHARS {
            if let Some(trimmed) = ci.trim_span(cur, pe) {
                children.push(trimmed);
            }
            break;
        }

        let min_pos = (cur + CHILD_MIN_BREAK_CHARS).min(pe);
        let preferred = (cur + CHILD_TARGET_CHARS).min(pe);
        let max_pos = (cur + CHILD_MAX_CHARS).min(pe);
        let mut end = find_natural_break(ci, min_pos, preferred, max_pos);
        if end <= cur {
            end = preferred.max(cur + 1).min(pe);
        }

        // 若尾段非常短（≤ 120 字符）且合并后不超过 580，直接并入当前子块避免尾部碎片
        if pe - end <= 120 && pe - cur <= CHILD_MAX_CHARS + 80 {
            end = pe;
        }

        if let Some(trimmed) = ci.trim_span(cur, end) {
            children.push(trimmed);
        }

        if end >= pe {
            break;
        }

        // 计算下一个子块的段内 overlap 起点，严格保证向前推进避免死循环
        let raw_next = end.saturating_sub(CHILD_OVERLAP_CHARS).max(cur + 1);
        let mut next = raw_next;
        // 避免从 ASCII 单词中间起切
        if next > cur + 1 && next < end {
            let mut probe = next;
            let limit = (next + 16).min(end);
            if ci.chars[probe - 1].is_ascii_alphanumeric() && ci.chars[probe].is_ascii_alphanumeric()
            {
                while probe < limit && ci.chars[probe].is_ascii_alphanumeric() {
                    probe += 1;
                }
                if probe < end {
                    next = probe;
                }
            }
        }
        if next <= cur {
            next = end;
        }
        cur = next;
    }

    children
}

/// 在单个父块 `[parent_start, parent_end)` 内切分子块（抗漂移二级规则）：
/// - 短自然段贪心聚合至 `<= CHILD_MAX_CHARS`（500 字）避免碎片爆炸；
/// - 相邻独立自然段之间**严格不做跨段 70 字 overlap**；
/// - 仅当单个超长自然段（> 500 字）内部拆分时保留 70 字 overlap。
fn split_parent_into_children(
    ci: &CharIndex<'_>,
    parent_start: usize,
    parent_end: usize,
    prefer_blank_lines: bool,
) -> Vec<(usize, usize)> {
    let Some((ps, pe)) = ci.trim_span(parent_start, parent_end) else {
        return Vec::new();
    };
    if pe - ps <= CHILD_MAX_CHARS {
        return vec![(ps, pe)];
    }

    let units = if prefer_blank_lines {
        let paras = split_blank_line_paragraphs(ci, ps, pe);
        if paras.len() > 1 {
            paras
        } else {
            let lines = split_non_empty_lines(ci, ps, pe);
            if lines.len() > 1 {
                lines
            } else {
                return split_oversized_paragraph_with_overlap(ci, ps, pe);
            }
        }
    } else {
        let lines = split_non_empty_lines(ci, ps, pe);
        if lines.len() > 1 {
            lines
        } else {
            return split_oversized_paragraph_with_overlap(ci, ps, pe);
        }
    };

    let mut children: Vec<(usize, usize)> = Vec::new();
    let mut cur_start: Option<usize> = None;
    let mut cur_end: usize = 0;

    for (us, ue) in units {
        let unit_len = ue.saturating_sub(us);
        if unit_len > CHILD_MAX_CHARS {
            if let Some(cs) = cur_start.take() {
                // 若此前仅累积了一行极短的 Markdown 章节标题，直接并入超长段首部，避免产出无语义的孤立标题碎片
                if cur_end.saturating_sub(cs) <= SHORT_HEADING_MERGE_MAX_CHARS
                    && parse_markdown_heading(ci.slice(cs, cur_end).trim()).is_some()
                {
                    children.extend(split_oversized_paragraph_with_overlap(ci, cs, ue));
                    continue;
                }
                if let Some(trimmed) = ci.trim_span(cs, cur_end) {
                    children.push(trimmed);
                }
            }
            children.extend(split_oversized_paragraph_with_overlap(ci, us, ue));
            continue;
        }

        match cur_start {
            None => {
                cur_start = Some(us);
                cur_end = ue;
            }
            Some(cs) => {
                let merged_len = ue.saturating_sub(cs);
                if merged_len <= CHILD_MAX_CHARS {
                    cur_end = ue;
                } else {
                    if let Some(trimmed) = ci.trim_span(cs, cur_end) {
                        children.push(trimmed);
                    }
                    cur_start = Some(us);
                    cur_end = ue;
                }
            }
        }
    }

    if let Some(cs) = cur_start {
        if let Some(trimmed) = ci.trim_span(cs, cur_end) {
            children.push(trimmed);
        }
    }

    children
}

/// 构造用于向量编码的子块文本（决策 A1 标题解耦）：
/// - 统一不再拼入笔记 `title`（标题已由 FTS5 强加权与整篇向量覆盖），确保修改笔记标题时 0 子块失效；
/// - 仅在 `heading_path` 非空时前置 `[heading_path]\n`，**严禁拼入 `topics`**。
pub fn format_chunk_embed_text(heading_path: &str, child_text: &str) -> String {
    let clean_heading = heading_path.trim();
    if clean_heading.is_empty() {
        child_text.to_string()
    } else {
        format!("[{}]\n{}", clean_heading, child_text)
    }
}

/// 计算整篇文档向量输入的有效前缀 SHA-256（决策 B1）：
///
/// 拼接规范与 `index::build_embed_text` / `vault.rs` 完全一致：
/// - `title_part`：当 `title` 非空且未被 `body` 包含时取 `title`，否则取 `""`（占位自动标题由调用方传 `""`）；
/// - `transcript_excerpt`：当 `transcript.trim()` 非空时至多取前 1500 个 UTF-8 字符；
/// - 拼接格式：`"{title_part}\n{tags.join(\" \")}\n{body}\n{transcript_excerpt}"`，再与 `try_embed_document` 一致做 `trim()`；
/// - 空文本返回 `""`；当 `max_effective_chars > 0` 时仅截取有效前 `max_effective_chars` 个 UTF-8 字符算 SHA-256，
///   使超出模型上下文窗口的尾部修改实现 0 推理短路；`max_effective_chars == 0` 表示不截断。
pub fn compute_doc_embed_input_hash(
    title: &str,
    tags: &[String],
    body: &str,
    transcript: &str,
    max_effective_chars: usize,
) -> String {
    let title_part = if !title.is_empty() && !body.contains(title) {
        title
    } else {
        ""
    };
    let tags_joined = tags.join(" ");
    let transcript_has_content = !transcript.trim().is_empty();

    // 流式等价于 `format!("{title_part}\n{tags_joined}\n{body}\n{transcript_excerpt}").trim()`
    // 并截取前 `max_effective_chars` 个字符，避免大文档不必要的全量内存分配。
    let mut effective = String::new();
    let mut started = false;
    let mut collected_chars = 0usize;
    let mut reached_limit = false;
    let mut has_non_ws_after_limit = false;

    let mut feed_char = |ch: char| -> bool {
        if !started {
            if ch.is_whitespace() {
                return true;
            }
            started = true;
        }
        if max_effective_chars > 0 && collected_chars >= max_effective_chars {
            reached_limit = true;
            if !ch.is_whitespace() {
                has_non_ws_after_limit = true;
                return false; // 确认截断点之后仍有实质内容，可立即早退
            }
            return true;
        }
        effective.push(ch);
        collected_chars += 1;
        true
    };

    'outer: {
        for ch in title_part.chars() {
            if !feed_char(ch) {
                break 'outer;
            }
        }
        if !feed_char('\n') {
            break 'outer;
        }
        for ch in tags_joined.chars() {
            if !feed_char(ch) {
                break 'outer;
            }
        }
        if !feed_char('\n') {
            break 'outer;
        }
        for ch in body.chars() {
            if !feed_char(ch) {
                break 'outer;
            }
        }
        if !feed_char('\n') {
            break 'outer;
        }
        if transcript_has_content {
            for ch in transcript.chars().take(DOC_EMBED_TRANSCRIPT_EXCERPT_CHARS) {
                if !feed_char(ch) {
                    break 'outer;
                }
            }
        }
    }

    if !started {
        return String::new();
    }

    let final_slice = if reached_limit && has_non_ws_after_limit {
        effective.as_str()
    } else {
        effective.trim_end()
    };
    if final_slice.is_empty() {
        return String::new();
    }
    sha256_hex(final_slice)
}

fn build_body_spans_chunks(
    note_id: &str,
    body_ci: &CharIndex<'_>,
    region: &str,
    spans: &[(usize, usize)],
) -> Vec<NoteChunkSpec> {
    let mut specs: Vec<NoteChunkSpec> = Vec::new();
    let mut local_seq = 0usize;
    let mut parent_idx = 0usize;

    for &(span_start, span_end) in spans {
        let sections = split_markdown_sections_in_range(body_ci, span_start, span_end);
        for sec in sections {
            let parent_ranges =
                split_span_into_parent_ranges(body_ci, sec.start, sec.end, true);
            for (p_start, p_end) in parent_ranges {
                let child_ranges =
                    split_parent_into_children(body_ci, p_start, p_end, true);
                if child_ranges.is_empty() {
                    continue;
                }
                let this_parent_idx = parent_idx;
                let mut produced_in_parent = false;
                for (c_start, c_end) in child_ranges {
                    let child_text = body_ci.slice(c_start, c_end);
                    if child_text.trim().is_empty() {
                        continue;
                    }
                    produced_in_parent = true;
                    let embed_text = format_chunk_embed_text(&sec.heading_path, child_text);
                    specs.push(NoteChunkSpec {
                        chunk_id: format!("{}#{}#{}", note_id, region, local_seq),
                        region: region.to_string(),
                        source_kind: "body".to_string(),
                        seq: local_seq,
                        heading_path: sec.heading_path.clone(),
                        parent_idx: this_parent_idx,
                        parent_start: p_start,
                        parent_end: p_end,
                        child_start: c_start,
                        child_end: c_end,
                        embed_text,
                    });
                    local_seq += 1;
                }
                if produced_in_parent {
                    parent_idx += 1;
                }
            }
        }
    }

    specs
}

fn build_transcript_ci_chunks(
    note_id: &str,
    transcript_ci: &CharIndex<'_>,
) -> Vec<NoteChunkSpec> {
    if transcript_ci.len() == 0 {
        return Vec::new();
    }

    let mut specs: Vec<NoteChunkSpec> = Vec::new();
    let mut local_seq = 0usize;
    let mut parent_idx = 0usize;

    let parent_ranges =
        split_span_into_parent_ranges(transcript_ci, 0, transcript_ci.len(), false);
    for (p_start, p_end) in parent_ranges {
        let child_ranges =
            split_parent_into_children(transcript_ci, p_start, p_end, false);
        if child_ranges.is_empty() {
            continue;
        }
        let this_parent_idx = parent_idx;
        let mut produced_in_parent = false;
        for (c_start, c_end) in child_ranges {
            let child_text = transcript_ci.slice(c_start, c_end);
            if child_text.trim().is_empty() {
                continue;
            }
            produced_in_parent = true;
            let embed_text = format_chunk_embed_text("", child_text);
            specs.push(NoteChunkSpec {
                chunk_id: format!("{}#{}#{}", note_id, REGION_TRANSCRIPT, local_seq),
                region: REGION_TRANSCRIPT.to_string(),
                source_kind: "transcript".to_string(),
                seq: local_seq,
                heading_path: String::new(),
                parent_idx: this_parent_idx,
                parent_start: p_start,
                parent_end: p_end,
                child_start: c_start,
                child_end: c_end,
                embed_text,
            });
            local_seq += 1;
        }
        if produced_in_parent {
            parent_idx += 1;
        }
    }

    specs
}

/// 单独对正文的单个分区（[`REGION_SUMMARY`] 或 [`REGION_NOTES`]）执行父子分层切块。
///
/// - 自动跳过围栏代码块内的伪标记并剥离注释标记行本身；
/// - 返回的所有字符偏移始终相对于**完整 `body`**；
/// - `seq` 与 `parent_idx` 在该分区内从 `0` 开始独立编号，`chunk_id` 为 `{note_id}#{region}#{local_seq}`；
/// - `source_kind` 严格保持 `"body"`。
pub fn build_body_region_chunks(
    note_id: &str,
    body: &str,
    region: &str,
) -> Vec<NoteChunkSpec> {
    if region != REGION_SUMMARY && region != REGION_NOTES {
        return Vec::new();
    }
    let body_ci = CharIndex::new(body);
    if body_ci.len() == 0 {
        return Vec::new();
    }
    let parsed = parse_body_regions(&body_ci);
    let spans = if region == REGION_SUMMARY {
        &parsed.summary_spans
    } else {
        &parsed.notes_spans
    };
    if spans.is_empty() {
        return Vec::new();
    }
    build_body_spans_chunks(note_id, &body_ci, region, spans)
}

/// 单独对逐字稿分区（[`REGION_TRANSCRIPT`]）执行父子分层切块。
///
/// - 返回的所有字符偏移始终相对于**完整 `transcript`**；
/// - `seq` 与 `parent_idx` 从 `0` 开始独立编号，`chunk_id` 为 `{note_id}#transcript#{local_seq}`；
/// - `source_kind` 严格保持 `"transcript"`。
pub fn build_transcript_region_chunks(note_id: &str, transcript: &str) -> Vec<NoteChunkSpec> {
    let transcript_ci = CharIndex::new(transcript);
    build_transcript_ci_chunks(note_id, &transcript_ci)
}

/// 对长笔记（正文 + 逐字稿总字符数 > [`LONG_NOTE_CHUNK_THRESHOLD_CHARS`]）执行三区硬隔离父子分层切块。
///
/// - 短笔记（总字符数 ≤ 1200）返回空 `Vec`，零子块、零冗余存储；
/// - `summary` / `notes` / `transcript` 三区硬隔离，各自独立从 `0` 编号 `seq` 与 `parent_idx`，
///   `chunk_id` 统一为 `{note_id}#{region}#{local_seq}`；
/// - 保留 `_title` 参数完全兼容既有调用方，但遵循决策 A1 不再将 `title` 拼入子块 `embed_text`；
/// - 偏移字段均为相对于完整 `body` 或 `transcript` 的精确 UTF-8 字符偏移，统一配合 [`slice_chars`] 使用。
pub fn build_parent_child_chunks(
    note_id: &str,
    _title: &str,
    body: &str,
    transcript: &str,
) -> Vec<NoteChunkSpec> {
    let body_ci = CharIndex::new(body);
    let transcript_ci = CharIndex::new(transcript);
    if body_ci.len() + transcript_ci.len() <= LONG_NOTE_CHUNK_THRESHOLD_CHARS {
        return Vec::new();
    }

    let mut specs: Vec<NoteChunkSpec> = Vec::new();

    if body_ci.len() > 0 {
        let parsed = parse_body_regions(&body_ci);
        if !parsed.summary_spans.is_empty() {
            specs.extend(build_body_spans_chunks(
                note_id,
                &body_ci,
                REGION_SUMMARY,
                &parsed.summary_spans,
            ));
        }
        if !parsed.notes_spans.is_empty() {
            specs.extend(build_body_spans_chunks(
                note_id,
                &body_ci,
                REGION_NOTES,
                &parsed.notes_spans,
            ));
        }
    }

    if transcript_ci.len() > 0 {
        specs.extend(build_transcript_ci_chunks(note_id, &transcript_ci));
    }

    specs
}

#[derive(Debug, Clone)]
struct ContextUnit {
    source_idx: usize, // 0 = body, 1 = transcript
    source_kind: &'static str,
    heading_path: Option<String>,
    start: usize,
    end: usize,
    score: f64,
    first_hit_offset: Option<usize>,
}

fn collect_context_units(
    ci: &CharIndex<'_>,
    source_idx: usize,
    source_kind: &'static str,
    is_markdown: bool,
) -> Vec<ContextUnit> {
    if ci.len() == 0 {
        return Vec::new();
    }
    let mut raw_blocks: Vec<(Option<String>, usize, usize)> = Vec::new();
    if is_markdown {
        let sections = split_markdown_sections(ci);
        for sec in sections {
            let heading = if sec.heading_path.is_empty() {
                None
            } else {
                Some(sec.heading_path)
            };
            let paras = split_blank_line_paragraphs(ci, sec.start, sec.end);
            if paras.is_empty() {
                raw_blocks.push((heading, sec.start, sec.end));
            } else {
                for (ps, pe) in paras {
                    raw_blocks.push((heading.clone(), ps, pe));
                }
            }
        }
    } else {
        let lines = split_non_empty_lines(ci, 0, ci.len());
        // 将较短相邻逐字稿行轻度聚合成 ~250 字段落用于密度评分，同时保留精确字符区间
        let mut cur_start: Option<usize> = None;
        let mut cur_end = 0usize;
        for (ls, le) in lines {
            match cur_start {
                None => {
                    cur_start = Some(ls);
                    cur_end = le;
                }
                Some(cs) => {
                    if le.saturating_sub(cs) <= CONTEXT_SLIDE_WINDOW_CHARS {
                        cur_end = le;
                    } else {
                        raw_blocks.push((None, cs, cur_end));
                        cur_start = Some(ls);
                        cur_end = le;
                    }
                }
            }
        }
        if let Some(cs) = cur_start {
            raw_blocks.push((None, cs, cur_end));
        }
    }

    // 对超过 420 字符的无换行长块进行滑窗细化，确保 5000 字无空行长文末尾命中也能精准锚定
    let mut units = Vec::new();
    for (heading, bs, be) in raw_blocks {
        if be.saturating_sub(bs) <= CONTEXT_SLIDE_WINDOW_CHARS + 120 {
            units.push(ContextUnit {
                source_idx,
                source_kind,
                heading_path: heading,
                start: bs,
                end: be,
                score: 0.0,
                first_hit_offset: None,
            });
        } else {
            let mut cur = bs;
            while cur < be {
                let win_end = (cur + CONTEXT_SLIDE_WINDOW_CHARS).min(be);
                units.push(ContextUnit {
                    source_idx,
                    source_kind,
                    heading_path: heading.clone(),
                    start: cur,
                    end: win_end,
                    score: 0.0,
                    first_hit_offset: None,
                });
                if win_end >= be {
                    break;
                }
                cur = cur.saturating_add(CONTEXT_SLIDE_STEP_CHARS);
            }
        }
    }

    units
}

/// 计算一段文本对查询的匹配密度得分，并返回 `(score, first_hit_char_offset_in_unit)`
fn score_text_unit(
    text: &str,
    heading_path: Option<&str>,
    norm_phrase: &str,
    tokens: &[String],
) -> (f64, Option<usize>) {
    if text.trim().is_empty() || (norm_phrase.is_empty() && tokens.is_empty()) {
        return (0.0, None);
    }

    let lower = text.to_lowercase();
    let mut score = 0.0f64;
    let mut first_hit_byte: Option<usize> = None;

    // 1. 精确短语匹配
    if norm_phrase.chars().count() >= 2 {
        if let Some(pos) = lower.find(norm_phrase) {
            score += 8.0;
            first_hit_byte = Some(pos);
        }
    }

    // 2. Token 覆盖率 + 词频密度 + 最小窗口紧凑度
    if !tokens.is_empty() {
        let mut matched_weight = 0.0f64;
        let mut total_weight = 0.0f64;
        let mut distinct_hits = 0usize;
        let mut total_occurrences = 0usize;
        let mut token_positions: Vec<(usize, usize)> = Vec::new(); // (byte_pos, token_idx)

        for (ti, tok) in tokens.iter().enumerate() {
            let char_len = tok.chars().count();
            let weight = if char_len >= 2 { 1.5 } else { 0.8 };
            total_weight += weight;

            let mut search_from = 0usize;
            let mut hits_for_tok = 0usize;
            while let Some(rel) = lower[search_from..].find(tok.as_str()) {
                let pos = search_from + rel;
                if hits_for_tok == 0 {
                    matched_weight += weight;
                    distinct_hits += 1;
                }
                hits_for_tok += 1;
                total_occurrences += 1;
                if first_hit_byte.map(|f| pos < f).unwrap_or(true) {
                    first_hit_byte = Some(pos);
                }
                if hits_for_tok <= 4 {
                    token_positions.push((pos, ti));
                }
                search_from = pos + tok.len().max(1);
                if hits_for_tok >= 6 || search_from >= lower.len() {
                    break;
                }
            }
        }

        if distinct_hits > 0 && total_weight > 0.0 {
            let coverage = matched_weight / total_weight;
            score += coverage * 6.0;
            // 额外多词共现奖励
            score += (distinct_hits as f64).min(6.0) * 0.6;
            // 词频饱和增益
            score += ((total_occurrences as f64).ln_1p()) * 0.9;

            // 紧凑度：多词命中时计算覆盖所有已命中词项的最短跨度
            if distinct_hits >= 2 {
                let min_span = min_covering_span(&mut token_positions, distinct_hits);
                if let Some(span_bytes) = min_span {
                    // 跨度越小越紧凑（约 120 字节内满奖励）
                    let compactness = 1.0 / (1.0 + (span_bytes as f64) / 120.0);
                    score += compactness * 2.5;
                }
            }
        }
    }

    // 3. 标题路径命中加成
    if let Some(hp) = heading_path {
        let hp_lower = hp.to_lowercase();
        let mut hp_hits = 0usize;
        if norm_phrase.chars().count() >= 2 && hp_lower.contains(norm_phrase) {
            score += 2.0;
        }
        for tok in tokens {
            if hp_lower.contains(tok.as_str()) {
                hp_hits += 1;
            }
        }
        if hp_hits > 0 && !tokens.is_empty() {
            score += (hp_hits as f64 / tokens.len() as f64) * 1.5;
        }
    }

    // 轻微长度归一化，防止超长稀释段无故压过紧凑高密段
    if score > 0.0 {
        let char_count = text.chars().count().max(1) as f64;
        let len_factor = 1.0 / (1.0 + (char_count / 1200.0).max(0.0) * 0.15);
        score *= len_factor;
    }

    let first_hit_char = first_hit_byte.map(|b| lower[..b.min(lower.len())].chars().count());
    (score, first_hit_char)
}

/// 滑动窗口计算覆盖 `target_distinct` 个不同 token 所需的最小字节跨度
fn min_covering_span(positions: &mut [(usize, usize)], target_distinct: usize) -> Option<usize> {
    if target_distinct < 2 || positions.len() < target_distinct {
        return None;
    }
    positions.sort_unstable_by_key(|&(pos, _)| pos);
    let mut counts = std::collections::HashMap::<usize, usize>::new();
    let mut covered = 0usize;
    let mut left = 0usize;
    let mut best: Option<usize> = None;

    for right in 0..positions.len() {
        let (r_pos, r_tok) = positions[right];
        let entry = counts.entry(r_tok).or_insert(0);
        if *entry == 0 {
            covered += 1;
        }
        *entry += 1;

        while covered == target_distinct && left <= right {
            let span = r_pos.saturating_sub(positions[left].0);
            best = Some(best.map(|b| b.min(span)).unwrap_or(span));
            let (_, l_tok) = positions[left];
            if let Some(c) = counts.get_mut(&l_tok) {
                *c -= 1;
                if *c == 0 {
                    covered -= 1;
                }
            }
            left += 1;
        }
    }

    best
}

/// 以锚点区间 `[anchor_start, anchor_end)` 为中心向外扩展窗口至 `budget` 字符，并尽量对齐自然边界
fn expand_window_around(
    ci: &CharIndex<'_>,
    anchor_start: usize,
    anchor_end: usize,
    budget: usize,
) -> (usize, usize) {
    let total = ci.len();
    if total == 0 || budget == 0 {
        return (0, 0);
    }
    if total <= budget {
        return (0, total);
    }

    let a_start = anchor_start.min(total);
    let a_end = anchor_end.clamp(a_start, total);
    let anchor_len = a_end - a_start;

    let (mut win_start, mut win_end) = if anchor_len >= budget {
        // 锚点本身超过预算：取锚点前部（含首个命中位置）
        (a_start, (a_start + budget).min(total))
    } else {
        let extra = budget - anchor_len;
        // 前后大致 40% / 60% 扩展，保留上下文前因与后续结论
        let before = extra * 2 / 5;
        let after = extra - before;
        let mut s = a_start.saturating_sub(before);
        let mut e = (a_end + after).min(total);
        // 一侧顶到边界时，将剩余预算补偿给另一侧
        let actual = e - s;
        if actual < budget {
            let deficit = budget - actual;
            if s == 0 {
                e = (e + deficit).min(total);
            } else if e == total {
                s = s.saturating_sub(deficit);
            }
        }
        (s, e)
    };

    // 轻微向内对齐自然边界，避免腰斩句子/单词（最多收缩不超过预算的 12%）
    let max_trim = (budget / 10).min(48);
    if win_start > 0 && win_start < a_start {
        let limit = (win_start + max_trim).min(a_start);
        for i in win_start..limit {
            if ci.chars[i] == '\n' {
                win_start = i + 1;
                break;
            }
        }
    }
    if win_end < total && win_end > a_end {
        let limit = win_end.saturating_sub(max_trim).max(a_end);
        for i in (limit..win_end).rev() {
            let ch = ci.chars[i];
            if ch == '\n' || matches!(ch, '。' | '！' | '？' | '；') {
                win_end = i + 1;
                break;
            }
        }
    }

    if win_end - win_start > budget {
        win_end = win_start + budget;
    }

    ci.trim_span(win_start, win_end).unwrap_or((win_start, win_end))
}

fn build_compact_snippet(
    ci: &CharIndex<'_>,
    anchor_start: usize,
    _anchor_end: usize,
    first_hit_in_anchor: Option<usize>,
) -> String {
    if ci.len() == 0 {
        return String::new();
    }
    let center = first_hit_in_anchor
        .map(|off| (anchor_start + off).min(ci.len()))
        .unwrap_or_else(|| anchor_start.min(ci.len()));
    let half = SNIPPET_MAX_CHARS / 2;
    let s = center.saturating_sub(half / 2);
    let e = (s + SNIPPET_MAX_CHARS).min(ci.len());
    let s = if e == ci.len() {
        e.saturating_sub(SNIPPET_MAX_CHARS)
    } else {
        s
    };

    let raw = ci.slice(s, e);
    let collapsed: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let prefix = if s > 0 { "..." } else { "" };
    let suffix = if e < ci.len() { "..." } else { "" };
    format!("{}{}{}", prefix, collapsed, suffix)
}

/// 从整篇笔记的正文与逐字稿中动态提取最相关的上下文窗口（总字符数严格 ≤ `max_chars`）。
///
/// 策略：
/// 1. 按自然段 / Markdown 节（以及超长无换行段滑窗）扫描正文与逐字稿；
/// 2. 基于精确短语命中、查询词覆盖率、窗口词距紧凑度与标题路径打分；
/// 3. 以最高分命中段为中心向外扩展窗口至 `max_chars`；
/// 4. 若在另一来源（如逐字稿）或远端不重叠位置存在第二处高密命中，自动分配预算拼入最多 2 段不重叠窗口（以 `\n...\n` 分隔）。
pub fn extract_relevant_context(
    body: &str,
    transcript: &str,
    query: &str,
    query_tokens: &[String],
    max_chars: usize,
) -> ExtractedContext {
    let body_ci = CharIndex::new(body);
    let transcript_ci = CharIndex::new(transcript);

    if max_chars == 0 || (body_ci.len() == 0 && transcript_ci.len() == 0) {
        return ExtractedContext {
            text: String::new(),
            source_kind: if body_ci.len() > 0 || transcript_ci.len() == 0 {
                "body".to_string()
            } else {
                "transcript".to_string()
            },
            heading_path: None,
            snippet: String::new(),
        };
    }

    // 规整查询词与精确短语
    let norm_phrase: String = query
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    let mut tokens: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let raw_tok_iter: Vec<String> = if !query_tokens.is_empty() {
        query_tokens.to_vec()
    } else {
        crate::tokenizer::tokenize_for_query(query)
    };
    for tok in raw_tok_iter {
        let lc = tok.trim().to_lowercase();
        if !lc.is_empty() && seen.insert(lc.clone()) {
            tokens.push(lc);
        }
    }

    let mut units = collect_context_units(&body_ci, 0, "body", true);
    units.extend(collect_context_units(&transcript_ci, 1, "transcript", false));

    let sources = [&body_ci, &transcript_ci];
    for unit in &mut units {
        let text = sources[unit.source_idx].slice(unit.start, unit.end);
        let (sc, first_hit) =
            score_text_unit(text, unit.heading_path.as_deref(), &norm_phrase, &tokens);
        unit.score = sc;
        unit.first_hit_offset = first_hit;
    }

    // 找出最高分单元（稳定排序：高分优先，同分优先正文再按位置靠前）
    let best_idx = units
        .iter()
        .enumerate()
        .filter(|(_, u)| u.score > 0.0)
        .max_by(|(_, a), (_, b)| {
            a.score
                .total_cmp(&b.score)
                .then_with(|| b.source_idx.cmp(&a.source_idx))
                .then_with(|| b.start.cmp(&a.start))
        })
        .map(|(i, _)| i);

    let Some(best_i) = best_idx else {
        // 无任何词项命中：回退到首个非空源开头窗口
        let fallback_idx = if body_ci.len() > 0 { 0 } else { 1 };
        let ci = sources[fallback_idx];
        let source_kind = if fallback_idx == 0 {
            "body"
        } else {
            "transcript"
        };
        let (ws, we) = expand_window_around(ci, 0, ci.len().min(max_chars), max_chars);
        let text = ci.slice(ws, we).to_string();
        let snippet = build_compact_snippet(ci, ws, we, Some(0));
        let heading_path = units
            .iter()
            .find(|u| u.source_idx == fallback_idx && u.heading_path.is_some())
            .and_then(|u| u.heading_path.clone());
        return ExtractedContext {
            text,
            source_kind: source_kind.to_string(),
            heading_path,
            snippet,
        };
    };

    let primary = &units[best_i];
    let primary_ci = sources[primary.source_idx];

    // 先按单窗口预算检查是否存在第二处高密不重叠命中
    let (single_ws, single_we) =
        expand_window_around(primary_ci, primary.start, primary.end, max_chars);

    let sep = "\n...\n";
    let sep_chars = sep.chars().count();
    let second_candidate = if max_chars >= 260 {
        let min_second_score = (primary.score * 0.45).max(2.5);
        units
            .iter()
            .enumerate()
            .filter(|&(idx, u)| {
                if idx == best_i || u.score < min_second_score {
                    return false;
                }
                if u.source_idx != primary.source_idx {
                    true
                } else {
                    // 同源必须落在单窗口之外，避免重复截取同一片段
                    u.end <= single_ws || u.start >= single_we
                }
            })
            .max_by(|(_, a), (_, b)| a.score.total_cmp(&b.score))
            .map(|(i, _)| i)
    } else {
        None
    };

    let final_text = if let Some(sec_i) = second_candidate {
        let secondary = &units[sec_i];
        let secondary_ci = sources[secondary.source_idx];
        let usable = max_chars.saturating_sub(sep_chars);
        let mut primary_budget = (usable * 65) / 100;
        let mut secondary_budget = usable.saturating_sub(primary_budget);

        // 若主源总长度小于其预算，将多余空间让渡给次窗口
        if primary_ci.len() < primary_budget {
            let spare = primary_budget - primary_ci.len();
            primary_budget = primary_ci.len();
            secondary_budget = secondary_budget.saturating_add(spare);
        } else if secondary_ci.len() < secondary_budget {
            let spare = secondary_budget - secondary_ci.len();
            secondary_budget = secondary_ci.len();
            primary_budget = primary_budget.saturating_add(spare);
        }

        let (p_ws, p_we) =
            expand_window_around(primary_ci, primary.start, primary.end, primary_budget);
        let (s_ws, s_we) =
            expand_window_around(secondary_ci, secondary.start, secondary.end, secondary_budget);

        // 再次确认同源时不重叠
        let overlaps_same_source =
            primary.source_idx == secondary.source_idx && !(s_we <= p_ws || s_ws >= p_we);

        if overlaps_same_source || p_ws >= p_we || s_ws >= s_we {
            primary_ci.slice(single_ws, single_we).to_string()
        } else {
            let p_str = primary_ci.slice(p_ws, p_we);
            let s_str = secondary_ci.slice(s_ws, s_we);
            let combined = if primary.source_idx == secondary.source_idx && s_ws < p_ws {
                format!("{}{}{}", s_str, sep, p_str)
            } else {
                format!("{}{}{}", p_str, sep, s_str)
            };
            // 硬保护：确保严格不超过 max_chars
            if combined.chars().count() > max_chars {
                slice_chars(&combined, 0, max_chars).to_string()
            } else {
                combined
            }
        }
    } else {
        primary_ci.slice(single_ws, single_we).to_string()
    };

    let snippet = build_compact_snippet(
        primary_ci,
        primary.start,
        primary.end,
        primary.first_hit_offset,
    );

    ExtractedContext {
        text: final_text,
        source_kind: primary.source_kind.to_string(),
        heading_path: primary.heading_path.clone(),
        snippet,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slice_chars_handles_multibyte_utf8_and_bounds_safely() {
        let s = "你好🚀Rust世界";
        assert_eq!(slice_chars(s, 0, 2), "你好");
        assert_eq!(slice_chars(s, 2, 3), "🚀");
        assert_eq!(slice_chars(s, 3, 7), "Rust");
        assert_eq!(slice_chars(s, 7, 999), "世界");
        assert_eq!(slice_chars(s, 5, 5), "");
        assert_eq!(slice_chars(s, 9, 3), "");
        assert_eq!(slice_chars(s, 99, 120), "");
    }

    #[test]
    fn short_note_produces_zero_chunks() {
        let body = "这是一篇短笔记，介绍 SQLite FTS5 与向量检索。".repeat(10);
        assert!(body.chars().count() <= LONG_NOTE_CHUNK_THRESHOLD_CHARS);
        let chunks = build_parent_child_chunks("note-short", "短笔记", &body, "");
        assert!(chunks.is_empty());
    }

    #[test]
    fn long_markdown_and_transcript_build_accurate_parent_child_chunks_without_topics() {
        let sec1 = "# 项目背景\n\n".to_string()
            + &"我们正在升级 Mote 的本地检索与问答引擎，目标是做到万级笔记零延迟与高召回。".repeat(22)
            + "\n\n";
        let sec2 = "## 数据库索引设计\n\n```bash\n# 这行注释绝不能被误判为标题\necho ok\n```\n\n"
            .to_string()
            + &"采用 SQLite WAL 配合分层向量缓存，对超过阈值的大文档建立父子索引以提升定位精度。".repeat(28)
            + "\n\n### 向量缓存同步\n\n"
            + &"利用 vec_rev 增量版本号同步内存矩阵，避免每次查询全表扫描。".repeat(18);
        let body = format!("{}{}", sec1, sec2);
        let transcript = (0..35)
            .map(|i| {
                format!(
                    "[00:{:02}:00] 讨论第 {} 项需求：会议录音逐字稿也要被独立切块与检索，确保原话可追溯。",
                    i, i
                )
            })
            .collect::<Vec<_>>()
            .join("\n");

        let chunks =
            build_parent_child_chunks("note-2026", "Mote 架构评审", &body, &transcript);
        assert!(!chunks.is_empty());

        let body_chunks: Vec<&NoteChunkSpec> = chunks
            .iter()
            .filter(|c| c.source_kind == "body")
            .collect();
        let tr_chunks: Vec<&NoteChunkSpec> = chunks
            .iter()
            .filter(|c| c.source_kind == "transcript")
            .collect();
        assert!(!body_chunks.is_empty());
        assert!(!tr_chunks.is_empty());

        // 无 summary 标记时正文全部归属 REGION_NOTES，逐字稿归属 REGION_TRANSCRIPT
        assert!(body_chunks.iter().all(|c| c.region == REGION_NOTES));
        assert!(tr_chunks.iter().all(|c| c.region == REGION_TRANSCRIPT));

        // 验证代码块里的 # 没被误判为标题
        assert!(body_chunks
            .iter()
            .all(|c| !c.heading_path.contains("这行注释")));
        // 验证多级标题路径正确生成
        assert!(body_chunks
            .iter()
            .any(|c| c.heading_path == "项目背景 > 数据库索引设计 > 向量缓存同步"));

        // 验证各分区内 local_seq 与 parent_idx 各自从 0 开始独立递增
        for (i, c) in body_chunks.iter().enumerate() {
            assert_eq!(c.seq, i);
            assert_eq!(c.chunk_id, format!("note-2026#{}#{}", REGION_NOTES, i));
        }
        assert_eq!(body_chunks[0].parent_idx, 0);
        for (i, c) in tr_chunks.iter().enumerate() {
            assert_eq!(c.seq, i);
            assert_eq!(c.chunk_id, format!("note-2026#{}#{}", REGION_TRANSCRIPT, i));
        }
        assert_eq!(tr_chunks[0].parent_idx, 0);

        // 逐条校验偏移不变式、slice_chars 精确还原与决策 A1 标题解耦后的 embed_text 格式
        let body_len = body.chars().count();
        let tr_len = transcript.chars().count();
        for c in &chunks {
            let src = if c.source_kind == "body" {
                &body
            } else {
                &transcript
            };
            let src_len = if c.source_kind == "body" {
                body_len
            } else {
                tr_len
            };
            assert!(c.parent_start < c.parent_end);
            assert!(c.parent_end <= src_len);
            assert!(c.parent_start <= c.child_start);
            assert!(c.child_start < c.child_end);
            assert!(c.child_end <= c.parent_end);

            let child_slice = slice_chars(src, c.child_start, c.child_end);
            assert!(!child_slice.trim().is_empty());
            assert!(c.embed_text.contains(child_slice));
            // 决策 A1：embed_text 绝不拼入笔记标题，仅在有 heading_path 时前置 [heading_path]
            assert!(!c.embed_text.contains("Mote 架构评审"));
            if c.heading_path.is_empty() {
                assert_eq!(c.embed_text, child_slice);
            } else {
                assert_eq!(c.embed_text, format!("[{}]\n{}", c.heading_path, child_slice));
            }
        }

        // sec1 含 >500 字超长自然段，验证超长自然段内部拆分保留合理 overlap
        let same_parent: Vec<&NoteChunkSpec> = body_chunks
            .iter()
            .copied()
            .filter(|c| c.parent_idx == body_chunks[0].parent_idx)
            .collect();
        assert!(same_parent.len() >= 2);
        assert!(same_parent[1].child_start < same_parent[0].child_end);
        let overlap = same_parent[0].child_end - same_parent[1].child_start;
        assert!(
            (30..=120).contains(&overlap),
            "unexpected intra-paragraph overlap: {}",
            overlap
        );
    }

    #[test]
    fn three_regions_isolation_markers_code_fences_and_fingerprints() {
        // 0. 仅代码块内存在成对伪标记时，绝不能误判为 summary
        let fenced_only_body = format!(
            "```markdown\n{}\n这是代码块示例\n{}\n```\n\n~~~md\n{}\n波浪线代码块示例\n{}\n~~~\n\n真实手记正文。",
            SUMMARY_START_MARKER,
            SUMMARY_END_MARKER,
            SUMMARY_START_MARKER,
            SUMMARY_END_MARKER
        );
        let fenced_info = inspect_body_regions(&fenced_only_body);
        assert!(!fenced_info.has_summary);
        assert!(fenced_info.summary_fingerprint.is_empty());
        assert!(fenced_info.has_notes);
        assert!(build_body_region_chunks("n-fence", &fenced_only_body, REGION_SUMMARY).is_empty());
        assert!(!build_body_region_chunks("n-fence", &fenced_only_body, REGION_NOTES).is_empty());

        let summary_content = "## 会议结论\n\n🚀 本次架构评审敲定了三区硬隔离方案，确保修改手记时不触发摘要和逐字稿重算。\n\n## 行动项\n\n- 完成 chunker 三区切分与偏移校验\n- 完成 index_db 分区局部 Diff 更新";
        let notes_before = format!(
            "会前准备：整理了核心痛点清单。\n\n```markdown\n{}\n前导代码块伪标记必须跳过\n{}\n```",
            SUMMARY_START_MARKER, SUMMARY_END_MARKER
        );
        let notes_after = format!(
            "## 我的手记\n\n这里记录原始思考与代码示例：\n\n```markdown\n{}\n这是代码块里的伪摘要，绝不能被识别为分区边界\n{}\n```\n\n~~~text\n{}\n波浪线围栏中的伪标记同样必须忽略\n{}\n~~~\n\n{}",
            SUMMARY_START_MARKER,
            SUMMARY_END_MARKER,
            SUMMARY_START_MARKER,
            SUMMARY_END_MARKER,
            "后续手记补充：验证 Emoji 🧪🎉 与多字节中文在完整 body 中的精确字符偏移。".repeat(25)
        );
        let body = format!(
            "{}\n\n{}\n{}\n{}\n\n{}",
            notes_before, SUMMARY_START_MARKER, summary_content, SUMMARY_END_MARKER, notes_after
        );
        let transcript = (0..25)
            .map(|i| format!("[00:{:02}:00] 参会者讨论第 {} 个模块的性能瓶颈与优化细节。", i, i))
            .collect::<Vec<_>>()
            .join("\n");

        // 1. 指纹检视与三区隔离稳定性
        let info1 = inspect_body_regions(&body);
        assert!(info1.has_summary);
        assert!(info1.has_notes);
        assert!(!info1.summary_fingerprint.is_empty());
        assert!(!info1.notes_fingerprint.is_empty());

        // 仅改手记末尾，summary_fingerprint 必须 100% 不变
        let body_edited_notes = format!("{}\n\n追加了一行新的用户手记。", body);
        let info2 = inspect_body_regions(&body_edited_notes);
        assert_eq!(info1.summary_fingerprint, info2.summary_fingerprint);
        assert_ne!(info1.notes_fingerprint, info2.notes_fingerprint);

        // 仅改摘要内容，notes_fingerprint 必须 100% 不变
        let body_edited_summary = body.replace("敲定了三区硬隔离方案", "正式落地了三区硬隔离与抗漂移切块方案");
        let info3 = inspect_body_regions(&body_edited_summary);
        assert_ne!(info1.summary_fingerprint, info3.summary_fingerprint);
        assert_eq!(info1.notes_fingerprint, info3.notes_fingerprint);

        // 2. 分区切块 API 与整篇切块结果完全一致
        let sum_chunks = build_body_region_chunks("n-iso", &body, REGION_SUMMARY);
        let notes_chunks = build_body_region_chunks("n-iso", &body, REGION_NOTES);
        let tr_chunks = build_transcript_region_chunks("n-iso", &transcript);
        let all_chunks = build_parent_child_chunks("n-iso", "任意标题", &body, &transcript);

        assert!(!sum_chunks.is_empty());
        assert!(!notes_chunks.is_empty());
        assert!(!tr_chunks.is_empty());

        let mut expected_all = Vec::new();
        expected_all.extend(sum_chunks.clone());
        expected_all.extend(notes_chunks.clone());
        expected_all.extend(tr_chunks.clone());
        assert_eq!(all_chunks, expected_all);

        // 3. 校验各分区独立编号、source_kind 兼容、剥离注释标记及精确完整 body/transcript 偏移
        let body_len = body.chars().count();
        let tr_len = transcript.chars().count();

        for (i, c) in sum_chunks.iter().enumerate() {
            assert_eq!(c.region, REGION_SUMMARY);
            assert_eq!(c.source_kind, "body");
            assert_eq!(c.seq, i);
            assert_eq!(c.chunk_id, format!("n-iso#summary#{}", i));
            assert!(c.parent_end <= body_len);
            let p_slice = slice_chars(&body, c.parent_start, c.parent_end);
            let c_slice = slice_chars(&body, c.child_start, c.child_end);
            assert!(!p_slice.contains(SUMMARY_START_MARKER));
            assert!(!p_slice.contains(SUMMARY_END_MARKER));
            assert!(!c.embed_text.contains(SUMMARY_START_MARKER));
            assert!(!c.embed_text.contains(SUMMARY_END_MARKER));
            assert!(!c_slice.contains("会前准备"));
            assert!(!c_slice.contains("我的手记"));
        }
        assert_eq!(sum_chunks[0].parent_idx, 0);

        for (i, c) in notes_chunks.iter().enumerate() {
            assert_eq!(c.region, REGION_NOTES);
            assert_eq!(c.source_kind, "body");
            assert_eq!(c.seq, i);
            assert_eq!(c.chunk_id, format!("n-iso#notes#{}", i));
            assert!(c.parent_end <= body_len);
            let p_slice = slice_chars(&body, c.parent_start, c.parent_end);
            let c_slice = slice_chars(&body, c.child_start, c.child_end);
            assert!(!p_slice.contains("敲定了三区硬隔离方案"));
            assert!(!c_slice.contains("敲定了三区硬隔离方案"));
            assert!(c.embed_text.contains(c_slice));
        }
        assert_eq!(notes_chunks[0].parent_idx, 0);
        // before 与 after 两段手记均被完整覆盖，且代码块里的伪标记文本原样保留在 notes 中
        let all_notes_text: String = notes_chunks
            .iter()
            .map(|c| slice_chars(&body, c.child_start, c.child_end))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(all_notes_text.contains("会前准备"));
        assert!(all_notes_text.contains("这是代码块里的伪摘要"));
        assert!(all_notes_text.contains("波浪线围栏中的伪标记"));

        for (i, c) in tr_chunks.iter().enumerate() {
            assert_eq!(c.region, REGION_TRANSCRIPT);
            assert_eq!(c.source_kind, "transcript");
            assert_eq!(c.seq, i);
            assert_eq!(c.chunk_id, format!("n-iso#transcript#{}", i));
            assert!(c.parent_end <= tr_len);
            let c_slice = slice_chars(&transcript, c.child_start, c.child_end);
            assert_eq!(c.embed_text, c_slice);
        }
        assert_eq!(tr_chunks[0].parent_idx, 0);
    }

    #[test]
    fn orphan_summary_marker_falls_back_to_notes_without_dropping_content_or_leaking_marker() {
        let body = format!(
            "开篇第一段正文。\n\n{}\n\n后续正文内容不可丢失。",
            SUMMARY_START_MARKER
        );
        let info = inspect_body_regions(&body);
        assert!(!info.has_summary);
        assert!(info.summary_fingerprint.is_empty());
        assert!(info.has_notes);
        assert!(!info.notes_fingerprint.is_empty());

        let sum_chunks = build_body_region_chunks("n-orphan", &body, REGION_SUMMARY);
        assert!(sum_chunks.is_empty());

        let notes_chunks = build_body_region_chunks("n-orphan", &body, REGION_NOTES);
        assert!(!notes_chunks.is_empty());
        let joined: String = notes_chunks
            .iter()
            .map(|c| slice_chars(&body, c.child_start, c.child_end))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(joined.contains("开篇第一段正文"));
        assert!(joined.contains("后续正文内容不可丢失"));
        assert!(!joined.contains(SUMMARY_START_MARKER));
    }

    #[test]
    fn title_change_invalidates_zero_chunks_under_decision_a1() {
        let body = format!(
            "{}\n## 摘要结论\n\n{}\n{}\n\n## 详细手记\n\n{}",
            SUMMARY_START_MARKER,
            "摘要要点记录了季度 OKR 目标、核心里程碑与风险预案。".repeat(20),
            SUMMARY_END_MARKER,
            "用户手记补充了研发排期细节与跨团队接口约定。".repeat(35)
        );
        let transcript = (0..20)
            .map(|i| format!("[00:{:02}:00] 逐字稿讨论第 {} 项交付验收标准。", i, i))
            .collect::<Vec<_>>()
            .join("\n");

        let chunks_a = build_parent_child_chunks("n-a1", "原标题：周例会", &body, &transcript);
        let chunks_b = build_parent_child_chunks("n-a1", "改名后：Q4 架构评审终稿", &body, &transcript);
        assert!(!chunks_a.is_empty());
        assert_eq!(chunks_a, chunks_b);
        assert!(chunks_a
            .iter()
            .all(|c| !c.embed_text.contains("原标题") && !c.embed_text.contains("改名后")));
    }

    #[test]
    fn only_oversized_single_paragraph_gets_overlap_while_distinct_paragraphs_have_zero_overlap() {
        // 1. 多个独立自然段（每段 ~190 字），验证相邻子块之间严格无跨段 overlap
        let distinct_paras = (0..12)
            .map(|i| {
                format!(
                    "第 {:02} 个独立自然段：本段围绕子系统 {:02} 展开完整论述，记录其数据流向、缓存失效条件、容量评估指标、异常降级路径以及压测观测结果，确保语义自洽且长度控制在两百字以内，以便验证短段聚合时绝不产生跨段重叠。",
                    i, i
                )
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        let chunks_distinct = build_body_region_chunks("n-no-ov", &distinct_paras, REGION_NOTES);
        assert!(
            chunks_distinct.len() >= 4,
            "expected >= 4 chunks, got {}",
            chunks_distinct.len()
        );
        for pair in chunks_distinct.windows(2) {
            assert!(
                pair[1].child_start >= pair[0].child_end,
                "distinct paragraphs must NOT overlap: prev=({}, {}), next=({}, {})",
                pair[0].child_start,
                pair[0].child_end,
                pair[1].child_start,
                pair[1].child_end
            );
        }

        // 2. 独立短段 + 单个 >500 字超长自然段 + 独立短段：
        //    仅超长自然段内部拆分存在 ~70 字 overlap，与前后独立段之间 0 overlap
        let short_before = "前置独立自然段：概述系统背景与本次改造的边界约束，共约六十余字用于验证不向后续超长自然段发生跨段重叠，保持清晰边界。".repeat(2);
        let oversized = (0..22)
            .map(|i| {
                format!(
                    "超长单段第{:02}句：这里连续阐述无换行的核心实现细节与内存布局优化方法，保证单段总长度显著超过五百字阈值。",
                    i
                )
            })
            .collect::<Vec<_>>()
            .join("");
        assert!(oversized.chars().count() > 800);
        let short_after = "后置独立自然段：总结上线后的监控大盘指标与告警阈值，同样应与前方的超长自然段保持严格零重叠。".repeat(2);
        let mixed = format!("{}\n\n{}\n\n{}", short_before, oversized, short_after);

        let mixed_chunks = build_body_region_chunks("n-mixed-ov", &mixed, REGION_NOTES);
        assert!(mixed_chunks.len() >= 4);

        let over_start = short_before.chars().count() + 2;
        let over_end = over_start + oversized.chars().count();

        let mut intra_overlap_count = 0usize;
        for pair in mixed_chunks.windows(2) {
            let prev_in_over = pair[0].child_start >= over_start && pair[0].child_end <= over_end;
            let next_in_over = pair[1].child_start >= over_start && pair[1].child_end <= over_end;
            if prev_in_over && next_in_over {
                assert!(
                    pair[1].child_start < pair[0].child_end,
                    "oversized paragraph internal split should keep overlap"
                );
                let ov = pair[0].child_end - pair[1].child_start;
                assert!((30..=110).contains(&ov), "unexpected intra overlap: {}", ov);
                intra_overlap_count += 1;
            } else {
                assert!(
                    pair[1].child_start >= pair[0].child_end,
                    "must NOT overlap across distinct paragraphs: prev=({}, {}), next=({}, {})",
                    pair[0].child_start,
                    pair[0].child_end,
                    pair[1].child_start,
                    pair[1].child_end
                );
            }
        }
        assert!(
            intra_overlap_count >= 1,
            "expected at least one intra-paragraph overlap inside oversized paragraph"
        );
    }

    #[test]
    fn resync_reuses_majority_of_hashes_after_head_or_middle_insertion() {
        // 构造万字无标题超长自然段流（~11000 字，160 个独立自然段，约 12 个父块）
        let paras: Vec<String> = (0..160)
            .map(|i| {
                format!(
                    "段落编号 {:03}：围绕模块 M{:02} 梳理存储引擎读写路径、索引一致性校验策略与压测耗时基线数据，确保每段内容具备唯一语义指纹。",
                    i,
                    i * 7 + 3
                )
            })
            .collect();
        let orig_body = paras.join("\n\n");
        let orig_chunks = build_body_region_chunks("n-resync", &orig_body, REGION_NOTES);
        assert!(orig_chunks.len() >= 20);
        let orig_hashes: HashSet<String> = orig_chunks
            .iter()
            .map(|c| sha256_hex(&c.embed_text))
            .collect();

        // 1. 开头插入一段新内容，验证 1-2 个父块内自动 Re-sync，后续大部分子块 text_hash 恢复命中
        let inserted = "全新开篇插入段：临时补充一段两百字左右的背景说明，测试 Content-Defined Chunking 锚点在开头发生长度偏移后能否迅速重新同步后续父块边界并复用既有向量缓存。";
        let head_edited = format!("{}\n\n{}", inserted, orig_body);
        let head_chunks = build_body_region_chunks("n-resync", &head_edited, REGION_NOTES);
        let head_reused = head_chunks
            .iter()
            .filter(|c| orig_hashes.contains(&sha256_hex(&c.embed_text)))
            .count();
        let head_reuse_ratio = head_reused as f64 / head_chunks.len() as f64;
        assert!(
            head_reuse_ratio >= 0.75,
            "head insertion resync reuse ratio too low: {:.2} ({}/{})",
            head_reuse_ratio,
            head_reused,
            head_chunks.len()
        );

        // 2. 中间（第 70 段处）插入一段新内容，前半段 100% 复用 + 后半段迅速 Re-sync
        let mut mid_paras = paras.clone();
        mid_paras.insert(
            70,
            "中间插入新段落：在正文中部新增会议补充纪要，验证前半部分 0 漂移且后半部分在 1~2 个父块内自动对齐。"
                .to_string(),
        );
        let mid_edited = mid_paras.join("\n\n");
        let mid_chunks = build_body_region_chunks("n-resync", &mid_edited, REGION_NOTES);
        let mid_reused = mid_chunks
            .iter()
            .filter(|c| orig_hashes.contains(&sha256_hex(&c.embed_text)))
            .count();
        let mid_reuse_ratio = mid_reused as f64 / mid_chunks.len() as f64;
        assert!(
            mid_reuse_ratio >= 0.75,
            "middle insertion resync reuse ratio too low: {:.2} ({}/{})",
            mid_reuse_ratio,
            mid_reused,
            mid_chunks.len()
        );

        // 3. 逐字稿同样具备开头/中间插入高复用 Re-sync 能力（~8500 字，180 行）
        let tr_lines: Vec<String> = (0..180)
            .map(|i| {
                format!(
                    "[00:{:02}:{:02}] 发言人 {} 汇报第 {:03} 项需求交付状态、风险排查结论与下一阶段时间表。",
                    i / 60,
                    i % 60,
                    i % 5,
                    i
                )
            })
            .collect();
        let orig_tr = tr_lines.join("\n");
        let orig_tr_chunks = build_transcript_region_chunks("n-resync", &orig_tr);
        let orig_tr_hashes: HashSet<String> = orig_tr_chunks
            .iter()
            .map(|c| sha256_hex(&c.embed_text))
            .collect();

        let head_tr = format!(
            "[00:00:00] 主持人补充开场白：本次录音为补录片段，用于检验逐字稿开头插入后的 Re-sync 复用率。\n{}",
            orig_tr
        );
        let head_tr_chunks = build_transcript_region_chunks("n-resync", &head_tr);
        let tr_reused = head_tr_chunks
            .iter()
            .filter(|c| orig_tr_hashes.contains(&sha256_hex(&c.embed_text)))
            .count();
        let tr_reuse_ratio = tr_reused as f64 / head_tr_chunks.len() as f64;
        assert!(
            tr_reuse_ratio >= 0.70,
            "transcript head insertion resync reuse ratio too low: {:.2} ({}/{})",
            tr_reuse_ratio,
            tr_reused,
            head_tr_chunks.len()
        );

        // 4. 一级硬防火墙：Markdown 标题隔离——修改第一章不影响后续任何章节的子块 text_hash
        let sec1_v1 = format!("# 第一章 背景\n\n{}", "第一章原始内容，介绍背景。".repeat(30));
        let sec1_v2 = format!("# 第一章 背景\n\n新增开头导语！\n\n{}", "第一章原始内容，介绍背景。".repeat(30));
        let sec2 = format!("## 第二章 核心方案\n\n{}", "第二章独立方案内容，绝不应受第一章修改影响。".repeat(30));
        let sec3 = format!("## 第三章 上线计划\n\n{}", "第三章里程碑与回滚方案说明。".repeat(30));

        let md_v1 = format!("{}\n\n{}\n\n{}", sec1_v1, sec2, sec3);
        let md_v2 = format!("{}\n\n{}\n\n{}", sec1_v2, sec2, sec3);
        let c1 = build_body_region_chunks("n-fw", &md_v1, REGION_NOTES);
        let c2 = build_body_region_chunks("n-fw", &md_v2, REGION_NOTES);

        let sec23_v1: Vec<&str> = c1
            .iter()
            .filter(|c| c.heading_path.contains("第二章") || c.heading_path.contains("第三章"))
            .map(|c| c.embed_text.as_str())
            .collect();
        let sec23_v2: Vec<&str> = c2
            .iter()
            .filter(|c| c.heading_path.contains("第二章") || c.heading_path.contains("第三章"))
            .map(|c| c.embed_text.as_str())
            .collect();
        assert!(!sec23_v1.is_empty());
        assert_eq!(sec23_v1, sec23_v2);
    }

    #[test]
    fn compute_doc_embed_input_hash_matches_canonical_prefix_and_short_circuits_tail_edits() {
        let naive_hash = |title: &str, tags: &[String], body: &str, transcript: &str, max_chars: usize| -> String {
            let title_part = if !title.is_empty() && !body.contains(title) {
                title
            } else {
                ""
            };
            let transcript_excerpt: String = if transcript.trim().is_empty() {
                String::new()
            } else {
                transcript.chars().take(1500).collect()
            };
            let raw = format!(
                "{}\n{}\n{}\n{}",
                title_part,
                tags.join(" "),
                body,
                transcript_excerpt
            );
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return String::new();
            }
            let effective = if max_chars > 0 {
                slice_chars(trimmed, 0, max_chars)
            } else {
                trimmed
            };
            sha256_hex(effective)
        };

        // 1. 空输入返回空串
        assert_eq!(compute_doc_embed_input_hash("", &[], "   \n\t ", "  ", 1000), "");

        // 2. 与朴素拼接+截断在多种边界下 100% 字节等价
        let tags = vec!["rust".to_string(), "架构".to_string()];
        let prefix = "🚀 顶部摘要核心内容：记录了季度研发规划与向量引擎升级细节。".repeat(45);
        assert!(prefix.chars().count() > 1300);
        let tail_v1 = "\n\n底部手记原始版本：待补充会后细节。";
        let tail_v2 = "\n\n底部手记修改后版本：追加了 500 字全新跟进事项和 Todo 清单！";
        let body_v1 = format!("{}{}", prefix, tail_v1);
        let body_v2 = format!("{}{}", prefix, tail_v2);
        let tr = "会议录音逐字稿片段内容。".repeat(180);

        for &limit in &[0usize, 50, 500, 1200, 3000] {
            assert_eq!(
                compute_doc_embed_input_hash("架构评审", &tags, &body_v1, &tr, limit),
                naive_hash("架构评审", &tags, &body_v1, &tr, limit),
                "mismatch at limit={}",
                limit
            );
            // title 已包含在 body 中时应与 build_embed_text 一样省略重复 title
            assert_eq!(
                compute_doc_embed_input_hash("顶部摘要核心内容", &tags, &body_v1, &tr, limit),
                naive_hash("顶部摘要核心内容", &tags, &body_v1, &tr, limit),
                "mismatch with contained title at limit={}",
                limit
            );
            // 无标题无 tags + 尾部空白
            assert_eq!(
                compute_doc_embed_input_hash("", &[], "   短正文   \n  ", "   ", limit),
                naive_hash("", &[], "   短正文   \n  ", "   ", limit),
                "mismatch with whitespace body at limit={}",
                limit
            );
        }

        // 3. 决策 B1：窗口外尾部修改 0 变化（整篇向量短路），窗口内修改/改标题/改 tags 立即失效
        let h_v1 = compute_doc_embed_input_hash("架构评审", &tags, &body_v1, &tr, 1200);
        let h_v2 = compute_doc_embed_input_hash("架构评审", &tags, &body_v2, &tr, 1200);
        assert!(!h_v1.is_empty());
        assert_eq!(h_v1, h_v2, "tail edit beyond max_effective_chars must keep hash unchanged");

        let h_title_changed = compute_doc_embed_input_hash("新标题", &tags, &body_v1, &tr, 1200);
        assert_ne!(h_v1, h_title_changed);

        let h_tags_changed = compute_doc_embed_input_hash("架构评审", &["新标签".into()], &body_v1, &tr, 1200);
        assert_ne!(h_v1, h_tags_changed);
    }

    #[test]
    fn extract_relevant_context_finds_tail_hit_in_5000_char_long_note() {
        let filler = "这是一段日常会议寒暄与无关历史背景说明，记录了常规项目进度和例行同步内容。\n\n"
            .repeat(140);
        assert!(filler.chars().count() > 4800);
        let tail = "## 最终报价方案\n\n经过三轮商务谈判，客户最终确认了年度框架合同报价为 188 万元，分三期里程碑付款，验收周期 15 个工作日。";
        let body = format!("{}{}", filler, tail);

        let tokens = vec!["报价".into(), "188".into(), "里程碑".into()];
        let ctx = extract_relevant_context(&body, "", "最终报价方案 188 万元", &tokens, 600);

        assert_eq!(ctx.source_kind, "body");
        assert_eq!(ctx.heading_path.as_deref(), Some("最终报价方案"));
        assert!(ctx.text.contains("188 万元"));
        assert!(ctx.text.contains("里程碑付款"));
        assert!(ctx.text.chars().count() <= 600);
        assert!(ctx.snippet.contains("188"));
    }

    #[test]
    fn extract_relevant_context_hits_pure_transcript_and_dual_windows() {
        let body = "# 会议纪要\n\n本次例会同步了设计排期与 UI 细节，整体进展平稳。";
        let transcript = (0..40)
            .map(|i| {
                if i == 28 {
                    "[00:28:12] 张总原话：关于 Redis 缓存击穿问题，必须采用互斥锁加逻辑过期双保险方案。".to_string()
                } else {
                    format!("[00:{:02}:00] 例行同步普通模块开发状态与测试排期。", i)
                }
            })
            .collect::<Vec<_>>()
            .join("\n");

        let tokens = vec!["redis".into(), "缓存击穿".into(), "逻辑过期".into()];
        let ctx = extract_relevant_context(body, &transcript, "Redis 缓存击穿 逻辑过期", &tokens, 500);
        assert_eq!(ctx.source_kind, "transcript");
        assert!(ctx.text.contains("逻辑过期双保险方案"));
        assert!(ctx.text.chars().count() <= 500);

        // 双窗口测试：正文和逐字稿均有高密命中
        let body2 = "# 方案概述\n\n我们采用 Redis 互斥锁防止缓存击穿，降低数据库压力。\n\n"
            .to_string()
            + &"其它无关补充说明。".repeat(80);
        let ctx_dual =
            extract_relevant_context(&body2, &transcript, "Redis 缓存击穿 互斥锁", &tokens, 800);
        assert!(ctx_dual.text.contains("\n...\n"), "expected dual window merge: {}", ctx_dual.text);
        assert!(ctx_dual.text.contains("降低数据库压力"));
        assert!(ctx_dual.text.contains("逻辑过期双保险方案"));
        assert!(ctx_dual.text.chars().count() <= 800);
    }

    #[test]
    fn extract_relevant_context_handles_mixed_cjk_english_and_emoji_utf8() {
        let body = "🚀启动说明：\n".repeat(40)
            + "核心架构使用 Rust + SQLite FTS5 + CoreML 加速🎉，端侧延迟控制在 12ms 以内。"
            + &"附加 emoji 🧪✨ 结尾文本。".repeat(30);
        let tokens = vec!["rust".into(), "coreml".into(), "12ms".into()];
        let ctx = extract_relevant_context(&body, "", "Rust CoreML 12ms", &tokens, 320);
        assert!(ctx.text.contains("CoreML 加速🎉"));
        assert!(ctx.text.contains("12ms"));
        assert!(ctx.text.chars().count() <= 320);
    }
}
