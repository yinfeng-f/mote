use std::collections::HashSet;

use serde::{Deserialize, Serialize};

/// 触发父子分层切块的长笔记字符数阈值（正文字符数 + 逐字稿字符数严格大于该值才切块；短笔记零切块）
pub const LONG_NOTE_CHUNK_THRESHOLD_CHARS: usize = 1200;

const PARENT_TARGET_CHARS: usize = 1200;
const PARENT_MAX_CHARS: usize = 1500;
const CHILD_TARGET_CHARS: usize = 420;
const CHILD_MIN_BREAK_CHARS: usize = 300;
const CHILD_MAX_CHARS: usize = 500;
const CHILD_OVERLAP_CHARS: usize = 70;
const CONTEXT_SLIDE_WINDOW_CHARS: usize = 300;
const CONTEXT_SLIDE_STEP_CHARS: usize = 220;
const SNIPPET_MAX_CHARS: usize = 160;

/// 长笔记父子分层切块描述（用于子块向量索引与父块回溯）。
///
/// 所有 `parent_start`、`parent_end`、`child_start`、`child_end` 均为相对于对应源文本
///（`source_kind == "body"` 时相对于 `body`，`source_kind == "transcript"` 时相对于 `transcript`）
/// 的 **UTF-8 字符偏移 `[start, end)`**。
/// 还原原文时统一使用 [`slice_chars`]，保证多字节中文/Emoji 零越界、零 panic。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NoteChunkSpec {
    /// 稳定唯一的子块 ID，格式：`<note_id>#<source_kind>#<seq>`
    pub chunk_id: String,
    /// 子块来源：`"body"` | `"transcript"`
    pub source_kind: String,
    /// 笔记内全局递增子块序号（0, 1, 2, ...）
    pub seq: usize,
    /// 所属 Markdown 标题路径（如 `"架构评审 > 索引设计"`；无标题或逐字稿为空串）
    pub heading_path: String,
    /// 笔记内全局唯一父块索引（跨正文与逐字稿连续递增，便于调用方按父块去重）
    pub parent_idx: usize,
    /// 父块在源文本中的起始 UTF-8 字符偏移（含）
    pub parent_start: usize,
    /// 父块在源文本中的结束 UTF-8 字符偏移（不含）
    pub parent_end: usize,
    /// 子块在源文本中的起始 UTF-8 字符偏移（含）
    pub child_start: usize,
    /// 子块在源文本中的结束 UTF-8 字符偏移（不含）
    pub child_end: usize,
    /// 用于向量编码的子块文本（前置 `[title | heading_path]` 上下文头，严禁拼入 topics）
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

fn scan_lines(ci: &CharIndex<'_>) -> Vec<LineSpan> {
    let mut lines = Vec::new();
    let n = ci.len();
    let mut i = 0usize;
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

fn is_code_fence(line: &str) -> Option<char> {
    let trimmed = line.trim_start();
    if trimmed.starts_with("```") {
        Some('`')
    } else if trimmed.starts_with("~~~") {
        Some('~')
    } else {
        None
    }
}

#[derive(Debug, Clone)]
struct SectionBlock {
    heading_path: String,
    start: usize,
    end: usize,
}

/// 按 Markdown 标题切分正文为逻辑章节，代码块内的 `#` 不会被误判为标题
fn split_markdown_sections(ci: &CharIndex<'_>) -> Vec<SectionBlock> {
    let lines = scan_lines(ci);
    if lines.is_empty() {
        return Vec::new();
    }

    let mut sections: Vec<SectionBlock> = Vec::new();
    let mut heading_stack: Vec<(usize, String)> = Vec::new();
    let mut current_heading_path = String::new();
    let mut current_start: Option<usize> = None;
    let mut current_end: usize = 0;
    let mut active_fence: Option<char> = None;

    for line in &lines {
        let raw_line = ci.slice(line.start, line.end);
        if let Some(fence_ch) = is_code_fence(raw_line) {
            if active_fence == Some(fence_ch) {
                active_fence = None;
            } else if active_fence.is_none() {
                active_fence = Some(fence_ch);
            }
        }

        if active_fence.is_none() {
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

/// 将任意超长区间 `[start, end)` 按目标大小 `target` 与上限 `max_len` 切分为多个连续不重叠父块区间
fn split_span_into_parent_ranges(
    ci: &CharIndex<'_>,
    start: usize,
    end: usize,
    prefer_blank_lines: bool,
) -> Vec<(usize, usize)> {
    let Some((ts, te)) = ci.trim_span(start, end) else {
        return Vec::new();
    };
    if te - ts <= PARENT_MAX_CHARS {
        return vec![(ts, te)];
    }

    // 先按空行或单行切分为原子段，再贪心聚合至 ~1200 字符（上限 1500）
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
                let merged_len = ue.saturating_sub(cs);
                let cur_len = cur_end.saturating_sub(cs);
                if merged_len <= PARENT_MAX_CHARS
                    && (cur_len < PARENT_TARGET_CHARS || merged_len <= PARENT_TARGET_CHARS + 180)
                {
                    cur_end = ue;
                } else {
                    if let Some(trimmed) = ci.trim_span(cs, cur_end) {
                        parents.push(trimmed);
                    }
                    cur_start = Some(us);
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

/// 在单个父块 `[parent_start, parent_end)` 内按句/段切分子块（~350~500 字符，相邻 overlap ~70 字符）
fn split_parent_into_children(
    ci: &CharIndex<'_>,
    parent_start: usize,
    parent_end: usize,
) -> Vec<(usize, usize)> {
    let Some((ps, pe)) = ci.trim_span(parent_start, parent_end) else {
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

        // 计算下一个子块的 overlap 起点，严格保证向前推进避免死循环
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

/// 构造用于向量编码的子块文本：前置 `[title | heading_path]` 上下文头，**严禁拼入 topics**
fn format_chunk_embed_text(title: &str, heading_path: &str, child_text: &str) -> String {
    let clean_title = title.trim();
    let clean_heading = heading_path.trim();
    match (clean_title.is_empty(), clean_heading.is_empty()) {
        (false, false) => format!("[{} | {}]\n{}", clean_title, clean_heading, child_text),
        (false, true) => format!("[{}]\n{}", clean_title, child_text),
        (true, false) => format!("[{}]\n{}", clean_heading, child_text),
        (true, true) => child_text.to_string(),
    }
}

/// 对长笔记（正文 + 逐字稿总字符数 > [`LONG_NOTE_CHUNK_THRESHOLD_CHARS`]）执行父子分层切块。
///
/// - 短笔记（总字符数 ≤ 1200）返回空 `Vec`，零子块、零冗余存储；
/// - 正文按 Markdown 标题（`#`/`##`/`###`）切分父块（~1000~1500 字，超长节按空行二次切），
///   逐字稿按换行/段落聚合成 ~1200 字父块；
/// - 每个父块内按句/段切子块（~350~500 字，相邻 overlap ~70 字）；
/// - `embed_text` 前置 `[title | heading_path]`，绝不拼入 topics；
/// - 偏移字段均为精确 UTF-8 字符偏移，统一配合 [`slice_chars`] 使用。
pub fn build_parent_child_chunks(
    note_id: &str,
    title: &str,
    body: &str,
    transcript: &str,
) -> Vec<NoteChunkSpec> {
    let body_ci = CharIndex::new(body);
    let transcript_ci = CharIndex::new(transcript);
    if body_ci.len() + transcript_ci.len() <= LONG_NOTE_CHUNK_THRESHOLD_CHARS {
        return Vec::new();
    }

    let mut specs: Vec<NoteChunkSpec> = Vec::new();
    let mut seq = 0usize;
    let mut parent_idx = 0usize;

    // 1. 正文父子切块（Markdown 标题优先 + 超长节空行二次切）
    if body_ci.len() > 0 {
        let sections = split_markdown_sections(&body_ci);
        for sec in sections {
            let parent_ranges =
                split_span_into_parent_ranges(&body_ci, sec.start, sec.end, true);
            for (p_start, p_end) in parent_ranges {
                let child_ranges = split_parent_into_children(&body_ci, p_start, p_end);
                if child_ranges.is_empty() {
                    continue;
                }
                let this_parent_idx = parent_idx;
                parent_idx += 1;
                for (c_start, c_end) in child_ranges {
                    let child_text = body_ci.slice(c_start, c_end);
                    if child_text.trim().is_empty() {
                        continue;
                    }
                    let embed_text =
                        format_chunk_embed_text(title, &sec.heading_path, child_text);
                    specs.push(NoteChunkSpec {
                        chunk_id: format!("{}#body#{}", note_id, seq),
                        source_kind: "body".to_string(),
                        seq,
                        heading_path: sec.heading_path.clone(),
                        parent_idx: this_parent_idx,
                        parent_start: p_start,
                        parent_end: p_end,
                        child_start: c_start,
                        child_end: c_end,
                        embed_text,
                    });
                    seq += 1;
                }
            }
        }
    }

    // 2. 逐字稿父子切块（按换行/段落聚合成 ~1200 字父块）
    if transcript_ci.len() > 0 {
        let parent_ranges =
            split_span_into_parent_ranges(&transcript_ci, 0, transcript_ci.len(), false);
        for (p_start, p_end) in parent_ranges {
            let child_ranges = split_parent_into_children(&transcript_ci, p_start, p_end);
            if child_ranges.is_empty() {
                continue;
            }
            let this_parent_idx = parent_idx;
            parent_idx += 1;
            for (c_start, c_end) in child_ranges {
                let child_text = transcript_ci.slice(c_start, c_end);
                if child_text.trim().is_empty() {
                    continue;
                }
                let embed_text = format_chunk_embed_text(title, "", child_text);
                specs.push(NoteChunkSpec {
                    chunk_id: format!("{}#transcript#{}", note_id, seq),
                    source_kind: "transcript".to_string(),
                    seq,
                    heading_path: String::new(),
                    parent_idx: this_parent_idx,
                    parent_start: p_start,
                    parent_end: p_end,
                    child_start: c_start,
                    child_end: c_end,
                    embed_text,
                });
                seq += 1;
            }
        }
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

        // 验证代码块里的 # 没被误判为标题
        assert!(body_chunks
            .iter()
            .all(|c| !c.heading_path.contains("这行注释")));
        // 验证多级标题路径正确生成
        assert!(body_chunks
            .iter()
            .any(|c| c.heading_path == "项目背景 > 数据库索引设计 > 向量缓存同步"));

        // 验证正文与逐字稿父块索引无碰撞
        let body_parents: HashSet<usize> = body_chunks.iter().map(|c| c.parent_idx).collect();
        let tr_parents: HashSet<usize> = tr_chunks.iter().map(|c| c.parent_idx).collect();
        assert!(body_parents.is_disjoint(&tr_parents));

        // 逐条校验偏移不变式、slice_chars 精确还原与 embed_text 格式
        let body_len = body.chars().count();
        let tr_len = transcript.chars().count();
        for (i, c) in chunks.iter().enumerate() {
            assert_eq!(c.seq, i);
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
            assert!(c.embed_text.starts_with("[Mote 架构评审"));
        }

        // 验证同父块内相邻子块存在合理重叠
        let same_parent: Vec<&NoteChunkSpec> = body_chunks
            .iter()
            .copied()
            .filter(|c| c.parent_idx == body_chunks[0].parent_idx)
            .collect();
        if same_parent.len() >= 2 {
            assert!(same_parent[1].child_start < same_parent[0].child_end);
            let overlap = same_parent[0].child_end - same_parent[1].child_start;
            assert!(
                (30..=120).contains(&overlap),
                "unexpected overlap: {}",
                overlap
            );
        }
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
