import type {
  DocxCellLayout,
  DocxDynamicTableGroup,
  DocxTemplateLayout,
} from "@/types/mote";

export type LineRange = [number, number];

interface ParsedKvEntry {
  value: string;
  lineRange: LineRange;
}

interface ParsedSection {
  heading: string;
  normHeading: string;
  body: string;
  bodyWithoutKv: string;
  lineRange: LineRange;
  nonKvLineRange?: LineRange;
}

interface ParsedMdTable {
  sectionHeading: string;
  normHeading: string;
  headers: string[];
  normHeaders: string[];
  rows: string[][];
  rawMarkdown: string;
  lineRange: LineRange;
  rowLineRanges: LineRange[];
}

interface ParsedTodoItem {
  text: string;
  lineRange: LineRange;
}

interface ParsedMarkdownDoc {
  title: string;
  kvMap: Map<string, ParsedKvEntry>;
  sections: ParsedSection[];
  tables: ParsedMdTable[];
  todos: ParsedTodoItem[];
}

export interface MappedLeftoverSection {
  heading: string;
  body: string;
  markdown: string;
  sourceLineRange?: LineRange;
}

export interface MappedDocxPreviewData {
  /** key: `${tableIndex}:${rowIndex}:${cellIndex}` -> value text (null 表示骨架未匹配到该字段) */
  fieldValues: Map<string, string | null>;
  /** key: `${tableIndex}:${rowIndex}:${cellIndex}` -> 对应左侧 Markdown 起始/结束行号（1-based） */
  fieldLineRanges: Map<string, LineRange>;
  /** key: `${tableIndex}:${rowIndex}:${cellIndex}` -> markdown body to render inside rich cell */
  richBlocks: Map<string, string>;
  /** key: `${tableIndex}:${rowIndex}:${cellIndex}` -> 对应左侧 Markdown 一个或多个行号区间（1-based） */
  richBlockLineRanges: Map<string, LineRange[]>;
  /** key: `${tableIndex}:${templateRowIndex}` -> dynamic rows aligned to columns */
  dynamicRows: Map<string, string[][]>;
  /** key: `${tableIndex}:${templateRowIndex}` -> 整组动态表/待办在左侧 Markdown 中的行号区间 */
  dynamicGroupLineRanges: Map<string, LineRange>;
  /** key: `${tableIndex}:${templateRowIndex}` -> 每条动态行在左侧 Markdown 中的行号区间 */
  dynamicRowLineRanges: Map<string, (LineRange | undefined)[]>;
  /** 用户在编辑骨架后未匹配到原 Word 表格的字段清单（温和提醒与一键补插用） */
  unmatchedFieldKeys: string[];
  /** 当母版不存在任何 rich_block_slot 时，将追加到表格末尾的新增章节（与后端导出行为 100% 对齐） */
  leftoverSections: MappedLeftoverSection[];
}

const SUMMARY_START_MARKER = "<!-- mote:summary:start -->";
const SUMMARY_END_MARKER = "<!-- mote:summary:end -->";

const DYNAMIC_HEADER_KWS = [
  "#no",
  "no.",
  "序号",
  "编号",
  "后续跟进",
  "follow up",
  "行动项",
  "待办",
  "负责人",
  "owner",
  "责任人",
  "计划完成",
  "scheduled",
  "截止日期",
  "deadline",
  "交付物",
  "里程碑",
  "风险",
  "状态",
  "status",
  "优先级",
  "备注",
];

const GENERIC_META_HEADERS = new Set([
  "项目",
  "字段",
  "信息",
  "键",
  "属性",
  "field",
]);

const TITLE_FALLBACK_KEYS = new Set([
  "会议名称",
  "会议主题",
  "主题",
  "文档标题",
  "项目名称",
]);

function normalizeSlotKey(key: string): string {
  const base = (key.split("/")[0] ?? key)
    .trim()
    .replace(/[:：\s]+$/g, "")
    .toLowerCase();
  return base.replace(/[\s*#]/g, "");
}

function isDynamicHeaderKeyword(text: string): boolean {
  const lower = text.trim().toLowerCase();
  return (
    DYNAMIC_HEADER_KWS.some((k) => lower.includes(k)) ||
    lower === "no" ||
    lower === "#"
  );
}

function isDocumentTitleBanner(text: string): boolean {
  const lower = text.trim().toLowerCase();
  return (
    lower.includes("会议纪要") ||
    lower.includes("meeting minutes") ||
    lower.includes("报告")
  );
}

function looksLikeFieldLabel(s: string): boolean {
  const t = s.trim();
  if (!t || t.length > 20) return false;
  if (/[。；，]$/.test(t)) return false;
  if (/^[\d\-/: ]+$/.test(t)) return false;
  return true;
}

function cleanCellKey(raw: string): string {
  return raw
    .trim()
    .replace(/^\*+|\*+$/g, "")
    .replace(/[:：\s]+$/g, "")
    .trim();
}

function splitMdTableCells(line: string): string[] {
  let s = line.trim();
  if (s.startsWith("|")) s = s.slice(1);
  if (s.endsWith("|")) {
    let bs = 0;
    for (let k = s.length - 2; k >= 0 && s[k] === "\\"; k--) bs++;
    if (bs % 2 === 0) {
      s = s.slice(0, -1);
    }
  }
  const cells: string[] = [];
  let cur = "";
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (ch === "\\" && i + 1 < s.length && s[i + 1] === "|") {
      cur += "|";
      i += 1;
    } else if (ch === "|") {
      cells.push(cur.trim());
      cur = "";
    } else {
      cur += ch;
    }
  }
  cells.push(cur.trim());
  return cells;
}

function isMdTableSeparator(line: string): boolean {
  const t = line.trim();
  if (!t.startsWith("|") || !t.endsWith("|")) return false;
  const cells = splitMdTableCells(t);
  return (
    cells.length > 0 &&
    cells.every((c) => c.trim().length > 0 && /^[-:\s]+$/.test(c.trim()))
  );
}

function extractMarkdownKv(line: string): [string, string] | null {
  let s = line.trim();
  if (s.startsWith("- ") || s.startsWith("* ")) {
    s = s.slice(2).trim();
  }
  if (!s || s.startsWith("[") || s.startsWith("#") || s.startsWith(">")) {
    return null;
  }

  let rawKey = "";
  let rawVal = "";
  if (s.startsWith("**")) {
    const close = s.indexOf("**", 2);
    if (close < 0) return null;
    const keyPart = s.slice(2, close);
    const after = s.slice(close + 2).trim();
    if (after.startsWith("：") || after.startsWith(":")) {
      rawKey = keyPart;
      rawVal = after.slice(1).trim();
    } else if (keyPart.endsWith("：") || keyPart.endsWith(":")) {
      rawKey = keyPart.slice(0, -1);
      rawVal = after;
    } else {
      return null;
    }
  } else {
    if (/^\d{1,2}:\d{2}/.test(s)) return null;
    const zhIdx = s.indexOf("：");
    const enIdx = s.indexOf(":");
    const sepIdx =
      zhIdx >= 0 && enIdx >= 0
        ? Math.min(zhIdx, enIdx)
        : zhIdx >= 0
          ? zhIdx
          : enIdx;
    if (sepIdx < 0) return null;
    if (s[sepIdx] === ":" && s.slice(sepIdx, sepIdx + 3) === "://") {
      return null;
    }
    rawKey = s.slice(0, sepIdx).trim();
    rawVal = s.slice(sepIdx + 1).trim();
  }

  const key = rawKey.replace(/^\*+|\*+$/g, "").trim();
  if (!key || key.length > 22) return null;
  return [key, rawVal];
}

function insertKv(
  map: Map<string, ParsedKvEntry>,
  key: string,
  val: string,
  lineRange: LineRange,
) {
  const trimmedVal = val.trim();
  const entry: ParsedKvEntry = { value: trimmedVal, lineRange };
  const norm = normalizeSlotKey(key);
  if (norm && !map.has(norm)) {
    map.set(norm, entry);
  }
  const fullNorm = key.trim().toLowerCase();
  if (fullNorm && !map.has(fullNorm)) {
    map.set(fullNorm, entry);
  }
}

function fieldKeyAliases(slotKey: string): string[] {
  const norm = normalizeSlotKey(slotKey);
  const list = [norm, slotKey.trim().toLowerCase()];
  const aliasMap: Record<string, string[]> = {
    会议名称: ["会议名称", "会议主题", "主题", "标题"],
    会议主题: ["会议名称", "会议主题", "主题", "标题"],
    主题: ["会议名称", "会议主题", "主题", "标题"],
    会议时间: ["会议时间", "会议日期", "日期", "时间"],
    会议日期: ["会议时间", "会议日期", "日期", "时间"],
    日期: ["会议时间", "会议日期", "日期", "时间"],
    时间: ["会议时间", "会议日期", "日期", "时间"],
    参会人员: ["参会人员", "参与人", "参会人", "与会人员", "参与人员"],
    参与人: ["参会人员", "参与人", "参会人", "与会人员", "参与人员"],
    参会人: ["参会人员", "参与人", "参会人", "与会人员", "参与人员"],
    与会人员: ["参会人员", "参与人", "参会人", "与会人员", "参与人员"],
    会议主持: ["会议主持", "主持人", "主持"],
    主持人: ["会议主持", "主持人", "主持"],
    会议记录: ["会议记录", "记录人", "记录"],
    记录人: ["会议记录", "记录人", "记录"],
    会议地点: ["会议地点", "地点"],
    地点: ["会议地点", "地点"],
    主办方: ["主办方", "发起方", "组织方"],
    发起方: ["主办方", "发起方", "组织方"],
    议题: ["议题", "会议议题", "核心议题", "主题"],
  };
  for (const extra of aliasMap[norm] ?? []) {
    if (!list.includes(extra)) list.push(extra);
  }
  return list;
}

function parseStructuredMarkdown(
  md: string,
  title = "",
): ParsedMarkdownDoc {
  const kvMap = new Map<string, ParsedKvEntry>();
  const sections: ParsedSection[] = [];
  const tables: ParsedMdTable[] = [];
  const todos: ParsedTodoItem[] = [];

  const lines = md.replace(/\r\n/g, "\n").split("\n");
  let currentHeading = "";
  let currentHeadingLine: number | null = null;
  let currentLines: { text: string; lineNo: number }[] = [];
  let currentNonKvLines: { text: string; lineNo: number }[] = [];

  const flushSection = () => {
    const body = currentLines
      .map((l) => l.text)
      .join("\n")
      .trim();
    const bodyWithoutKv = currentNonKvLines
      .map((l) => l.text)
      .join("\n")
      .trim();
    const trimmedHeading = currentHeading.trim();
    if (trimmedHeading || body) {
      const nonEmptyLines = currentLines.filter((l) => l.text.trim().length > 0);
      const startLine =
        currentHeadingLine ??
        nonEmptyLines[0]?.lineNo ??
        currentLines[0]?.lineNo ??
        1;
      const endLine =
        nonEmptyLines[nonEmptyLines.length - 1]?.lineNo ?? startLine;

      const nonEmptyNonKv = currentNonKvLines.filter(
        (l) => l.text.trim().length > 0,
      );
      const nonKvLineRange: LineRange | undefined =
        nonEmptyNonKv.length > 0
          ? [
              nonEmptyNonKv[0].lineNo,
              nonEmptyNonKv[nonEmptyNonKv.length - 1].lineNo,
            ]
          : undefined;

      sections.push({
        heading: trimmedHeading,
        normHeading: normalizeSlotKey(trimmedHeading),
        body,
        bodyWithoutKv,
        lineRange: [startLine, Math.max(startLine, endLine)],
        nonKvLineRange,
      });
    }
    currentHeading = "";
    currentHeadingLine = null;
    currentLines = [];
    currentNonKvLines = [];
  };

  let fence: { char: "`" | "~"; len: number } | null = null;
  let i = 0;
  while (i < lines.length) {
    const rawLine = lines[i];
    const lineNo = i + 1;
    const trimmed = rawLine.trim();

    // 跳过 summary 起止注释标记行但保留行号对齐
    if (
      fence === null &&
      (trimmed === SUMMARY_START_MARKER || trimmed === SUMMARY_END_MARKER)
    ) {
      i += 1;
      continue;
    }

    if (fence === null) {
      const openMatch = rawLine.match(/^[ ]{0,3}(`{3,}|~{3,})(.*)$/);
      if (openMatch) {
        const ch = openMatch[1][0] as "`" | "~";
        if (!(ch === "`" && openMatch[2].includes("`"))) {
          fence = { char: ch, len: openMatch[1].length };
          currentLines.push({ text: rawLine, lineNo });
          currentNonKvLines.push({ text: rawLine, lineNo });
          i += 1;
          continue;
        }
      }
    } else {
      const closeMatch = rawLine.match(/^[ ]{0,3}(`{3,}|~{3,})[ \t]*$/);
      if (
        closeMatch &&
        closeMatch[1][0] === fence.char &&
        closeMatch[1].length >= fence.len
      ) {
        fence = null;
      }
      currentLines.push({ text: rawLine, lineNo });
      currentNonKvLines.push({ text: rawLine, lineNo });
      i += 1;
      continue;
    }

    if (
      trimmed.startsWith("## ") ||
      (trimmed.startsWith("# ") && !trimmed.startsWith("### "))
    ) {
      flushSection();
      currentHeading = trimmed.replace(/^#+/, "").trim();
      currentHeadingLine = lineNo;
      i += 1;
      continue;
    }

    if (
      trimmed.startsWith("|") &&
      trimmed.endsWith("|") &&
      i + 1 < lines.length &&
      isMdTableSeparator(lines[i + 1])
    ) {
      const tableStartLine = lineNo;
      const headers = splitMdTableCells(trimmed);
      const headerLineNo = lineNo;
      i += 2;
      const rows: string[][] = [];
      const rowLineRanges: LineRange[] = [];
      let tableEndLine = tableStartLine + 1;
      while (i < lines.length) {
        const rowLine = lines[i].trim();
        const rLineNo = i + 1;
        if (rowLine.startsWith("|") && rowLine.endsWith("|")) {
          const cells = splitMdTableCells(rowLine);
          if (!cells.every((c) => !c)) {
            rows.push(cells);
            rowLineRanges.push([rLineNo, rLineNo]);
          }
          tableEndLine = rLineNo;
          i += 1;
        } else {
          break;
        }
      }

      let consumedAsMeta = false;
      if (
        headers.length === 4 &&
        !headers.some((h) => isDynamicHeaderKeyword(h))
      ) {
        const h0 = cleanCellKey(headers[0]);
        const h2 = cleanCellKey(headers[2]);
        const isGeneric =
          GENERIC_META_HEADERS.has(h0.toLowerCase()) &&
          GENERIC_META_HEADERS.has(h2.toLowerCase());
        const rowsLookKv =
          rows.length > 0 &&
          rows.every(
            (r) =>
              r.length === 4 &&
              looksLikeFieldLabel(cleanCellKey(r[0])) &&
              looksLikeFieldLabel(cleanCellKey(r[2])),
          );
        if (isGeneric || rowsLookKv) {
          if (
            !isGeneric &&
            looksLikeFieldLabel(h0) &&
            looksLikeFieldLabel(h2)
          ) {
            insertKv(kvMap, h0, headers[1], [headerLineNo, headerLineNo]);
            insertKv(kvMap, h2, headers[3], [headerLineNo, headerLineNo]);
          }
          rows.forEach((r, rIdx) => {
            const range = rowLineRanges[rIdx] ?? [tableStartLine, tableEndLine];
            if (r.length >= 4) {
              const k1 = cleanCellKey(r[0]);
              const k2 = cleanCellKey(r[2]);
              if (looksLikeFieldLabel(k1)) insertKv(kvMap, k1, r[1], range);
              if (looksLikeFieldLabel(k2)) insertKv(kvMap, k2, r[3], range);
            }
          });
          consumedAsMeta = true;
        }
      } else if (
        headers.length === 2 &&
        !isDynamicHeaderKeyword(headers[0])
      ) {
        const h0 = cleanCellKey(headers[0]);
        const isGeneric = GENERIC_META_HEADERS.has(h0.toLowerCase());
        const rowsLookKv =
          rows.length > 0 &&
          rows.every(
            (r) => r.length >= 2 && looksLikeFieldLabel(cleanCellKey(r[0])),
          );
        if (isGeneric || rowsLookKv) {
          if (!isGeneric && looksLikeFieldLabel(h0)) {
            insertKv(kvMap, h0, headers[1], [headerLineNo, headerLineNo]);
          }
          rows.forEach((r, rIdx) => {
            const range = rowLineRanges[rIdx] ?? [tableStartLine, tableEndLine];
            if (r.length >= 2) {
              const k = cleanCellKey(r[0]);
              if (looksLikeFieldLabel(k)) insertKv(kvMap, k, r[1], range);
            }
          });
          consumedAsMeta = true;
        }
      }

      if (!consumedAsMeta) {
        const tblIdx = tables.length;
        const rawTableMd = [
          `| ${headers.join(" | ")} |`,
          `| ${headers.map(() => "---").join(" | ")} |`,
          ...rows.map((r) => `| ${r.join(" | ")} |`),
        ].join("\n");
        const anchorLine = `<!-- mote:md_table:${tblIdx} -->`;
        tables.push({
          sectionHeading: currentHeading,
          normHeading: normalizeSlotKey(currentHeading),
          headers,
          normHeaders: headers.map((h) => normalizeSlotKey(h)),
          rows,
          rawMarkdown: rawTableMd,
          lineRange: [tableStartLine, tableEndLine],
          rowLineRanges,
        });
        currentLines.push({ text: anchorLine, lineNo: tableStartLine });
        currentNonKvLines.push({ text: anchorLine, lineNo: tableStartLine });
      }
      continue;
    }

    // 复选框待办收集（与后端一致，用于没有显式表格时的动态表兜底）
    const todoMatch = trimmed.match(/^-\s*\[[ xX]\]\s+(.+)$/);
    if (todoMatch) {
      const cleanTodo = todoMatch[1].trim();
      if (cleanTodo) {
        todos.push({ text: cleanTodo, lineRange: [lineNo, lineNo] });
      }
    }

    const kv = extractMarkdownKv(trimmed);
    if (kv) {
      insertKv(kvMap, kv[0], kv[1], [lineNo, lineNo]);
      currentLines.push({ text: rawLine, lineNo });
      i += 1;
      continue;
    }

    currentLines.push({ text: rawLine, lineNo });
    currentNonKvLines.push({ text: rawLine, lineNo });
    i += 1;
  }

  flushSection();
  return { title: title.trim(), kvMap, sections, tables, todos };
}

function lookupFieldValue(
  slotKey: string,
  parsed: ParsedMarkdownDoc,
): { value: string; lineRange?: LineRange; matchedSectionIdx?: number } | null {
  const aliases = fieldKeyAliases(slotKey);
  for (const cand of aliases) {
    const entry = parsed.kvMap.get(cand);
    if (entry && entry.value.trim().length > 0) {
      return { value: entry.value, lineRange: entry.lineRange };
    }
  }
  for (let idx = 0; idx < parsed.sections.length; idx += 1) {
    const sec = parsed.sections[idx];
    if (aliases.includes(sec.normHeading) && sec.body.trim().length > 0) {
      return {
        value: sec.body,
        lineRange: sec.lineRange,
        matchedSectionIdx: idx,
      };
    }
  }
  // 与后端一致：若是「会议名称 / 会议主题 / 主题 / 文档标题 / 项目名称」且正文未单独列出，回退到文档标题
  const norm = normalizeSlotKey(slotKey);
  if (TITLE_FALLBACK_KEYS.has(norm) && parsed.title.length > 0) {
    return { value: parsed.title };
  }
  return null;
}

const MD_TABLE_ANCHOR_RE = /^<!-- mote:md_table:(\d+) -->$/;

function expandSectionBodyWithUnusedTables(
  rawBody: string,
  tables: ParsedMdTable[],
  usedTables: Set<number>,
): string {
  const outLines: string[] = [];
  for (const line of rawBody.split("\n")) {
    const m = line.trim().match(MD_TABLE_ANCHOR_RE);
    if (m) {
      const idx = Number(m[1]);
      if (!usedTables.has(idx) && tables[idx]?.rawMarkdown) {
        outLines.push(tables[idx].rawMarkdown);
      }
      continue;
    }
    outLines.push(line);
  }
  return outLines.join("\n").trim();
}

function matchDynamicRows(
  grp: DocxDynamicTableGroup,
  parsed: ParsedMarkdownDoc,
  usedTables: Set<number>,
  usedSections: Set<number>,
): {
  rows: string[][];
  groupLineRange?: LineRange;
  rowLineRanges: (LineRange | undefined)[];
} {
  const targetCols = grp.columns.length;
  const grpNorm = normalizeSlotKey(grp.section_key);
  const normGrpCols = grp.columns
    .map((col) => normalizeSlotKey(col))
    .filter(Boolean);
  let bestIdx: number | null = null;
  let bestScore = 0;

  parsed.tables.forEach((tbl, idx) => {
    if (usedTables.has(idx) || tbl.rows.length === 0) return;
    let score = 1;
    if (tbl.headers.length === targetCols) score += 4;
    const secNorm = tbl.normHeading;
    if (
      secNorm &&
      grpNorm &&
      (secNorm.includes(grpNorm) || grpNorm.includes(secNorm))
    ) {
      score += 5;
    }
    for (const cn of normGrpCols) {
      if (
        tbl.normHeaders.some(
          (hn) => hn && (hn === cn || hn.includes(cn) || cn.includes(hn)),
        )
      ) {
        score += 2;
      }
    }
    if (score > bestScore) {
      bestScore = score;
      bestIdx = idx;
    }
  });

  if (bestIdx !== null) {
    usedTables.add(bestIdx);
    const tbl = parsed.tables[bestIdx];
    let sectionStartLine: number | undefined;
    parsed.sections.forEach((sec, sidx) => {
      const bodyWithoutConsumedTables = expandSectionBodyWithUnusedTables(
        sec.body,
        parsed.tables,
        usedTables,
      );
      if (sec.heading === tbl.sectionHeading && !bodyWithoutConsumedTables) {
        usedSections.add(sidx);
        sectionStartLine = sec.lineRange[0];
      }
    });

    const firstColIsIndex = Boolean(
      grp.columns[0] && /(^#$|no|序号|编号)/i.test(grp.columns[0].trim()),
    );

    const mappedRows = tbl.rows.map((row, rowIdx) => {
      const out = new Array<string>(targetCols).fill("");
      if (row.length === targetCols) {
        row.forEach((v, c) => {
          out[c] = v;
        });
      } else if (firstColIsIndex && row.length + 1 === targetCols) {
        out[0] = String(rowIdx + 1);
        row.forEach((v, c) => {
          out[c + 1] = v;
        });
      } else {
        row.slice(0, targetCols).forEach((v, c) => {
          out[c] = v;
        });
      }
      if (firstColIsIndex && !out[0].trim()) {
        out[0] = String(rowIdx + 1);
      }
      return out;
    });

    const groupStart = sectionStartLine
      ? Math.min(sectionStartLine, tbl.lineRange[0])
      : tbl.lineRange[0];
    return {
      rows: mappedRows,
      groupLineRange: [groupStart, tbl.lineRange[1]],
      rowLineRanges: tbl.rowLineRanges,
    };
  }

  // 与后端一致兜底：正文中没写 Markdown 表格但有 `- [ ]` 行动项待办，自动填充到动态跟进表
  if (parsed.todos.length > 0 && targetCols >= 2) {
    const todoRows = parsed.todos.map((item, idx) => {
      const row = new Array<string>(targetCols).fill("");
      row[0] = String(idx + 1);
      row[1] = item.text;
      if (targetCols >= 3) row[2] = "待定";
      if (targetCols >= 4) row[3] = "待定";
      return row;
    });
    const rowRanges = parsed.todos.map((item) => item.lineRange);
    const groupRange: LineRange = [
      parsed.todos[0].lineRange[0],
      parsed.todos[parsed.todos.length - 1].lineRange[1],
    ];
    return {
      rows: todoRows,
      groupLineRange: groupRange,
      rowLineRanges: rowRanges,
    };
  }

  return { rows: [], rowLineRanges: [] };
}

function matchRichBlock(
  cell: DocxCellLayout,
  parsed: ParsedMarkdownDoc,
  usedTables: Set<number>,
  usedSections: Set<number>,
): { markdown: string; lineRanges: LineRange[] } {
  const slotKey = cell.slot_key || "主要内容";
  const targetNorm = normalizeSlotKey(slotKey);

  // 1. 按章节名精确 / 模糊匹配
  for (let idx = 0; idx < parsed.sections.length; idx++) {
    if (usedSections.has(idx)) continue;
    const sec = parsed.sections[idx];
    const secNorm = sec.normHeading;
    const matched =
      Boolean(secNorm && targetNorm) &&
      (secNorm === targetNorm ||
        secNorm.includes(targetNorm) ||
        targetNorm.includes(secNorm) ||
        (targetNorm === "主要内容" &&
          [
            "主要内容",
            "核心内容",
            "会议内容",
            "讨论内容",
            "主要沟通内容",
            "核心结论",
          ].includes(secNorm)));
    const expanded = expandSectionBodyWithUnusedTables(
      sec.body,
      parsed.tables,
      usedTables,
    );
    if (matched && expanded) {
      usedSections.add(idx);
      return { markdown: expanded, lineRanges: [sec.lineRange] };
    }
  }

  // 2. 与后端一致：若该大格已知 sub_headings 且正文将其写为顶级 ## 章节，自动聚合填入同一大格
  const subHeadings = cell.sub_headings ?? [];
  if (subHeadings.length > 0) {
    const combinedParts: string[] = [];
    const combinedRanges: LineRange[] = [];
    for (const sub of subHeadings) {
      const subNorm = normalizeSlotKey(sub);
      if (!subNorm) continue;
      for (let idx = 0; idx < parsed.sections.length; idx++) {
        if (usedSections.has(idx)) continue;
        const sec = parsed.sections[idx];
        const secNorm = sec.normHeading;
        if (
          secNorm &&
          (secNorm === subNorm ||
            secNorm.includes(subNorm) ||
            subNorm.includes(secNorm))
        ) {
          usedSections.add(idx);
          const headingPart = sec.heading.trim() ? `### ${sec.heading.trim()}\n` : "";
          const bodyPart = expandSectionBodyWithUnusedTables(
            sec.body,
            parsed.tables,
            usedTables,
          );
          if (headingPart || bodyPart) {
            combinedParts.push(`${headingPart}${bodyPart}`.trim());
            combinedRanges.push(sec.lineRange);
          }
        }
      }
    }
    if (combinedParts.length > 0) {
      return {
        markdown: combinedParts.join("\n\n"),
        lineRanges: combinedRanges,
      };
    }
  }

  return { markdown: "", lineRanges: [] };
}

/**
 * 将唯一事实源 `output_structure`（或真实试套笔记 Markdown）实时映射回原 Word 表格布局的每个槽位，
 * 保证「Word 原表样式预览」「笔记排版预览」与最终导出 Word 100% 同源一致、并支持光标行双向高亮联动。
 */
export function mapMarkdownToDocxLayout(
  layout: DocxTemplateLayout,
  markdownBody: string,
  title = "",
): MappedDocxPreviewData {
  const parsed = parseStructuredMarkdown(markdownBody, title);
  const fieldValues = new Map<string, string | null>();
  const fieldLineRanges = new Map<string, LineRange>();
  const richBlocks = new Map<string, string>();
  const richBlockLineRanges = new Map<string, LineRange[]>();
  const dynamicRows = new Map<string, string[][]>();
  const dynamicGroupLineRanges = new Map<string, LineRange>();
  const dynamicRowLineRanges = new Map<string, (LineRange | undefined)[]>();
  const unmatchedFieldKeys: string[] = [];

  const usedSections = new Set<number>();
  const usedTables = new Set<number>();

  let lastRichCoord: string | null = null;

  // 与后端严格对齐为多遍遍历：
  // 1) 先遍历所有表完成 FieldSlot（标记独立章节命中防末尾重出）与全部 DynamicGroup（防多表下被 rich_block 抢占）
  for (const table of layout.tables) {
    for (const row of table.rows) {
      if (
        row.kind === "spacer" ||
        row.kind === "dynamic_header" ||
        row.kind === "dynamic_template_row" ||
        row.kind === "dropped_sample_row"
      ) {
        continue;
      }
      for (const cell of row.cells) {
        if (cell.vmerge_continue || cell.role !== "field_slot") continue;
        const coord = `${table.table_index}:${row.row_index}:${cell.cell_index}`;
        const key = cell.slot_key || "";
        const lookup = key ? lookupFieldValue(key, parsed) : null;
        const val = lookup
          ? expandSectionBodyWithUnusedTables(
              lookup.value,
              parsed.tables,
              usedTables,
            )
          : null;
        fieldValues.set(coord, val);
        if (lookup?.lineRange) {
          fieldLineRanges.set(coord, lookup.lineRange);
        }
        if (lookup?.matchedSectionIdx !== undefined) {
          usedSections.add(lookup.matchedSectionIdx);
        }
        if (val === null && key && !unmatchedFieldKeys.includes(key)) {
          unmatchedFieldKeys.push(key);
        }
      }
    }
  }

  for (const table of layout.tables) {
    for (const grp of table.dynamic_groups) {
      const grpKey = `${table.table_index}:${grp.template_row_index}`;
      const matchedDyn = matchDynamicRows(grp, parsed, usedTables, usedSections);
      dynamicRows.set(grpKey, matchedDyn.rows);
      if (matchedDyn.groupLineRange) {
        dynamicGroupLineRanges.set(grpKey, matchedDyn.groupLineRange);
      }
      dynamicRowLineRanges.set(grpKey, matchedDyn.rowLineRanges);
    }
  }

  // 2) 再遍历所有表处理 RichBlockSlot
  for (const table of layout.tables) {
    for (const row of table.rows) {
      if (
        row.kind === "spacer" ||
        row.kind === "dynamic_header" ||
        row.kind === "dynamic_template_row" ||
        row.kind === "dropped_sample_row"
      ) {
        continue;
      }

      for (const cell of row.cells) {
        if (cell.vmerge_continue || cell.role !== "rich_block_slot") continue;
        const coord = `${table.table_index}:${row.row_index}:${cell.cell_index}`;
        lastRichCoord = coord;
        const matchedRich = matchRichBlock(cell, parsed, usedTables, usedSections);
        richBlocks.set(coord, matchedRich.markdown);
        if (matchedRich.lineRanges.length > 0) {
          richBlockLineRanges.set(coord, matchedRich.lineRanges);
        }
      }
    }
  }

  // 收集未被消费的额外章节：
  // - 若存在 rich_block_slot，并入最后一个大段内容格（与后端导出兜底 100% 一致）
  // - 若母版无任何 rich_block_slot，产出 leftoverSections 供预览在表格末尾独立渲染
  const leftoverItems: MappedLeftoverSection[] = [];
  parsed.sections.forEach((sec, idx) => {
    if (usedSections.has(idx)) return;
    const normH = sec.normHeading;
    if (
      normH === "基本信息" ||
      normH === "会议概览" ||
      normH === "会议信息" ||
      normH === "基础信息" ||
      isDocumentTitleBanner(sec.heading)
    ) {
      const extraBody = expandSectionBodyWithUnusedTables(
        sec.bodyWithoutKv,
        parsed.tables,
        usedTables,
      );
      if (extraBody) {
        leftoverItems.push({
          heading: "",
          body: extraBody,
          markdown: extraBody,
          sourceLineRange: sec.nonKvLineRange ?? sec.lineRange,
        });
      }
      return;
    }
    const expandedBody = expandSectionBodyWithUnusedTables(
      sec.body,
      parsed.tables,
      usedTables,
    );
    if (expandedBody) {
      const heading = sec.heading.trim();
      leftoverItems.push({
        heading,
        body: expandedBody,
        markdown: heading ? `### ${heading}\n${expandedBody}` : expandedBody,
        sourceLineRange: sec.lineRange,
      });
    }
  });

  let leftoverSections: MappedLeftoverSection[] = [];
  if (leftoverItems.length > 0) {
    if (lastRichCoord) {
      const existing = richBlocks.get(lastRichCoord) || "";
      richBlocks.set(
        lastRichCoord,
        [existing, ...leftoverItems.map((item) => item.markdown)]
          .filter(Boolean)
          .join("\n\n"),
      );
      const existingRanges = richBlockLineRanges.get(lastRichCoord) ?? [];
      const extraRanges = leftoverItems
        .map((item) => item.sourceLineRange)
        .filter((r): r is LineRange => Boolean(r));
      if (existingRanges.length > 0 || extraRanges.length > 0) {
        richBlockLineRanges.set(lastRichCoord, [
          ...existingRanges,
          ...extraRanges,
        ]);
      }
    } else {
      leftoverSections = leftoverItems;
    }
  }

  return {
    fieldValues,
    fieldLineRanges,
    richBlocks,
    richBlockLineRanges,
    dynamicRows,
    dynamicGroupLineRanges,
    dynamicRowLineRanges,
    unmatchedFieldKeys,
    leftoverSections,
  };
}
