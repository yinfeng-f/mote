import {
  Decoration,
  type DecorationSet,
  EditorView,
  ViewPlugin,
  type ViewUpdate,
  WidgetType,
} from "@codemirror/view";
import type { Range } from "@codemirror/state";
import { syntaxTree } from "@codemirror/language";
import { resolveAssetUrl } from "@/lib/moteApi";

// 模块级预编译正则，彻底消除逐行循环内重复创建 RegExp
const FENCE_LINE_RE = /^\s*(?:```|~~~)/;
const HEADING_RE = /^(#{1,6})\s+/;
const QUOTE_RE = /^(\s*>\s?)/;
const TASK_RE = /^(\s*[-*+]\s+)\[([ xX])\](\s+)/;
const IMG_RE = /!\[([^\]]*)\]\(([^)\s]+)(?:\s+"[^"]*")?\)/g;
const BOLD_RE = /\*\*([^*\n]+)\*\*/g;
const STRIKE_RE = /~~([^~\n]+)~~/g;
const INLINE_CODE_RE = /`([^`\n]+)`/g;
const LINK_RE = /(?<!!)\[([^\]]+)\]\((https?:\/\/[^)]+)\)/g;
const TAG_RE = /(?:^|\s)(#[\p{L}\p{N}_-]{1,24})(?=\s|$)/gu;
// 快速嗅探单行是否包含可能需要随光标展开/折叠的 Markdown 语法标记
const LINE_MARKDOWN_HINT_RE = /[#>`*~[\]!]/;
const INLINE_FOLDABLE_HINT_RE = /[`*~[\]!]/;

class TaskCheckboxWidget extends WidgetType {
  constructor(
    readonly checked: boolean,
    readonly pos: number,
    readonly readOnly: boolean,
  ) {
    super();
  }

  eq(other: TaskCheckboxWidget): boolean {
    return (
      other.checked === this.checked &&
      other.pos === this.pos &&
      other.readOnly === this.readOnly
    );
  }

  toDOM(view: EditorView): HTMLElement {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "mote-task-checkbox";
    btn.dataset.checked = this.checked ? "true" : "false";
    btn.setAttribute("aria-label", this.checked ? "标记为未完成" : "标记为已完成");
    if (this.checked) {
      btn.innerHTML = `<svg width="10" height="10" viewBox="0 0 12 12" fill="none"><path d="M2.5 6.2L5 8.7L9.5 3.5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
    }

    if (!this.readOnly) {
      btn.addEventListener("mousedown", (e) => {
        e.preventDefault();
        btn.classList.add("anim-checkbox-pop");
        const nextChar = this.checked ? " " : "x";
        if (this.pos >= 0 && this.pos + 1 <= view.state.doc.length) {
          view.dispatch({
            changes: {
              from: this.pos,
              to: this.pos + 1,
              insert: nextChar,
            },
          });
        }
      });
    }
    return btn;
  }

  ignoreEvent(): boolean {
    return true;
  }
}

class InlineImageWidget extends WidgetType {
  constructor(
    readonly src: string,
    readonly alt: string,
  ) {
    super();
  }

  eq(other: InlineImageWidget): boolean {
    return other.src === this.src && other.alt === this.alt;
  }

  toDOM(): HTMLElement {
    const wrap = document.createElement("span");
    wrap.className = "mote-inline-image-wrap anim-image-reveal";

    if (!this.src) {
      const fallback = document.createElement("span");
      fallback.textContent = `无法加载图片：${this.alt || "无效路径"}`;
      fallback.style.fontSize = "12px";
      fallback.style.color = "var(--mote-text-muted)";
      wrap.appendChild(fallback);
      return wrap;
    }

    const img = document.createElement("img");
    img.src = this.src;
    img.alt = this.alt || "图片";
    img.loading = "lazy";
    img.className = "mote-inline-image";
    img.onerror = () => {
      img.style.display = "none";
      const fallback = document.createElement("span");
      fallback.textContent = `无法加载图片：${this.alt || this.src}`;
      fallback.style.fontSize = "12px";
      fallback.style.color = "var(--mote-text-muted)";
      wrap.appendChild(fallback);
    };
    wrap.appendChild(img);
    return wrap;
  }

  ignoreEvent(): boolean {
    return false;
  }
}

function isRangeActive(view: EditorView, from: number, to: number): boolean {
  for (const r of view.state.selection.ranges) {
    if (r.from <= to && r.to >= from) return true;
  }
  return false;
}

/**
 * 判断区间 [from, to) 是否与已注册的 replace 区间重叠；
 * 彻底杜绝嵌套 Markdown（如 `**a**`、[**bold**](url)、~~**a~~**）导致 CodeMirror
 * 抛出 RangeError: Replacing decorations may not overlap 崩溃。
 */
interface Span {
  from: number;
  to: number;
}

function hasOverlap(spans: Span[], from: number, to: number): boolean {
  for (let i = 0; i < spans.length; i += 1) {
    const s = spans[i];
    if (from < s.to && to > s.from) {
      return true;
    }
  }
  return false;
}

function buildDecorations(
  view: EditorView,
  vaultPath: string,
  readOnly: boolean,
): DecorationSet {
  const ranges: Range<Decoration>[] = [];
  const doc = view.state.doc;
  const tree = syntaxTree(view.state);

  // 仅基于 Lezer 增量语法树遍历可见区域内的 FencedCode，彻底消除 O(N) 全文档行扫描
  const fenceLines = new Set<number>();
  const fenceFirst = new Set<number>();
  const fenceLast = new Set<number>();

  for (const { from, to } of view.visibleRanges) {
    tree.iterate({
      from,
      to,
      enter(node) {
        if (node.name === "FencedCode") {
          const codeStartLine = doc.lineAt(node.from).number;
          const codeEndLine = doc.lineAt(Math.max(node.from, node.to - 1)).number;
          const visStart = Math.max(codeStartLine, doc.lineAt(from).number);
          const visEnd = Math.min(codeEndLine, doc.lineAt(to).number);
          fenceFirst.add(codeStartLine);
          fenceLast.add(codeEndLine);
          for (let ln = visStart; ln <= visEnd; ln += 1) {
            fenceLines.add(ln);
          }
          return false;
        }
        return undefined;
      },
    });
  }

  const processedLines = new Set<number>();

  for (const { from, to } of view.visibleRanges) {
    const startLine = doc.lineAt(from).number;
    const endLine = doc.lineAt(to).number;

    for (let lineNo = startLine; lineNo <= endLine; lineNo += 1) {
      if (processedLines.has(lineNo)) continue;
      processedLines.add(lineNo);

      const line = doc.line(lineNo);
      const text = line.text;
      const lineActive = isRangeActive(view, line.from, line.to);
      const replaceSpans: Span[] = [];

      const pushReplace = (rFrom: number, rTo: number, deco: Decoration): boolean => {
        if (rFrom >= rTo) return false;
        if (hasOverlap(replaceSpans, rFrom, rTo)) return false;
        replaceSpans.push({ from: rFrom, to: rTo });
        ranges.push(deco.range(rFrom, rTo));
        return true;
      };

      // 代码块行（由 Lezer FencedCode 精确判定）
      if (fenceLines.has(lineNo)) {
        const classes = ["cm-mote-codeblock-line"];
        if (fenceFirst.has(lineNo)) classes.push("cm-mote-codeblock-first");
        if (fenceLast.has(lineNo)) classes.push("cm-mote-codeblock-last");
        ranges.push(
          Decoration.line({ attributes: { class: classes.join(" ") } }).range(
            line.from,
          ),
        );
        if (FENCE_LINE_RE.test(text)) {
          ranges.push(
            Decoration.mark({ class: "cm-mote-syntax-dim" }).range(line.from, line.to),
          );
        }
        continue;
      }

      // 标题 # ~ ######
      const headingMatch = HEADING_RE.exec(text);
      if (headingMatch) {
        const level = headingMatch[1].length;
        const markerLen = headingMatch[0].length;
        const cls =
          level === 1 ? "cm-mote-h1" : level === 2 ? "cm-mote-h2" : "cm-mote-h3";
        ranges.push(Decoration.line({ attributes: { class: cls } }).range(line.from));
        if (!lineActive) {
          pushReplace(line.from, line.from + markerLen, Decoration.replace({}));
        } else {
          ranges.push(
            Decoration.mark({ class: "cm-mote-syntax-dim" }).range(
              line.from,
              line.from + markerLen,
            ),
          );
        }
      }

      // 引用块 >
      const quoteMatch = QUOTE_RE.exec(text);
      if (quoteMatch) {
        ranges.push(
          Decoration.line({ attributes: { class: "cm-mote-blockquote" } }).range(
            line.from,
          ),
        );
        if (!lineActive) {
          pushReplace(line.from, line.from + quoteMatch[1].length, Decoration.replace({}));
        } else {
          ranges.push(
            Decoration.mark({ class: "cm-mote-syntax-dim" }).range(
              line.from,
              line.from + quoteMatch[1].length,
            ),
          );
        }
      }

      // 待办复选框 - [ ] / - [x]
      const taskMatch = TASK_RE.exec(text);
      if (taskMatch) {
        const prefixLen = taskMatch[1].length;
        const checked = taskMatch[2].toLowerCase() === "x";
        const bracketStart = line.from + prefixLen;
        const charPos = bracketStart + 1;
        const widgetEnd = bracketStart + 3 + taskMatch[3].length;
        pushReplace(
          line.from,
          widgetEnd,
          Decoration.replace({
            widget: new TaskCheckboxWidget(checked, charPos, readOnly),
          }),
        );
        if (checked && widgetEnd < line.to) {
          ranges.push(
            Decoration.mark({ class: "cm-mote-task-done" }).range(widgetEnd, line.to),
          );
        }
      }

      // 优先解析行内代码 `code`，并记录代码区间避免内部 `**` / `~~` / `#tag` 误装饰或冲突
      const codeSpans: Span[] = [];
      INLINE_CODE_RE.lastIndex = 0;
      let m: RegExpExecArray | null;
      while ((m = INLINE_CODE_RE.exec(text)) !== null) {
        const fromPos = line.from + m.index;
        const toPos = fromPos + m[0].length;
        codeSpans.push({ from: fromPos, to: toPos });
        const active = isRangeActive(view, fromPos, toPos);
        if (!active) {
          pushReplace(fromPos, fromPos + 1, Decoration.replace({}));
          ranges.push(
            Decoration.mark({ class: "cm-mote-inline-code" }).range(
              fromPos + 1,
              toPos - 1,
            ),
          );
          pushReplace(toPos - 1, toPos, Decoration.replace({}));
        } else {
          ranges.push(
            Decoration.mark({ class: "cm-mote-inline-code" }).range(fromPos, toPos),
          );
        }
      }

      // 图片语法 ![alt](src)
      IMG_RE.lastIndex = 0;
      let imgMatch: RegExpExecArray | null;
      while ((imgMatch = IMG_RE.exec(text)) !== null) {
        const matchFrom = line.from + imgMatch.index;
        const matchTo = matchFrom + imgMatch[0].length;
        if (hasOverlap(codeSpans, matchFrom, matchTo)) continue;
        const resolved = resolveAssetUrl(imgMatch[2], vaultPath);
        if (!isRangeActive(view, matchFrom, matchTo)) {
          ranges.push(
            Decoration.mark({ class: "cm-mote-syntax-dim" }).range(matchFrom, matchTo),
          );
        }
        ranges.push(
          Decoration.widget({
            widget: new InlineImageWidget(resolved, imgMatch[1]),
            side: 1,
            block: false,
          }).range(matchTo),
        );
      }

      // Markdown 链接 [label](url)（排除图片 ![]()）
      const linkSpans: Span[] = [];
      LINK_RE.lastIndex = 0;
      while ((m = LINK_RE.exec(text)) !== null) {
        const fromPos = line.from + m.index;
        const toPos = fromPos + m[0].length;
        if (hasOverlap(codeSpans, fromPos, toPos)) continue;
        const labelEnd = fromPos + 1 + m[1].length;
        linkSpans.push({ from: fromPos, to: toPos });
        if (!isRangeActive(view, fromPos, toPos)) {
          pushReplace(fromPos, fromPos + 1, Decoration.replace({}));
          ranges.push(
            Decoration.mark({ class: "cm-mote-link" }).range(fromPos + 1, labelEnd),
          );
          pushReplace(labelEnd, toPos, Decoration.replace({}));
        } else {
          ranges.push(
            Decoration.mark({ class: "cm-mote-link" }).range(fromPos + 1, labelEnd),
          );
        }
      }

      // 粗体 **text**
      BOLD_RE.lastIndex = 0;
      while ((m = BOLD_RE.exec(text)) !== null) {
        const fromPos = line.from + m.index;
        const toPos = fromPos + m[0].length;
        if (hasOverlap(codeSpans, fromPos, toPos)) continue;
        const active = isRangeActive(view, fromPos, toPos);
        if (!active) {
          pushReplace(fromPos, fromPos + 2, Decoration.replace({}));
          ranges.push(
            Decoration.mark({ class: "cm-mote-strong" }).range(fromPos + 2, toPos - 2),
          );
          pushReplace(toPos - 2, toPos, Decoration.replace({}));
        } else {
          ranges.push(
            Decoration.mark({ class: "cm-mote-syntax-dim" }).range(fromPos, fromPos + 2),
          );
          ranges.push(
            Decoration.mark({ class: "cm-mote-strong" }).range(fromPos + 2, toPos - 2),
          );
          ranges.push(
            Decoration.mark({ class: "cm-mote-syntax-dim" }).range(toPos - 2, toPos),
          );
        }
      }

      // 删除线 ~~text~~
      STRIKE_RE.lastIndex = 0;
      while ((m = STRIKE_RE.exec(text)) !== null) {
        const fromPos = line.from + m.index;
        const toPos = fromPos + m[0].length;
        if (hasOverlap(codeSpans, fromPos, toPos)) continue;
        const active = isRangeActive(view, fromPos, toPos);
        if (!active) {
          pushReplace(fromPos, fromPos + 2, Decoration.replace({}));
          ranges.push(
            Decoration.mark({ class: "cm-mote-strike" }).range(fromPos + 2, toPos - 2),
          );
          pushReplace(toPos - 2, toPos, Decoration.replace({}));
        } else {
          ranges.push(
            Decoration.mark({ class: "cm-mote-strike" }).range(fromPos + 2, toPos - 2),
          );
        }
      }

      // 内联 #tag
      TAG_RE.lastIndex = 0;
      while ((m = TAG_RE.exec(text)) !== null) {
        const offsetInMatch = m[0].indexOf("#");
        const fromPos = line.from + m.index + offsetInMatch;
        const toPos = fromPos + m[1].length;
        if (
          hasOverlap(codeSpans, fromPos, toPos) ||
          hasOverlap(linkSpans, fromPos, toPos)
        ) {
          continue;
        }
        ranges.push(Decoration.mark({ class: "cm-mote-tag" }).range(fromPos, toPos));
      }
    }
  }

  return Decoration.set(ranges, true);
}

/**
 * 判定纯选区移动（无 docChanged / viewportChanged）时是否真正需要重建可视区装饰：
 * - 若新旧选区全部落在不含 Markdown 语法的普通文本行上，跳过重建；
 * - 若新旧选区始终在同一单行且该行不含行内可折叠语法（仅光标左右移动），跳过重建。
 */
function selectionChangeAffectsDecorations(update: ViewUpdate): boolean {
  const prevState = update.startState;
  const nextState = update.state;
  const doc = nextState.doc;
  const prevRanges = prevState.selection.ranges;
  const nextRanges = nextState.selection.ranges;

  if (prevRanges.length === 1 && nextRanges.length === 1) {
    const p = prevRanges[0];
    const n = nextRanges[0];
    const pStartLine = doc.lineAt(p.from).number;
    const pEndLine = doc.lineAt(p.to).number;
    const nStartLine = doc.lineAt(n.from).number;
    const nEndLine = doc.lineAt(n.to).number;

    if (pStartLine === pEndLine && nStartLine === nEndLine) {
      if (pStartLine === nStartLine) {
        return INLINE_FOLDABLE_HINT_RE.test(doc.line(nStartLine).text);
      }
      return (
        LINE_MARKDOWN_HINT_RE.test(doc.line(pStartLine).text) ||
        LINE_MARKDOWN_HINT_RE.test(doc.line(nStartLine).text)
      );
    }
  }

  return true;
}

export function createLivePreviewExtension(vaultPath: string, readOnly: boolean) {
  return ViewPlugin.fromClass(
    class {
      decorations: DecorationSet;
      constructor(view: EditorView) {
        this.decorations = buildDecorations(view, vaultPath, readOnly);
      }
      update(update: ViewUpdate) {
        const treeChanged = syntaxTree(update.startState) !== syntaxTree(update.state);
        if (update.docChanged || update.viewportChanged || treeChanged) {
          this.decorations = buildDecorations(update.view, vaultPath, readOnly);
          return;
        }
        if (update.selectionSet && selectionChangeAffectsDecorations(update)) {
          this.decorations = buildDecorations(update.view, vaultPath, readOnly);
        }
      }
    },
    {
      decorations: (v) => v.decorations,
    },
  );
}
