import React, { useDeferredValue, useEffect, useMemo, useRef } from "react";
import {
  AlertCircle,
  FileSpreadsheet,
  Image as ImageIcon,
  Plus,
  Repeat2,
} from "lucide-react";
import { SafeMarkdownPreview } from "@/components/stream/SafeMarkdownPreview";
import { useI18n } from "@/i18n";
import {
  mapMarkdownToDocxLayout,
  type LineRange,
  type MappedDocxPreviewData,
} from "@/lib/docxPreviewMapper";
import type {
  DocxCellLayout,
  DocxTableLayout,
  DocxTemplateLayout,
} from "@/types/mote";

interface DocxLayoutPreviewProps {
  layout: DocxTemplateLayout;
  /** 唯一内容事实源：AI 蒸馏并支持手动微调的 Markdown 骨架，或真实试套笔记正文 */
  markdownBody?: string;
  /** 可选文档标题：当正文未单独写出会议名称/主题字段时回退填充 */
  documentTitle?: string;
  vaultPath?: string;
  headerOverride?: string | null;
  footerOverride?: string | null;
  /** 左侧编辑器当前光标所在行号（1-based），用于右侧对应单元格柔光高亮并滚入视口 */
  activeSourceLine?: number | null;
  /** 点击底部未匹配母版字段胶囊时，向左侧骨架光标处一键补插该字段 */
  onInsertMissingField?: (fieldKey: string) => void;
  /** 试套真实笔记时关闭占位胶囊样式，让真实内容自然排版 */
  templatePreview?: boolean;
}

function isLineInRange(
  line: number | null | undefined,
  range: LineRange | undefined,
): boolean {
  if (!line || !range) return false;
  return line >= range[0] && line <= range[1];
}

function isLineInRanges(
  line: number | null | undefined,
  ranges: LineRange[] | undefined,
): boolean {
  if (!line || !ranges || ranges.length === 0) return false;
  return ranges.some((r) => line >= r[0] && line <= r[1]);
}

/**
 * 原版 Word (.docx) 表格样式母版的高保真预览（单一事实源驱动）。
 * - 在白纸容器上显式覆写 CSS 变量，彻底根治深色模式下白字配白底；
 * - 全量接入 useI18n，零硬编码中文；
 * - 支持左侧光标行双向高亮联动、一键补插未匹配字段槽位，以及无 rich_block_slot 时的表尾新增章节预览。
 */
export const DocxLayoutPreview = React.memo(function DocxLayoutPreview({
  layout,
  markdownBody,
  documentTitle = "",
  vaultPath = "",
  headerOverride,
  footerOverride,
  activeSourceLine = null,
  onInsertMissingField,
  templatePreview = true,
}: DocxLayoutPreviewProps) {
  const { t } = useI18n();
  const deferredMarkdownBody = useDeferredValue(markdownBody);
  const paperRootRef = useRef<HTMLDivElement | null>(null);
  const lastScrolledTargetKeyRef = useRef<string | null>(null);

  const effectiveHeader =
    headerOverride !== undefined
      ? headerOverride?.trim() || null
      : layout.header_text?.trim() || null;
  const effectiveFooter =
    footerOverride !== undefined
      ? footerOverride?.trim() || null
      : layout.footer_text?.trim() || null;

  const mapped = useMemo<MappedDocxPreviewData | null>(() => {
    const trimmed = deferredMarkdownBody?.trim();
    if (!trimmed) return null;
    return mapMarkdownToDocxLayout(layout, trimmed, documentTitle);
  }, [layout, deferredMarkdownBody, documentTitle]);

  const layoutStats = useMemo(() => {
    let fields = 0;
    let rich = 0;
    for (const tbl of layout.tables) {
      for (const row of tbl.rows) {
        if (row.kind === "dropped_sample_row") continue;
        for (const cell of row.cells) {
          if (cell.vmerge_continue) continue;
          if (cell.role === "field_slot") fields += 1;
          else if (cell.role === "rich_block_slot") rich += 1;
        }
      }
    }
    return {
      tables: layout.tables.length,
      fields,
      rich,
    };
  }, [layout]);

  // 计算当前被高亮的目标键，仅在目标区块切换时平滑滚入视口，避免打字时抖动
  const activeTargetKey = useMemo<string | null>(() => {
    if (!mapped || !activeSourceLine) return null;
    for (const [coord, range] of mapped.fieldLineRanges.entries()) {
      if (isLineInRange(activeSourceLine, range)) return `field:${coord}`;
    }
    for (const [grpKey, rowRanges] of mapped.dynamicRowLineRanges.entries()) {
      for (let idx = 0; idx < rowRanges.length; idx++) {
        if (isLineInRange(activeSourceLine, rowRanges[idx])) {
          return `dynrow:${grpKey}:${idx}`;
        }
      }
      if (
        isLineInRange(activeSourceLine, mapped.dynamicGroupLineRanges.get(grpKey))
      ) {
        return `dyngrp:${grpKey}`;
      }
    }
    for (const [coord, ranges] of mapped.richBlockLineRanges.entries()) {
      if (isLineInRanges(activeSourceLine, ranges)) return `rich:${coord}`;
    }
    for (let idx = 0; idx < mapped.leftoverSections.length; idx++) {
      if (
        isLineInRange(
          activeSourceLine,
          mapped.leftoverSections[idx].sourceLineRange,
        )
      ) {
        return `leftover:${idx}`;
      }
    }
    return null;
  }, [mapped, activeSourceLine]);

  useEffect(() => {
    if (!activeTargetKey) {
      lastScrolledTargetKeyRef.current = null;
      return;
    }
    if (lastScrolledTargetKeyRef.current === activeTargetKey) return;
    lastScrolledTargetKeyRef.current = activeTargetKey;
    const root = paperRootRef.current;
    if (!root) return;
    const activeEl = root.querySelector<HTMLElement>('[data-docx-active="true"]');
    if (activeEl) {
      activeEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }, [activeTargetKey]);

  return (
    <div ref={paperRootRef} className="space-y-2.5">
      {/* 母版结构紧凑摘要条 */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--mote-text-muted)]">
        <span className="inline-flex items-center gap-1.5 font-medium text-[var(--mote-text-secondary)]">
          <FileSpreadsheet className="h-3.5 w-3.5 shrink-0 text-sky-600 dark:text-sky-400" />
          <span>{t("settings.docxPreview.titleBadge")}</span>
        </span>
        <span>
          {t("settings.docxPreview.tablesCount", {
            tables: layoutStats.tables,
            fields: layoutStats.fields,
            rich: layoutStats.rich,
          })}
        </span>
      </div>

      {/* 仿真白纸容器：显式覆写 --mote-* CSS 变量，明暗主题一律白纸黑字 */}
      <div className="overflow-hidden rounded-xl border border-slate-300/90 bg-white text-slate-900 shadow-[0_2px_12px_rgba(15,23,42,0.08)] [--mote-accent:#0369a1] [--mote-accent-soft:rgba(3,105,161,0.1)] [--mote-border:#cbd5e1] [--mote-border-strong:#94a3b8] [--mote-card-fresh:#ffffff] [--mote-code-bg:#f1f5f9] [--mote-hover:#f1f5f9] [--mote-list:#f8fafc] [--mote-paper:#ffffff] [--mote-surface:#ffffff] [--mote-text:#0f172a] [--mote-text-muted:#64748b] [--mote-text-secondary:#334155]">
        {/* 模拟 Word 页眉 */}
        {(effectiveHeader || layout.has_header_media) && (
          <div className="flex items-center justify-between gap-3 border-b border-slate-200 bg-slate-50/90 px-4 py-2 text-[11px] text-slate-600">
            {layout.has_header_media ? (
              <span
                title={t("settings.docxPreview.titleBadge")}
                className="inline-flex items-center gap-1 rounded bg-sky-50 px-1.5 py-0.5 text-[10px] font-medium text-sky-700 ring-1 ring-sky-200"
              >
                <ImageIcon className="h-3 w-3" />
                <span>Logo</span>
              </span>
            ) : (
              <span />
            )}
            {effectiveHeader && (
              <span className="truncate text-right font-normal text-slate-600">
                <span className="text-slate-400">
                  {t("settings.docxPreview.headerPrefix")}
                </span>
                {effectiveHeader}
              </span>
            )}
          </div>
        )}

        {/* 原 Word 表格主体 */}
        <div className="space-y-4 p-4">
          {layout.tables.map((table) => (
            <DocxTableCanvas
              key={table.table_index}
              table={table}
              mapped={mapped}
              vaultPath={vaultPath}
              activeSourceLine={activeSourceLine}
              templatePreview={templatePreview}
            />
          ))}

          {/* 无 rich_block_slot 但存在额外新增章节时，展示将追加到表格末尾的新增章节 */}
          {mapped && mapped.leftoverSections.length > 0 && (
            <div className="space-y-2 rounded-lg border border-dashed border-slate-300 bg-slate-50/75 p-3">
              <div className="text-[11px] font-medium text-slate-500">
                {t("settings.docxPreview.extraContentTitle")}
              </div>
              <div className="space-y-2.5">
                {mapped.leftoverSections.map((sec, idx) => {
                  const isActive = isLineInRange(
                    activeSourceLine,
                    sec.sourceLineRange,
                  );
                  return (
                    <div
                      key={`${sec.heading}-${idx}`}
                      data-docx-active={isActive ? "true" : undefined}
                      className={`rounded-md px-2 py-1.5 transition-colors duration-200 ${
                        isActive
                          ? "bg-sky-50/90 ring-2 ring-sky-400/75"
                          : "bg-white/80"
                      }`}
                    >
                      <SafeMarkdownPreview
                        body={sec.markdown}
                        vaultPath={vaultPath}
                        readOnly
                        templatePreview={templatePreview}
                      />
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>

        {/* 模拟 Word 页脚 */}
        {(effectiveFooter || layout.has_footer_media) && (
          <div className="flex items-center justify-center gap-2 border-t border-slate-200 bg-slate-50/90 px-4 py-2 text-[11px] text-slate-600">
            {layout.has_footer_media && (
              <span
                title={t("settings.docxPreview.titleBadge")}
                className="inline-flex items-center gap-1 rounded bg-sky-50 px-1.5 py-0.5 text-[10px] font-medium text-sky-700 ring-1 ring-sky-200"
              >
                <ImageIcon className="h-3 w-3" />
              </span>
            )}
            {effectiveFooter && (
              <span className="truncate">
                <span className="text-slate-400">
                  {t("settings.docxPreview.footerPrefix")}
                </span>
                {effectiveFooter}
              </span>
            )}
          </div>
        )}
      </div>

      {/* 底部未匹配字段槽位提示 + 一键补插胶囊 */}
      {mapped && mapped.unmatchedFieldKeys.length > 0 && (
        <div className="flex items-start gap-2 rounded-xl border border-amber-400/50 bg-amber-500/[0.09] px-3 py-2.5 text-[11.5px] leading-snug text-amber-900 dark:text-amber-200">
          <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-600 dark:text-amber-400" />
          <div className="min-w-0 flex-1 space-y-1.5">
            <div>{t("settings.docxPreview.unmatchedFieldsTitle")}</div>
            <div className="flex flex-wrap gap-1.5">
              {mapped.unmatchedFieldKeys.map((fieldKey) =>
                onInsertMissingField ? (
                  <button
                    key={fieldKey}
                    type="button"
                    onClick={() => onInsertMissingField(fieldKey)}
                    title={t("settings.templates.workspace.insertSlotHint")}
                    className="inline-flex items-center gap-1 rounded-md border border-amber-500/45 bg-amber-500/15 px-2 py-0.5 text-[11px] font-medium text-amber-900 transition-colors hover:border-amber-500 hover:bg-amber-500/25 dark:text-amber-100"
                  >
                    <Plus className="h-3 w-3 shrink-0" />
                    <span>{fieldKey}</span>
                  </button>
                ) : (
                  <span
                    key={fieldKey}
                    className="inline-flex items-center rounded-md border border-amber-500/35 bg-amber-500/10 px-2 py-0.5 text-[11px] font-medium text-amber-900 dark:text-amber-100"
                  >
                    {fieldKey}
                  </span>
                ),
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
});

function DocxTableCanvas({
  table,
  mapped,
  vaultPath,
  activeSourceLine,
  templatePreview,
}: {
  table: DocxTableLayout;
  mapped: MappedDocxPreviewData | null;
  vaultPath: string;
  activeSourceLine: number | null;
  templatePreview: boolean;
}) {
  const visibleRows = table.rows.filter((r) => r.kind !== "dropped_sample_row");
  const hasDouble = Boolean(table.has_double_border);

  return (
    <div className="overflow-x-auto">
      <table
        className={`w-full table-fixed border-collapse text-[12px] leading-snug text-slate-800 ${
          hasDouble
            ? "border-[3px] border-double border-slate-800"
            : "border border-slate-400"
        }`}
      >
        {table.col_width_percents.length > 0 && (
          <colgroup>
            {table.col_width_percents.map((pct, idx) => (
              <col key={idx} style={{ width: `${pct}%` }} />
            ))}
          </colgroup>
        )}
        <tbody>
          {visibleRows.map((row) => {
            if (row.kind === "spacer") {
              return (
                <tr key={row.row_index} className="h-4 bg-white">
                  {row.cells
                    .filter((c) => !c.vmerge_continue)
                    .map((cell) => (
                      <td
                        key={cell.cell_index}
                        colSpan={cell.colspan > 1 ? cell.colspan : undefined}
                        rowSpan={cell.rowspan > 1 ? cell.rowspan : undefined}
                        className="border border-slate-300/80 px-2 py-1"
                      />
                    ))}
                </tr>
              );
            }

            const isDynamicRow = row.kind === "dynamic_template_row";
            const grpKey = `${table.table_index}:${row.row_index}`;
            const mappedDynRows =
              isDynamicRow && mapped ? mapped.dynamicRows.get(grpKey) ?? [] : [];
            const dynRowList =
              isDynamicRow && mappedDynRows.length > 0 ? mappedDynRows : [null];
            const dynRowRanges =
              isDynamicRow && mapped
                ? mapped.dynamicRowLineRanges.get(grpKey) ?? []
                : [];
            const dynGroupRange =
              isDynamicRow && mapped
                ? mapped.dynamicGroupLineRanges.get(grpKey)
                : undefined;

            return dynRowList.map((dynValues, dynRowIdx) => {
              const specificRowActive =
                isDynamicRow &&
                isLineInRange(activeSourceLine, dynRowRanges[dynRowIdx]);
              const fallbackGroupActive =
                isDynamicRow &&
                dynRowIdx === 0 &&
                !dynRowRanges.some((r) => isLineInRange(activeSourceLine, r)) &&
                isLineInRange(activeSourceLine, dynGroupRange);
              const isDynRowActive = specificRowActive || fallbackGroupActive;

              return (
                <tr
                  key={`${row.row_index}-${dynRowIdx}`}
                  data-docx-active={isDynRowActive ? "true" : undefined}
                  className={`transition-colors duration-200 ${
                    isDynRowActive
                      ? "bg-sky-100/85 ring-2 ring-inset ring-sky-400/80"
                      : isDynamicRow
                        ? "bg-sky-50/30"
                        : ""
                  }`}
                >
                  {row.cells
                    .filter((c) => !c.vmerge_continue)
                    .map((cell, visibleIdx, visibleArr) => {
                      const coord = `${table.table_index}:${row.row_index}:${cell.cell_index}`;
                      const isLastCellInDynamicRow =
                        isDynamicRow &&
                        dynRowIdx === dynRowList.length - 1 &&
                        visibleIdx === visibleArr.length - 1;
                      const dynCellText =
                        dynValues && dynValues[cell.cell_index] !== undefined
                          ? dynValues[cell.cell_index]
                          : undefined;

                      const isCellActive =
                        !isDynamicRow &&
                        ((cell.role === "field_slot" &&
                          isLineInRange(
                            activeSourceLine,
                            mapped?.fieldLineRanges.get(coord),
                          )) ||
                          (cell.role === "rich_block_slot" &&
                            isLineInRanges(
                              activeSourceLine,
                              mapped?.richBlockLineRanges.get(coord),
                            )));

                      return (
                        <td
                          key={cell.cell_index}
                          colSpan={cell.colspan > 1 ? cell.colspan : undefined}
                          rowSpan={cell.rowspan > 1 ? cell.rowspan : undefined}
                          data-docx-active={isCellActive ? "true" : undefined}
                          style={{
                            backgroundColor: isCellActive
                              ? undefined
                              : cell.bg_color || undefined,
                            textAlign:
                              cell.align === "center"
                                ? "center"
                                : cell.align === "right"
                                  ? "right"
                                  : "left",
                          }}
                          className={`border border-slate-400/90 px-2.5 py-2 align-top break-words transition-colors duration-200 ${
                            isCellActive
                              ? "bg-sky-100/80 ring-2 ring-inset ring-sky-400/85"
                              : ""
                          }`}
                        >
                          <DocxCellContent
                            cell={cell}
                            coord={coord}
                            mapped={mapped}
                            vaultPath={vaultPath}
                            dynCellText={dynCellText}
                            showDynamicBadge={isLastCellInDynamicRow}
                            templatePreview={templatePreview}
                          />
                        </td>
                      );
                    })}
                </tr>
              );
            });
          })}
        </tbody>
      </table>
    </div>
  );
}

/** 将包含 `【...】` 占位的文本渲染为精致的虚线占位胶囊，其余按普通文本呈现 */
function RenderInlineSlotValue({
  text,
  templatePreview,
}: {
  text: string;
  templatePreview: boolean;
}) {
  const trimmed = text.trim();
  if (!trimmed) return null;

  if (!templatePreview) {
    return (
      <span className="whitespace-pre-wrap text-[11.5px] leading-relaxed text-slate-800">
        {trimmed}
      </span>
    );
  }

  const parts = trimmed.split(/(【[^】]+】)/g).filter(Boolean);
  if (parts.length === 1 && !parts[0].startsWith("【")) {
    return (
      <span className="inline-block rounded border border-dashed border-sky-300/90 bg-sky-50/70 px-1.5 py-0.5 text-[11.5px] text-sky-800">
        {parts[0]}
      </span>
    );
  }

  return (
    <span className="inline-flex flex-wrap items-center gap-1 text-[11.5px] leading-relaxed text-slate-800">
      {parts.map((part, idx) =>
        part.startsWith("【") && part.endsWith("】") ? (
          <span
            key={idx}
            className="inline-block rounded border border-dashed border-sky-300/90 bg-sky-50/75 px-1.5 py-0.5 text-[11px] text-sky-800"
          >
            {part.slice(1, -1)}
          </span>
        ) : (
          <span key={idx} className="whitespace-pre-wrap">
            {part}
          </span>
        ),
      )}
    </span>
  );
}

function DocxCellContent({
  cell,
  coord,
  mapped,
  vaultPath,
  dynCellText,
  showDynamicBadge,
  templatePreview,
}: {
  cell: DocxCellLayout;
  coord: string;
  mapped: MappedDocxPreviewData | null;
  vaultPath: string;
  dynCellText?: string;
  showDynamicBadge: boolean;
  templatePreview: boolean;
}) {
  const { t } = useI18n();
  const emptyPlaceholder = t("settings.docxPreview.emptyPlaceholder");

  if (cell.role === "spacer") {
    return <span className="inline-block h-3" />;
  }

  if (cell.role === "static_label") {
    return (
      <span
        className={`whitespace-pre-wrap text-slate-900 ${
          cell.bold ? "font-semibold" : "font-medium"
        }`}
      >
        {cell.label_text}
      </span>
    );
  }

  if (cell.role === "rich_block_slot") {
    const mappedMd = mapped?.richBlocks.get(coord)?.trim();
    if (mappedMd) {
      return (
        <div className="docx-rich-cell text-left text-[12px] text-slate-800 [&_li]:text-[12px] [&_p]:text-[12px] [&_td]:text-[12px] [&_th]:text-[12px]">
          <SafeMarkdownPreview
            body={mappedMd}
            vaultPath={vaultPath}
            readOnly
            templatePreview={templatePreview}
          />
        </div>
      );
    }
    return (
      <div className="rounded border border-dashed border-sky-300/90 bg-sky-50/60 px-2.5 py-2 text-left text-[11.5px] text-sky-800/90">
        {cell.placeholder || emptyPlaceholder}
      </div>
    );
  }

  if (cell.role === "dynamic_cell") {
    const displayText =
      dynCellText !== undefined && dynCellText.trim().length > 0
        ? dynCellText
        : cell.placeholder || emptyPlaceholder;
    return (
      <div className="space-y-1">
        <RenderInlineSlotValue
          text={displayText}
          templatePreview={templatePreview}
        />
        {showDynamicBadge && (
          <div
            title={t("settings.docxPreview.titleBadge")}
            className="mt-1 flex items-center justify-end text-sky-600/80"
          >
            <Repeat2 className="h-3 w-3 shrink-0" />
          </div>
        )}
      </div>
    );
  }

  // field_slot：优先实时读取唯一事实源 markdownBody 中对应字段
  const hasMapped = mapped !== null && mapped.fieldValues.has(coord);
  const mappedVal = hasMapped ? mapped.fieldValues.get(coord) ?? null : undefined;

  return (
    <div className="space-y-1">
      {cell.preserve_prefix && (
        <div className="text-[12px] font-semibold text-slate-900">
          {cell.preserve_prefix}
        </div>
      )}
      {mappedVal === null ? (
        <span className="inline-block rounded border border-dashed border-amber-400/80 bg-amber-50/90 px-1.5 py-0.5 text-[10.5px] text-amber-800">
          {emptyPlaceholder}
        </span>
      ) : (
        <RenderInlineSlotValue
          text={mappedVal || cell.placeholder || emptyPlaceholder}
          templatePreview={templatePreview}
        />
      )}
    </div>
  );
}
