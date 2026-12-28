import { useEffect, useRef, useState } from "react";
import { ClipboardPaste, Download, FileText, FileUp, Loader2, Save, Undo2 } from "lucide-react";
import { isTauriRuntime, pickLocalPaperFile } from "../../lib/tauri.ts";
import { RichText } from "../RichText.tsx";
import type {
  DraftDocument,
  IngestSyncResult,
  ResolvedCitation,
  RewriteEdit,
} from "../../types/ajisai.ts";
import type { InspectorMode } from "./types.ts";

interface DraftPaneProps {
  draft: DraftDocument | null;
  syncInfo: IngestSyncResult | null;
  showImport?: boolean;
  highlightSection?: string | null;
  focusedSection: string | null;
  acceptedEdits: Record<string, RewriteEdit>;
  citations: ResolvedCitation[];
  isImporting: boolean;
  importError: string | null;
  isSavingDraft: boolean;
  onChangeMode: (mode: InspectorMode, showImport?: boolean) => void;
  onImportPath: (filePath: string) => Promise<void>;
  onImportContent: (payload: {
    title: string;
    content: string;
    format: "markdown" | "text";
  }) => Promise<void>;
  onLoadSample: () => Promise<void>;
  onToggleFocusSection: (sectionTitle: string) => void;
  onUndoAcceptedEdit: (sectionTitle: string) => void;
  onExportMergedMarkdown: () => void;
  onSaveRevisedDraft: () => Promise<void>;
  onPreviewDraftPdf: (draft: DraftDocument, page?: number) => void;
  onOpenCitation?: (citation: ResolvedCitation) => void;
}

export function DraftPane({
  draft,
  syncInfo,
  showImport,
  highlightSection,
  focusedSection,
  acceptedEdits,
  citations,
  isImporting,
  importError,
  isSavingDraft,
  onChangeMode,
  onImportPath,
  onImportContent,
  onLoadSample,
  onToggleFocusSection,
  onUndoAcceptedEdit,
  onExportMergedMarkdown,
  onSaveRevisedDraft,
  onPreviewDraftPdf,
  onOpenCitation,
}: DraftPaneProps) {
  const [pasteMode, setPasteMode] = useState(false);
  const [pasteTitle, setPasteTitle] = useState("");
  const [pasteContent, setPasteContent] = useState("");
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const sectionRefs = useRef<Record<string, HTMLElement | null>>({});

  useEffect(() => {
    if (!highlightSection) return;
    const node = sectionRefs.current[highlightSection];
    if (node) {
      node.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }, [highlightSection]);

  const acceptedCount = Object.keys(acceptedEdits).length;

  const handleChooseFile = async () => {
    if (isTauriRuntime()) {
      const path = await pickLocalPaperFile();
      if (path) await onImportPath(path);
      return;
    }
    fileInputRef.current?.click();
  };

  const handleBrowserFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    const lower = file.name.toLowerCase();
    if (lower.endsWith(".pdf")) {
      setPasteMode(true);
      return;
    }
    const content = await file.text();
    await onImportContent({
      title: file.name.replace(/\.(md|markdown|txt)$/i, ""),
      content,
      format: lower.endsWith(".txt") ? "text" : "markdown",
    });
  };

  const handlePasteSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!pasteContent.trim()) return;
    await onImportContent({
      title: pasteTitle.trim() || "未命名论文草稿",
      content: pasteContent,
      format: "markdown",
    });
    setPasteMode(false);
    setPasteTitle("");
    setPasteContent("");
  };

  return (
    <>
      <input
        ref={fileInputRef}
        type="file"
        accept=".md,.markdown,.txt,.pdf"
        className="hidden"
        onChange={handleBrowserFile}
      />

      {!draft || showImport ? (
        <div className="space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="font-editorial text-[18px] font-medium text-ink">放入论文草稿</h2>
            {draft && (
              <button
                type="button"
                onClick={() => onChangeMode("paper", false)}
                className="text-[12px] text-ink-3 hover:text-ink"
              >
                返回阅读
              </button>
            )}
          </div>
          <p className="text-[12.5px] text-ink-2">
            支持 PDF / Markdown / TXT，也可以直接将文件拖入主对话窗口。
          </p>

          {importError && (
            <div className="rounded-lg bg-rust-tint px-3 py-2 text-[12px] text-rust">
              {importError}
            </div>
          )}

          <div className="space-y-2 border-t border-hairline pt-4">
            <button
              type="button"
              disabled={isImporting}
              onClick={handleChooseFile}
              className="flex w-full items-center justify-center gap-2 rounded-lg bg-btn px-4 py-2 text-[13px] font-medium text-btn-fg transition hover:bg-btn-hover disabled:opacity-50"
            >
              <FileUp className="h-4 w-4" />
              {isImporting ? "正在解析..." : "选择本地文件"}
            </button>
            <div className="flex gap-2">
              <button
                type="button"
                onClick={() => setPasteMode((v) => !v)}
                className="flex flex-1 items-center justify-center gap-1.5 rounded-lg border border-hairline bg-paper py-2 text-[12.5px] text-ink transition hover:bg-chrome"
              >
                <ClipboardPaste className="h-3.5 w-3.5 text-ink-2" />
                粘贴文本
              </button>
              <button
                type="button"
                disabled={isImporting}
                onClick={onLoadSample}
                className="flex-1 rounded-lg border border-hairline bg-paper py-2 text-[12.5px] text-ink-2 transition hover:bg-chrome hover:text-ink"
              >
                载入示例论文
              </button>
            </div>
          </div>

          {pasteMode && (
            <form onSubmit={handlePasteSubmit} className="space-y-2.5 pt-2">
              <input
                type="text"
                value={pasteTitle}
                onChange={(e) => setPasteTitle(e.target.value)}
                placeholder="标题（可选）"
                className="w-full rounded-lg border border-hairline bg-paper px-3 py-1.5 text-[13px] text-ink focus:border-ink"
              />
              <textarea
                rows={8}
                value={pasteContent}
                onChange={(e) => setPasteContent(e.target.value)}
                placeholder={"# 论文标题\n\n## 1. 引言\n粘贴正文..."}
                className="font-mono-meta w-full resize-none rounded-lg border border-hairline bg-paper p-3 text-[12px] text-ink focus:border-ink"
              />
              <button
                type="submit"
                disabled={isImporting || !pasteContent.trim()}
                className="w-full rounded-lg bg-btn py-1.5 text-[12.5px] font-medium text-btn-fg disabled:opacity-40"
              >
                解析并导入
              </button>
            </form>
          )}
        </div>
      ) : (
        <div>
          <div className="mb-3 flex items-start justify-between gap-2 border-b border-hairline pb-3.5">
            <div className="min-w-0">
              <h2 className="font-editorial text-[18px] leading-snug font-medium text-ink">
                {draft.title}
              </h2>
              <div className="mt-1 flex items-center gap-2 text-[11.5px] text-ink-3">
                <span>{draft.sections.length} 个章节</span>
                <span>·</span>
                <span>
                  {syncInfo?.backend === "powercontext"
                    ? "PowerContext 已同步"
                    : syncInfo?.backend === "demo"
                      ? "演示锚点"
                      : "本地索引"}
                </span>
              </div>
            </div>
            <div className="flex shrink-0 items-center gap-2.5">
              {draft.format === "pdf" && draft.source_path && (
                <button
                  type="button"
                  onClick={() => onPreviewDraftPdf(draft, 1)}
                  className="inline-flex items-center gap-1 text-[12px] font-medium text-ink underline decoration-hairline underline-offset-4 hover:decoration-sunbeam"
                >
                  <FileText className="h-3.5 w-3.5" />
                  原 PDF
                </button>
              )}
              <button
                type="button"
                onClick={() => onChangeMode("paper", true)}
                className="shrink-0 text-[12px] text-ink-3 hover:text-ink"
              >
                更换
              </button>
            </div>
          </div>

          {acceptedCount > 0 && (
            <div className="mb-4 flex flex-wrap items-center justify-between gap-2 rounded-lg bg-moss-tint px-3 py-2 text-[12px]">
              <span className="font-medium text-moss">已采纳 {acceptedCount} 处修改</span>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={onExportMergedMarkdown}
                  className="inline-flex items-center gap-1 rounded-md border border-moss/30 bg-raised px-2 py-1 text-[11.5px] font-medium text-ink transition hover:border-moss"
                >
                  <Download className="h-3 w-3" />
                  导出 .md
                </button>
                <button
                  type="button"
                  disabled={isSavingDraft}
                  onClick={() => void onSaveRevisedDraft()}
                  className="inline-flex items-center gap-1 rounded-md bg-btn px-2.5 py-1 text-[11.5px] font-medium text-btn-fg transition hover:bg-btn-hover disabled:opacity-50"
                >
                  {isSavingDraft ? (
                    <Loader2 className="h-3 w-3 animate-spin" />
                  ) : (
                    <Save className="h-3 w-3" />
                  )}
                  保存新版本
                </button>
              </div>
            </div>
          )}

          <div className="space-y-6">
            {draft.sections.map((sec) => {
              const isHighlighted = highlightSection === sec.title;
              const isFocused = focusedSection === sec.title;
              const accepted = acceptedEdits[sec.title];
              const displayText = accepted
                ? sec.text.includes(accepted.original_excerpt)
                  ? sec.text.replace(accepted.original_excerpt, accepted.rewritten_text)
                  : `${sec.text}\n\n${accepted.rewritten_text}`
                : sec.text;

              return (
                <section
                  key={sec.section_id}
                  ref={(el) => {
                    sectionRefs.current[sec.title] = el;
                  }}
                  className={`rounded-lg py-2 transition ${
                    isHighlighted
                      ? "border-l-2 border-sunbeam bg-sunbeam-tint/60 pl-3 pr-2"
                      : accepted
                        ? "border-l-2 border-moss bg-moss-tint/60 pl-3 pr-2"
                        : ""
                  }`}
                >
                  <div className="mb-1.5 flex items-center justify-between gap-2">
                    <h3 className="text-[13px] font-semibold text-ink">
                      {sec.title}
                      <span className="font-mono-meta ml-2 text-[10.5px] font-normal text-ink-3">
                        p.{sec.page_start}
                      </span>
                    </h3>
                    <div className="flex items-center gap-2 text-[11px]">
                      {accepted && (
                        <button
                          type="button"
                          onClick={() => onUndoAcceptedEdit(sec.title)}
                          className="inline-flex items-center gap-0.5 text-moss hover:underline"
                        >
                          <Undo2 className="h-3 w-3" />
                          撤销
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => onToggleFocusSection(sec.title)}
                        className={
                          isFocused
                            ? "font-medium text-sunbeam-ink"
                            : "text-ink-3 hover:text-ink"
                        }
                      >
                        {isFocused ? "已设为焦点" : "聚焦提问"}
                      </button>
                    </div>
                  </div>
                  <div className="text-[13px] text-ink-2">
                    <RichText
                      text={displayText}
                      citations={accepted ? [...accepted.citations, ...citations] : citations}
                      onOpenCitation={onOpenCitation}
                    />
                  </div>
                </section>
              );
            })}
          </div>
        </div>
      )}
    </>
  );
}
