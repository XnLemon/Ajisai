import { useEffect, useRef, useState } from "react";
import {
  ArrowUp,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  ClipboardPaste,
  Download,
  ExternalLink,
  FileText,
  FileUp,
  Loader2,
  MessageSquarePlus,
  Save,
  Search,
  Undo2,
  X,
} from "lucide-react";
import { isTauriRuntime, pickLocalPaperFile } from "../lib/tauri.ts";
import { PdfCanvasViewer } from "./PdfCanvasViewer.tsx";
import { RichText, formatShortSection } from "./RichText.tsx";
import type {
  DraftDocument,
  IngestSyncResult,
  PaperRecord,
  ResearchRunResult,
  ResolvedCitation,
  RewriteEdit,
  TraceEvent,
} from "../types/ajisai.ts";

export type InspectorMode = "paper" | "papers" | "pdf" | "thinking" | "compare" | "citation";

export interface PdfPreviewTarget {
  title: string;
  url: string;
  page?: number;
  subtitle?: string;
  externalUrl?: string | null;
  citation?: ResolvedCitation | null;
}

export interface InspectorState {
  mode: InspectorMode;
  citation?: ResolvedCitation;
  pdfTarget?: PdfPreviewTarget;
  showImport?: boolean;
  highlightSection?: string | null;
  turnId?: string | null;
}

interface InspectorDrawerProps {
  state: InspectorState;
  draft: DraftDocument | null;
  syncInfo: IngestSyncResult | null;
  papers: PaperRecord[];
  run: ResearchRunResult | null;
  traceEvents: TraceEvent[];
  focusedSection: string | null;
  acceptedEdits: Record<string, RewriteEdit>;
  isImporting: boolean;
  importError: string | null;
  isSavingDraft: boolean;
  onChangeMode: (mode: InspectorMode, showImport?: boolean) => void;
  onClose: () => void;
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
  onSearchPapers: (query: string) => Promise<PaperRecord[]>;
  onIngestPaper: (paperId: string) => Promise<void>;
  onImportLocalPaper: () => Promise<void>;
  onPreviewPaperPdf: (paper: PaperRecord, page?: number) => void;
  onPreviewDraftPdf: (draft: DraftDocument, page?: number) => void;
  onPreviewCitationPdf: (citation: ResolvedCitation) => void;
  onChangePdfPage: (page: number) => void;
  citations?: ResolvedCitation[];
  onOpenCitation?: (citation: ResolvedCitation) => void;
  onAskPrompt?: (prompt: string) => void;
  isRunning?: boolean;
  demoMode: boolean;
  isOverlay?: boolean;
  widthClass?: string;
}

const TOOL_LABELS: Record<string, string> = {
  inspect_user_draft: "检查草稿",
  search_papers: "学术检索",
  get_paper_details: "获取详情",
  download_and_ingest_paper: "解析与入库",
  recall_memory: "记忆召回",
  trace_paper_references: "引文回溯",
  compare_papers: "多文献对比",
};

function asStringArray(value: unknown): string[] {
  return Array.isArray(value) ? value.map((v) => String(v)) : [];
}

export function InspectorDrawer({
  state,
  draft,
  syncInfo,
  papers,
  run,
  traceEvents,
  focusedSection,
  acceptedEdits,
  isImporting,
  importError,
  isSavingDraft,
  onChangeMode,
  onClose,
  onImportPath,
  onImportContent,
  onLoadSample,
  onToggleFocusSection,
  onUndoAcceptedEdit,
  onExportMergedMarkdown,
  onSaveRevisedDraft,
  onSearchPapers,
  onIngestPaper,
  onImportLocalPaper,
  onPreviewPaperPdf,
  onPreviewDraftPdf,
  onPreviewCitationPdf,
  onChangePdfPage,
  citations = [],
  onOpenCitation,
  onAskPrompt,
  isRunning = false,
  demoMode,
  isOverlay = false,
  widthClass,
}: InspectorDrawerProps) {
  const [pasteMode, setPasteMode] = useState(false);
  const [pasteTitle, setPasteTitle] = useState("");
  const [pasteContent, setPasteContent] = useState("");

  const [searchQuery, setSearchQuery] = useState("");
  const [searchResults, setSearchResults] = useState<PaperRecord[] | null>(null);
  const [isSearching, setIsSearching] = useState(false);
  const [ingestingId, setIngestingId] = useState<string | null>(null);
  const [paperError, setPaperError] = useState<string | null>(null);
  const [pageInput, setPageInput] = useState<string>(
    String(state.pdfTarget?.page && state.pdfTarget.page > 0 ? state.pdfTarget.page : 1),
  );
  const [askOpen, setAskOpen] = useState(false);
  const [askText, setAskText] = useState("");
  const [quoteExpanded, setQuoteExpanded] = useState(false);
  const [quoteDismissed, setQuoteDismissed] = useState(false);

  useEffect(() => {
    setPageInput(
      String(state.pdfTarget?.page && state.pdfTarget.page > 0 ? state.pdfTarget.page : 1),
    );
  }, [state.pdfTarget?.url, state.pdfTarget?.page]);

  useEffect(() => {
    setQuoteDismissed(false);
    setQuoteExpanded(false);
  }, [state.pdfTarget?.citation?.source_id]);

  const submitContextQuestion = (raw: string, title: string, page?: number) => {
    const q = raw.trim();
    if (!q || !onAskPrompt || isRunning) return;
    const prefix = page && page > 0 ? `关于《${title}》（p.${page}）：` : `关于《${title}》：`;
    onAskPrompt(`${prefix}${q}`);
    setAskText("");
    setAskOpen(false);
  };

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const sectionRefs = useRef<Record<string, HTMLElement | null>>({});

  useEffect(() => {
    if (state.mode !== "paper" || !state.highlightSection) return;
    const node = sectionRefs.current[state.highlightSection];
    if (node) {
      node.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }, [state.mode, state.highlightSection]);

  const acceptedCount = Object.keys(acceptedEdits).length;

  const tabs: Array<{ id: InspectorMode; label: string; show: boolean }> = [
    { id: "paper", label: "论文", show: true },
    { id: "papers", label: "文献", show: true },
    { id: "pdf", label: "PDF", show: Boolean(state.pdfTarget) },
    { id: "thinking", label: "思考", show: traceEvents.length > 0 },
    { id: "compare", label: "对比", show: (run?.compare?.rows.length ?? 0) > 0 },
    { id: "citation", label: "引用", show: Boolean(state.citation) },
  ];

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

  const handleSearchSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const q = searchQuery.trim();
    if (!q) {
      setSearchResults(null);
      return;
    }
    setPaperError(null);
    setIsSearching(true);
    try {
      const found = await onSearchPapers(q);
      setSearchResults(found);
    } catch (err) {
      setPaperError(err instanceof Error ? err.message : "检索失败");
    } finally {
      setIsSearching(false);
    }
  };

  const handleIngest = async (paperId: string) => {
    setPaperError(null);
    setIngestingId(paperId);
    try {
      await onIngestPaper(paperId);
      setSearchResults((prev) =>
        prev
          ? prev.map((p) => (p.paper_id === paperId ? { ...p, ingested: true } : p))
          : null,
      );
    } catch (err) {
      setPaperError(err instanceof Error ? err.message : "入库失败");
    } finally {
      setIngestingId(null);
    }
  };

  const visiblePapers = searchResults ?? papers;
  const isPdfView = state.mode === "pdf" && Boolean(state.pdfTarget);
  const pdfBaseUrl = state.pdfTarget ? state.pdfTarget.url.split("#")[0] : "";
  const pdfCurrentPage =
    state.pdfTarget?.page && state.pdfTarget.page > 0 ? state.pdfTarget.page : 1;

  return (
    <aside
      className={`flex h-full shrink-0 flex-col border-l border-hairline bg-raised transition-[width] duration-150 ${
        isOverlay
          ? "fixed inset-y-0 right-0 z-40 w-[min(94vw,540px)] shadow-[var(--drawer-shadow-r)]"
          : widthClass ?? (isPdfView ? "w-[clamp(440px,44vw,560px)]" : "w-[clamp(360px,36vw,440px)]")
      }`}
    >
      {/* Header tabs */}
      <div className="flex items-center justify-between gap-2 border-b border-hairline px-4 py-2.5">
        <div role="tablist" className="flex min-w-0 flex-1 items-center gap-1 overflow-x-auto">
          {tabs
            .filter((t) => t.show)
            .map((t) => {
              const active = state.mode === t.id;
              return (
                <button
                  key={t.id}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  onClick={() => onChangeMode(t.id, false)}
                  className={`shrink-0 rounded-md px-2.5 py-1 text-[12px] font-medium whitespace-nowrap transition ${
                    active ? "bg-chrome text-ink" : "text-ink-3 hover:bg-paper hover:text-ink"
                  }`}
                >
                  {t.label}
                </button>
              );
            })}
        </div>
        <button
          type="button"
          onClick={onClose}
          className="shrink-0 rounded-md p-1 text-ink-3 transition hover:bg-chrome hover:text-ink"
          aria-label="关闭侧栏"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* Body */}
      <div className={`flex-1 ${isPdfView ? "flex min-h-0 flex-col overflow-hidden" : "overflow-y-auto px-5 py-5"}`}>
        {/* EMBEDDED PDF PREVIEW */}
        {isPdfView && state.pdfTarget && (
          <div className="flex h-full min-h-0 flex-col">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline bg-paper px-4 py-2.5">
              <div className="min-w-0 flex-1 basis-[180px]">
                <div className="truncate text-[12.5px] font-semibold text-ink">
                  {state.pdfTarget.title}
                </div>
                {state.pdfTarget.subtitle && (
                  <div className="truncate text-[11px] text-ink-3">
                    {state.pdfTarget.subtitle}
                  </div>
                )}
              </div>
              <div className="flex shrink-0 items-center gap-2">
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    const parsed = Number.parseInt(pageInput, 10);
                    if (Number.isFinite(parsed) && parsed > 0) {
                      onChangePdfPage(parsed);
                    }
                  }}
                  className="flex items-center gap-1 rounded-md border border-hairline bg-raised px-2 py-0.5 text-[11.5px] text-ink-2"
                >
                  <span className="font-mono-meta text-ink-3">p.</span>
                  <input
                    type="number"
                    min={1}
                    value={pageInput}
                    onChange={(e) => setPageInput(e.target.value)}
                    className="font-mono-meta w-9 bg-transparent text-center text-ink outline-none"
                    aria-label="跳转页码"
                  />
                </form>
                <button
                  type="button"
                  onClick={() => setAskOpen((v) => !v)}
                  className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[11.5px] font-medium transition ${
                    askOpen
                      ? "border-sunbeam/40 bg-sunbeam-tint text-sunbeam-ink"
                      : "border-hairline bg-raised text-ink-2 hover:border-ink/30 hover:text-ink"
                  }`}
                  title="针对当前 PDF 页面追问"
                >
                  <MessageSquarePlus className="h-3.5 w-3.5" />
                  提问
                </button>
                {state.pdfTarget.externalUrl && (
                  <a
                    href={state.pdfTarget.externalUrl}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 rounded-md border border-hairline bg-raised px-2 py-1 text-[11.5px] text-ink-2 transition hover:border-ink/30 hover:text-ink"
                  >
                    <ExternalLink className="h-3 w-3" />
                    外部打开
                  </a>
                )}
              </div>
            </div>

            {/* Inline contextual quick-ask bar */}
            {askOpen && onAskPrompt && (
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  submitContextQuestion(askText, state.pdfTarget!.title, pdfCurrentPage);
                }}
                className="space-y-2 border-b border-hairline bg-raised px-4 py-2.5"
              >
                <div className="flex items-center gap-1.5 rounded-lg border border-hairline bg-paper px-2.5 py-1.5 focus-within:border-ink">
                  <input
                    type="text"
                    autoFocus
                    value={askText}
                    onChange={(e) => setAskText(e.target.value)}
                    placeholder={`针对 p.${pdfCurrentPage} 提问，回车发送到主对话...`}
                    className="w-full bg-transparent text-[12px] text-ink placeholder:text-ink-3"
                  />
                  <button
                    type="submit"
                    disabled={isRunning || !askText.trim()}
                    className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-btn text-btn-fg disabled:opacity-35"
                    aria-label="发送提问"
                  >
                    <ArrowUp className="h-3.5 w-3.5" />
                  </button>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {["解读这一页的关键论据与局限", "对比本文方法并给出可插入引用建议"].map((tpl) => (
                    <button
                      key={tpl}
                      type="button"
                      disabled={isRunning}
                      onClick={() => submitContextQuestion(tpl, state.pdfTarget!.title, pdfCurrentPage)}
                      className="rounded-md bg-chrome px-2 py-0.5 text-[11px] text-ink-2 transition hover:bg-hover hover:text-ink disabled:opacity-40"
                    >
                      {tpl}
                    </button>
                  ))}
                </div>
              </form>
            )}

            {/* Collapsible grounded citation excerpt strip */}
            {state.pdfTarget.citation && !quoteDismissed && (
              <div className="border-b border-moss/25 bg-moss-tint px-4 py-2 text-[11.5px]">
                <div className="flex items-center justify-between gap-2">
                  <button
                    type="button"
                    onClick={() => setQuoteExpanded((v) => !v)}
                    className="flex min-w-0 items-center gap-1.5 text-left font-medium text-moss"
                  >
                    {quoteExpanded ? (
                      <ChevronUp className="h-3.5 w-3.5 shrink-0" />
                    ) : (
                      <ChevronDown className="h-3.5 w-3.5 shrink-0" />
                    )}
                    <span className="truncate">
                      已定位引用 · § {formatShortSection(state.pdfTarget.citation.section_path)} · p.
                      {state.pdfTarget.citation.page_start}
                    </span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setQuoteDismissed(true)}
                    className="shrink-0 text-ink-3 hover:text-ink"
                    aria-label="收起引用摘录"
                  >
                    <X className="h-3 w-3" />
                  </button>
                </div>
                <p
                  className={`mt-1 border-l-2 border-moss pl-2 italic leading-relaxed text-ink ${
                    quoteExpanded ? "" : "line-clamp-2"
                  }`}
                >
                  “{state.pdfTarget.citation.excerpt}”
                </p>
              </div>
            )}

            <PdfCanvasViewer
              url={pdfBaseUrl}
              page={pdfCurrentPage}
              onPageChange={onChangePdfPage}
              highlightBbox={state.pdfTarget.citation?.bbox ?? null}
              highlightPage={state.pdfTarget.citation?.page_start ?? null}
            />
          </div>
        )}

        {/* PAPER VIEW */}
        {state.mode === "paper" && (
          <>
            <input
              ref={fileInputRef}
              type="file"
              accept=".md,.markdown,.txt,.pdf"
              className="hidden"
              onChange={handleBrowserFile}
            />

            {!draft || state.showImport ? (
              <div className="space-y-4">
                <div className="flex items-center justify-between">
                  <h2 className="font-editorial text-[18px] font-medium text-ink">
                    放入论文草稿
                  </h2>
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
                    <span className="font-medium text-moss">
                      已采纳 {acceptedCount} 处修改
                    </span>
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
                    const isHighlighted = state.highlightSection === sec.title;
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
        )}

        {/* PAPERS / REFERENCES VIEW */}
        {state.mode === "papers" && (
          <div className="space-y-4">
            <div className="flex items-start justify-between gap-2 border-b border-hairline pb-3">
              <div>
                <h2 className="font-editorial text-[18px] font-medium text-ink">参考文献</h2>
                <p className="mt-0.5 text-[12px] text-ink-3">
                  管理当前工作区已入库文献，或检索 arXiv / OpenAlex / S2 补充入库
                </p>
              </div>
              <button
                type="button"
                onClick={() => {
                  setPaperError(null);
                  onImportLocalPaper().catch((err) => {
                    setPaperError(err instanceof Error ? err.message : "导入失败");
                  });
                }}
                className="inline-flex shrink-0 items-center gap-1 rounded-md border border-hairline bg-paper px-2.5 py-1 text-[11.5px] font-medium text-ink transition hover:border-ink/40"
              >
                <FileUp className="h-3.5 w-3.5" />
                本地文献
              </button>
            </div>

            <form onSubmit={handleSearchSubmit} className="flex gap-1.5">
              <div className="flex flex-1 items-center gap-1.5 rounded-lg border border-hairline bg-paper px-2.5 py-1.5 focus-within:border-ink">
                <Search className="h-3.5 w-3.5 shrink-0 text-ink-3" />
                <input
                  type="text"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="检索学术论文..."
                  className="w-full bg-transparent text-[12.5px] text-ink placeholder:text-ink-3"
                />
                {searchResults && (
                  <button
                    type="button"
                    onClick={() => {
                      setSearchQuery("");
                      setSearchResults(null);
                    }}
                    className="text-ink-3 hover:text-ink"
                    title="返回工作区文献"
                  >
                    <X className="h-3 w-3" />
                  </button>
                )}
              </div>
              <button
                type="submit"
                disabled={isSearching}
                className="shrink-0 rounded-lg bg-btn px-3 py-1.5 text-[12px] font-medium text-btn-fg transition hover:bg-btn-hover disabled:opacity-50"
              >
                {isSearching ? "检索中" : "检索"}
              </button>
            </form>

            {paperError && (
              <div className="rounded-lg bg-rust-tint px-3 py-2 text-[12px] text-rust">
                {paperError}
              </div>
            )}

            <div className="flex items-center justify-between text-[11px] text-ink-3">
              <span>
                {searchResults ? `检索结果（${searchResults.length}）` : `工作区文献（${papers.length}）`}
              </span>
              {searchResults && (
                <button
                  type="button"
                  onClick={() => {
                    setSearchQuery("");
                    setSearchResults(null);
                  }}
                  className="hover:text-ink"
                >
                  查看全部已保存
                </button>
              )}
            </div>

            <div className="divide-y divide-hairline border-t border-hairline">
              {visiblePapers.length === 0 && (
                <div className="py-8 text-center text-[12.5px] text-ink-3">
                  暂无文献，发起对话或使用上方检索框添加
                </div>
              )}
              {visiblePapers.map((paper) => (
                <article key={paper.paper_id} className="space-y-1.5 py-3.5">
                  <div className="flex items-start justify-between gap-2">
                    <h3 className="text-[13px] leading-snug font-semibold text-ink">
                      {paper.title}
                    </h3>
                    {paper.ingested ? (
                      <span className="font-mono-meta shrink-0 rounded bg-moss-tint px-1.5 py-0.5 text-[10px] font-medium text-moss">
                        已入库{paper.anchor_count > 0 ? ` · ${paper.anchor_count}` : ""}
                      </span>
                    ) : (
                      <button
                        type="button"
                        disabled={ingestingId === paper.paper_id}
                        onClick={() => void handleIngest(paper.paper_id)}
                        className="shrink-0 rounded-md border border-hairline bg-paper px-2 py-0.5 text-[11px] font-medium text-ink transition hover:border-ink disabled:opacity-50"
                      >
                        {ingestingId === paper.paper_id ? "入库中" : "入库"}
                      </button>
                    )}
                  </div>
                  <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[11.5px] text-ink-3">
                    {paper.authors.length > 0 && (
                      <span className="max-w-[240px] truncate">
                        {paper.authors.slice(0, 3).join(", ")}
                        {paper.authors.length > 3 ? " et al." : ""}
                      </span>
                    )}
                    {paper.year && <span>{paper.year}</span>}
                    {paper.venue && <span>{paper.venue}</span>}
                    <span className="font-mono-meta text-[10.5px]">{paper.source_provider}</span>
                  </div>
                  {paper.abstract && (
                    <p className="line-clamp-3 text-[12px] leading-relaxed text-ink-2">
                      {paper.abstract}
                    </p>
                  )}
                  <div className="flex items-center gap-3 pt-0.5 text-[11.5px]">
                    {(demoMode || paper.local_pdf_path || paper.pdf_url) && (
                      <button
                        type="button"
                        onClick={() => onPreviewPaperPdf(paper, 1)}
                        className="inline-flex items-center gap-1 font-medium text-ink underline decoration-hairline underline-offset-4 transition hover:decoration-sunbeam"
                      >
                        <FileText className="h-3.5 w-3.5 text-ink-2" />
                        {paper.local_pdf_path || demoMode ? "预览 PDF" : "在线 PDF"}
                      </button>
                    )}
                    {paper.url && (
                      <a
                        href={paper.url}
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex items-center gap-1 text-ink-3 transition hover:text-ink"
                      >
                        <ExternalLink className="h-3 w-3" />
                        主页
                      </a>
                    )}
                  </div>
                </article>
              ))}
            </div>
          </div>
        )}

        {/* THINKING TRACE VIEW */}
        {state.mode === "thinking" && (
          <div className="space-y-4">
            <div className="border-b border-hairline pb-3">
              <h2 className="font-editorial text-[18px] font-medium text-ink">思考轨迹</h2>
              {run?.metrics && (
                <>
                  <p className="font-mono-meta mt-1 text-[11.5px] text-ink-3">
                    {(run.metrics.duration_ms / 1000).toFixed(1)}s · {run.metrics.papers_ingested} 篇入库 ·
                    重规划 {run.metrics.replan_count} 次 · 核验{" "}
                    {Math.round(run.metrics.traceability_rate * 100)}%
                  </p>
                  {((run.metrics.llm_ms ?? 0) > 0 ||
                    (run.metrics.search_io_ms ?? 0) > 0 ||
                    (run.metrics.pdf_ingest_ms ?? 0) > 0 ||
                    (run.metrics.memory_ms ?? 0) > 0) && (
                    <p className="font-mono-meta mt-0.5 text-[10.5px] text-ink-3">
                      {[
                        (run.metrics.llm_ms ?? 0) > 0
                          ? `LLM ${((run.metrics.llm_ms ?? 0) / 1000).toFixed(1)}s`
                          : null,
                        (run.metrics.search_io_ms ?? 0) > 0
                          ? `检索 ${((run.metrics.search_io_ms ?? 0) / 1000).toFixed(1)}s`
                          : null,
                        (run.metrics.pdf_ingest_ms ?? 0) > 0
                          ? `解析 ${((run.metrics.pdf_ingest_ms ?? 0) / 1000).toFixed(1)}s`
                          : null,
                        (run.metrics.memory_ms ?? 0) > 0
                          ? `记忆 ${((run.metrics.memory_ms ?? 0) / 1000).toFixed(1)}s`
                          : null,
                      ]
                        .filter(Boolean)
                        .join(" · ")}
                    </p>
                  )}
                </>
              )}
            </div>

            <div className="space-y-3 border-l border-hairline pl-4">
              {traceEvents.map((evt) => {
                const p = evt.payload;
                if (evt.event_type === "run_started") {
                  return (
                    <div key={evt.event_id} className="text-[12.5px] text-ink-2">
                      启动任务
                      {p.target_section ? ` · 聚焦 § ${String(p.target_section)}` : ""}
                    </div>
                  );
                }
                if (evt.event_type === "plan_created") {
                  const queries = asStringArray(p.search_queries);
                  return (
                    <div key={evt.event_id} className="space-y-1.5 text-[12.5px]">
                      <div className="font-semibold text-ink">自主规划</div>
                      {Boolean(p.objective) && (
                        <p className="text-ink-2">{String(p.objective)}</p>
                      )}
                      {queries.length > 0 && (
                        <div className="font-mono-meta space-y-0.5 text-[11px] text-ink-3">
                          {queries.map((q) => (
                            <div key={q}>→ {q}</div>
                          ))}
                        </div>
                      )}
                    </div>
                  );
                }
                if (evt.event_type === "tool_called") {
                  const tool = String(p.tool ?? "");
                  const query = (p.arguments as { query?: string } | undefined)?.query;
                  return (
                    <div key={evt.event_id} className="text-[12.5px] text-ink-2">
                      调用 {TOOL_LABELS[tool] ?? tool}
                      {query ? ` “${query}”` : ""}
                    </div>
                  );
                }
                if (evt.event_type === "tool_succeeded") {
                  const tool = String(p.tool ?? "");
                  const summary = (p.summary as Record<string, unknown> | undefined) ?? {};
                  const count = summary.count ?? summary.anchor_count;
                  return (
                    <div key={evt.event_id} className="text-[12.5px] text-moss">
                      {TOOL_LABELS[tool] ?? tool}完成
                      {typeof count === "number" ? `（${count} 条）` : ""}
                    </div>
                  );
                }
                if (evt.event_type === "paper_ingested") {
                  return (
                    <div key={evt.event_id} className="text-[12.5px] text-ink">
                      已阅读《{String(p.title ?? p.paper_id ?? "")}》
                      {typeof p.anchor_count === "number" && (
                        <span className="font-mono-meta ml-1.5 text-[11px] text-ink-3">
                          {p.anchor_count} 锚点
                        </span>
                      )}
                    </div>
                  );
                }
                if (evt.event_type === "evaluation_completed") {
                  const ok = Boolean(p.sufficient);
                  const score = typeof p.coverage_score === "number" ? p.coverage_score : null;
                  return (
                    <div key={evt.event_id} className="space-y-1 text-[12.5px]">
                      <div className={ok ? "font-medium text-moss" : "font-medium text-sunbeam-ink"}>
                        第 {String(p.round ?? "?")} 轮评估 · {ok ? "证据充足" : "存在缺口"}
                        {score !== null ? ` (${Math.round(score * 100)}%)` : ""}
                      </div>
                      {Boolean(p.reasoning) && (
                        <p className="text-[12px] text-ink-2">{String(p.reasoning)}</p>
                      )}
                    </div>
                  );
                }
                if (evt.event_type === "replan_triggered") {
                  return (
                    <div key={evt.event_id} className="space-y-1 text-[12.5px]">
                      <div className="font-medium text-sunbeam-ink">
                        重规划 · {String(p.action ?? "expand_search")}
                      </div>
                      {asStringArray(p.rewritten_queries).map((q) => (
                        <div key={q} className="font-mono-meta text-[11px] text-ink-3">
                          → {q}
                        </div>
                      ))}
                    </div>
                  );
                }
                if (evt.event_type === "run_completed") {
                  return (
                    <div key={evt.event_id} className="flex items-center gap-1.5 text-[12.5px] font-medium text-moss">
                      <CheckCircle2 className="h-3.5 w-3.5" />
                      完成
                    </div>
                  );
                }
                if (evt.event_type === "run_failed") {
                  return (
                    <div key={evt.event_id} className="text-[12.5px] text-rust">
                      失败：{String(p.error ?? "未知错误")}
                    </div>
                  );
                }
                if (evt.event_type === "run_cancelled") {
                  return (
                    <div key={evt.event_id} className="text-[12.5px] text-ink-3">
                      已取消任务
                    </div>
                  );
                }
                return null;
              })}
            </div>
          </div>
        )}

        {/* COMPARE VIEW */}
        {state.mode === "compare" && (
          <div className="space-y-4">
            <div className="border-b border-hairline pb-3">
              <h2 className="font-editorial text-[18px] font-medium text-ink">文献对比</h2>
              {run?.compare?.summary && (
                <p className="mt-1 text-[12.5px] text-ink-2">{run.compare.summary}</p>
              )}
            </div>

            <div className="space-y-3">
              {(run?.compare?.rows ?? []).map((row) => (
                <div
                  key={row.doc_id}
                  className={`border-b border-hairline pb-3.5 ${
                    row.is_user_draft ? "rounded-lg bg-sunbeam-tint px-3 pt-2.5" : ""
                  }`}
                >
                  <div className="mb-1.5 flex items-center gap-2 text-[13px] font-semibold text-ink">
                    {row.is_user_draft && (
                      <span className="rounded bg-sunbeam px-1.5 py-0.5 text-[10px] font-semibold text-[#1C1917]">
                        本文
                      </span>
                    )}
                    {row.title}
                  </div>
                  <dl className="space-y-1 text-[12px] leading-relaxed text-ink-2">
                    <div>
                      <dt className="inline font-medium text-ink">问题：</dt>
                      <dd className="inline">{row.research_problem}</dd>
                    </div>
                    <div>
                      <dt className="inline font-medium text-ink">方法：</dt>
                      <dd className="inline">{row.method}</dd>
                    </div>
                    <div>
                      <dt className="inline font-medium text-ink">指标：</dt>
                      <dd className="inline">{row.metrics_and_results}</dd>
                    </div>
                    <div>
                      <dt className="inline font-medium text-rust">局限：</dt>
                      <dd className="inline">{row.limitations}</dd>
                    </div>
                  </dl>
                </div>
              ))}
            </div>

            {run?.compare?.key_differences_vs_draft &&
              run.compare.key_differences_vs_draft.length > 0 && (
                <div className="pt-1">
                  <div className="mb-1.5 text-[12px] font-semibold text-ink">关键差异</div>
                  <ul className="list-disc space-y-1 pl-4 text-[12.5px] leading-relaxed text-ink-2">
                    {run.compare.key_differences_vs_draft.map((d) => (
                      <li key={d}>
                        <RichText
                          text={d}
                          citations={citations}
                          onOpenCitation={onOpenCitation}
                        />
                      </li>
                    ))}
                  </ul>
                </div>
              )}
          </div>
        )}

        {/* CITATION PROVENANCE VIEW */}
        {state.mode === "citation" && state.citation && (
          <div className="space-y-4">
            <div className="border-b border-hairline pb-3">
              <div className="font-mono-meta text-[11px] font-medium text-moss">
                已核验引用锚点
              </div>
              <h2 className="font-editorial mt-1 text-[18px] leading-snug font-medium text-ink">
                {state.citation.doc_title}
              </h2>
              <div className="mt-1 text-[12px] text-ink-3">
                § {state.citation.section_path} · p.{state.citation.page_start}
                {state.citation.page_end > state.citation.page_start
                  ? `-${state.citation.page_end}`
                  : ""}
              </div>
            </div>

            <blockquote className="border-l-2 border-moss pl-3.5 text-[13.5px] leading-[1.8] italic text-ink">
              “{state.citation.excerpt}”
            </blockquote>

            <div className="font-mono-meta break-all text-[11px] text-ink-3">
              {state.citation.source_id}
            </div>

            <button
              type="button"
              onClick={() => onPreviewCitationPdf(state.citation!)}
              className="inline-flex items-center gap-1.5 rounded-lg bg-btn px-3 py-1.5 text-[12px] font-medium text-btn-fg transition hover:bg-btn-hover"
            >
              <FileText className="h-3.5 w-3.5" />
              在原 PDF 中定位（p.{state.citation.page_start}）
            </button>

            {onAskPrompt && (
              <div className="space-y-2 border-t border-hairline pt-4">
                <div className="text-[11.5px] font-medium text-ink-2">针对此引用继续提问</div>
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    submitContextQuestion(
                      askText,
                      state.citation!.doc_title,
                      state.citation!.page_start,
                    );
                  }}
                  className="flex items-center gap-1.5 rounded-lg border border-hairline bg-paper px-2.5 py-1.5 focus-within:border-ink"
                >
                  <input
                    type="text"
                    value={askText}
                    onChange={(e) => setAskText(e.target.value)}
                    placeholder="输入问题，回车发送到主对话..."
                    className="w-full bg-transparent text-[12px] text-ink placeholder:text-ink-3"
                  />
                  <button
                    type="submit"
                    disabled={isRunning || !askText.trim()}
                    className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-btn text-btn-fg disabled:opacity-35"
                    aria-label="发送提问"
                  >
                    <ArrowUp className="h-3.5 w-3.5" />
                  </button>
                </form>
                <div className="flex flex-wrap gap-1.5">
                  {["解读这段依据对本文的支撑", "与本文方法对比差异"].map((tpl) => (
                    <button
                      key={tpl}
                      type="button"
                      disabled={isRunning}
                      onClick={() =>
                        submitContextQuestion(
                          tpl,
                          state.citation!.doc_title,
                          state.citation!.page_start,
                        )
                      }
                      className="rounded-md bg-chrome px-2 py-0.5 text-[11px] text-ink-2 transition hover:bg-hover hover:text-ink disabled:opacity-40"
                    >
                      {tpl}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </aside>
  );
}
