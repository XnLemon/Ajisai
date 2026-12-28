import { useEffect, useState } from "react";
import {
  ArrowUp,
  ChevronDown,
  ChevronUp,
  ExternalLink,
  MessageSquarePlus,
  X,
} from "lucide-react";
import { PdfCanvasViewer } from "../PdfCanvasViewer.tsx";
import { formatShortSection } from "../RichText.tsx";
import type { PdfPreviewTarget } from "./types.ts";

interface PdfPaneProps {
  target: PdfPreviewTarget;
  isRunning: boolean;
  onChangePdfPage: (page: number) => void;
  onAskPrompt?: (prompt: string) => void;
}

export function PdfPane({ target, isRunning, onChangePdfPage, onAskPrompt }: PdfPaneProps) {
  const pdfBaseUrl = target.url.split("#")[0];
  const pdfCurrentPage = target.page && target.page > 0 ? target.page : 1;

  const [pageInput, setPageInput] = useState<string>(String(pdfCurrentPage));
  const [askOpen, setAskOpen] = useState(false);
  const [askText, setAskText] = useState("");
  const [quoteExpanded, setQuoteExpanded] = useState(false);
  const [quoteDismissed, setQuoteDismissed] = useState(false);

  useEffect(() => {
    setPageInput(String(target.page && target.page > 0 ? target.page : 1));
  }, [target.url, target.page]);

  useEffect(() => {
    setQuoteDismissed(false);
    setQuoteExpanded(false);
  }, [target.citation?.source_id]);

  const submitContextQuestion = (raw: string) => {
    const q = raw.trim();
    if (!q || !onAskPrompt || isRunning) return;
    const prefix =
      pdfCurrentPage > 0
        ? `关于《${target.title}》（p.${pdfCurrentPage}）：`
        : `关于《${target.title}》：`;
    onAskPrompt(`${prefix}${q}`);
    setAskText("");
    setAskOpen(false);
  };

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline bg-paper px-4 py-2.5">
        <div className="min-w-0 flex-1 basis-[180px]">
          <div className="truncate text-[12.5px] font-semibold text-ink">{target.title}</div>
          {target.subtitle && (
            <div className="truncate text-[11px] text-ink-3">{target.subtitle}</div>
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
          {target.externalUrl && (
            <a
              href={target.externalUrl}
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
            submitContextQuestion(askText);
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
                onClick={() => submitContextQuestion(tpl)}
                className="rounded-md bg-chrome px-2 py-0.5 text-[11px] text-ink-2 transition hover:bg-hover hover:text-ink disabled:opacity-40"
              >
                {tpl}
              </button>
            ))}
          </div>
        </form>
      )}

      {/* Collapsible grounded citation excerpt strip */}
      {target.citation && !quoteDismissed && (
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
                已定位引用 · § {formatShortSection(target.citation.section_path)} · p.
                {target.citation.page_start}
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
            “{target.citation.excerpt}”
          </p>
        </div>
      )}

      <PdfCanvasViewer
        url={pdfBaseUrl}
        page={pdfCurrentPage}
        onPageChange={onChangePdfPage}
        highlightBbox={target.citation?.bbox ?? null}
        highlightPage={target.citation?.page_start ?? null}
      />
    </div>
  );
}
