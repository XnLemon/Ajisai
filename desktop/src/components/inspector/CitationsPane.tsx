import { useState } from "react";
import { ArrowUp, FileText } from "lucide-react";
import type { ResolvedCitation } from "../../types/ajisai.ts";

interface CitationsPaneProps {
  citation: ResolvedCitation;
  isRunning: boolean;
  onPreviewCitationPdf: (citation: ResolvedCitation) => void;
  onAskPrompt?: (prompt: string) => void;
}

export function CitationsPane({
  citation,
  isRunning,
  onPreviewCitationPdf,
  onAskPrompt,
}: CitationsPaneProps) {
  const [askText, setAskText] = useState("");

  const submitContextQuestion = (raw: string) => {
    const q = raw.trim();
    if (!q || !onAskPrompt || isRunning) return;
    const prefix =
      citation.page_start > 0
        ? `关于《${citation.doc_title}》（p.${citation.page_start}）：`
        : `关于《${citation.doc_title}》：`;
    onAskPrompt(`${prefix}${q}`);
    setAskText("");
  };

  return (
    <div className="space-y-4">
      <div className="border-b border-hairline pb-3">
        <div className="font-mono-meta text-[11px] font-medium text-moss">已核验引用锚点</div>
        <h2 className="font-editorial mt-1 text-[18px] leading-snug font-medium text-ink">
          {citation.doc_title}
        </h2>
        <div className="mt-1 text-[12px] text-ink-3">
          § {citation.section_path} · p.{citation.page_start}
          {citation.page_end > citation.page_start ? `-${citation.page_end}` : ""}
        </div>
      </div>

      <blockquote className="border-l-2 border-moss pl-3.5 text-[13.5px] leading-[1.8] italic text-ink">
        “{citation.excerpt}”
      </blockquote>

      <div className="font-mono-meta break-all text-[11px] text-ink-3">{citation.source_id}</div>

      <button
        type="button"
        onClick={() => onPreviewCitationPdf(citation)}
        className="inline-flex items-center gap-1.5 rounded-lg bg-btn px-3 py-1.5 text-[12px] font-medium text-btn-fg transition hover:bg-btn-hover"
      >
        <FileText className="h-3.5 w-3.5" />
        在原 PDF 中定位（p.{citation.page_start}）
      </button>

      {onAskPrompt && (
        <div className="space-y-2 border-t border-hairline pt-4">
          <div className="text-[11.5px] font-medium text-ink-2">针对此引用继续提问</div>
          <form
            onSubmit={(e) => {
              e.preventDefault();
              submitContextQuestion(askText);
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
                onClick={() => submitContextQuestion(tpl)}
                className="rounded-md bg-chrome px-2 py-0.5 text-[11px] text-ink-2 transition hover:bg-hover hover:text-ink disabled:opacity-40"
              >
                {tpl}
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
