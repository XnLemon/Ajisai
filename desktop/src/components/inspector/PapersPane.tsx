import { useState } from "react";
import { ExternalLink, FileText, FileUp, Search, X } from "lucide-react";
import type { PaperRecord } from "../../types/ajisai.ts";

interface PapersPaneProps {
  papers: PaperRecord[];
  demoMode: boolean;
  onSearchPapers: (query: string) => Promise<PaperRecord[]>;
  onIngestPaper: (paperId: string) => Promise<void>;
  onImportLocalPaper: () => Promise<void>;
  onPreviewPaperPdf: (paper: PaperRecord, page?: number) => void;
}

export function PapersPane({
  papers,
  demoMode,
  onSearchPapers,
  onIngestPaper,
  onImportLocalPaper,
  onPreviewPaperPdf,
}: PapersPaneProps) {
  const [searchQuery, setSearchQuery] = useState("");
  const [searchResults, setSearchResults] = useState<PaperRecord[] | null>(null);
  const [isSearching, setIsSearching] = useState(false);
  const [ingestingId, setIngestingId] = useState<string | null>(null);
  const [paperError, setPaperError] = useState<string | null>(null);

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
        prev ? prev.map((p) => (p.paper_id === paperId ? { ...p, ingested: true } : p)) : null,
      );
    } catch (err) {
      setPaperError(err instanceof Error ? err.message : "入库失败");
    } finally {
      setIngestingId(null);
    }
  };

  const visiblePapers = searchResults ?? papers;

  return (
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
        <div className="rounded-lg bg-rust-tint px-3 py-2 text-[12px] text-rust">{paperError}</div>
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
              <h3 className="text-[13px] leading-snug font-semibold text-ink">{paper.title}</h3>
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
  );
}
