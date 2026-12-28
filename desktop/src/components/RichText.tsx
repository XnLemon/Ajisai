import { type ReactNode } from "react";
import type { ResolvedCitation } from "../types/ajisai.ts";

function shortenTitle(rawTitle: string): string {
  const clean = rawTitle.trim().replace(/\s+/g, " ");
  const colonIdx = clean.indexOf(":");
  const base = colonIdx >= 4 && colonIdx <= 34 ? clean.slice(0, colonIdx).trim() : clean;
  if (base.length <= 26) return base;
  return `${base.slice(0, 24).trimEnd()}…`;
}

export function formatShortSection(sectionPath: string): string {
  const parts = sectionPath
    .split(">")
    .map((p) => p.trim())
    .filter(Boolean);
  const tail = parts[parts.length - 1] ?? sectionPath.trim();
  if (tail.length <= 28) return tail;
  return `${tail.slice(0, 26).trimEnd()}…`;
}

export function formatShortPage(pageStart: number, pageEnd: number): string {
  return pageStart === pageEnd ? `p.${pageStart}` : `pp.${pageStart}-${pageEnd}`;
}

export function formatShortCitation(cit: ResolvedCitation): string {
  return `${shortenTitle(cit.doc_title)} · ${formatShortPage(cit.page_start, cit.page_end)}`;
}

function findMatchingCitation(
  rawBracket: string,
  citations: ResolvedCitation[],
): { citation: ResolvedCitation | null; label: string; unverified?: boolean } {
  const inner = rawBracket.slice(1, -1).trim();

  if (inner.startsWith("UNVERIFIED:")) {
    return {
      citation: null,
      label: "未核验引用",
      unverified: true,
    };
  }

  if (inner.startsWith("cite:")) {
    const sid = inner.slice(5).trim();
    const hit = citations.find((c) => c.source_id === sid) ?? null;
    return {
      citation: hit,
      label: hit ? formatShortCitation(hit) : shortenTitle(sid),
      unverified: !hit,
    };
  }

  // Exact match on formatted citation string
  const exact = citations.find((c) => c.formatted.trim() === rawBracket.trim());
  if (exact) {
    return { citation: exact, label: formatShortCitation(exact) };
  }

  // Parse "[Title, §Section, p.N]" robustly even when title contains commas
  const parsed = /^(.*?),\s*§(.*?),\s*(pp?\.\s*\d+(?:-\d+)?)\s*$/i.exec(inner);
  if (parsed) {
    const rawTitle = parsed[1].trim();
    const rawSection = parsed[2].trim();
    const rawPage = parsed[3].replace(/\s+/g, "");
    const titleLower = rawTitle.toLowerCase();
    const hit =
      citations.find((c) => c.doc_title.toLowerCase() === titleLower) ??
      citations.find(
        (c) =>
          c.doc_title.toLowerCase().includes(titleLower) ||
          titleLower.includes(c.doc_title.toLowerCase().split(":")[0]),
      ) ??
      citations.find(
        (c) =>
          rawSection.length > 3 &&
          c.section_path.toLowerCase().includes(rawSection.toLowerCase().slice(0, 12)),
      ) ??
      null;
    if (hit) {
      return {
        citation: hit,
        label: `${shortenTitle(hit.doc_title)} · ${rawPage}`,
      };
    }
    return {
      citation: null,
      label: `${shortenTitle(rawTitle)} · ${rawPage}`,
    };
  }

  return { citation: null, label: shortenTitle(inner) };
}

// Non-backtracking linear token regex for citations, inline code, bold, italic
const INLINE_TOKEN_RE =
  /(\[cite:[^\]]+\]|\[UNVERIFIED:[^\]]+\]|\[[^\]]*§[^\]]*,\s*pp?\.\s*\d+(?:-\d+)?\]|`[^`\n]+`|\*\*[^*\n]+\*\*|\*(?!\s)[^*\n]+(?<!\s)\*)/g;

function renderInline(
  text: string,
  citations: ResolvedCitation[],
  onOpenCitation?: (c: ResolvedCitation) => void,
  keyPrefix = "in",
): ReactNode[] {
  const nodes: ReactNode[] = [];
  let lastIndex = 0;
  let tokenIdx = 0;

  for (const match of text.matchAll(INLINE_TOKEN_RE)) {
    const start = match.index ?? 0;
    if (start > lastIndex) {
      nodes.push(text.slice(lastIndex, start));
    }
    const token = match[0];
    const key = `${keyPrefix}_${tokenIdx++}`;

    if (token.startsWith("[")) {
      const { citation, label, unverified } = findMatchingCitation(token, citations);
      if (unverified) {
        nodes.push(
          <span
            key={key}
            title={token}
            className="font-mono-meta mx-0.5 inline-flex items-baseline rounded bg-rust-tint px-1.5 py-0.5 align-baseline text-[10.5px] font-medium text-rust"
          >
            {label}
          </span>,
        );
      } else if (citation && onOpenCitation) {
        nodes.push(
          <button
            key={key}
            type="button"
            title={citation.formatted}
            onClick={() => onOpenCitation(citation)}
            className="font-mono-meta mx-0.5 inline-flex items-baseline rounded bg-moss-tint px-1.5 py-0.5 align-baseline text-[10.5px] font-medium text-moss transition hover:ring-1 hover:ring-moss/45"
          >
            {label}
          </button>,
        );
      } else {
        nodes.push(
          <span
            key={key}
            title={token}
            className="font-mono-meta mx-0.5 inline-flex items-baseline rounded bg-chrome px-1.5 py-0.5 align-baseline text-[10.5px] font-medium text-ink-2"
          >
            {label}
          </span>,
        );
      }
    } else if (token.startsWith("`")) {
      nodes.push(
        <code
          key={key}
          className="font-mono-meta rounded bg-chrome px-1 py-0.5 text-[0.9em] text-ink"
        >
          {token.slice(1, -1)}
        </code>,
      );
    } else if (token.startsWith("**")) {
      nodes.push(
        <strong key={key} className="font-semibold text-ink">
          {renderInline(token.slice(2, -2), citations, onOpenCitation, `${key}_b`)}
        </strong>,
      );
    } else if (token.startsWith("*")) {
      nodes.push(
        <em key={key} className="italic">
          {renderInline(token.slice(1, -1), citations, onOpenCitation, `${key}_i`)}
        </em>,
      );
    }

    lastIndex = start + token.length;
  }

  if (lastIndex < text.length) {
    nodes.push(text.slice(lastIndex));
  }
  return nodes;
}

interface RichTextProps {
  text: string;
  citations?: ResolvedCitation[];
  onOpenCitation?: (c: ResolvedCitation) => void;
  className?: string;
}

export function RichText({
  text,
  citations = [],
  onOpenCitation,
  className = "",
}: RichTextProps) {
  if (!text) return null;

  const blocks = text.replace(/\r\n/g, "\n").split(/\n{2,}/);

  return (
    <div className={`space-y-2.5 ${className}`}>
      {blocks.map((rawBlock, bIdx) => {
        const block = rawBlock.trim();
        if (!block) return null;
        const lines = block.split("\n");

        // Heading
        const hMatch = /^(#{1,3})\s+(.+)$/.exec(block);
        if (hMatch && lines.length === 1) {
          return (
            <div key={`b_${bIdx}`} className="font-semibold text-ink">
              {renderInline(hMatch[2], citations, onOpenCitation, `h_${bIdx}`)}
            </div>
          );
        }

        // Unordered list
        if (lines.every((l) => /^\s*[-*•]\s+/.test(l))) {
          return (
            <ul key={`b_${bIdx}`} className="list-disc space-y-1 pl-5">
              {lines.map((line, lIdx) => (
                <li key={`li_${lIdx}`}>
                  {renderInline(
                    line.replace(/^\s*[-*•]\s+/, ""),
                    citations,
                    onOpenCitation,
                    `ul_${bIdx}_${lIdx}`,
                  )}
                </li>
              ))}
            </ul>
          );
        }

        // Ordered list
        if (lines.every((l) => /^\s*\d+[.)]\s+/.test(l))) {
          return (
            <ol key={`b_${bIdx}`} className="list-decimal space-y-1 pl-5">
              {lines.map((line, lIdx) => (
                <li key={`ol_${lIdx}`}>
                  {renderInline(
                    line.replace(/^\s*\d+[.)]\s+/, ""),
                    citations,
                    onOpenCitation,
                    `ol_${bIdx}_${lIdx}`,
                  )}
                </li>
              ))}
            </ol>
          );
        }

        // Blockquote
        if (lines.every((l) => /^\s*>\s?/.test(l))) {
          const quoteText = lines.map((l) => l.replace(/^\s*>\s?/, "")).join("\n");
          return (
            <blockquote
              key={`b_${bIdx}`}
              className="border-l-2 border-hairline pl-3 italic text-ink-2"
            >
              {renderInline(quoteText, citations, onOpenCitation, `bq_${bIdx}`)}
            </blockquote>
          );
        }

        // Standard paragraph preserving intentional single line breaks
        return (
          <p key={`b_${bIdx}`} className="leading-[1.78]">
            {lines.map((line, lIdx) => (
              <span key={`ln_${lIdx}`}>
                {lIdx > 0 && <br />}
                {renderInline(line, citations, onOpenCitation, `p_${bIdx}_${lIdx}`)}
              </span>
            ))}
          </p>
        );
      })}
    </div>
  );
}
