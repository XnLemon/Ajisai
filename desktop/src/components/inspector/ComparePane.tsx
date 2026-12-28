import { RichText } from "../RichText.tsx";
import type { ResearchRunResult, ResolvedCitation } from "../../types/ajisai.ts";

interface ComparePaneProps {
  run: ResearchRunResult | null;
  citations: ResolvedCitation[];
  onOpenCitation?: (citation: ResolvedCitation) => void;
}

export function ComparePane({ run, citations, onOpenCitation }: ComparePaneProps) {
  return (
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
                  <RichText text={d} citations={citations} onOpenCitation={onOpenCitation} />
                </li>
              ))}
            </ul>
          </div>
        )}
    </div>
  );
}
