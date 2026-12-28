import { CheckCircle2 } from "lucide-react";
import type { ResearchRunResult, TraceEvent } from "../../types/ajisai.ts";
import { TOOL_LABELS, asStringArray } from "./types.ts";

interface TracePaneProps {
  run: ResearchRunResult | null;
  traceEvents: TraceEvent[];
}

export function TracePane({ run, traceEvents }: TracePaneProps) {
  return (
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
                {Boolean(p.objective) && <p className="text-ink-2">{String(p.objective)}</p>}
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
                {Boolean(p.reasoning) && <p className="text-[12px] text-ink-2">{String(p.reasoning)}</p>}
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
              <div
                key={evt.event_id}
                className="flex items-center gap-1.5 text-[12.5px] font-medium text-moss"
              >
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
  );
}
