import { ArrowRight, Check, Copy } from "lucide-react";
import { RichText, formatShortCitation, formatShortSection } from "../RichText.tsx";
import type {
  ChatTurn,
  DraftDocument,
  ResolvedCitation,
  RewriteEdit,
  TraceEvent,
} from "../../types/ajisai.ts";

function liveThinkingLabel(events: TraceEvent[]): string {
  const last = events[events.length - 1];
  if (!last) return "正在思考...";
  switch (last.event_type) {
    case "plan_created":
      return "正在规划检索方向...";
    case "tool_called":
    case "tool_succeeded":
      return "正在检索相关文献...";
    case "paper_ingested":
      return `正在阅读《${String(last.payload.title ?? "文献")}》...`;
    case "evaluation_completed":
      return "正在评估证据覆盖度...";
    case "replan_triggered":
      return "证据不足，正在重新规划检索...";
    case "workflow_completed":
      return "正在整理修改建议...";
    default:
      return "正在思考...";
  }
}

interface ChatTurnViewProps {
  turn: ChatTurn;
  turnIdx: number;
  draft: DraftDocument | null;
  paperCount: number;
  acceptedEdits: Record<string, RewriteEdit>;
  copiedKey: string | null;
  onCopy: (key: string, text: string) => void;
  onInspectTurnThinking: (turn: ChatTurn) => void;
  onInspectTurnCompare: (turn: ChatTurn) => void;
  onOpenCitation: (citation: ResolvedCitation) => void;
  onOpenPaper: (showImport?: boolean) => void;
  onOpenPapers: () => void;
  onJumpToSection: (sectionTitle: string) => void;
  onAcceptEdit: (edit: RewriteEdit) => void;
}

export function ChatTurnView({
  turn,
  turnIdx,
  draft,
  paperCount,
  acceptedEdits,
  copiedKey,
  onCopy,
  onInspectTurnThinking,
  onInspectTurnCompare,
  onOpenCitation,
  onOpenPaper,
  onOpenPapers,
  onJumpToSection,
  onAcceptEdit,
}: ChatTurnViewProps) {
  const turnRunning = turn.status === "running";
  const completedEvent = turn.events.find((e) => e.event_type === "run_completed");
  const metrics =
    turn.run?.metrics ??
    ((completedEvent?.payload?.metrics as NonNullable<ChatTurn["run"]>["metrics"] | undefined) ||
      null);
  const rewriteEdits = turn.run?.rewrite?.edits ?? [];
  const augmentItems = turn.run?.augment?.suggestions ?? [];
  const compareRows = turn.run?.compare?.rows ?? [];
  const turnCitations = turn.run?.citations ?? [];

  return (
    <div className={`space-y-6 ${turnIdx > 0 ? "border-t border-hairline pt-8" : ""}`}>
      {/* User message */}
      <div className="flex justify-end">
        <div className="max-w-[82%] rounded-2xl bg-stone px-4 py-2.5 text-[14px] leading-relaxed text-ink">
          <div>{turn.task}</div>
          {turn.focused_section && (
            <div className="mt-1 text-[11px] text-ink-2">§ {turn.focused_section}</div>
          )}
        </div>
      </div>

      {/* Assistant turn */}
      <div className="space-y-6">
        {/* Single-line thinking entry */}
        <div className="flex flex-wrap items-center gap-3 text-[12.5px]">
          <button
            type="button"
            onClick={() => onInspectTurnThinking(turn)}
            className="group inline-flex flex-wrap items-center gap-x-2 gap-y-1 rounded-md py-0.5 text-left text-ink-2 transition hover:text-ink"
          >
            <span
              className={`h-2 w-2 rounded-full ${
                turnRunning
                  ? "animate-pulse-soft bg-sunbeam"
                  : turn.status === "failed"
                    ? "bg-rust"
                    : turn.status === "cancelled"
                      ? "bg-ink-3"
                      : "bg-moss"
              }`}
            />
            <span className="font-medium text-ink">
              {turnRunning
                ? liveThinkingLabel(turn.events)
                : turn.status === "cancelled"
                  ? "已取消"
                  : turn.status === "failed"
                    ? "推演失败"
                    : "已完成思考"}
            </span>
            {!turnRunning && metrics && (
              <span className="font-mono-meta text-[11.5px] text-ink-3">
                {metrics.papers_ingested} 篇文献 ·{" "}
                {metrics.replan_count > 0 ? `${metrics.replan_count} 次重规划 · ` : ""}
                {(metrics.duration_ms / 1000).toFixed(1)}s
              </span>
            )}
            <span className="inline-flex items-center gap-0.5 text-[12px] text-ink-3 transition group-hover:text-sunbeam-ink">
              查看详情
              <ArrowRight className="h-3 w-3" />
            </span>
          </button>
        </div>

        {/* Summary prose (only once run has completed) */}
        {!turnRunning && turn.run && turn.status === "completed" && (
          <div className="max-w-[68ch] text-[14.5px] text-ink">
            <RichText
              text={
                turn.run.rewrite?.summary ||
                turn.run.augment?.summary ||
                turn.run.compare?.summary ||
                "已整理本次分析结果。"
              }
              citations={turnCitations}
              onOpenCitation={onOpenCitation}
            />
          </div>
        )}

        {/* Grounded Rewrite Suggestions */}
        {rewriteEdits.length > 0 && (
          <section className="space-y-1">
            <h2 className="text-[11.5px] font-semibold tracking-wide text-ink-3">改写建议</h2>
            {rewriteEdits.map((edit, idx) => {
              const accepted =
                acceptedEdits[edit.target_section]?.rewritten_text === edit.rewritten_text;
              const copyKey = `${turn.turn_id}_rw_${idx}`;
              return (
                <div
                  key={`${turn.turn_id}_${edit.target_section}_${idx}`}
                  className="border-t border-hairline py-4"
                >
                  <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                    <button
                      type="button"
                      onClick={() => onJumpToSection(edit.target_section)}
                      className="text-[12.5px] font-semibold text-ink underline decoration-hairline underline-offset-4 transition hover:decoration-sunbeam"
                    >
                      § {edit.target_section}
                    </button>
                    <div className="flex items-center gap-3 text-[12px]">
                      <button
                        type="button"
                        onClick={() => onJumpToSection(edit.target_section)}
                        className="text-ink-3 transition hover:text-ink"
                      >
                        在论文中查看
                      </button>
                      <button
                        type="button"
                        onClick={() => onCopy(copyKey, edit.rewritten_text)}
                        className="inline-flex items-center gap-1 text-ink-3 transition hover:text-ink"
                      >
                        {copiedKey === copyKey ? (
                          <Check className="h-3.5 w-3.5 text-moss" />
                        ) : (
                          <Copy className="h-3.5 w-3.5" />
                        )}
                        {copiedKey === copyKey ? "已复制" : "复制"}
                      </button>
                      <button
                        type="button"
                        onClick={() => onAcceptEdit(edit)}
                        className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 text-[11.5px] font-medium transition ${
                          accepted
                            ? "bg-moss-tint text-moss"
                            : "bg-btn text-btn-fg hover:bg-btn-hover"
                        }`}
                      >
                        {accepted && <Check className="h-3 w-3" />}
                        {accepted ? "已采纳" : "采纳"}
                      </button>
                    </div>
                  </div>

                  <p className="mb-2.5 text-[12.5px] leading-relaxed text-ink-3 line-through decoration-[var(--strike)]">
                    {edit.original_excerpt}
                  </p>
                  <div className="border-l-2 border-moss pl-3.5 text-[14px] text-ink">
                    <RichText
                      text={edit.rewritten_text}
                      citations={[...edit.citations, ...turnCitations]}
                      onOpenCitation={onOpenCitation}
                    />
                  </div>

                  <div className="mt-2.5 text-[12.5px] text-ink-2">
                    <RichText
                      text={edit.rationale}
                      citations={[...edit.citations, ...turnCitations]}
                      onOpenCitation={onOpenCitation}
                    />
                  </div>

                  {edit.citations.length > 0 && (
                    <div className="mt-2.5 flex flex-wrap gap-1.5">
                      {edit.citations.map((cit) => (
                        <button
                          key={cit.source_id}
                          type="button"
                          title={cit.formatted}
                          onClick={() => onOpenCitation(cit)}
                          className="font-mono-meta inline-flex max-w-full items-center gap-1 rounded-md border border-moss/25 bg-moss-tint px-2 py-0.5 text-[10.5px] text-moss transition hover:border-moss"
                        >
                          <span className="truncate">{formatShortCitation(cit)}</span>
                          <span className="hidden truncate text-ink-3 sm:inline">
                            · §{formatShortSection(cit.section_path)}
                          </span>
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              );
            })}
          </section>
        )}

        {/* Augment Suggestions */}
        {augmentItems.length > 0 && (
          <section className="space-y-1">
            <h2 className="text-[11.5px] font-semibold tracking-wide text-ink-3">补充论据</h2>
            {augmentItems.map((item, idx) => (
              <div
                key={`${turn.turn_id}_aug_${idx}`}
                className="border-t border-hairline py-3.5"
              >
                <div className="mb-1 flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => onJumpToSection(item.target_section)}
                    className="text-[12.5px] font-semibold text-ink hover:underline"
                  >
                    § {item.target_section}
                  </button>
                  <span className="rounded bg-sunbeam-tint px-1.5 py-0.5 text-[11px] font-medium text-sunbeam-ink">
                    缺口：{item.gap_description}
                  </span>
                </div>
                <div className="text-[13.5px] text-ink-2">
                  <RichText
                    text={item.suggested_addition}
                    citations={[...item.citations, ...turnCitations]}
                    onOpenCitation={onOpenCitation}
                  />
                </div>
                {item.citations.length > 0 && (
                  <div className="mt-2 flex flex-wrap gap-1.5">
                    {item.citations.map((cit) => (
                      <button
                        key={cit.source_id}
                        type="button"
                        title={cit.formatted}
                        onClick={() => onOpenCitation(cit)}
                        className="font-mono-meta inline-flex max-w-full items-center gap-1 rounded-md border border-moss/25 bg-moss-tint px-2 py-0.5 text-[10.5px] text-moss transition hover:border-moss"
                      >
                        <span className="truncate">{formatShortCitation(cit)}</span>
                        <span className="hidden truncate text-ink-3 sm:inline">
                          · §{formatShortSection(cit.section_path)}
                        </span>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            ))}
          </section>
        )}

        {/* Artifact Entry Pills */}
        {(compareRows.length > 0 || draft || paperCount > 0) && !turnRunning && (
          <div className="flex flex-wrap items-center gap-2 pt-1">
            {compareRows.length > 0 && (
              <button
                type="button"
                onClick={() => onInspectTurnCompare(turn)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-hairline bg-raised px-3 py-1.5 text-[12.5px] font-medium text-ink transition hover:border-ink/30"
              >
                文献对比矩阵（{compareRows.length} 篇）
                <ArrowRight className="h-3.5 w-3.5 text-ink-3" />
              </button>
            )}
            <button
              type="button"
              onClick={onOpenPapers}
              className="inline-flex items-center gap-1.5 rounded-lg border border-hairline bg-raised px-3 py-1.5 text-[12.5px] font-medium text-ink-2 transition hover:border-ink/30 hover:text-ink"
            >
              参考文献库（{paperCount}）
              <ArrowRight className="h-3.5 w-3.5 text-ink-3" />
            </button>
            {draft && (
              <button
                type="button"
                onClick={() => onOpenPaper(false)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-hairline bg-raised px-3 py-1.5 text-[12.5px] font-medium text-ink-2 transition hover:border-ink/30 hover:text-ink"
              >
                打开论文预览
                <ArrowRight className="h-3.5 w-3.5 text-ink-3" />
              </button>
            )}
          </div>
        )}

        {turn.status === "failed" && (turn.error || turn.run?.error) && (
          <div className="rounded-lg bg-rust-tint px-3.5 py-2.5 text-[13px] text-rust">
            {turn.error || turn.run?.error}
          </div>
        )}
      </div>
    </div>
  );
}
