import { useEffect, useRef, useState } from "react";
import {
  ArrowRight,
  ArrowUp,
  BookOpen,
  Check,
  Copy,
  FileText,
  Loader2,
  PanelLeft,
  Paperclip,
  X,
} from "lucide-react";
import type {
  ChatTurn,
  DraftDocument,
  ResolvedCitation,
  RewriteEdit,
  TraceEvent,
  WorkflowAction,
} from "../types/ajisai.ts";

interface ChatStageProps {
  draft: DraftDocument | null;
  paperCount: number;
  focusedSection: string | null;
  question: string;
  selectedActions: WorkflowAction[];
  turns: ChatTurn[];
  isRunning: boolean;
  isDraggingFile: boolean;
  runError: string | null;
  acceptedEdits: Record<string, RewriteEdit>;
  onQuestionChange: (v: string) => void;
  onToggleAction: (a: WorkflowAction) => void;
  onSubmit: (promptOverride?: string) => void;
  onClearFocusSection: () => void;
  onOpenPaper: (showImport?: boolean) => void;
  onOpenPapers: () => void;
  onInspectTurnThinking: (turn: ChatTurn) => void;
  onInspectTurnCompare: (turn: ChatTurn) => void;
  onOpenCitation: (citation: ResolvedCitation) => void;
  onJumpToSection: (sectionTitle: string) => void;
  onAcceptEdit: (edit: RewriteEdit) => void;
  onPickOrImportFile: () => void;
  onDropBrowserFile: (file: File) => void;
  sidebarOpen: boolean;
  onToggleSidebar: () => void;
}

const ACTION_OPTIONS: Array<{ id: WorkflowAction; label: string }> = [
  { id: "rewrite", label: "改写" },
  { id: "augment", label: "补充" },
  { id: "compare", label: "对比" },
];

const STARTER_PROMPTS = [
  "检查相关工作论据是否充分，并给出可溯源改写建议",
  "对比本文方法与 Self-RAG、ALCE、CiteME 的核心差异",
  "定位当前草稿缺少的实证支撑与可插入引用",
];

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

export function ChatStage({
  draft,
  paperCount,
  focusedSection,
  question,
  selectedActions,
  turns,
  isRunning,
  isDraggingFile,
  runError,
  acceptedEdits,
  onQuestionChange,
  onToggleAction,
  onSubmit,
  onClearFocusSection,
  onOpenPaper,
  onOpenPapers,
  onInspectTurnThinking,
  onInspectTurnCompare,
  onOpenCitation,
  onJumpToSection,
  onAcceptEdit,
  onPickOrImportFile,
  onDropBrowserFile,
  sidebarOpen,
  onToggleSidebar,
}: ChatStageProps) {
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [webDragOver, setWebDragOver] = useState(false);
  const scrollBottomRef = useRef<HTMLDivElement | null>(null);

  const hasConversation = turns.length > 0;
  const activeDrag = isDraggingFile || webDragOver;

  useEffect(() => {
    if (turns.length === 0) return;
    scrollBottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [turns.length, isRunning]);

  const handleCopy = async (key: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedKey(key);
      window.setTimeout(() => setCopiedKey((curr) => (curr === key ? null : curr)), 1400);
    } catch {
      // ignore clipboard errors
    }
  };

  const handleFormSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    onSubmit();
  };

  return (
    <main
      className="relative flex h-full min-w-0 flex-1 flex-col bg-[#FAF8F4]"
      onDragOver={(e) => {
        if (e.dataTransfer.types.includes("Files")) {
          e.preventDefault();
          setWebDragOver(true);
        }
      }}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setWebDragOver(false);
      }}
      onDrop={(e) => {
        const file = e.dataTransfer.files?.[0];
        if (file) {
          e.preventDefault();
          setWebDragOver(false);
          onDropBrowserFile(file);
        }
      }}
    >
      {/* Subtle drop overlay */}
      {activeDrag && (
        <div className="pointer-events-none absolute inset-3 z-30 flex items-center justify-center rounded-2xl border-2 border-dashed border-[#E5A00D] bg-[#FEF7E0]/75">
          <div className="text-[14px] font-medium text-[#713F12]">松开即可放入论文草稿</div>
        </div>
      )}

      {/* Minimal top edge bar (keeps sidebar toggle accessible at all widths) */}
      <header className="flex items-center justify-between gap-2 px-4 py-2.5 sm:px-6">
        <div className="flex min-w-0 items-center gap-1.5">
          {!sidebarOpen && (
            <button
              type="button"
              onClick={onToggleSidebar}
              className="shrink-0 rounded-md p-1.5 text-[#57534E] transition hover:bg-[#EFECE4] hover:text-[#1C1917]"
              title="展开工作区 (⌘B)"
              aria-label="展开工作区"
            >
              <PanelLeft className="h-4 w-4" />
            </button>
          )}
          {hasConversation && draft && (
            <button
              type="button"
              onClick={() => onOpenPaper(false)}
              className="inline-flex max-w-[min(360px,52vw)] items-center gap-1.5 rounded-md px-2 py-1 text-[12px] text-[#57534E] transition hover:bg-[#EFECE4] hover:text-[#1C1917]"
            >
              <FileText className="h-3.5 w-3.5 shrink-0 text-[#8A837A]" />
              <span className="truncate">{draft.title}</span>
            </button>
          )}
        </div>
        <div className="flex shrink-0 items-center gap-2.5 text-[11.5px] text-[#8A837A]">
          {hasConversation && draft && (
            <span className="font-mono-meta hidden sm:inline">{draft.sections.length} 节</span>
          )}
          {paperCount > 0 && (
            <button
              type="button"
              onClick={onOpenPapers}
              className="inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 transition hover:bg-[#EFECE4] hover:text-[#1C1917]"
            >
              <BookOpen className="h-3.5 w-3.5" />
              <span>文献 {paperCount}</span>
            </button>
          )}
        </div>
      </header>

      {/* Scrollable conversation stage */}
      <div className="flex-1 overflow-y-auto px-4 sm:px-6">
        <div className="mx-auto flex min-h-full w-full max-w-[740px] flex-col">
          {!hasConversation ? (
            <div className="flex flex-1 flex-col justify-center py-8 sm:py-12">
              <h1 className="font-editorial text-[23px] leading-snug font-medium tracking-tight text-[#1C1917] sm:text-[30px] sm:leading-tight">
                {draft ? "你想打磨这篇论文的哪一部分？" : "放入你的论文，开始对话。"}
              </h1>

              <div className="mt-4 flex flex-wrap items-center gap-2 text-[13px] text-[#57534E]">
                {draft ? (
                  <>
                    <button
                      type="button"
                      onClick={() => onOpenPaper(false)}
                      className="inline-flex items-center gap-1.5 rounded-md bg-[#EFECE4] px-2.5 py-1 text-[12.5px] font-medium text-[#1C1917] transition hover:bg-[#E7E2D8]"
                    >
                      <FileText className="h-3.5 w-3.5 text-[#57534E]" />
                      {draft.title}
                    </button>
                    <button
                      type="button"
                      onClick={() => onOpenPaper(true)}
                      className="text-[12px] text-[#8A837A] underline decoration-[#E7E2D8] underline-offset-4 transition hover:text-[#1C1917]"
                    >
                      更换论文
                    </button>
                  </>
                ) : (
                  <button
                    type="button"
                    onClick={() => onOpenPaper(true)}
                    className="inline-flex items-center gap-1.5 rounded-md bg-[#EFECE4] px-2.5 py-1 text-[12.5px] font-medium text-[#1C1917] transition hover:bg-[#E7E2D8]"
                  >
                    <Paperclip className="h-3.5 w-3.5" />
                    放入 PDF / Markdown 论文
                  </button>
                )}
              </div>

              <div className="mt-10 border-t border-[#E7E2D8]">
                {STARTER_PROMPTS.map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    onClick={() => onSubmit(prompt)}
                    className="group flex w-full items-center justify-between gap-4 border-b border-[#E7E2D8] py-3.5 text-left text-[13.5px] text-[#57534E] transition hover:text-[#1C1917]"
                  >
                    <span>{prompt}</span>
                    <ArrowRight className="h-3.5 w-3.5 shrink-0 text-[#8A837A] transition-transform group-hover:translate-x-0.5 group-hover:text-[#1C1917]" />
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="space-y-10 pt-5 pb-10">
              {turns.map((turn, turnIdx) => {
                const turnRunning = turn.status === "running";
                const completedEvent = turn.events.find((e) => e.event_type === "run_completed");
                const metrics =
                  turn.run?.metrics ??
                  ((completedEvent?.payload?.metrics as NonNullable<ChatTurn["run"]>["metrics"] | undefined) ||
                    null);
                const rewriteEdits = turn.run?.rewrite?.edits ?? [];
                const augmentItems = turn.run?.augment?.suggestions ?? [];
                const compareRows = turn.run?.compare?.rows ?? [];

                return (
                  <div
                    key={turn.turn_id}
                    className={`space-y-6 ${turnIdx > 0 ? "border-t border-[#E7E2D8] pt-8" : ""}`}
                  >
                    {/* User message */}
                    <div className="flex justify-end">
                      <div className="max-w-[82%] rounded-2xl bg-[#EFECE4] px-4 py-2.5 text-[14px] leading-relaxed text-[#1C1917]">
                        <div>{turn.task}</div>
                        {turn.focused_section && (
                          <div className="mt-1 text-[11px] text-[#57534E]">
                            § {turn.focused_section}
                          </div>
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
                          className="group inline-flex flex-wrap items-center gap-x-2 gap-y-1 rounded-md py-0.5 text-left text-[#57534E] transition hover:text-[#1C1917]"
                        >
                          <span
                            className={`h-2 w-2 rounded-full ${
                              turnRunning
                                ? "animate-pulse-soft bg-[#E5A00D]"
                                : turn.status === "failed"
                                  ? "bg-[#B4532A]"
                                  : "bg-[#2B6E5B]"
                            }`}
                          />
                          <span className="font-medium text-[#1C1917]">
                            {turnRunning ? liveThinkingLabel(turn.events) : "已完成思考"}
                          </span>
                          {!turnRunning && metrics && (
                            <span className="font-mono-meta text-[11.5px] text-[#8A837A]">
                              {metrics.papers_ingested} 篇文献 ·{" "}
                              {metrics.replan_count > 0 ? `${metrics.replan_count} 次重规划 · ` : ""}
                              {(metrics.duration_ms / 1000).toFixed(1)}s
                            </span>
                          )}
                          <span className="inline-flex items-center gap-0.5 text-[12px] text-[#8A837A] transition group-hover:text-[#713F12]">
                            查看详情
                            <ArrowRight className="h-3 w-3" />
                          </span>
                        </button>
                      </div>

                      {/* Summary prose */}
                      {turn.run && (
                        <p className="max-w-[68ch] text-[14.5px] leading-[1.75] text-[#1C1917]">
                          {turn.run.rewrite?.summary ||
                            turn.run.augment?.summary ||
                            turn.run.compare?.summary ||
                            "已整理本次分析结果。"}
                        </p>
                      )}

                      {/* Grounded Rewrite Suggestions */}
                      {rewriteEdits.length > 0 && (
                        <section className="space-y-1">
                          <h2 className="text-[11.5px] font-semibold tracking-wide text-[#8A837A]">
                            改写建议
                          </h2>
                          {rewriteEdits.map((edit, idx) => {
                            const accepted =
                              acceptedEdits[edit.target_section]?.rewritten_text ===
                              edit.rewritten_text;
                            const copyKey = `${turn.turn_id}_rw_${idx}`;
                            return (
                              <div
                                key={`${turn.turn_id}_${edit.target_section}_${idx}`}
                                className="border-t border-[#E7E2D8] py-4"
                              >
                                <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                                  <button
                                    type="button"
                                    onClick={() => onJumpToSection(edit.target_section)}
                                    className="text-[12.5px] font-semibold text-[#1C1917] underline decoration-[#E7E2D8] underline-offset-4 transition hover:decoration-[#E5A00D]"
                                  >
                                    § {edit.target_section}
                                  </button>
                                  <div className="flex items-center gap-3 text-[12px]">
                                    <button
                                      type="button"
                                      onClick={() => onJumpToSection(edit.target_section)}
                                      className="text-[#8A837A] transition hover:text-[#1C1917]"
                                    >
                                      在论文中查看
                                    </button>
                                    <button
                                      type="button"
                                      onClick={() => void handleCopy(copyKey, edit.rewritten_text)}
                                      className="inline-flex items-center gap-1 text-[#8A837A] transition hover:text-[#1C1917]"
                                    >
                                      {copiedKey === copyKey ? (
                                        <Check className="h-3.5 w-3.5 text-[#2B6E5B]" />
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
                                          ? "bg-[#ECF5F1] text-[#2B6E5B]"
                                          : "bg-[#1C1917] text-[#FAF8F4] hover:bg-[#35302C]"
                                      }`}
                                    >
                                      {accepted && <Check className="h-3 w-3" />}
                                      {accepted ? "已采纳" : "采纳"}
                                    </button>
                                  </div>
                                </div>

                                <p className="mb-2.5 text-[12.5px] leading-relaxed text-[#8A837A] line-through decoration-[#CFC7B8]">
                                  {edit.original_excerpt}
                                </p>
                                <div className="border-l-2 border-[#2B6E5B] pl-3.5 text-[14px] leading-[1.78] text-[#1C1917]">
                                  {edit.rewritten_text}
                                </div>

                                <p className="mt-2.5 text-[12.5px] text-[#57534E]">
                                  {edit.rationale}
                                </p>

                                {edit.citations.length > 0 && (
                                  <div className="mt-2.5 flex flex-wrap gap-x-3 gap-y-1">
                                    {edit.citations.map((cit) => (
                                      <button
                                        key={cit.source_id}
                                        type="button"
                                        onClick={() => onOpenCitation(cit)}
                                        className="font-mono-meta text-[11px] text-[#2B6E5B] underline decoration-[#2B6E5B]/35 underline-offset-4 transition hover:decoration-[#2B6E5B]"
                                      >
                                        {cit.formatted}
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
                          <h2 className="text-[11.5px] font-semibold tracking-wide text-[#8A837A]">
                            补充论据
                          </h2>
                          {augmentItems.map((item, idx) => (
                            <div
                              key={`${turn.turn_id}_aug_${idx}`}
                              className="border-t border-[#E7E2D8] py-3.5"
                            >
                              <div className="mb-1 flex flex-wrap items-center gap-2">
                                <button
                                  type="button"
                                  onClick={() => onJumpToSection(item.target_section)}
                                  className="text-[12.5px] font-semibold text-[#1C1917] hover:underline"
                                >
                                  § {item.target_section}
                                </button>
                                <span className="rounded bg-[#FEF7E0] px-1.5 py-0.5 text-[11px] font-medium text-[#713F12]">
                                  缺口：{item.gap_description}
                                </span>
                              </div>
                              <p className="text-[13.5px] leading-[1.7] text-[#57534E]">
                                {item.suggested_addition}
                              </p>
                              {item.citations.length > 0 && (
                                <div className="mt-2 flex flex-wrap gap-x-3 gap-y-1">
                                  {item.citations.map((cit) => (
                                    <button
                                      key={cit.source_id}
                                      type="button"
                                      onClick={() => onOpenCitation(cit)}
                                      className="font-mono-meta text-[11px] text-[#2B6E5B] underline decoration-[#2B6E5B]/35 underline-offset-4 hover:decoration-[#2B6E5B]"
                                    >
                                      {cit.formatted}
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
                              className="inline-flex items-center gap-1.5 rounded-lg border border-[#E7E2D8] bg-white px-3 py-1.5 text-[12.5px] font-medium text-[#1C1917] transition hover:border-[#1C1917]/30"
                            >
                              文献对比矩阵（{compareRows.length} 篇）
                              <ArrowRight className="h-3.5 w-3.5 text-[#8A837A]" />
                            </button>
                          )}
                          <button
                            type="button"
                            onClick={onOpenPapers}
                            className="inline-flex items-center gap-1.5 rounded-lg border border-[#E7E2D8] bg-white px-3 py-1.5 text-[12.5px] font-medium text-[#57534E] transition hover:border-[#1C1917]/30 hover:text-[#1C1917]"
                          >
                            参考文献库（{paperCount}）
                            <ArrowRight className="h-3.5 w-3.5 text-[#8A837A]" />
                          </button>
                          {draft && (
                            <button
                              type="button"
                              onClick={() => onOpenPaper(false)}
                              className="inline-flex items-center gap-1.5 rounded-lg border border-[#E7E2D8] bg-white px-3 py-1.5 text-[12.5px] font-medium text-[#57534E] transition hover:border-[#1C1917]/30 hover:text-[#1C1917]"
                            >
                              打开论文预览
                              <ArrowRight className="h-3.5 w-3.5 text-[#8A837A]" />
                            </button>
                          )}
                        </div>
                      )}

                      {turn.status === "failed" && (turn.error || turn.run?.error) && (
                        <div className="rounded-lg bg-[#FDF2EC] px-3.5 py-2.5 text-[13px] text-[#B4532A]">
                          {turn.error || turn.run?.error}
                        </div>
                      )}
                    </div>
                  </div>
                );
              })}
              <div ref={scrollBottomRef} />
            </div>
          )}
        </div>
      </div>

      {/* Floating Raised Composer */}
      <div className="border-t border-[#E7E2D8]/60 bg-[#FAF8F4] px-3 pt-2.5 pb-4 sm:px-6 sm:pt-3 sm:pb-5">
        <form
          onSubmit={handleFormSubmit}
          className="surface-raised mx-auto w-full max-w-[740px] rounded-2xl p-2.5 sm:p-3"
        >
          {(draft || focusedSection) && (
            <div className="mb-2 flex flex-wrap items-center gap-1.5 px-1">
              {draft && (
                <button
                  type="button"
                  onClick={() => onOpenPaper(false)}
                  className="inline-flex max-w-[260px] items-center gap-1 rounded-md bg-[#F3F0E9] px-2 py-0.5 text-[11.5px] text-[#57534E] transition hover:bg-[#E7E2D8] hover:text-[#1C1917]"
                >
                  <FileText className="h-3 w-3 shrink-0" />
                  <span className="truncate">{draft.title}</span>
                </button>
              )}
              {focusedSection && (
                <button
                  type="button"
                  onClick={onClearFocusSection}
                  className="inline-flex items-center gap-1 rounded-md bg-[#FEF7E0] px-2 py-0.5 text-[11.5px] font-medium text-[#713F12]"
                >
                  <span>§ {focusedSection}</span>
                  <X className="h-3 w-3" />
                </button>
              )}
            </div>
          )}

          <textarea
            rows={2}
            value={question}
            onChange={(e) => onQuestionChange(e.target.value)}
            onKeyDown={(e) => {
              if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                e.preventDefault();
                onSubmit();
              }
            }}
            placeholder={
              draft
                ? "针对论文继续追问，或直接拖入新稿..."
                : "输入问题，或拖入 PDF / Markdown 论文..."
            }
            className="w-full resize-none bg-transparent px-1 text-[14px] leading-relaxed text-[#1C1917] placeholder:text-[#8A837A]"
          />

          <div className="mt-2 flex flex-wrap items-center justify-between gap-2 pt-1">
            <div className="flex min-w-0 flex-wrap items-center gap-1">
              <button
                type="button"
                onClick={onPickOrImportFile}
                className="inline-flex shrink-0 items-center gap-1 rounded-lg px-2 py-1 text-[12px] text-[#57534E] transition hover:bg-[#F3F0E9] hover:text-[#1C1917]"
              >
                <Paperclip className="h-3.5 w-3.5" />
                <span>放入论文</span>
              </button>

              <span className="mx-0.5 hidden h-3.5 w-px bg-[#E7E2D8] sm:inline-block" />

              <div role="group" aria-label="输出类型" className="flex items-center gap-0.5">
                {ACTION_OPTIONS.map((opt) => {
                  const active = selectedActions.includes(opt.id);
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => onToggleAction(opt.id)}
                      className={`shrink-0 rounded-md px-2 py-1 text-[11.5px] font-medium transition ${
                        active
                          ? "bg-[#FEF7E0] text-[#713F12]"
                          : "text-[#8A837A] hover:bg-[#F3F0E9] hover:text-[#1C1917]"
                      }`}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
            </div>

            <button
              type="submit"
              disabled={isRunning || !question.trim()}
              className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-[#1C1917] text-[#FAF8F4] transition hover:bg-[#35302C] disabled:opacity-35"
              title="发送（Cmd/Ctrl + Enter）"
              aria-label="发送"
            >
              {isRunning ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <ArrowUp className="h-4 w-4" />
              )}
            </button>
          </div>

          {runError && (
            <div className="mt-2 rounded-lg bg-[#FDF2EC] px-2.5 py-1.5 text-[12px] text-[#B4532A]">
              {runError}
            </div>
          )}
        </form>
      </div>
    </main>
  );
}
