import { useEffect, useRef, useState } from "react";
import {
  ArrowRight,
  ArrowUp,
  BookOpen,
  Check,
  Copy,
  Cpu,
  FileText,
  Moon,
  PanelLeft,
  Paperclip,
  Sparkles,
  Square,
  Sun,
  X,
} from "lucide-react";
import type { ResolvedTheme } from "../lib/theme.ts";
import { RichText, formatShortCitation, formatShortSection } from "./RichText.tsx";
import type {
  ChatTurn,
  DraftDocument,
  LocalGatewayInfo,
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
  resolvedTheme: ResolvedTheme;
  onToggleTheme: () => void;
  activeModelLabel: string;
  magpieBanner: LocalGatewayInfo | null;
  onOpenModelSettings: () => void;
  onQuickConnectMagpie: (gw: LocalGatewayInfo) => void;
  onDismissMagpieBanner: () => void;
  extractEvidence: boolean;
  onToggleExtractEvidence: () => void;
  onCancelRun: () => void;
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
  resolvedTheme,
  onToggleTheme,
  activeModelLabel,
  magpieBanner,
  onOpenModelSettings,
  onQuickConnectMagpie,
  onDismissMagpieBanner,
  extractEvidence,
  onToggleExtractEvidence,
  onCancelRun,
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
      className="relative flex h-full min-w-0 flex-1 flex-col bg-paper"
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
        <div className="pointer-events-none absolute inset-3 z-30 flex items-center justify-center rounded-2xl border-2 border-dashed border-sunbeam bg-sunbeam-tint/85">
          <div className="text-[14px] font-medium text-sunbeam-ink">松开即可放入论文草稿</div>
        </div>
      )}

      {/* Minimal top edge bar */}
      <header className="flex items-center justify-between gap-2 px-4 py-2.5 sm:px-6">
        <div className="flex min-w-0 items-center gap-1.5">
          {!sidebarOpen && (
            <button
              type="button"
              onClick={onToggleSidebar}
              className="shrink-0 rounded-md p-1.5 text-ink-2 transition hover:bg-stone hover:text-ink"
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
              className="inline-flex max-w-[min(360px,50vw)] items-center gap-1.5 rounded-md px-2 py-1 text-[12px] text-ink-2 transition hover:bg-stone hover:text-ink"
            >
              <FileText className="h-3.5 w-3.5 shrink-0 text-ink-3" />
              <span className="truncate">{draft.title}</span>
            </button>
          )}
        </div>
        <div className="flex shrink-0 items-center gap-2 text-[11.5px] text-ink-3">
          {hasConversation && draft && (
            <span className="font-mono-meta hidden sm:inline">{draft.sections.length} 节</span>
          )}
          {paperCount > 0 && (
            <button
              type="button"
              onClick={onOpenPapers}
              className="inline-flex items-center gap-1 rounded-md px-1.5 py-1 transition hover:bg-stone hover:text-ink"
            >
              <BookOpen className="h-3.5 w-3.5" />
              <span>文献 {paperCount}</span>
            </button>
          )}
          {!sidebarOpen && (
            <button
              type="button"
              onClick={onToggleTheme}
              className="rounded-md p-1.5 text-ink-3 transition hover:bg-stone hover:text-ink"
              title={resolvedTheme === "dark" ? "切换浅色主题" : "切换深色主题"}
              aria-label={resolvedTheme === "dark" ? "切换浅色主题" : "切换深色主题"}
            >
              {resolvedTheme === "dark" ? (
                <Sun className="h-3.5 w-3.5" />
              ) : (
                <Moon className="h-3.5 w-3.5" />
              )}
            </button>
          )}
        </div>
      </header>

      {/* Scrollable conversation stage */}
      <div className="flex-1 overflow-y-auto px-4 sm:px-6">
        <div className="mx-auto flex min-h-full w-full max-w-[740px] flex-col">
          {!hasConversation ? (
            <div className="flex flex-1 flex-col justify-center py-8 sm:py-12">
              <h1 className="font-editorial text-[23px] leading-snug font-medium tracking-tight text-ink sm:text-[30px] sm:leading-tight">
                {draft ? "你想打磨这篇论文的哪一部分？" : "放入你的论文，开始对话。"}
              </h1>

              <div className="mt-4 flex flex-wrap items-center gap-2 text-[13px] text-ink-2">
                {draft ? (
                  <>
                    <button
                      type="button"
                      onClick={() => onOpenPaper(false)}
                      className="inline-flex items-center gap-1.5 rounded-md bg-stone px-2.5 py-1 text-[12.5px] font-medium text-ink transition hover:bg-hover"
                    >
                      <FileText className="h-3.5 w-3.5 text-ink-2" />
                      {draft.title}
                    </button>
                    <button
                      type="button"
                      onClick={() => onOpenPaper(true)}
                      className="text-[12px] text-ink-3 underline decoration-hairline underline-offset-4 transition hover:text-ink"
                    >
                      更换论文
                    </button>
                  </>
                ) : (
                  <button
                    type="button"
                    onClick={() => onOpenPaper(true)}
                    className="inline-flex items-center gap-1.5 rounded-md bg-stone px-2.5 py-1 text-[12.5px] font-medium text-ink transition hover:bg-hover"
                  >
                    <Paperclip className="h-3.5 w-3.5" />
                    放入 PDF / Markdown 论文
                  </button>
                )}
              </div>

              <div className="mt-10 border-t border-hairline">
                {STARTER_PROMPTS.map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    onClick={() => onSubmit(prompt)}
                    className="group flex w-full items-center justify-between gap-4 border-b border-hairline py-3.5 text-left text-[13.5px] text-ink-2 transition hover:text-ink"
                  >
                    <span>{prompt}</span>
                    <ArrowRight className="h-3.5 w-3.5 shrink-0 text-ink-3 transition-transform group-hover:translate-x-0.5 group-hover:text-ink" />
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
                const turnCitations = turn.run?.citations ?? [];

                return (
                  <div
                    key={turn.turn_id}
                    className={`space-y-6 ${turnIdx > 0 ? "border-t border-hairline pt-8" : ""}`}
                  >
                    {/* User message */}
                    <div className="flex justify-end">
                      <div className="max-w-[82%] rounded-2xl bg-stone px-4 py-2.5 text-[14px] leading-relaxed text-ink">
                        <div>{turn.task}</div>
                        {turn.focused_section && (
                          <div className="mt-1 text-[11px] text-ink-2">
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
                          <h2 className="text-[11.5px] font-semibold tracking-wide text-ink-3">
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
                                      onClick={() => void handleCopy(copyKey, edit.rewritten_text)}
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
                          <h2 className="text-[11.5px] font-semibold tracking-wide text-ink-3">
                            补充论据
                          </h2>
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
              })}
              <div ref={scrollBottomRef} />
            </div>
          )}
        </div>
      </div>

      {/* Floating Raised Composer */}
      <div className="border-t border-hairline/70 bg-paper px-3 pt-2.5 pb-4 sm:px-6 sm:pt-3 sm:pb-5">
        {magpieBanner && (
          <div className="mx-auto mb-2 flex w-full max-w-[740px] items-center justify-between gap-2 rounded-xl border border-moss/30 bg-moss-tint px-3 py-1.5 text-[12px]">
            <span className="inline-flex min-w-0 items-center gap-1.5 text-ink">
              <Sparkles className="h-3.5 w-3.5 shrink-0 text-moss" />
              <span className="truncate">
                检测到本地 Magpie 网关（{magpieBanner.model_count} 个模型）
              </span>
            </span>
            <div className="flex shrink-0 items-center gap-2">
              <button
                type="button"
                onClick={() => onQuickConnectMagpie(magpieBanner)}
                className="font-medium text-moss underline decoration-moss/40 underline-offset-4 hover:decoration-moss"
              >
                一键接入
              </button>
              <button
                type="button"
                onClick={onDismissMagpieBanner}
                className="text-ink-3 hover:text-ink"
                aria-label="忽略提示"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        )}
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
                  className="inline-flex max-w-[260px] items-center gap-1 rounded-md bg-chrome px-2 py-0.5 text-[11.5px] text-ink-2 transition hover:bg-hover hover:text-ink"
                >
                  <FileText className="h-3 w-3 shrink-0" />
                  <span className="truncate">{draft.title}</span>
                </button>
              )}
              {focusedSection && (
                <button
                  type="button"
                  onClick={onClearFocusSection}
                  className="inline-flex items-center gap-1 rounded-md bg-sunbeam-tint px-2 py-0.5 text-[11.5px] font-medium text-sunbeam-ink"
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
            className="w-full resize-none bg-transparent px-1 text-[14px] leading-relaxed text-ink placeholder:text-ink-3"
          />

          <div className="mt-2 flex flex-wrap items-center justify-between gap-2 pt-1">
            <div className="flex min-w-0 flex-wrap items-center gap-1">
              <button
                type="button"
                onClick={onPickOrImportFile}
                className="inline-flex shrink-0 items-center gap-1 rounded-lg px-2 py-1 text-[12px] text-ink-2 transition hover:bg-chrome hover:text-ink"
              >
                <Paperclip className="h-3.5 w-3.5" />
                <span>放入论文</span>
              </button>

              <span className="mx-0.5 hidden h-3.5 w-px bg-hairline sm:inline-block" />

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
                          ? "bg-sunbeam-tint text-sunbeam-ink"
                          : "text-ink-3 hover:bg-chrome hover:text-ink"
                      }`}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>

              <span className="mx-0.5 hidden h-3.5 w-px bg-hairline sm:inline-block" />

              <button
                type="button"
                onClick={onToggleExtractEvidence}
                title="开启后先逐条抽取结构化原文证据，精度更高"
                className={`shrink-0 rounded-md px-2 py-1 text-[11.5px] font-medium transition ${
                  extractEvidence
                    ? "bg-sunbeam-tint text-sunbeam-ink"
                    : "text-ink-3 hover:bg-chrome hover:text-ink"
                }`}
              >
                证据抽取
              </button>
            </div>

            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={onOpenModelSettings}
                className="font-mono-meta inline-flex max-w-[160px] items-center gap-1 rounded-md px-2 py-1 text-[11px] text-ink-3 transition hover:bg-chrome hover:text-ink"
                title="切换模型或配置 API / Magpie"
              >
                <Cpu className="h-3 w-3 shrink-0" />
                <span className="truncate">{activeModelLabel}</span>
              </button>
              {isRunning ? (
                <button
                  type="button"
                  onClick={onCancelRun}
                  className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-btn text-btn-fg transition hover:bg-btn-hover"
                  title="停止当前任务"
                  aria-label="停止当前任务"
                >
                  <Square className="h-3 w-3 fill-current" />
                </button>
              ) : (
                <button
                  type="submit"
                  disabled={!question.trim()}
                  className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-btn text-btn-fg transition hover:bg-btn-hover disabled:opacity-35"
                  title="发送（Cmd/Ctrl + Enter）"
                  aria-label="发送"
                >
                  <ArrowUp className="h-4 w-4" />
                </button>
              )}
            </div>
          </div>

          {runError && (
            <div className="mt-2 rounded-lg bg-rust-tint px-2.5 py-1.5 text-[12px] text-rust">
              {runError}
            </div>
          )}
        </form>
      </div>
    </main>
  );
}
