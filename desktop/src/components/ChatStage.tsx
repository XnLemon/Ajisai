import { useEffect, useRef, useState } from "react";
import { ArrowRight, BookOpen, FileText, Moon, PanelLeft, Paperclip, Sun } from "lucide-react";
import type { ResolvedTheme } from "../lib/theme.ts";
import type {
  ChatTurn,
  DraftDocument,
  LocalGatewayInfo,
  ResolvedCitation,
  RewriteEdit,
  WorkflowAction,
} from "../types/ajisai.ts";
import { ChatComposer } from "./chat/ChatComposer.tsx";
import { ChatTurnView } from "./chat/ChatTurnView.tsx";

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

const STARTER_PROMPTS = [
  "检查相关工作论据是否充分，并给出可溯源改写建议",
  "对比本文方法与 Self-RAG、ALCE、CiteME 的核心差异",
  "定位当前草稿缺少的实证支撑与可插入引用",
];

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

  const handleCopy = (key: string, text: string) => {
    navigator.clipboard
      .writeText(text)
      .then(() => {
        setCopiedKey(key);
        window.setTimeout(() => setCopiedKey((curr) => (curr === key ? null : curr)), 1400);
      })
      .catch(() => {});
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
              {turns.map((turn, turnIdx) => (
                <ChatTurnView
                  key={turn.turn_id}
                  turn={turn}
                  turnIdx={turnIdx}
                  draft={draft}
                  paperCount={paperCount}
                  acceptedEdits={acceptedEdits}
                  copiedKey={copiedKey}
                  onCopy={handleCopy}
                  onInspectTurnThinking={onInspectTurnThinking}
                  onInspectTurnCompare={onInspectTurnCompare}
                  onOpenCitation={onOpenCitation}
                  onOpenPaper={onOpenPaper}
                  onOpenPapers={onOpenPapers}
                  onJumpToSection={onJumpToSection}
                  onAcceptEdit={onAcceptEdit}
                />
              ))}
              <div ref={scrollBottomRef} />
            </div>
          )}
        </div>
      </div>

      {/* Floating Raised Composer */}
      <ChatComposer
        draft={draft}
        focusedSection={focusedSection}
        question={question}
        selectedActions={selectedActions}
        isRunning={isRunning}
        runError={runError}
        activeModelLabel={activeModelLabel}
        magpieBanner={magpieBanner}
        extractEvidence={extractEvidence}
        onQuestionChange={onQuestionChange}
        onToggleAction={onToggleAction}
        onSubmit={() => onSubmit()}
        onCancelRun={onCancelRun}
        onClearFocusSection={onClearFocusSection}
        onOpenPaper={onOpenPaper}
        onPickOrImportFile={onPickOrImportFile}
        onToggleExtractEvidence={onToggleExtractEvidence}
        onOpenModelSettings={onOpenModelSettings}
        onQuickConnectMagpie={onQuickConnectMagpie}
        onDismissMagpieBanner={onDismissMagpieBanner}
      />
    </main>
  );
}
