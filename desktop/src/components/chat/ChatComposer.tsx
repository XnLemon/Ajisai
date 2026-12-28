import { ArrowUp, Cpu, FileText, Paperclip, Sparkles, Square, X } from "lucide-react";
import type { DraftDocument, LocalGatewayInfo, WorkflowAction } from "../../types/ajisai.ts";

const ACTION_OPTIONS: Array<{ id: WorkflowAction; label: string }> = [
  { id: "rewrite", label: "改写" },
  { id: "augment", label: "补充" },
  { id: "compare", label: "对比" },
];

interface ChatComposerProps {
  draft: DraftDocument | null;
  focusedSection: string | null;
  question: string;
  selectedActions: WorkflowAction[];
  isRunning: boolean;
  runError: string | null;
  activeModelLabel: string;
  magpieBanner: LocalGatewayInfo | null;
  extractEvidence: boolean;
  onQuestionChange: (v: string) => void;
  onToggleAction: (a: WorkflowAction) => void;
  onSubmit: () => void;
  onCancelRun: () => void;
  onClearFocusSection: () => void;
  onOpenPaper: (showImport?: boolean) => void;
  onPickOrImportFile: () => void;
  onToggleExtractEvidence: () => void;
  onOpenModelSettings: () => void;
  onQuickConnectMagpie: (gw: LocalGatewayInfo) => void;
  onDismissMagpieBanner: () => void;
}

export function ChatComposer({
  draft,
  focusedSection,
  question,
  selectedActions,
  isRunning,
  runError,
  activeModelLabel,
  magpieBanner,
  extractEvidence,
  onQuestionChange,
  onToggleAction,
  onSubmit,
  onCancelRun,
  onClearFocusSection,
  onOpenPaper,
  onPickOrImportFile,
  onToggleExtractEvidence,
  onOpenModelSettings,
  onQuickConnectMagpie,
  onDismissMagpieBanner,
}: ChatComposerProps) {
  const handleFormSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    onSubmit();
  };

  return (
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
            draft ? "针对论文继续追问，或直接拖入新稿..." : "输入问题，或拖入 PDF / Markdown 论文..."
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
  );
}
