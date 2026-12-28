import { X } from "lucide-react";
import type {
  DraftDocument,
  IngestSyncResult,
  PaperRecord,
  ResearchRunResult,
  ResolvedCitation,
  RewriteEdit,
  TraceEvent,
} from "../types/ajisai.ts";
import { CitationsPane } from "./inspector/CitationsPane.tsx";
import { ComparePane } from "./inspector/ComparePane.tsx";
import { DraftPane } from "./inspector/DraftPane.tsx";
import { PapersPane } from "./inspector/PapersPane.tsx";
import { PdfPane } from "./inspector/PdfPane.tsx";
import { TracePane } from "./inspector/TracePane.tsx";
import type { InspectorMode, InspectorState, PdfPreviewTarget } from "./inspector/types.ts";

export type { InspectorMode, InspectorState, PdfPreviewTarget };

interface InspectorDrawerProps {
  state: InspectorState;
  draft: DraftDocument | null;
  syncInfo: IngestSyncResult | null;
  papers: PaperRecord[];
  run: ResearchRunResult | null;
  traceEvents: TraceEvent[];
  focusedSection: string | null;
  acceptedEdits: Record<string, RewriteEdit>;
  isImporting: boolean;
  importError: string | null;
  isSavingDraft: boolean;
  onChangeMode: (mode: InspectorMode, showImport?: boolean) => void;
  onClose: () => void;
  onImportPath: (filePath: string) => Promise<void>;
  onImportContent: (payload: {
    title: string;
    content: string;
    format: "markdown" | "text";
  }) => Promise<void>;
  onLoadSample: () => Promise<void>;
  onToggleFocusSection: (sectionTitle: string) => void;
  onUndoAcceptedEdit: (sectionTitle: string) => void;
  onExportMergedMarkdown: () => void;
  onSaveRevisedDraft: () => Promise<void>;
  onSearchPapers: (query: string) => Promise<PaperRecord[]>;
  onIngestPaper: (paperId: string) => Promise<void>;
  onImportLocalPaper: () => Promise<void>;
  onPreviewPaperPdf: (paper: PaperRecord, page?: number) => void;
  onPreviewDraftPdf: (draft: DraftDocument, page?: number) => void;
  onPreviewCitationPdf: (citation: ResolvedCitation) => void;
  onChangePdfPage: (page: number) => void;
  citations?: ResolvedCitation[];
  onOpenCitation?: (citation: ResolvedCitation) => void;
  onAskPrompt?: (prompt: string) => void;
  isRunning?: boolean;
  demoMode: boolean;
  isOverlay?: boolean;
  widthClass?: string;
}

export function InspectorDrawer({
  state,
  draft,
  syncInfo,
  papers,
  run,
  traceEvents,
  focusedSection,
  acceptedEdits,
  isImporting,
  importError,
  isSavingDraft,
  onChangeMode,
  onClose,
  onImportPath,
  onImportContent,
  onLoadSample,
  onToggleFocusSection,
  onUndoAcceptedEdit,
  onExportMergedMarkdown,
  onSaveRevisedDraft,
  onSearchPapers,
  onIngestPaper,
  onImportLocalPaper,
  onPreviewPaperPdf,
  onPreviewDraftPdf,
  onPreviewCitationPdf,
  onChangePdfPage,
  citations = [],
  onOpenCitation,
  onAskPrompt,
  isRunning = false,
  demoMode,
  isOverlay = false,
  widthClass,
}: InspectorDrawerProps) {
  const tabs: Array<{ id: InspectorMode; label: string; show: boolean }> = [
    { id: "paper", label: "论文", show: true },
    { id: "papers", label: "文献", show: true },
    { id: "pdf", label: "PDF", show: Boolean(state.pdfTarget) },
    { id: "thinking", label: "思考", show: traceEvents.length > 0 },
    { id: "compare", label: "对比", show: (run?.compare?.rows.length ?? 0) > 0 },
    { id: "citation", label: "引用", show: Boolean(state.citation) },
  ];

  const isPdfView = state.mode === "pdf" && Boolean(state.pdfTarget);

  return (
    <aside
      className={`flex h-full shrink-0 flex-col border-l border-hairline bg-raised transition-[width] duration-150 ${
        isOverlay
          ? "fixed inset-y-0 right-0 z-40 w-[min(94vw,540px)] shadow-[var(--drawer-shadow-r)]"
          : widthClass ?? (isPdfView ? "w-[clamp(440px,44vw,560px)]" : "w-[clamp(360px,36vw,440px)]")
      }`}
    >
      {/* Header tabs */}
      <div className="flex items-center justify-between gap-2 border-b border-hairline px-4 py-2.5">
        <div role="tablist" className="flex min-w-0 flex-1 items-center gap-1 overflow-x-auto">
          {tabs
            .filter((t) => t.show)
            .map((t) => {
              const active = state.mode === t.id;
              return (
                <button
                  key={t.id}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  onClick={() => onChangeMode(t.id, false)}
                  className={`shrink-0 rounded-md px-2.5 py-1 text-[12px] font-medium whitespace-nowrap transition ${
                    active ? "bg-chrome text-ink" : "text-ink-3 hover:bg-paper hover:text-ink"
                  }`}
                >
                  {t.label}
                </button>
              );
            })}
        </div>
        <button
          type="button"
          onClick={onClose}
          className="shrink-0 rounded-md p-1 text-ink-3 transition hover:bg-chrome hover:text-ink"
          aria-label="关闭侧栏"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* Body */}
      <div
        className={`flex-1 ${
          isPdfView ? "flex min-h-0 flex-col overflow-hidden" : "overflow-y-auto px-5 py-5"
        }`}
      >
        {isPdfView && state.pdfTarget && (
          <PdfPane
            target={state.pdfTarget}
            isRunning={isRunning}
            onChangePdfPage={onChangePdfPage}
            onAskPrompt={onAskPrompt}
          />
        )}

        {state.mode === "paper" && (
          <DraftPane
            draft={draft}
            syncInfo={syncInfo}
            showImport={state.showImport}
            highlightSection={state.highlightSection}
            focusedSection={focusedSection}
            acceptedEdits={acceptedEdits}
            citations={citations}
            isImporting={isImporting}
            importError={importError}
            isSavingDraft={isSavingDraft}
            onChangeMode={onChangeMode}
            onImportPath={onImportPath}
            onImportContent={onImportContent}
            onLoadSample={onLoadSample}
            onToggleFocusSection={onToggleFocusSection}
            onUndoAcceptedEdit={onUndoAcceptedEdit}
            onExportMergedMarkdown={onExportMergedMarkdown}
            onSaveRevisedDraft={onSaveRevisedDraft}
            onPreviewDraftPdf={onPreviewDraftPdf}
            onOpenCitation={onOpenCitation}
          />
        )}

        {state.mode === "papers" && (
          <PapersPane
            papers={papers}
            demoMode={demoMode}
            onSearchPapers={onSearchPapers}
            onIngestPaper={onIngestPaper}
            onImportLocalPaper={onImportLocalPaper}
            onPreviewPaperPdf={onPreviewPaperPdf}
          />
        )}

        {state.mode === "thinking" && <TracePane run={run} traceEvents={traceEvents} />}

        {state.mode === "compare" && (
          <ComparePane run={run} citations={citations} onOpenCitation={onOpenCitation} />
        )}

        {state.mode === "citation" && state.citation && (
          <CitationsPane
            citation={state.citation}
            isRunning={isRunning}
            onPreviewCitationPdf={onPreviewCitationPdf}
            onAskPrompt={onAskPrompt}
          />
        )}
      </div>
    </aside>
  );
}
