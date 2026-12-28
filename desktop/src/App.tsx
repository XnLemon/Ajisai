import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ChatStage } from "./components/ChatStage.tsx";
import {
  InspectorDrawer,
  type InspectorMode,
  type InspectorState,
} from "./components/InspectorDrawer.tsx";
import { ModelSettingsModal } from "./components/ModelSettingsModal.tsx";
import { WorkspaceSidebar } from "./components/WorkspaceSidebar.tsx";
import { useModelGateway } from "./hooks/useModelGateway.ts";
import { useResearchRuns } from "./hooks/useResearchRuns.ts";
import { useWorkspaceData } from "./hooks/useWorkspaceData.ts";
import { AjisaiApiClient } from "./lib/api.ts";
import { createDemoPdfBlobUrl } from "./lib/demoData.ts";
import { isTauriRuntime, pickLocalPaperFile, subscribeNativeFileDrop } from "./lib/tauri.ts";
import { useTheme } from "./lib/theme.ts";
import type {
  DraftDocument,
  HealthStatus,
  PaperRecord,
  ResolvedCitation,
} from "./types/ajisai.ts";

const DEFAULT_API_URL = "http://127.0.0.1:8100";
const STORAGE_KEY_API = "ajisai_api_base_url";

export default function App() {
  const [apiBaseUrl, setApiBaseUrl] = useState<string>(() => {
    try {
      return localStorage.getItem(STORAGE_KEY_API) || DEFAULT_API_URL;
    } catch {
      return DEFAULT_API_URL;
    }
  });
  const api = useMemo(() => new AjisaiApiClient(apiBaseUrl), [apiBaseUrl]);

  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [demoMode, setDemoMode] = useState(false);
  const [focusedSection, setFocusedSection] = useState<string | null>(null);
  const [isDraggingFile, setIsDraggingFile] = useState(false);
  const [inspector, setInspector] = useState<InspectorState | null>(null);

  const {
    preference: themePreference,
    resolvedTheme,
    setPreference: setThemePreference,
    toggleLightDark,
  } = useTheme();

  // Responsive viewport breakpoints & sidebar toggle
  const [viewportWidth, setViewportWidth] = useState<number>(() =>
    typeof window !== "undefined" ? window.innerWidth : 1360,
  );
  const isCompact = viewportWidth < 860;
  const isMedium = viewportWidth >= 860 && viewportWidth < 1180;
  const [sidebarOpen, setSidebarOpen] = useState<boolean>(() =>
    typeof window !== "undefined" ? window.innerWidth >= 860 : true,
  );

  useEffect(() => {
    const onResize = () => {
      const next = window.innerWidth;
      setViewportWidth(next);
      if (next < 860) setSidebarOpen(false);
    };
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "b") {
        e.preventDefault();
        setSidebarOpen((v) => !v);
      } else if (e.key === "Escape") {
        if (isCompact && inspector) setInspector(null);
        else if (isCompact && sidebarOpen) setSidebarOpen(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [isCompact, inspector, sidebarOpen]);

  const openInspector = useCallback(
    (next: InspectorState | ((prev: InspectorState | null) => InspectorState | null)) => {
      setInspector(next);
      if (viewportWidth < 1180) setSidebarOpen(false);
    },
    [viewportWidth],
  );
  const closeInspector = useCallback(() => setInspector(null), []);

  const demoPdfBlobRef = useRef<string | null>(null);
  useEffect(() => {
    return () => {
      if (demoPdfBlobRef.current) {
        URL.revokeObjectURL(demoPdfBlobRef.current);
        demoPdfBlobRef.current = null;
      }
    };
  }, []);

  const setDemoPdfUrl = useCallback((url: string) => {
    if (demoPdfBlobRef.current) URL.revokeObjectURL(demoPdfBlobRef.current);
    demoPdfBlobRef.current = url;
    return url;
  }, []);

  const previewPaperPdfRef = useRef<(paper: PaperRecord, page?: number) => void>(() => {});
  const resetEditsRef = useRef<() => void>(() => {});

  const gateway = useModelGateway({ api, demoMode });

  const workspace = useWorkspaceData({
    api,
    demoMode,
    onDraftChanged: useCallback(() => {
      resetEditsRef.current();
      setFocusedSection(null);
    }, []),
    onShowPaperImport: useCallback((showImport: boolean) => {
      setInspector({ mode: "paper", showImport });
    }, []),
    onImportedLocalPaper: useCallback((paper: PaperRecord) => {
      previewPaperPdfRef.current(paper, 1);
    }, []),
  });

  const runState = useResearchRuns({
    api,
    apiBaseUrl,
    demoMode,
    activeProjectId: workspace.activeProjectId,
    activeDraft: workspace.activeDraft,
    focusedSection,
    ensureProject: workspace.ensureProject,
    onPapersUpdated: workspace.setPapers,
    onCloseInspector: closeInspector,
  });

  resetEditsRef.current = () => runState.setAcceptedEdits({});

  const activateDemoMode = useCallback(() => {
    runState.stopActiveStream();
    setDemoMode(true);
    setHealth(null);
    workspace.seedDemoWorkspace();
    runState.resetForProject([]);
    setFocusedSection(null);
    setInspector(null);
  }, [runState, workspace]);

  const connectBackend = useCallback(async () => {
    runState.stopActiveStream();
    try {
      const status = await api.health();
      setHealth(status);
      setDemoMode(false);
      gateway.loadModelConfig();
      void gateway.discoverGateways(false);
      const list = await api.listProjects();
      workspace.setProjects(list);
      if (list.length > 0) {
        const pid = list[0].project_id;
        workspace.setActiveProjectId(pid);
        const projRuns = await workspace.loadProjectData(pid);
        runState.resetForProject(projRuns);
        setFocusedSection(null);
        setInspector(null);
      } else {
        workspace.clearWorkspace();
        runState.resetForProject([]);
        setInspector(null);
      }
    } catch {
      activateDemoMode();
      void gateway.discoverGateways(true);
    }
    // Intentionally keyed on api/client identity changes only
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [api]);

  useEffect(() => {
    void connectBackend();
    return () => runState.stopActiveStream();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [connectBackend]);

  useEffect(() => {
    let cleanup: (() => void) | undefined;
    void subscribeNativeFileDrop(
      (paths) => {
        if (paths[0]) void workspace.handleImportPath(paths[0]);
      },
      (hovering) => setIsDraggingFile(hovering),
    ).then((fn) => {
      cleanup = fn;
    });
    return () => cleanup?.();
  }, [workspace.handleImportPath]);

  const handleSelectProject = async (projectId: string) => {
    if (projectId === workspace.activeProjectId) return;
    runState.stopActiveStream();
    workspace.setActiveProjectId(projectId);
    if (!demoMode) {
      const projRuns = await workspace.loadProjectData(projectId);
      runState.resetForProject(projRuns);
      setFocusedSection(null);
      setInspector(null);
    }
  };

  const handleCreateProject = async (title: string) => {
    const projRuns = await workspace.handleCreateProject(title);
    if (!demoMode) {
      runState.resetForProject(projRuns);
      setFocusedSection(null);
      setInspector(null);
    }
  };

  const handlePickOrImportFile = async () => {
    if (isTauriRuntime() && !demoMode) {
      const path = await pickLocalPaperFile();
      if (path) {
        await workspace.handleImportPath(path);
        return;
      }
    }
    setInspector({ mode: "paper", showImport: true });
  };

  const handleSaveApiUrl = (nextUrl: string) => {
    const cleaned = nextUrl.trim().replace(/\/+$/, "") || DEFAULT_API_URL;
    setApiBaseUrl(cleaned);
    try {
      localStorage.setItem(STORAGE_KEY_API, cleaned);
    } catch {
      // ignore storage failure
    }
  };

  const handlePreviewPaperPdf = (
    paper: PaperRecord,
    page = 1,
    citation?: ResolvedCitation | null,
  ) => {
    if (demoMode) {
      const url = setDemoPdfUrl(
        createDemoPdfBlobUrl(
          paper.title,
          `${paper.venue ?? paper.source_provider}${paper.year ? ` · ${paper.year}` : ""}`,
          citation?.excerpt || paper.abstract || "Demo preview PDF content.",
          page,
        ),
      );
      openInspector((prev) => ({
        ...prev,
        mode: "pdf",
        citation: citation ?? prev?.citation,
        pdfTarget: {
          title: paper.title,
          url,
          page,
          subtitle: "演示模式 PDF 预览（连接本地后端可预览真实原文件）",
          externalUrl: paper.pdf_url ?? paper.url,
          citation: citation ?? null,
        },
      }));
      return;
    }

    if (workspace.activeProjectId && paper.local_pdf_path) {
      const url = api.getPaperFileUrl(workspace.activeProjectId, paper.paper_id, page);
      openInspector((prev) => ({
        ...prev,
        mode: "pdf",
        citation: citation ?? prev?.citation,
        pdfTarget: {
          title: paper.title,
          url,
          page,
          subtitle: `${paper.source_provider} · 本地 PDF`,
          externalUrl: paper.pdf_url ?? paper.url,
          citation: citation ?? null,
        },
      }));
      return;
    }

    if (paper.pdf_url) {
      openInspector((prev) => ({
        ...prev,
        mode: "pdf",
        citation: citation ?? prev?.citation,
        pdfTarget: {
          title: paper.title,
          url: paper.pdf_url!,
          page,
          subtitle: `${paper.source_provider} · 在线 PDF`,
          externalUrl: paper.pdf_url,
          citation: citation ?? null,
        },
      }));
    }
  };
  previewPaperPdfRef.current = handlePreviewPaperPdf;

  const handlePreviewDraftPdf = (
    draft: DraftDocument,
    page = 1,
    citation?: ResolvedCitation | null,
  ) => {
    if (!workspace.activeProjectId || !draft.source_path) return;
    const url = demoMode
      ? setDemoPdfUrl(createDemoPdfBlobUrl(draft.title, "Manuscript Draft", draft.raw_text, page))
      : api.getDraftFileUrl(workspace.activeProjectId, draft.draft_id, page);
    openInspector((prev) => ({
      ...prev,
      mode: "pdf",
      citation: citation ?? prev?.citation,
      pdfTarget: {
        title: draft.title,
        url,
        page,
        subtitle: demoMode ? "演示模式草稿预览" : "本地草稿 PDF",
        externalUrl: null,
        citation: citation ?? null,
      },
    }));
  };

  const handlePreviewCitationPdf = (citation: ResolvedCitation) => {
    const matchedPaper = workspace.papers.find(
      (p) => p.paper_id === citation.doc_id || p.title === citation.doc_title,
    );
    if (matchedPaper && (demoMode || matchedPaper.local_pdf_path || matchedPaper.pdf_url)) {
      handlePreviewPaperPdf(matchedPaper, citation.page_start, citation);
      return true;
    }
    const { activeDraft } = workspace;
    if (
      activeDraft?.source_path &&
      activeDraft.format === "pdf" &&
      (activeDraft.draft_id === citation.doc_id || activeDraft.title === citation.doc_title)
    ) {
      handlePreviewDraftPdf(activeDraft, citation.page_start, citation);
      return true;
    }
    if (demoMode) {
      const url = setDemoPdfUrl(
        createDemoPdfBlobUrl(
          citation.doc_title,
          `§ ${citation.section_path} · p.${citation.page_start}`,
          citation.excerpt,
          citation.page_start,
        ),
      );
      openInspector((prev) => ({
        ...prev,
        mode: "pdf",
        citation,
        pdfTarget: {
          title: citation.doc_title,
          url,
          page: citation.page_start,
          subtitle: `§ ${citation.section_path} · 演示锚点`,
          externalUrl: null,
          citation,
        },
      }));
      return true;
    }
    return false;
  };

  // 1-click direct jump to the exact PDF page; falls back to citation view if no PDF exists
  const handleOpenCitation = (citation: ResolvedCitation) => {
    if (!handlePreviewCitationPdf(citation)) {
      openInspector((prev) => ({
        mode: "citation",
        citation,
        pdfTarget: prev?.pdfTarget,
        turnId: prev?.turnId ?? null,
      }));
    }
  };

  const handleChangePdfPage = (page: number) => {
    setInspector((prev) =>
      prev?.pdfTarget ? { ...prev, pdfTarget: { ...prev.pdfTarget, page } } : prev,
    );
  };

  const handleChangeInspectorMode = (mode: InspectorMode, showImport = false) => {
    setInspector((prev) => ({
      mode,
      citation: prev?.citation,
      pdfTarget: prev?.pdfTarget,
      showImport,
      highlightSection: prev?.highlightSection ?? null,
      turnId: prev?.turnId ?? null,
    }));
  };

  const inspectedTurn =
    (inspector?.turnId ? runState.turns.find((t) => t.turn_id === inspector.turnId) : null) ??
    runState.turns[runState.turns.length - 1] ??
    null;

  const sidebarIsOverlay = isCompact || (isMedium && Boolean(inspector) && sidebarOpen);
  const inspectorIsOverlay = isCompact;
  const inspectorWidthClass = isMedium
    ? "w-[clamp(360px,46vw,500px)]"
    : inspector?.mode === "pdf"
      ? "w-[clamp(440px,44vw,560px)]"
      : "w-[clamp(380px,36vw,440px)]";

  return (
    <div className="relative flex h-screen w-screen overflow-hidden bg-paper text-ink">
      {/* Scrim backdrop for overlay sidebars/drawers */}
      {(sidebarIsOverlay && sidebarOpen) || (inspectorIsOverlay && inspector) ? (
        <div
          className="fixed inset-0 z-30 bg-[var(--scrim)]"
          onClick={() => {
            if (inspectorIsOverlay && inspector) setInspector(null);
            if (sidebarIsOverlay && sidebarOpen) setSidebarOpen(false);
          }}
        />
      ) : null}

      {sidebarOpen && (
        <WorkspaceSidebar
          projects={workspace.projects}
          activeProjectId={workspace.activeProjectId}
          drafts={workspace.drafts}
          activeDraftId={workspace.activeDraftId}
          paperCount={workspace.papers.length}
          runs={runState.runs}
          activeRunId={runState.turns[runState.turns.length - 1]?.run?.run_id ?? null}
          demoMode={demoMode}
          health={health}
          apiBaseUrl={apiBaseUrl}
          themePreference={themePreference}
          resolvedTheme={resolvedTheme}
          onSetThemePreference={setThemePreference}
          onToggleTheme={toggleLightDark}
          isOverlay={sidebarIsOverlay}
          onCollapse={() => setSidebarOpen(false)}
          onSelectProject={(pid) => void handleSelectProject(pid)}
          onCreateProject={handleCreateProject}
          onOpenDraft={(did) => {
            workspace.setActiveDraftId(did);
            openInspector({ mode: "paper", showImport: false });
          }}
          onOpenPapers={() => openInspector({ mode: "papers" })}
          onOpenImport={() => openInspector({ mode: "paper", showImport: true })}
          onNewChat={runState.handleNewChat}
          onSelectRun={(r) => void runState.handleSelectRun(r)}
          onToggleDemoMode={() => {
            if (demoMode) void connectBackend();
            else activateDemoMode();
          }}
          onSaveApiUrl={handleSaveApiUrl}
          onReconnect={() => void connectBackend()}
          onOpenModelSettings={() => gateway.setModelSettingsOpen(true)}
        />
      )}

      <ChatStage
        draft={workspace.activeDraft}
        paperCount={workspace.papers.length}
        focusedSection={focusedSection}
        question={runState.question}
        selectedActions={runState.selectedActions}
        turns={runState.turns}
        isRunning={runState.isRunning}
        isDraggingFile={isDraggingFile}
        runError={runState.runError}
        acceptedEdits={runState.acceptedEdits}
        sidebarOpen={sidebarOpen}
        onToggleSidebar={() => setSidebarOpen((v) => !v)}
        resolvedTheme={resolvedTheme}
        onToggleTheme={toggleLightDark}
        activeModelLabel={gateway.modelConfig.llm_model}
        magpieBanner={gateway.showMagpieBanner}
        onOpenModelSettings={() => gateway.setModelSettingsOpen(true)}
        onQuickConnectMagpie={(gw) => void gateway.handleQuickConnectMagpie(gw)}
        onDismissMagpieBanner={gateway.dismissMagpieBanner}
        extractEvidence={runState.extractEvidence}
        onToggleExtractEvidence={runState.toggleExtractEvidence}
        onCancelRun={() => void runState.handleCancelRun()}
        onQuestionChange={runState.setQuestion}
        onToggleAction={runState.toggleAction}
        onSubmit={(override) => void runState.handleSubmit(override)}
        onClearFocusSection={() => setFocusedSection(null)}
        onOpenPaper={(showImport = false) => openInspector({ mode: "paper", showImport })}
        onOpenPapers={() => openInspector({ mode: "papers" })}
        onInspectTurnThinking={(turn) =>
          openInspector({ mode: "thinking", turnId: turn.turn_id })
        }
        onInspectTurnCompare={(turn) =>
          openInspector({ mode: "compare", turnId: turn.turn_id })
        }
        onOpenCitation={handleOpenCitation}
        onJumpToSection={(sectionTitle) =>
          openInspector({ mode: "paper", showImport: false, highlightSection: sectionTitle })
        }
        onAcceptEdit={runState.handleAcceptEdit}
        onPickOrImportFile={() => void handlePickOrImportFile()}
        onDropBrowserFile={(file) => void workspace.handleDropBrowserFile(file)}
      />

      {inspector && (
        <InspectorDrawer
          state={inspector}
          draft={workspace.activeDraft}
          syncInfo={
            workspace.activeDraft ? (workspace.syncMap[workspace.activeDraft.draft_id] ?? null) : null
          }
          papers={workspace.papers}
          run={inspectedTurn?.run ?? null}
          traceEvents={inspectedTurn?.events ?? []}
          focusedSection={focusedSection}
          acceptedEdits={runState.acceptedEdits}
          isImporting={workspace.isImporting}
          importError={workspace.importError}
          isSavingDraft={workspace.isSavingDraft}
          onChangeMode={handleChangeInspectorMode}
          onClose={closeInspector}
          onImportPath={workspace.handleImportPath}
          onImportContent={workspace.handleImportContent}
          onLoadSample={workspace.handleLoadSample}
          onToggleFocusSection={(title) =>
            setFocusedSection((prev) => (prev === title ? null : title))
          }
          onUndoAcceptedEdit={runState.handleUndoAcceptedEdit}
          onExportMergedMarkdown={() => workspace.handleExportMergedMarkdown(runState.acceptedEdits)}
          onSaveRevisedDraft={() => workspace.handleSaveRevisedDraft(runState.acceptedEdits)}
          onSearchPapers={workspace.handleSearchPapers}
          onIngestPaper={workspace.handleIngestPaper}
          onImportLocalPaper={workspace.handleImportLocalPaper}
          onPreviewPaperPdf={handlePreviewPaperPdf}
          onPreviewDraftPdf={handlePreviewDraftPdf}
          onPreviewCitationPdf={handlePreviewCitationPdf}
          onChangePdfPage={handleChangePdfPage}
          citations={inspectedTurn?.run?.citations ?? []}
          onOpenCitation={handleOpenCitation}
          onAskPrompt={(prompt) => void runState.handleSubmit(prompt)}
          isRunning={runState.isRunning}
          demoMode={demoMode}
          isOverlay={inspectorIsOverlay}
          widthClass={inspectorWidthClass}
        />
      )}

      <ModelSettingsModal
        open={gateway.modelSettingsOpen}
        demoMode={demoMode}
        modelConfig={gateway.modelConfig}
        gateways={gateway.gateways}
        isDiscovering={gateway.isDiscoveringGateways}
        onClose={() => gateway.setModelSettingsOpen(false)}
        onRediscover={() => gateway.discoverGateways(demoMode)}
        onFetchModels={gateway.handleFetchModels}
        onSave={gateway.handleSaveModelConfig}
      />
    </div>
  );
}
