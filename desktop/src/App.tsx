import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ChatStage } from "./components/ChatStage.tsx";
import {
  InspectorDrawer,
  type InspectorMode,
  type InspectorState,
} from "./components/InspectorDrawer.tsx";
import { ModelSettingsModal } from "./components/ModelSettingsModal.tsx";
import { WorkspaceSidebar } from "./components/WorkspaceSidebar.tsx";
import { AjisaiApiClient, probeLocalGatewaysClient, subscribeRunEvents } from "./lib/api.ts";
import {
  createDemoPdfBlobUrl,
  DEMO_DRAFT,
  DEMO_PAPERS,
  DEMO_PROJECT,
  mergeDraftWithEdits,
  parseMarkdownDraftClient,
  runDemoResearch,
  searchDemoPapers,
} from "./lib/demoData.ts";
import { isTauriRuntime, pickLocalPaperFile, subscribeNativeFileDrop } from "./lib/tauri.ts";
import { useTheme } from "./lib/theme.ts";
import type {
  ChatTurn,
  DraftDocument,
  FetchModelsResponse,
  HealthStatus,
  IngestSyncResult,
  LocalGatewayInfo,
  ModelConfig,
  PaperRecord,
  Project,
  ResearchRunResult,
  ResolvedCitation,
  RewriteEdit,
  UpdateModelConfigRequest,
  WorkflowAction,
} from "./types/ajisai.ts";

const DEFAULT_API_URL = "http://127.0.0.1:8100";
const STORAGE_KEY_API = "ajisai_api_base_url";
const DEFAULT_MODEL_CONFIG: ModelConfig = {
  llm_provider: "openai",
  base_url: "https://api.openai.com/v1",
  llm_model: "gpt-4o-mini",
  embedding_provider: "openai",
  embedding_model: "text-embedding-3-small",
  has_api_key: false,
  api_key_preview: "",
};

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

  const [projects, setProjects] = useState<Project[]>([]);
  const [activeProjectId, setActiveProjectId] = useState<string | null>(null);
  const [drafts, setDrafts] = useState<DraftDocument[]>([]);
  const [activeDraftId, setActiveDraftId] = useState<string | null>(null);
  const [papers, setPapers] = useState<PaperRecord[]>([]);
  const [syncMap, setSyncMap] = useState<Record<string, IngestSyncResult>>({});
  const [runs, setRuns] = useState<ResearchRunResult[]>([]);
  const [turns, setTurns] = useState<ChatTurn[]>([]);

  // Default pure 2-pane (Workspace + Chat); 3rd pane opens on demand only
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
      if (next < 860) {
        setSidebarOpen(false);
      }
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

  // Auto-collapse inline sidebar on medium split-screen when opening inspector
  const openInspector = useCallback(
    (next: InspectorState | ((prev: InspectorState | null) => InspectorState | null)) => {
      setInspector(next);
      if (viewportWidth < 1180) {
        setSidebarOpen(false);
      }
    },
    [viewportWidth],
  );

  const [isDraggingFile, setIsDraggingFile] = useState(false);
  const [isImporting, setIsImporting] = useState(false);
  const [importError, setImportError] = useState<string | null>(null);
  const [isSavingDraft, setIsSavingDraft] = useState(false);

  const [question, setQuestion] = useState("");
  const [selectedActions, setSelectedActions] = useState<WorkflowAction[]>([
    "rewrite",
    "augment",
    "compare",
  ]);
  const [extractEvidence, setExtractEvidence] = useState(false);
  const [focusedSection, setFocusedSection] = useState<string | null>(null);
  const [acceptedEdits, setAcceptedEdits] = useState<Record<string, RewriteEdit>>({});

  const [isRunning, setIsRunning] = useState(false);
  const [runError, setRunError] = useState<string | null>(null);

  const [modelSettingsOpen, setModelSettingsOpen] = useState(false);
  const [modelConfig, setModelConfig] = useState<ModelConfig>(DEFAULT_MODEL_CONFIG);
  const [gateways, setGateways] = useState<LocalGatewayInfo[]>([]);
  const [isDiscoveringGateways, setIsDiscoveringGateways] = useState(false);
  const [magpieBannerDismissed, setMagpieBannerDismissed] = useState(false);

  const streamCleanupRef = useRef<(() => void) | null>(null);
  const pollTimerRef = useRef<number | null>(null);
  const demoCancelRef = useRef(false);
  const cancelledTurnIdsRef = useRef<Set<string>>(new Set());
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
    if (demoPdfBlobRef.current) {
      URL.revokeObjectURL(demoPdfBlobRef.current);
    }
    demoPdfBlobRef.current = url;
    return url;
  }, []);

  const activeDraft = drafts.find((d) => d.draft_id === activeDraftId) ?? null;
  const inspectedTurn =
    (inspector?.turnId ? turns.find((t) => t.turn_id === inspector.turnId) : null) ??
    turns[turns.length - 1] ??
    null;

  const stopActiveStream = useCallback(() => {
    demoCancelRef.current = true;
    if (streamCleanupRef.current) {
      streamCleanupRef.current();
      streamCleanupRef.current = null;
    }
    if (pollTimerRef.current !== null) {
      window.clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  }, []);

  const startRunPolling = useCallback(
    (projectId: string, runId: string, turnId: string) => {
      if (pollTimerRef.current !== null) {
        window.clearInterval(pollTimerRef.current);
      }
      setIsRunning(true);
      const tick = async () => {
        try {
          const [freshRun, freshEvents] = await Promise.all([
            api.getRun(runId),
            api.getRunTrace(runId),
          ]);
          setTurns((prev) =>
            prev.map((t) =>
              t.turn_id === turnId
                ? {
                    ...t,
                    run: freshRun,
                    events: freshEvents,
                    status: freshRun.status,
                    error: freshRun.error,
                  }
                : t,
            ),
          );
          setRuns((prev) => prev.map((r) => (r.run_id === freshRun.run_id ? freshRun : r)));
          if (freshRun.status !== "running") {
            if (pollTimerRef.current !== null) {
              window.clearInterval(pollTimerRef.current);
              pollTimerRef.current = null;
            }
            setIsRunning(false);
            void api
              .listPapers(projectId)
              .then((updatedPapers) => setPapers(updatedPapers))
              .catch(() => {});
          }
        } catch {
          // keep polling softly on transient network blips
        }
      };
      void tick();
      pollTimerRef.current = window.setInterval(() => void tick(), 3000);
    },
    [api],
  );

  const activateDemoMode = useCallback(() => {
    stopActiveStream();
    setDemoMode(true);
    setHealth(null);
    setProjects([DEMO_PROJECT]);
    setActiveProjectId(DEMO_PROJECT.project_id);
    setDrafts([DEMO_DRAFT]);
    setActiveDraftId(DEMO_DRAFT.draft_id);
    setPapers(DEMO_PAPERS);
    setSyncMap({
      [DEMO_DRAFT.draft_id]: {
        backend: "demo",
        total_anchors: DEMO_DRAFT.sections.length,
        synced_count: DEMO_DRAFT.sections.length,
      },
    });
    setRuns([]);
    setTurns([]);
    setAcceptedEdits({});
    setFocusedSection(null);
    setInspector(null);
    setImportError(null);
    setRunError(null);
  }, [stopActiveStream]);

  const loadProjectData = useCallback(
    async (projectId: string) => {
      const [projDrafts, projRuns, projPapers] = await Promise.all([
        api.listDrafts(projectId),
        api.listRuns(projectId),
        api.listPapers(projectId),
      ]);
      setDrafts(projDrafts);
      setActiveDraftId(projDrafts[0]?.draft_id ?? null);
      setRuns(projRuns);
      setPapers(projPapers);
      setTurns([]);
      setAcceptedEdits({});
      setFocusedSection(null);
      setInspector(null);
    },
    [api],
  );

  const discoverGateways = useCallback(
    async (useClientProbe: boolean) => {
      setIsDiscoveringGateways(true);
      try {
        const list = useClientProbe
          ? await probeLocalGatewaysClient()
          : await api.discoverLocalGateways();
        setGateways(list);
      } catch {
        setGateways([]);
      } finally {
        setIsDiscoveringGateways(false);
      }
    },
    [api],
  );

  const connectBackend = useCallback(async () => {
    stopActiveStream();
    try {
      const status = await api.health();
      setHealth(status);
      setDemoMode(false);
      void api
        .getModelConfig()
        .then((cfg) => setModelConfig(cfg))
        .catch(() => {});
      void discoverGateways(false);
      const list = await api.listProjects();
      setProjects(list);
      if (list.length > 0) {
        const pid = list[0].project_id;
        setActiveProjectId(pid);
        await loadProjectData(pid);
      } else {
        setActiveProjectId(null);
        setDrafts([]);
        setActiveDraftId(null);
        setPapers([]);
        setRuns([]);
        setTurns([]);
        setInspector(null);
      }
    } catch {
      activateDemoMode();
      void discoverGateways(true);
    }
  }, [api, activateDemoMode, discoverGateways, loadProjectData, stopActiveStream]);

  useEffect(() => {
    void connectBackend();
    return () => stopActiveStream();
  }, [connectBackend, stopActiveStream]);

  const handleImportPath = useCallback(
    async (filePath: string) => {
      setImportError(null);
      if (demoMode) {
        setImportError("当前为演示模式，请启动 Ajisai 后端服务解析本地文件，或使用「粘贴文本」。");
        setInspector({ mode: "paper", showImport: true });
        return;
      }
      setIsImporting(true);
      try {
        let projectId = activeProjectId;
        if (!projectId) {
          const created = await api.createProject("默认工作区");
          setProjects([created]);
          setActiveProjectId(created.project_id);
          projectId = created.project_id;
        }
        const { draft, sync } = await api.importDraftFile(projectId, { file_path: filePath });
        setDrafts((prev) => [draft, ...prev.filter((d) => d.draft_id !== draft.draft_id)]);
        setActiveDraftId(draft.draft_id);
        setSyncMap((prev) => ({ ...prev, [draft.draft_id]: sync }));
        setAcceptedEdits({});
        setFocusedSection(null);
        setInspector({ mode: "paper", showImport: false });
      } catch (err) {
        setImportError(err instanceof Error ? err.message : "导入失败");
        setInspector({ mode: "paper", showImport: true });
      } finally {
        setIsImporting(false);
      }
    },
    [activeProjectId, api, demoMode],
  );

  useEffect(() => {
    let cleanup: (() => void) | undefined;
    void subscribeNativeFileDrop(
      (paths) => {
        if (paths[0]) void handleImportPath(paths[0]);
      },
      (hovering) => setIsDraggingFile(hovering),
    ).then((fn) => {
      cleanup = fn;
    });
    return () => {
      cleanup?.();
    };
  }, [handleImportPath]);

  const handleImportContent = async (payload: {
    title: string;
    content: string;
    format: "markdown" | "text";
  }) => {
    setImportError(null);
    setIsImporting(true);
    try {
      if (demoMode) {
        const draft = parseMarkdownDraftClient(payload.content, payload.title);
        setDrafts((prev) => [draft, ...prev]);
        setActiveDraftId(draft.draft_id);
        setSyncMap((prev) => ({
          ...prev,
          [draft.draft_id]: {
            backend: "demo",
            total_anchors: draft.sections.length,
            synced_count: draft.sections.length,
          },
        }));
        setAcceptedEdits({});
        setFocusedSection(null);
        setInspector({ mode: "paper", showImport: false });
        return;
      }
      let projectId = activeProjectId;
      if (!projectId) {
        const created = await api.createProject(payload.title || "默认工作区");
        setProjects([created]);
        setActiveProjectId(created.project_id);
        projectId = created.project_id;
      }
      const { draft, sync } = await api.uploadDraft(projectId, payload);
      setDrafts((prev) => [draft, ...prev.filter((d) => d.draft_id !== draft.draft_id)]);
      setActiveDraftId(draft.draft_id);
      setSyncMap((prev) => ({ ...prev, [draft.draft_id]: sync }));
      setAcceptedEdits({});
      setFocusedSection(null);
      setInspector({ mode: "paper", showImport: false });
    } catch (err) {
      setImportError(err instanceof Error ? err.message : "论文导入失败");
    } finally {
      setIsImporting(false);
    }
  };

  const handleDropBrowserFile = async (file: File) => {
    const lower = file.name.toLowerCase();
    if (lower.endsWith(".pdf")) {
      setImportError("浏览器预览暂不支持直接读取 PDF，请在 Tauri 桌面端拖入或粘贴文本。");
      setInspector({ mode: "paper", showImport: true });
      return;
    }
    const content = await file.text();
    await handleImportContent({
      title: file.name.replace(/\.(md|markdown|txt)$/i, ""),
      content,
      format: lower.endsWith(".txt") ? "text" : "markdown",
    });
  };

  const handleLoadSample = async () => {
    await handleImportContent({
      title: DEMO_DRAFT.title,
      content: DEMO_DRAFT.raw_text,
      format: "markdown",
    });
  };

  const handleExportMergedMarkdown = () => {
    if (!activeDraft) return;
    const merged = mergeDraftWithEdits(activeDraft, acceptedEdits);
    const blob = new Blob([merged], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${activeDraft.title.replace(/[\\/:*?"<>|]/g, "_")}_revised.md`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  const handleSaveRevisedDraft = async () => {
    if (!activeDraft) return;
    const merged = mergeDraftWithEdits(activeDraft, acceptedEdits);
    const nextTitle = activeDraft.title.includes("修订版")
      ? activeDraft.title
      : `${activeDraft.title}（修订版）`;
    setIsSavingDraft(true);
    try {
      await handleImportContent({
        title: nextTitle,
        content: merged,
        format: "markdown",
      });
    } finally {
      setIsSavingDraft(false);
    }
  };

  const handleSearchPapers = async (query: string): Promise<PaperRecord[]> => {
    if (demoMode) {
      return searchDemoPapers(query);
    }
    let projectId = activeProjectId;
    if (!projectId) {
      const created = await api.createProject("默认工作区");
      setProjects([created]);
      setActiveProjectId(created.project_id);
      projectId = created.project_id;
    }
    const res = await api.searchPapers(projectId, query, 6);
    const updated = await api.listPapers(projectId);
    setPapers(updated);
    return res.papers;
  };

  const handleIngestPaper = async (paperId: string) => {
    if (demoMode) {
      setPapers((prev) => {
        const exists = prev.some((p) => p.paper_id === paperId);
        if (exists) {
          return prev.map((p) =>
            p.paper_id === paperId ? { ...p, ingested: true, anchor_count: p.anchor_count || 12 } : p,
          );
        }
        const match = searchDemoPapers("").find((p) => p.paper_id === paperId);
        if (match) {
          return [{ ...match, ingested: true, anchor_count: 12 }, ...prev];
        }
        return prev;
      });
      return;
    }
    if (!activeProjectId) return;
    await api.ingestPaper(activeProjectId, paperId);
    const updated = await api.listPapers(activeProjectId);
    setPapers(updated);
  };

  const handleImportLocalPaper = async () => {
    if (demoMode) {
      throw new Error("当前为演示模式，请启动 Ajisai 后端服务后在桌面端导入本地参考文献。");
    }
    if (!isTauriRuntime()) {
      throw new Error("本地参考文献文件直连导入需在 Tauri 桌面端中使用。");
    }
    const filePath = await pickLocalPaperFile();
    if (!filePath) return;
    let projectId = activeProjectId;
    if (!projectId) {
      const created = await api.createProject("默认工作区");
      setProjects([created]);
      setActiveProjectId(created.project_id);
      projectId = created.project_id;
    }
    const { paper } = await api.importLocalPaperFile(projectId, { file_path: filePath });
    const updated = await api.listPapers(projectId);
    setPapers(updated);
    if (paper.local_pdf_path) {
      handlePreviewPaperPdf(paper, 1);
    }
  };

  const handlePickOrImportFile = async () => {
    if (isTauriRuntime() && !demoMode) {
      const path = await pickLocalPaperFile();
      if (path) {
        await handleImportPath(path);
        return;
      }
    }
    setInspector({ mode: "paper", showImport: true });
  };

  const handleSelectProject = async (projectId: string) => {
    if (projectId === activeProjectId) return;
    stopActiveStream();
    setActiveProjectId(projectId);
    if (!demoMode) {
      await loadProjectData(projectId);
    }
  };

  const handleCreateProject = async (title: string) => {
    if (demoMode) {
      const p: Project = {
        ...DEMO_PROJECT,
        project_id: `demo_proj_${Date.now().toString(36)}`,
        title,
      };
      setProjects((prev) => [p, ...prev]);
      setActiveProjectId(p.project_id);
      return;
    }
    const created = await api.createProject(title);
    setProjects((prev) => [created, ...prev]);
    setActiveProjectId(created.project_id);
    await loadProjectData(created.project_id);
  };

  const handleNewChat = () => {
    stopActiveStream();
    setTurns([]);
    setQuestion("");
    setRunError(null);
    setIsRunning(false);
    setInspector(null);
  };

  const handleSelectRun = async (run: ResearchRunResult) => {
    stopActiveStream();
    setIsRunning(run.status === "running");
    setRunError(null);
    setInspector(null);
    const turn: ChatTurn = {
      turn_id: run.run_id,
      task: run.task,
      focused_section: null,
      run,
      events: [],
      status: run.status,
      error: run.error,
    };
    setTurns([turn]);
    if (demoMode) return;
    try {
      const [freshRun, events] = await Promise.all([
        api.getRun(run.run_id),
        api.getRunTrace(run.run_id),
      ]);
      setTurns([
        {
          turn_id: freshRun.run_id,
          task: freshRun.task,
          focused_section: null,
          run: freshRun,
          events,
          status: freshRun.status,
          error: freshRun.error,
        },
      ]);
      if (freshRun.status === "running") {
        startRunPolling(freshRun.project_id, freshRun.run_id, freshRun.run_id);
      }
    } catch {
      // keep initial run snapshot
    }
  };

  const toggleAction = (action: WorkflowAction) => {
    setSelectedActions((prev) => {
      if (prev.includes(action)) {
        return prev.length === 1 ? prev : prev.filter((a) => a !== action);
      }
      return [...prev, action];
    });
  };

  const handleCancelRun = async () => {
    const activeTurn = [...turns].reverse().find((t) => t.status === "running");
    stopActiveStream();
    setIsRunning(false);
    if (!activeTurn) return;
    cancelledTurnIdsRef.current.add(activeTurn.turn_id);

    if (!demoMode && activeTurn.run?.run_id) {
      try {
        const cancelled = await api.cancelRun(activeTurn.run.run_id);
        setTurns((prev) =>
          prev.map((t) =>
            t.turn_id === activeTurn.turn_id
              ? { ...t, run: cancelled, status: "cancelled" }
              : t,
          ),
        );
        setRuns((prev) => prev.map((r) => (r.run_id === cancelled.run_id ? cancelled : r)));
        return;
      } catch {
        // fall through to local cancelled state update
      }
    }
    setTurns((prev) =>
      prev.map((t) => (t.turn_id === activeTurn.turn_id ? { ...t, status: "cancelled" } : t)),
    );
  };

  const handleSubmit = async (promptOverride?: string) => {
    const task = (promptOverride ?? question).trim();
    if (!task || isRunning) return;

    const turnId = `turn_${Date.now().toString(36)}`;
    const turnFocus = focusedSection;

    setQuestion("");
    setRunError(null);
    stopActiveStream();
    setIsRunning(true);

    setTurns((prev) => [
      ...prev,
      {
        turn_id: turnId,
        task,
        focused_section: turnFocus,
        run: null,
        events: [],
        status: "running",
      },
    ]);

    if (demoMode) {
      demoCancelRef.current = false;
      const result = await runDemoResearch(
        task,
        activeDraft,
        selectedActions,
        turnFocus,
        (evt) => {
          setTurns((prev) =>
            prev.map((t) =>
              t.turn_id === turnId ? { ...t, events: [...t.events, evt] } : t,
            ),
          );
        },
        () => demoCancelRef.current,
      );
      if (result) {
        setTurns((prev) =>
          prev.map((t) =>
            t.turn_id === turnId ? { ...t, run: result, status: "completed" } : t,
          ),
        );
        setRuns((prev) => [result, ...prev]);
      }
      setIsRunning(false);
      return;
    }

    try {
      let projectId = activeProjectId;
      if (!projectId) {
        const created = await api.createProject("默认工作区");
        setProjects([created]);
        setActiveProjectId(created.project_id);
        projectId = created.project_id;
      }

      const initialRun = await api.startRun(projectId, {
        task,
        actions: selectedActions,
        draft_id: activeDraft?.draft_id ?? null,
        target_section: turnFocus,
        max_papers: 5,
        max_replan_rounds: 2,
        locale: "zh-CN",
        extract_evidence: extractEvidence,
      });

      if (cancelledTurnIdsRef.current.has(turnId)) {
        cancelledTurnIdsRef.current.delete(turnId);
        try {
          const cancelled = await api.cancelRun(initialRun.run_id);
          setTurns((prev) =>
            prev.map((t) =>
              t.turn_id === turnId ? { ...t, run: cancelled, status: "cancelled" } : t,
            ),
          );
          setRuns((prev) => [cancelled, ...prev.filter((r) => r.run_id !== cancelled.run_id)]);
        } catch {
          setTurns((prev) =>
            prev.map((t) =>
              t.turn_id === turnId ? { ...t, run: initialRun, status: "cancelled" } : t,
            ),
          );
        }
        setIsRunning(false);
        return;
      }

      setTurns((prev) =>
        prev.map((t) => (t.turn_id === turnId ? { ...t, run: initialRun } : t)),
      );
      setRuns((prev) => [initialRun, ...prev.filter((r) => r.run_id !== initialRun.run_id)]);

      streamCleanupRef.current = subscribeRunEvents(
        apiBaseUrl,
        initialRun.run_id,
        (evt) => {
          setTurns((prev) =>
            prev.map((t) =>
              t.turn_id === turnId
                ? {
                    ...t,
                    events: t.events.some((e) => e.seq === evt.seq)
                      ? t.events
                      : [...t.events, evt],
                  }
                : t,
            ),
          );
          if (
            evt.event_type === "run_completed" ||
            evt.event_type === "run_failed" ||
            evt.event_type === "run_cancelled"
          ) {
            void Promise.all([api.getRun(initialRun.run_id), api.listPapers(projectId)])
              .then(([finalRun, updatedPapers]) => {
                setTurns((prev) =>
                  prev.map((t) =>
                    t.turn_id === turnId
                      ? {
                          ...t,
                          run: finalRun,
                          status: finalRun.status,
                          error: finalRun.error,
                        }
                      : t,
                  ),
                );
                setRuns((prev) =>
                  prev.map((r) => (r.run_id === finalRun.run_id ? finalRun : r)),
                );
                setPapers(updatedPapers);
              })
              .finally(() => setIsRunning(false));
          }
        },
        () => {
          // Seamless fallback to polling on transient SSE disconnect (e.g. long-running runs)
          if (streamCleanupRef.current) {
            streamCleanupRef.current();
            streamCleanupRef.current = null;
          }
          startRunPolling(projectId, initialRun.run_id, turnId);
        },
      );
    } catch (err) {
      const message = err instanceof Error ? err.message : "启动任务失败";
      setIsRunning(false);
      setRunError(message);
      setTurns((prev) =>
        prev.map((t) => (t.turn_id === turnId ? { ...t, status: "failed", error: message } : t)),
      );
    }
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

  const handleAcceptEdit = (edit: RewriteEdit) => {
    setAcceptedEdits((prev) => ({
      ...prev,
      [edit.target_section]: edit,
    }));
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

    if (activeProjectId && paper.local_pdf_path) {
      const url = api.getPaperFileUrl(activeProjectId, paper.paper_id, page);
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

  const handlePreviewDraftPdf = (
    draft: DraftDocument,
    page = 1,
    citation?: ResolvedCitation | null,
  ) => {
    if (!activeProjectId || !draft.source_path) return;
    const url = demoMode
      ? setDemoPdfUrl(createDemoPdfBlobUrl(draft.title, "Manuscript Draft", draft.raw_text, page))
      : api.getDraftFileUrl(activeProjectId, draft.draft_id, page);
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
    const matchedPaper = papers.find(
      (p) => p.paper_id === citation.doc_id || p.title === citation.doc_title,
    );
    if (matchedPaper && (demoMode || matchedPaper.local_pdf_path || matchedPaper.pdf_url)) {
      handlePreviewPaperPdf(matchedPaper, citation.page_start, citation);
      return true;
    }
    if (
      activeDraft &&
      activeDraft.source_path &&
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

  // 1-click direct jump to the exact PDF page (with excerpt banner); falls back to citation view if no PDF exists
  const handleOpenCitation = (citation: ResolvedCitation) => {
    const jumpedToPdf = handlePreviewCitationPdf(citation);
    if (!jumpedToPdf) {
      openInspector((prev) => ({
        mode: "citation",
        citation,
        pdfTarget: prev?.pdfTarget,
        turnId: prev?.turnId ?? null,
      }));
    }
  };

  const handleChangePdfPage = (page: number) => {
    setInspector((prev) => {
      if (!prev?.pdfTarget) return prev;
      return {
        ...prev,
        pdfTarget: {
          ...prev.pdfTarget,
          page,
        },
      };
    });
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

  const handleFetchModels = async (
    baseUrl: string,
    apiKey: string | null,
  ): Promise<FetchModelsResponse> => {
    if (!demoMode) {
      return api.fetchRemoteModels(baseUrl, apiKey);
    }
    const clean = baseUrl.trim().replace(/\/+$/, "");
    const headers: Record<string, string> = {};
    if (apiKey) headers.Authorization = `Bearer ${apiKey}`;
    try {
      const res = await fetch(`${clean}/models`, { headers });
      if (!res.ok) {
        return {
          ok: false,
          base_url: clean,
          models: [],
          error: `HTTP ${res.status}（后端未启动时可能受 CORS 限制，启动 ajisai serve 可代拉取）`,
        };
      }
      const data = (await res.json()) as { data?: Array<{ id?: string }> };
      const models = Array.isArray(data.data)
        ? Array.from(new Set(data.data.map((x) => x.id).filter(Boolean) as string[])).sort()
        : [];
      return { ok: true, base_url: clean, models };
    } catch (err) {
      return {
        ok: false,
        base_url: clean,
        models: [],
        error: `${err instanceof Error ? err.message : "网络错误"}（启动本地后端可绕过浏览器 CORS）`,
      };
    }
  };

  const handleSaveModelConfig = async (req: UpdateModelConfigRequest) => {
    if (demoMode) {
      setModelConfig((prev) => ({
        llm_provider: req.llm_provider ?? prev.llm_provider,
        base_url: req.base_url ?? prev.base_url,
        llm_model: req.llm_model ?? prev.llm_model,
        embedding_provider: req.embedding_provider ?? prev.embedding_provider,
        embedding_model: req.embedding_model ?? prev.embedding_model,
        has_api_key: req.api_key ? true : prev.has_api_key,
        api_key_preview: req.api_key ? "已设置（演示）" : prev.api_key_preview,
      }));
      return;
    }
    const updated = await api.updateModelConfig(req);
    setModelConfig(updated);
  };

  const handleQuickConnectMagpie = async (gw: LocalGatewayInfo) => {
    const model = gw.models[0] || modelConfig.llm_model;
    await handleSaveModelConfig({
      llm_provider: "openai",
      base_url: gw.base_url,
      llm_model: model,
    });
    setMagpieBannerDismissed(true);
  };

  const magpieGateway = gateways.find((g) => g.id === "magpie" && g.reachable) ?? null;
  const usingMagpie = modelConfig.base_url.replace(/\/+$/, "") === "http://127.0.0.1:3425/v1";
  const showMagpieBanner =
    magpieGateway && !usingMagpie && !magpieBannerDismissed ? magpieGateway : null;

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
          projects={projects}
          activeProjectId={activeProjectId}
          drafts={drafts}
          activeDraftId={activeDraftId}
          paperCount={papers.length}
          runs={runs}
          activeRunId={turns[turns.length - 1]?.run?.run_id ?? null}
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
            setActiveDraftId(did);
            openInspector({ mode: "paper", showImport: false });
          }}
          onOpenPapers={() => openInspector({ mode: "papers" })}
          onOpenImport={() => openInspector({ mode: "paper", showImport: true })}
          onNewChat={handleNewChat}
          onSelectRun={(r) => void handleSelectRun(r)}
          onToggleDemoMode={() => {
            if (demoMode) void connectBackend();
            else activateDemoMode();
          }}
          onSaveApiUrl={handleSaveApiUrl}
          onReconnect={() => void connectBackend()}
          onOpenModelSettings={() => setModelSettingsOpen(true)}
        />
      )}

      <ChatStage
        draft={activeDraft}
        paperCount={papers.length}
        focusedSection={focusedSection}
        question={question}
        selectedActions={selectedActions}
        turns={turns}
        isRunning={isRunning}
        isDraggingFile={isDraggingFile}
        runError={runError}
        acceptedEdits={acceptedEdits}
        sidebarOpen={sidebarOpen}
        onToggleSidebar={() => setSidebarOpen((v) => !v)}
        resolvedTheme={resolvedTheme}
        onToggleTheme={toggleLightDark}
        activeModelLabel={demoMode ? `${modelConfig.llm_model}` : modelConfig.llm_model}
        magpieBanner={showMagpieBanner}
        onOpenModelSettings={() => setModelSettingsOpen(true)}
        onQuickConnectMagpie={(gw) => void handleQuickConnectMagpie(gw)}
        onDismissMagpieBanner={() => setMagpieBannerDismissed(true)}
        extractEvidence={extractEvidence}
        onToggleExtractEvidence={() => setExtractEvidence((v) => !v)}
        onCancelRun={() => void handleCancelRun()}
        onQuestionChange={setQuestion}
        onToggleAction={toggleAction}
        onSubmit={(override) => void handleSubmit(override)}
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
        onAcceptEdit={handleAcceptEdit}
        onPickOrImportFile={() => void handlePickOrImportFile()}
        onDropBrowserFile={(file) => void handleDropBrowserFile(file)}
      />

      {inspector && (
        <InspectorDrawer
          state={inspector}
          draft={activeDraft}
          syncInfo={activeDraft ? (syncMap[activeDraft.draft_id] ?? null) : null}
          papers={papers}
          run={inspectedTurn?.run ?? null}
          traceEvents={inspectedTurn?.events ?? []}
          focusedSection={focusedSection}
          acceptedEdits={acceptedEdits}
          isImporting={isImporting}
          importError={importError}
          isSavingDraft={isSavingDraft}
          onChangeMode={handleChangeInspectorMode}
          onClose={() => setInspector(null)}
          onImportPath={handleImportPath}
          onImportContent={handleImportContent}
          onLoadSample={handleLoadSample}
          onToggleFocusSection={(title) =>
            setFocusedSection((prev) => (prev === title ? null : title))
          }
          onUndoAcceptedEdit={(sectionTitle) =>
            setAcceptedEdits((prev) => {
              const copy = { ...prev };
              delete copy[sectionTitle];
              return copy;
            })
          }
          onExportMergedMarkdown={handleExportMergedMarkdown}
          onSaveRevisedDraft={handleSaveRevisedDraft}
          onSearchPapers={handleSearchPapers}
          onIngestPaper={handleIngestPaper}
          onImportLocalPaper={handleImportLocalPaper}
          onPreviewPaperPdf={handlePreviewPaperPdf}
          onPreviewDraftPdf={handlePreviewDraftPdf}
          onPreviewCitationPdf={handlePreviewCitationPdf}
          onChangePdfPage={handleChangePdfPage}
          citations={inspectedTurn?.run?.citations ?? []}
          onOpenCitation={handleOpenCitation}
          onAskPrompt={(prompt) => void handleSubmit(prompt)}
          isRunning={isRunning}
          demoMode={demoMode}
          isOverlay={inspectorIsOverlay}
          widthClass={inspectorWidthClass}
        />
      )}

      <ModelSettingsModal
        open={modelSettingsOpen}
        demoMode={demoMode}
        modelConfig={modelConfig}
        gateways={gateways}
        isDiscovering={isDiscoveringGateways}
        onClose={() => setModelSettingsOpen(false)}
        onRediscover={() => discoverGateways(demoMode)}
        onFetchModels={handleFetchModels}
        onSave={handleSaveModelConfig}
      />
    </div>
  );
}
