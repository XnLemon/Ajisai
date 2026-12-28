import { useCallback, useState } from "react";
import { AjisaiApiClient } from "../lib/api.ts";
import {
  DEMO_DRAFT,
  DEMO_PAPERS,
  DEMO_PROJECT,
  mergeDraftWithEdits,
  parseMarkdownDraftClient,
  searchDemoPapers,
} from "../lib/demoData.ts";
import { isTauriRuntime, pickLocalPaperFile } from "../lib/tauri.ts";
import type {
  DraftDocument,
  IngestSyncResult,
  PaperRecord,
  Project,
  ResearchRunResult,
  RewriteEdit,
} from "../types/ajisai.ts";

interface UseWorkspaceDataOptions {
  api: AjisaiApiClient;
  demoMode: boolean;
  onDraftChanged: () => void;
  onShowPaperImport: (showImport: boolean) => void;
  onImportedLocalPaper: (paper: PaperRecord) => void;
}

export function useWorkspaceData({
  api,
  demoMode,
  onDraftChanged,
  onShowPaperImport,
  onImportedLocalPaper,
}: UseWorkspaceDataOptions) {
  const [projects, setProjects] = useState<Project[]>([]);
  const [activeProjectId, setActiveProjectId] = useState<string | null>(null);
  const [drafts, setDrafts] = useState<DraftDocument[]>([]);
  const [activeDraftId, setActiveDraftId] = useState<string | null>(null);
  const [papers, setPapers] = useState<PaperRecord[]>([]);
  const [syncMap, setSyncMap] = useState<Record<string, IngestSyncResult>>({});
  const [isImporting, setIsImporting] = useState(false);
  const [importError, setImportError] = useState<string | null>(null);
  const [isSavingDraft, setIsSavingDraft] = useState(false);

  const activeDraft = drafts.find((d) => d.draft_id === activeDraftId) ?? null;

  const ensureProject = useCallback(
    async (fallbackTitle = "默认工作区"): Promise<string> => {
      if (activeProjectId) return activeProjectId;
      const created = await api.createProject(fallbackTitle);
      setProjects([created]);
      setActiveProjectId(created.project_id);
      return created.project_id;
    },
    [activeProjectId, api],
  );

  const loadProjectData = useCallback(
    async (projectId: string): Promise<ResearchRunResult[]> => {
      const [projDrafts, projRuns, projPapers] = await Promise.all([
        api.listDrafts(projectId),
        api.listRuns(projectId),
        api.listPapers(projectId),
      ]);
      setDrafts(projDrafts);
      setActiveDraftId(projDrafts[0]?.draft_id ?? null);
      setPapers(projPapers);
      return projRuns;
    },
    [api],
  );

  const seedDemoWorkspace = useCallback(() => {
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
    setImportError(null);
  }, []);

  const clearWorkspace = useCallback(() => {
    setActiveProjectId(null);
    setDrafts([]);
    setActiveDraftId(null);
    setPapers([]);
  }, []);

  const handleImportPath = useCallback(
    async (filePath: string) => {
      setImportError(null);
      if (demoMode) {
        setImportError("当前为演示模式，请启动 Ajisai 后端服务解析本地文件，或使用「粘贴文本」。");
        onShowPaperImport(true);
        return;
      }
      setIsImporting(true);
      try {
        const projectId = await ensureProject("默认工作区");
        const { draft, sync } = await api.importDraftFile(projectId, { file_path: filePath });
        setDrafts((prev) => [draft, ...prev.filter((d) => d.draft_id !== draft.draft_id)]);
        setActiveDraftId(draft.draft_id);
        setSyncMap((prev) => ({ ...prev, [draft.draft_id]: sync }));
        onDraftChanged();
        onShowPaperImport(false);
      } catch (err) {
        setImportError(err instanceof Error ? err.message : "导入失败");
        onShowPaperImport(true);
      } finally {
        setIsImporting(false);
      }
    },
    [api, demoMode, ensureProject, onDraftChanged, onShowPaperImport],
  );

  const handleImportContent = useCallback(
    async (payload: { title: string; content: string; format: "markdown" | "text" }) => {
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
          onDraftChanged();
          onShowPaperImport(false);
          return;
        }
        const projectId = await ensureProject(payload.title || "默认工作区");
        const { draft, sync } = await api.uploadDraft(projectId, payload);
        setDrafts((prev) => [draft, ...prev.filter((d) => d.draft_id !== draft.draft_id)]);
        setActiveDraftId(draft.draft_id);
        setSyncMap((prev) => ({ ...prev, [draft.draft_id]: sync }));
        onDraftChanged();
        onShowPaperImport(false);
      } catch (err) {
        setImportError(err instanceof Error ? err.message : "论文导入失败");
      } finally {
        setIsImporting(false);
      }
    },
    [api, demoMode, ensureProject, onDraftChanged, onShowPaperImport],
  );

  const handleDropBrowserFile = useCallback(
    async (file: File) => {
      const lower = file.name.toLowerCase();
      if (lower.endsWith(".pdf")) {
        setImportError("浏览器预览暂不支持直接读取 PDF，请在 Tauri 桌面端拖入或粘贴文本。");
        onShowPaperImport(true);
        return;
      }
      const content = await file.text();
      await handleImportContent({
        title: file.name.replace(/\.(md|markdown|txt)$/i, ""),
        content,
        format: lower.endsWith(".txt") ? "text" : "markdown",
      });
    },
    [handleImportContent, onShowPaperImport],
  );

  const handleLoadSample = useCallback(async () => {
    await handleImportContent({
      title: DEMO_DRAFT.title,
      content: DEMO_DRAFT.raw_text,
      format: "markdown",
    });
  }, [handleImportContent]);

  const handleExportMergedMarkdown = useCallback(
    (acceptedEdits: Record<string, RewriteEdit>) => {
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
    },
    [activeDraft],
  );

  const handleSaveRevisedDraft = useCallback(
    async (acceptedEdits: Record<string, RewriteEdit>) => {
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
    },
    [activeDraft, handleImportContent],
  );

  const handleSearchPapers = useCallback(
    async (query: string): Promise<PaperRecord[]> => {
      if (demoMode) {
        return searchDemoPapers(query);
      }
      const projectId = await ensureProject("默认工作区");
      const res = await api.searchPapers(projectId, query, 6);
      const updated = await api.listPapers(projectId);
      setPapers(updated);
      return res.papers;
    },
    [api, demoMode, ensureProject],
  );

  const handleIngestPaper = useCallback(
    async (paperId: string) => {
      if (demoMode) {
        setPapers((prev) => {
          const exists = prev.some((p) => p.paper_id === paperId);
          if (exists) {
            return prev.map((p) =>
              p.paper_id === paperId
                ? { ...p, ingested: true, anchor_count: p.anchor_count || 12 }
                : p,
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
    },
    [activeProjectId, api, demoMode],
  );

  const handleImportLocalPaper = useCallback(async () => {
    if (demoMode) {
      throw new Error("当前为演示模式，请启动 Ajisai 后端服务后在桌面端导入本地参考文献。");
    }
    if (!isTauriRuntime()) {
      throw new Error("本地参考文献文件直连导入需在 Tauri 桌面端中使用。");
    }
    const filePath = await pickLocalPaperFile();
    if (!filePath) return;
    const projectId = await ensureProject("默认工作区");
    const { paper } = await api.importLocalPaperFile(projectId, { file_path: filePath });
    const updated = await api.listPapers(projectId);
    setPapers(updated);
    if (paper.local_pdf_path) {
      onImportedLocalPaper(paper);
    }
  }, [api, demoMode, ensureProject, onImportedLocalPaper]);

  const handleCreateProject = useCallback(
    async (title: string): Promise<ResearchRunResult[]> => {
      if (demoMode) {
        const p: Project = {
          ...DEMO_PROJECT,
          project_id: `demo_proj_${Date.now().toString(36)}`,
          title,
        };
        setProjects((prev) => [p, ...prev]);
        setActiveProjectId(p.project_id);
        return [];
      }
      const created = await api.createProject(title);
      setProjects((prev) => [created, ...prev]);
      setActiveProjectId(created.project_id);
      return loadProjectData(created.project_id);
    },
    [api, demoMode, loadProjectData],
  );

  return {
    projects,
    setProjects,
    activeProjectId,
    setActiveProjectId,
    drafts,
    activeDraftId,
    setActiveDraftId,
    activeDraft,
    papers,
    setPapers,
    syncMap,
    isImporting,
    importError,
    isSavingDraft,
    ensureProject,
    loadProjectData,
    seedDemoWorkspace,
    clearWorkspace,
    handleImportPath,
    handleImportContent,
    handleDropBrowserFile,
    handleLoadSample,
    handleExportMergedMarkdown,
    handleSaveRevisedDraft,
    handleSearchPapers,
    handleIngestPaper,
    handleImportLocalPaper,
    handleCreateProject,
  };
}
