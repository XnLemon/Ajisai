import { useState } from "react";
import {
  BookOpen,
  Check,
  ChevronDown,
  FileText,
  PanelLeftClose,
  Plus,
  RefreshCw,
  Settings2,
  SquarePen,
} from "lucide-react";
import type { DraftDocument, HealthStatus, Project, ResearchRunResult } from "../types/ajisai.ts";

interface WorkspaceSidebarProps {
  projects: Project[];
  activeProjectId: string | null;
  drafts: DraftDocument[];
  activeDraftId: string | null;
  paperCount: number;
  runs: ResearchRunResult[];
  activeRunId: string | null;
  demoMode: boolean;
  health: HealthStatus | null;
  apiBaseUrl: string;
  onSelectProject: (projectId: string) => void;
  onCreateProject: (title: string) => Promise<void>;
  onOpenDraft: (draftId: string) => void;
  onOpenPapers: () => void;
  onOpenImport: () => void;
  onNewChat: () => void;
  onSelectRun: (run: ResearchRunResult) => void;
  onToggleDemoMode: () => void;
  onSaveApiUrl: (url: string) => void;
  onReconnect: () => void;
  isOverlay?: boolean;
  onCollapse?: () => void;
}

function AjisaiMark() {
  return (
    <svg width="20" height="20" viewBox="0 0 20 20" aria-hidden="true" className="shrink-0">
      <rect width="20" height="20" rx="5" fill="#1C1917" />
      <circle cx="10" cy="10" r="3.2" fill="#E5A00D" />
    </svg>
  );
}

export function WorkspaceSidebar({
  projects,
  activeProjectId,
  drafts,
  activeDraftId,
  paperCount,
  runs,
  activeRunId,
  demoMode,
  health,
  apiBaseUrl,
  onSelectProject,
  onCreateProject,
  onOpenDraft,
  onOpenPapers,
  onOpenImport,
  onNewChat,
  onSelectRun,
  onToggleDemoMode,
  onSaveApiUrl,
  onReconnect,
  isOverlay = false,
  onCollapse,
}: WorkspaceSidebarProps) {
  const [projectMenuOpen, setProjectMenuOpen] = useState(false);
  const [creatingProject, setCreatingProject] = useState(false);
  const [newProjectTitle, setNewProjectTitle] = useState("");
  const [showSettings, setShowSettings] = useState(false);
  const [urlDraft, setUrlDraft] = useState(apiBaseUrl);

  const activeProject = projects.find((p) => p.project_id === activeProjectId) ?? null;
  const apiOnline = Boolean(health && !demoMode);

  const handleCreateSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const title = newProjectTitle.trim();
    if (!title) return;
    await onCreateProject(title);
    setNewProjectTitle("");
    setCreatingProject(false);
    setProjectMenuOpen(false);
  };

  const closeIfOverlay = () => {
    if (isOverlay) onCollapse?.();
  };

  return (
    <aside
      className={`flex h-full shrink-0 flex-col border-r border-[#E7E2D8] bg-[#F3F0E9] ${
        isOverlay
          ? "fixed inset-y-0 left-0 z-40 w-[252px] shadow-[0_12px_36px_rgba(28,25,23,0.14)]"
          : "w-[228px]"
      }`}
    >
      {/* Header */}
      <div className="flex items-center justify-between px-4 pt-4 pb-3">
        <div className="flex items-center gap-2">
          <AjisaiMark />
          <span className="text-[14px] font-semibold tracking-tight text-[#1C1917]">Ajisai</span>
        </div>
        <div className="flex items-center gap-0.5">
          <button
            type="button"
            onClick={() => {
              onNewChat();
              closeIfOverlay();
            }}
            className="rounded-md p-1.5 text-[#57534E] transition hover:bg-[#E7E2D8]/80 hover:text-[#1C1917]"
            title="新对话"
            aria-label="新对话"
          >
            <SquarePen className="h-4 w-4" />
          </button>
          {onCollapse && (
            <button
              type="button"
              onClick={onCollapse}
              className="rounded-md p-1.5 text-[#8A837A] transition hover:bg-[#E7E2D8]/80 hover:text-[#1C1917]"
              title="收起侧栏 (⌘B)"
              aria-label="收起侧栏"
            >
              <PanelLeftClose className="h-4 w-4" />
            </button>
          )}
        </div>
      </div>

      {/* Workspace switcher */}
      <div className="relative px-3 pb-3">
        <button
          type="button"
          onClick={() => setProjectMenuOpen((v) => !v)}
          className="flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-left transition hover:bg-[#E7E2D8]/70"
        >
          <div className="min-w-0">
            <div className="text-[10.5px] font-medium text-[#8A837A]">工作区</div>
            <div className="truncate text-[12.5px] font-medium text-[#1C1917]">
              {activeProject?.title ?? "选择工作区"}
            </div>
          </div>
          <ChevronDown
            className={`h-3.5 w-3.5 shrink-0 text-[#8A837A] transition-transform ${
              projectMenuOpen ? "rotate-180" : ""
            }`}
          />
        </button>

        {projectMenuOpen && (
          <div className="surface-raised absolute right-3 left-3 z-20 mt-1 rounded-xl p-1.5">
            <div className="max-h-48 overflow-y-auto">
              {projects.map((p) => {
                const selected = p.project_id === activeProjectId;
                return (
                  <button
                    key={p.project_id}
                    type="button"
                    onClick={() => {
                      onSelectProject(p.project_id);
                      setProjectMenuOpen(false);
                    }}
                    className="flex w-full items-center justify-between gap-2 rounded-lg px-2 py-1.5 text-left text-[12.5px] text-[#1C1917] transition hover:bg-[#F3F0E9]"
                  >
                    <span className="truncate">{p.title}</span>
                    {selected && <Check className="h-3.5 w-3.5 shrink-0 text-[#713F12]" />}
                  </button>
                );
              })}
            </div>
            <div className="my-1 border-t border-[#E7E2D8]" />
            {creatingProject ? (
              <form onSubmit={handleCreateSubmit} className="flex gap-1 p-1">
                <input
                  type="text"
                  autoFocus
                  value={newProjectTitle}
                  onChange={(e) => setNewProjectTitle(e.target.value)}
                  placeholder="工作区名称"
                  className="w-full rounded-md border border-[#E7E2D8] bg-[#FAF8F4] px-2 py-1 text-[12px] text-[#1C1917] focus:border-[#1C1917]"
                />
                <button
                  type="submit"
                  className="shrink-0 rounded-md bg-[#1C1917] px-2 py-1 text-[11px] font-medium text-[#FAF8F4]"
                >
                  新建
                </button>
              </form>
            ) : (
              <button
                type="button"
                onClick={() => setCreatingProject(true)}
                className="flex w-full items-center gap-1.5 rounded-lg px-2 py-1.5 text-[12px] text-[#57534E] transition hover:bg-[#F3F0E9] hover:text-[#1C1917]"
              >
                <Plus className="h-3.5 w-3.5" />
                新建工作区
              </button>
            )}
          </div>
        )}
      </div>

      {/* Scrollable lists */}
      <div className="flex-1 overflow-y-auto px-3 py-1">
        {/* Papers */}
        <section className="mb-5">
          <div className="mb-1 flex items-center justify-between px-2">
            <span className="text-[11px] font-medium text-[#8A837A]">论文文件</span>
            <button
              type="button"
              onClick={onOpenImport}
              className="rounded p-0.5 text-[#8A837A] transition hover:bg-[#E7E2D8]/80 hover:text-[#1C1917]"
              title="放入论文"
              aria-label="放入论文"
            >
              <Plus className="h-3.5 w-3.5" />
            </button>
          </div>
          <div className="space-y-0.5">
            {drafts.length === 0 ? (
              <button
                type="button"
                onClick={() => {
                  onOpenImport();
                  closeIfOverlay();
                }}
                className="w-full rounded-lg px-2 py-1.5 text-left text-[12px] text-[#8A837A] transition hover:bg-[#E7E2D8]/60 hover:text-[#1C1917]"
              >
                + 放入 PDF / Markdown
              </button>
            ) : (
              drafts.map((d) => {
                const active = d.draft_id === activeDraftId;
                return (
                  <button
                    key={d.draft_id}
                    type="button"
                    onClick={() => {
                      onOpenDraft(d.draft_id);
                      closeIfOverlay();
                    }}
                    className={`flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-left text-[12.5px] transition ${
                      active
                        ? "bg-[#E7E2D8]/70 font-medium text-[#1C1917]"
                        : "text-[#57534E] hover:bg-[#E7E2D8]/50 hover:text-[#1C1917]"
                    }`}
                  >
                    <FileText className="h-3.5 w-3.5 shrink-0 text-[#8A837A]" />
                    <span className="truncate">{d.title}</span>
                  </button>
                );
              })
            )}
          </div>
          <button
            type="button"
            onClick={() => {
              onOpenPapers();
              closeIfOverlay();
            }}
            className="mt-1 flex w-full items-center justify-between gap-2 rounded-lg px-2 py-1.5 text-left text-[12.5px] text-[#57534E] transition hover:bg-[#E7E2D8]/50 hover:text-[#1C1917]"
          >
            <span className="flex items-center gap-2">
              <BookOpen className="h-3.5 w-3.5 shrink-0 text-[#8A837A]" />
              参考文献
            </span>
            <span className="font-mono-meta text-[11px] text-[#8A837A]">{paperCount}</span>
          </button>
        </section>

        {/* Conversations */}
        <section>
          <div className="mb-1 px-2 text-[11px] font-medium text-[#8A837A]">对话</div>
          <div className="space-y-0.5">
            {runs.length === 0 ? (
              <div className="px-2 py-1.5 text-[12px] text-[#8A837A]">暂无记录</div>
            ) : (
              runs.slice(0, 14).map((r) => {
                const active = r.run_id === activeRunId;
                return (
                  <button
                    key={r.run_id}
                    type="button"
                    onClick={() => {
                      onSelectRun(r);
                      closeIfOverlay();
                    }}
                    className={`block w-full truncate rounded-lg px-2 py-1.5 text-left text-[12.5px] transition ${
                      active
                        ? "bg-[#E7E2D8]/85 font-medium text-[#1C1917]"
                        : "text-[#57534E] hover:bg-[#E7E2D8]/50 hover:text-[#1C1917]"
                    }`}
                    title={r.task}
                  >
                    {r.task}
                  </button>
                );
              })
            )}
          </div>
        </section>
      </div>

      {/* Quiet status footer */}
      <div className="relative border-t border-[#E7E2D8] px-3 py-2.5">
        {showSettings && (
          <div className="surface-raised absolute right-3 bottom-12 left-3 z-20 rounded-xl p-2.5">
            <label className="mb-1 block text-[11px] font-medium text-[#57534E]">
              Ajisai Core 服务地址
            </label>
            <input
              type="text"
              value={urlDraft}
              onChange={(e) => setUrlDraft(e.target.value)}
              className="font-mono-meta mb-2 w-full rounded-md border border-[#E7E2D8] bg-[#FAF8F4] px-2 py-1 text-[11px] text-[#1C1917] focus:border-[#1C1917]"
            />
            <div className="flex gap-1.5">
              <button
                type="button"
                onClick={() => {
                  onSaveApiUrl(urlDraft);
                  setShowSettings(false);
                }}
                className="flex-1 rounded-md bg-[#1C1917] py-1 text-[11px] font-medium text-[#FAF8F4]"
              >
                保存
              </button>
              <button
                type="button"
                onClick={onToggleDemoMode}
                className="rounded-md border border-[#E7E2D8] bg-white px-2 py-1 text-[11px] text-[#57534E] hover:text-[#1C1917]"
              >
                {demoMode ? "连后端" : "演示模式"}
              </button>
            </div>
          </div>
        )}

        <div className="flex items-center justify-between gap-2">
          <button
            type="button"
            onClick={demoMode ? onReconnect : onToggleDemoMode}
            className="flex min-w-0 items-center gap-1.5 rounded-md px-1.5 py-1 text-[11.5px] text-[#57534E] transition hover:bg-[#E7E2D8]/60 hover:text-[#1C1917]"
            title={demoMode ? "点击尝试重新连接本地后端" : `已连接 ${apiBaseUrl}`}
          >
            <span
              className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                demoMode ? "bg-[#E5A00D]" : apiOnline ? "bg-[#2B6E5B]" : "bg-[#8A837A]"
              }`}
            />
            <span className="truncate">
              {demoMode ? "演示模式" : apiOnline ? "本地服务在线" : "未连接服务"}
            </span>
          </button>
          <div className="flex items-center gap-0.5">
            <button
              type="button"
              onClick={onReconnect}
              className="rounded-md p-1.5 text-[#8A837A] transition hover:bg-[#E7E2D8]/70 hover:text-[#1C1917]"
              title="重新检测连接"
              aria-label="重新检测连接"
            >
              <RefreshCw className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => {
                setUrlDraft(apiBaseUrl);
                setShowSettings((v) => !v);
              }}
              className="rounded-md p-1.5 text-[#8A837A] transition hover:bg-[#E7E2D8]/70 hover:text-[#1C1917]"
              title="连接设置"
              aria-label="连接设置"
            >
              <Settings2 className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </div>
    </aside>
  );
}
