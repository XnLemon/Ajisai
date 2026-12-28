import { useState } from "react";
import {
  BookOpen,
  Check,
  ChevronDown,
  FileText,
  Monitor,
  Moon,
  PanelLeftClose,
  Plus,
  RefreshCw,
  Settings2,
  SquarePen,
  Sun,
} from "lucide-react";
import type { ResolvedTheme, ThemePreference } from "../lib/theme.ts";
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
  themePreference: ThemePreference;
  resolvedTheme: ResolvedTheme;
  onSetThemePreference: (pref: ThemePreference) => void;
  onToggleTheme: () => void;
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
  onOpenModelSettings: () => void;
  isOverlay?: boolean;
  onCollapse?: () => void;
}

function AjisaiMark() {
  return (
    <img
      src="/ajisai-icon.png"
      alt="Ajisai"
      className="h-6 w-6 shrink-0 rounded-md object-cover ring-1 ring-hairline"
    />
  );
}

const THEME_OPTIONS: Array<{ id: ThemePreference; label: string; icon: typeof Sun }> = [
  { id: "light", label: "浅色", icon: Sun },
  { id: "dark", label: "深色", icon: Moon },
  { id: "system", label: "系统", icon: Monitor },
];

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
  themePreference,
  resolvedTheme,
  onSetThemePreference,
  onToggleTheme,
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
  onOpenModelSettings,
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
      className={`flex h-full shrink-0 flex-col border-r border-hairline bg-chrome ${
        isOverlay
          ? "fixed inset-y-0 left-0 z-40 w-[252px] shadow-[var(--drawer-shadow-l)]"
          : "w-[228px]"
      }`}
    >
      {/* Header */}
      <div className="flex items-center justify-between px-4 pt-4 pb-3">
        <div className="flex items-center gap-2">
          <AjisaiMark />
          <span className="text-[14px] font-semibold tracking-tight text-ink">Ajisai</span>
        </div>
        <div className="flex items-center gap-0.5">
          <button
            type="button"
            onClick={() => {
              onNewChat();
              closeIfOverlay();
            }}
            className="rounded-md p-1.5 text-ink-2 transition hover:bg-hover/80 hover:text-ink"
            title="新对话"
            aria-label="新对话"
          >
            <SquarePen className="h-4 w-4" />
          </button>
          {onCollapse && (
            <button
              type="button"
              onClick={onCollapse}
              className="rounded-md p-1.5 text-ink-3 transition hover:bg-hover/80 hover:text-ink"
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
          className="flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-left transition hover:bg-hover/70"
        >
          <div className="min-w-0">
            <div className="text-[10.5px] font-medium text-ink-3">工作区</div>
            <div className="truncate text-[12.5px] font-medium text-ink">
              {activeProject?.title ?? "选择工作区"}
            </div>
          </div>
          <ChevronDown
            className={`h-3.5 w-3.5 shrink-0 text-ink-3 transition-transform ${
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
                    className="flex w-full items-center justify-between gap-2 rounded-lg px-2 py-1.5 text-left text-[12.5px] text-ink transition hover:bg-chrome"
                  >
                    <span className="truncate">{p.title}</span>
                    {selected && <Check className="h-3.5 w-3.5 shrink-0 text-sunbeam-ink" />}
                  </button>
                );
              })}
            </div>
            <div className="my-1 border-t border-hairline" />
            {creatingProject ? (
              <form onSubmit={handleCreateSubmit} className="flex gap-1 p-1">
                <input
                  type="text"
                  autoFocus
                  value={newProjectTitle}
                  onChange={(e) => setNewProjectTitle(e.target.value)}
                  placeholder="工作区名称"
                  className="w-full rounded-md border border-hairline bg-paper px-2 py-1 text-[12px] text-ink focus:border-ink"
                />
                <button
                  type="submit"
                  className="shrink-0 rounded-md bg-btn px-2 py-1 text-[11px] font-medium text-btn-fg"
                >
                  新建
                </button>
              </form>
            ) : (
              <button
                type="button"
                onClick={() => setCreatingProject(true)}
                className="flex w-full items-center gap-1.5 rounded-lg px-2 py-1.5 text-[12px] text-ink-2 transition hover:bg-chrome hover:text-ink"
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
            <span className="text-[11px] font-medium text-ink-3">论文文件</span>
            <button
              type="button"
              onClick={() => {
                onOpenImport();
                closeIfOverlay();
              }}
              className="rounded p-0.5 text-ink-3 transition hover:bg-hover/80 hover:text-ink"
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
                className="w-full rounded-lg px-2 py-1.5 text-left text-[12px] text-ink-3 transition hover:bg-hover/60 hover:text-ink"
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
                        ? "bg-hover/80 font-medium text-ink"
                        : "text-ink-2 hover:bg-hover/50 hover:text-ink"
                    }`}
                  >
                    <FileText className="h-3.5 w-3.5 shrink-0 text-ink-3" />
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
            className="mt-1 flex w-full items-center justify-between gap-2 rounded-lg px-2 py-1.5 text-left text-[12.5px] text-ink-2 transition hover:bg-hover/50 hover:text-ink"
          >
            <span className="flex items-center gap-2">
              <BookOpen className="h-3.5 w-3.5 shrink-0 text-ink-3" />
              参考文献
            </span>
            <span className="font-mono-meta text-[11px] text-ink-3">{paperCount}</span>
          </button>
        </section>

        {/* Conversations */}
        <section>
          <div className="mb-1 px-2 text-[11px] font-medium text-ink-3">对话</div>
          <div className="space-y-0.5">
            {runs.length === 0 ? (
              <div className="px-2 py-1.5 text-[12px] text-ink-3">暂无记录</div>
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
                        ? "bg-hover/90 font-medium text-ink"
                        : "text-ink-2 hover:bg-hover/50 hover:text-ink"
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
      <div className="relative border-t border-hairline px-3 py-2.5">
        {showSettings && (
          <div className="surface-raised absolute right-3 bottom-12 left-3 z-20 space-y-3 rounded-xl p-3">
            <div>
              <div className="mb-1.5 text-[11px] font-medium text-ink-2">外观主题</div>
              <div
                role="radiogroup"
                aria-label="外观主题"
                className="grid grid-cols-3 gap-1 rounded-lg bg-chrome p-0.5"
              >
                {THEME_OPTIONS.map((opt) => {
                  const Icon = opt.icon;
                  const active = themePreference === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      role="radio"
                      aria-checked={active}
                      onClick={() => onSetThemePreference(opt.id)}
                      className={`inline-flex items-center justify-center gap-1 rounded-md py-1 text-[11px] font-medium transition ${
                        active ? "bg-raised text-ink shadow-xs" : "text-ink-3 hover:text-ink"
                      }`}
                    >
                      <Icon className="h-3 w-3" />
                      {opt.label}
                    </button>
                  );
                })}
              </div>
            </div>

            <div>
              <button
                type="button"
                onClick={() => {
                  setShowSettings(false);
                  onOpenModelSettings();
                }}
                className="w-full rounded-md border border-hairline bg-paper px-2.5 py-1.5 text-left text-[11.5px] font-medium text-ink transition hover:border-ink/30"
              >
                模型与网关配置（Magpie / API）…
              </button>
            </div>

            <div>
              <label className="mb-1 block text-[11px] font-medium text-ink-2">
                Ajisai Core 服务地址
              </label>
              <input
                type="text"
                value={urlDraft}
                onChange={(e) => setUrlDraft(e.target.value)}
                className="font-mono-meta mb-2 w-full rounded-md border border-hairline bg-paper px-2 py-1 text-[11px] text-ink focus:border-ink"
              />
              <div className="flex gap-1.5">
                <button
                  type="button"
                  onClick={() => {
                    onSaveApiUrl(urlDraft);
                    setShowSettings(false);
                  }}
                  className="flex-1 rounded-md bg-btn py-1 text-[11px] font-medium text-btn-fg"
                >
                  保存
                </button>
                <button
                  type="button"
                  onClick={onToggleDemoMode}
                  className="rounded-md border border-hairline bg-raised px-2 py-1 text-[11px] text-ink-2 hover:text-ink"
                >
                  {demoMode ? "连后端" : "演示模式"}
                </button>
              </div>
            </div>
          </div>
        )}

        <div className="flex items-center justify-between gap-1.5">
          <button
            type="button"
            onClick={demoMode ? onReconnect : onToggleDemoMode}
            className="flex min-w-0 items-center gap-1.5 rounded-md px-1.5 py-1 text-[11.5px] text-ink-2 transition hover:bg-hover/60 hover:text-ink"
            title={demoMode ? "点击尝试重新连接本地后端" : `已连接 ${apiBaseUrl}`}
          >
            <span
              className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                demoMode ? "bg-sunbeam" : apiOnline ? "bg-moss" : "bg-ink-3"
              }`}
            />
            <span className="truncate">
              {demoMode ? "演示模式" : apiOnline ? "本地服务在线" : "未连接服务"}
            </span>
          </button>
          <div className="flex items-center gap-0.5">
            <button
              type="button"
              onClick={onToggleTheme}
              className="rounded-md p-1.5 text-ink-3 transition hover:bg-hover/70 hover:text-ink"
              title={resolvedTheme === "dark" ? "切换浅色主题" : "切换深色主题"}
              aria-label={resolvedTheme === "dark" ? "切换浅色主题" : "切换深色主题"}
            >
              {resolvedTheme === "dark" ? (
                <Sun className="h-3.5 w-3.5" />
              ) : (
                <Moon className="h-3.5 w-3.5" />
              )}
            </button>
            <button
              type="button"
              onClick={onReconnect}
              className="rounded-md p-1.5 text-ink-3 transition hover:bg-hover/70 hover:text-ink"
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
              className="rounded-md p-1.5 text-ink-3 transition hover:bg-hover/70 hover:text-ink"
              title="设置"
              aria-label="设置"
            >
              <Settings2 className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </div>
    </aside>
  );
}
