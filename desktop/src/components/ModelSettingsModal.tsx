import { useEffect, useMemo, useState } from "react";
import {
  CheckCircle2,
  ExternalLink,
  Eye,
  EyeOff,
  Loader2,
  RefreshCw,
  Search,
  Sparkles,
  X,
} from "lucide-react";
import type {
  FetchModelsResponse,
  LocalGatewayInfo,
  ModelConfig,
  UpdateModelConfigRequest,
} from "../types/ajisai.ts";

interface ModelSettingsModalProps {
  open: boolean;
  demoMode: boolean;
  modelConfig: ModelConfig;
  gateways: LocalGatewayInfo[];
  isDiscovering: boolean;
  onClose: () => void;
  onRediscover: () => Promise<void>;
  onFetchModels: (baseUrl: string, apiKey: string | null) => Promise<FetchModelsResponse>;
  onSave: (req: UpdateModelConfigRequest) => Promise<void>;
}

const PRESETS: Array<{
  id: string;
  label: string;
  provider: "openai" | "local";
  baseUrl: string;
  defaultModel?: string;
}> = [
  { id: "magpie", label: "Magpie", provider: "openai", baseUrl: "http://127.0.0.1:3425/v1" },
  { id: "openai", label: "OpenAI", provider: "openai", baseUrl: "https://api.openai.com/v1", defaultModel: "gpt-4o-mini" },
  { id: "deepseek", label: "DeepSeek", provider: "openai", baseUrl: "https://api.deepseek.com/v1", defaultModel: "deepseek-chat" },
  { id: "openrouter", label: "OpenRouter", provider: "openai", baseUrl: "https://openrouter.ai/api/v1" },
  { id: "siliconflow", label: "SiliconFlow", provider: "openai", baseUrl: "https://api.siliconflow.cn/v1" },
  { id: "ollama", label: "Ollama", provider: "local", baseUrl: "http://127.0.0.1:11434/v1" },
];

export function ModelSettingsModal({
  open,
  demoMode,
  modelConfig,
  gateways,
  isDiscovering,
  onClose,
  onRediscover,
  onFetchModels,
  onSave,
}: ModelSettingsModalProps) {
  const [provider, setProvider] = useState<"openai" | "local">(modelConfig.llm_provider);
  const [baseUrl, setBaseUrl] = useState(modelConfig.base_url);
  const [apiKey, setApiKey] = useState("");
  const [showKey, setShowKey] = useState(false);
  const [llmModel, setLlmModel] = useState(modelConfig.llm_model);
  const [embeddingModel, setEmbeddingModel] = useState(modelConfig.embedding_model);

  const [fetchedModels, setFetchedModels] = useState<string[]>([]);
  const [modelFilter, setModelFilter] = useState("");
  const [fetching, setFetching] = useState(false);
  const [fetchStatus, setFetchStatus] = useState<{ ok: boolean; text: string } | null>(null);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    if (!open) return;
    setProvider(modelConfig.llm_provider);
    setBaseUrl(modelConfig.base_url);
    setApiKey("");
    setLlmModel(modelConfig.llm_model);
    setEmbeddingModel(modelConfig.embedding_model);
    setFetchStatus(null);
    setModelFilter("");
  }, [open, modelConfig]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  const filteredModels = useMemo(() => {
    const q = modelFilter.trim().toLowerCase();
    if (!q) return fetchedModels;
    return fetchedModels.filter((m) => m.toLowerCase().includes(q));
  }, [fetchedModels, modelFilter]);

  if (!open) return null;

  const magpie = gateways.find((g) => g.id === "magpie");
  const ollama = gateways.find((g) => g.id === "ollama");

  const handleUseGateway = (gw: LocalGatewayInfo) => {
    setProvider(gw.id === "ollama" ? "local" : "openai");
    setBaseUrl(gw.base_url);
    setApiKey("");
    setFetchedModels(gw.models);
    if (gw.models.length > 0) {
      setLlmModel(gw.models[0]);
    }
    setFetchStatus({
      ok: true,
      text: `已加载 ${gw.name} 的 ${gw.models.length} 个可用模型`,
    });
  };

  const handleFetch = async () => {
    const clean = baseUrl.trim();
    if (!clean) return;
    setFetching(true);
    setFetchStatus(null);
    try {
      const res = await onFetchModels(clean, apiKey.trim() ? apiKey.trim() : null);
      if (res.ok) {
        setFetchedModels(res.models);
        if (res.models.length > 0 && !res.models.includes(llmModel)) {
          setLlmModel(res.models[0]);
        }
        setFetchStatus({
          ok: true,
          text:
            res.models.length > 0
              ? `成功拉取 ${res.models.length} 个模型`
              : "连接成功，但接口未返回模型列表",
        });
      } else {
        setFetchStatus({
          ok: false,
          text: res.error || "拉取失败，请检查 Base URL 与 API Key",
        });
      }
    } catch (err) {
      setFetchStatus({
        ok: false,
        text: err instanceof Error ? err.message : "拉取失败",
      });
    } finally {
      setFetching(false);
    }
  };

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    try {
      await onSave({
        llm_provider: provider,
        base_url: baseUrl.trim(),
        api_key: apiKey.trim() ? apiKey.trim() : null,
        llm_model: llmModel.trim(),
        embedding_model: embeddingModel.trim() || undefined,
      });
      onClose();
    } catch (err) {
      setFetchStatus({
        ok: false,
        text: err instanceof Error ? err.message : "保存失败",
      });
    } finally {
      setSaving(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-[var(--scrim)] p-4"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label="模型与网关设置"
        className="surface-raised flex max-h-[88vh] w-full max-w-[540px] flex-col overflow-hidden rounded-2xl"
      >
        {/* Header */}
        <div className="flex items-center justify-between border-b border-hairline px-5 py-3.5">
          <div>
            <h2 className="text-[15px] font-semibold text-ink">模型与网关设置</h2>
            <p className="text-[11.5px] text-ink-3">
              {demoMode
                ? "演示模式 · 配置仅本地预览，启动后端即可实时热切换"
                : "修改保存后立即热生效，并持久化至本地配置"}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-md p-1 text-ink-3 transition hover:bg-chrome hover:text-ink"
            aria-label="关闭弹窗"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Scrollable body */}
        <form onSubmit={handleSave} className="flex min-h-0 flex-1 flex-col">
          <div className="flex-1 space-y-5 overflow-y-auto px-5 py-4">
            {/* Section 1: Local Gateway Discovery (Magpie / Ollama) */}
            <section className="space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="text-[11.5px] font-semibold tracking-wide text-ink-3">
                  本地网关探测
                </span>
                <button
                  type="button"
                  disabled={isDiscovering}
                  onClick={() => void onRediscover()}
                  className="inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11.5px] text-ink-2 transition hover:bg-chrome hover:text-ink disabled:opacity-50"
                >
                  <RefreshCw className={`h-3 w-3 ${isDiscovering ? "animate-spin" : ""}`} />
                  重新探测
                </button>
              </div>

              {magpie?.reachable ? (
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-moss/30 bg-moss-tint px-3.5 py-2.5">
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5 text-[12.5px] font-semibold text-moss">
                      <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
                      检测到本地 Magpie 网关
                    </div>
                    <div className="font-mono-meta mt-0.5 text-[11px] text-ink-2">
                      {magpie.base_url} · {magpie.model_count} 个可用模型
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => handleUseGateway(magpie)}
                    className="shrink-0 rounded-lg bg-btn px-3 py-1.5 text-[11.5px] font-medium text-btn-fg transition hover:bg-btn-hover"
                  >
                    一键接入
                  </button>
                </div>
              ) : (
                <div className="rounded-xl border border-sunbeam/30 bg-sunbeam-tint px-3.5 py-2.5">
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="flex items-center gap-1.5 text-[12.5px] font-semibold text-sunbeam-ink">
                        <Sparkles className="h-3.5 w-3.5 shrink-0" />
                        推荐使用 Magpie 统一本地反代网关
                      </div>
                      <p className="mt-1 text-[11.5px] leading-relaxed text-ink-2">
                        未探测到本机 Magpie（127.0.0.1:3425）。启动 Magpie 后可汇聚订阅额度与多家 API，自动故障转移，免填 Key 一键接入。
                      </p>
                    </div>
                    <a
                      href="https://github.com/yetone/magpie"
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex shrink-0 items-center gap-1 rounded-md border border-hairline bg-raised px-2 py-1 text-[11px] font-medium text-ink transition hover:border-ink/30"
                    >
                      了解
                      <ExternalLink className="h-3 w-3" />
                    </a>
                  </div>
                </div>
              )}

              {ollama?.reachable && (
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-hairline bg-paper px-3.5 py-2">
                  <div className="min-w-0">
                    <div className="text-[12.5px] font-medium text-ink">
                      检测到本地 Ollama（{ollama.model_count} 个模型）
                    </div>
                    <div className="font-mono-meta text-[11px] text-ink-3">{ollama.base_url}</div>
                  </div>
                  <button
                    type="button"
                    onClick={() => handleUseGateway(ollama)}
                    className="shrink-0 rounded-md border border-hairline bg-raised px-2.5 py-1 text-[11.5px] font-medium text-ink transition hover:border-ink/30"
                  >
                    接入 Ollama
                  </button>
                </div>
              )}
            </section>

            {/* Section 2: Custom API + Key + Model Fetch */}
            <section className="space-y-3 border-t border-hairline pt-4">
              <div className="text-[11.5px] font-semibold tracking-wide text-ink-3">
                自定义 API 与模型选择
              </div>

              {/* Quick presets */}
              <div className="flex flex-wrap gap-1.5">
                {PRESETS.map((preset) => {
                  const active = baseUrl.trim().replace(/\/+$/, "") === preset.baseUrl;
                  return (
                    <button
                      key={preset.id}
                      type="button"
                      onClick={() => {
                        setProvider(preset.provider);
                        setBaseUrl(preset.baseUrl);
                        if (preset.defaultModel) setLlmModel(preset.defaultModel);
                        setFetchStatus(null);
                      }}
                      className={`rounded-md px-2.5 py-1 text-[11.5px] font-medium transition ${
                        active
                          ? "bg-sunbeam-tint text-sunbeam-ink ring-1 ring-sunbeam/40"
                          : "bg-chrome text-ink-2 hover:text-ink"
                      }`}
                    >
                      {preset.label}
                    </button>
                  );
                })}
              </div>

              <div>
                <label className="mb-1 block text-[11.5px] font-medium text-ink-2">
                  Base URL（OpenAI Compatible）
                </label>
                <input
                  type="text"
                  value={baseUrl}
                  onChange={(e) => setBaseUrl(e.target.value)}
                  placeholder="https://api.openai.com/v1"
                  className="font-mono-meta w-full rounded-lg border border-hairline bg-paper px-3 py-1.5 text-[12px] text-ink placeholder:text-ink-3 focus:border-ink"
                />
              </div>

              <div>
                <label className="mb-1 block text-[11.5px] font-medium text-ink-2">
                  API Key
                  {modelConfig.has_api_key && (
                    <span className="font-mono-meta ml-2 font-normal text-ink-3">
                      当前：{modelConfig.api_key_preview}
                    </span>
                  )}
                </label>
                <div className="flex gap-2">
                  <div className="relative flex-1">
                    <input
                      type={showKey ? "text" : "password"}
                      value={apiKey}
                      onChange={(e) => setApiKey(e.target.value)}
                      placeholder={
                        modelConfig.has_api_key
                          ? "留空保留现有 Key，或输入新 Key 覆盖"
                          : "本地网关可留空，云端 API 填入 sk-..."
                      }
                      className="font-mono-meta w-full rounded-lg border border-hairline bg-paper py-1.5 pr-8 pl-3 text-[12px] text-ink placeholder:text-ink-3 focus:border-ink"
                    />
                    <button
                      type="button"
                      onClick={() => setShowKey((v) => !v)}
                      className="absolute top-1/2 right-2 -translate-y-1/2 text-ink-3 hover:text-ink"
                      aria-label={showKey ? "隐藏 Key" : "显示 Key"}
                    >
                      {showKey ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
                    </button>
                  </div>
                  <button
                    type="button"
                    disabled={fetching || !baseUrl.trim()}
                    onClick={() => void handleFetch()}
                    className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-hairline bg-raised px-3 py-1.5 text-[12px] font-medium text-ink transition hover:border-ink/40 disabled:opacity-50"
                  >
                    {fetching && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                    拉取模型
                  </button>
                </div>
              </div>

              {fetchStatus && (
                <div
                  className={`rounded-lg px-3 py-1.5 text-[12px] ${
                    fetchStatus.ok ? "bg-moss-tint text-moss" : "bg-rust-tint text-rust"
                  }`}
                >
                  {fetchStatus.text}
                </div>
              )}

              {/* Searchable fetched model picker */}
              <div>
                <label className="mb-1 block text-[11.5px] font-medium text-ink-2">
                  对话模型（LLM）
                </label>
                <input
                  type="text"
                  value={llmModel}
                  onChange={(e) => setLlmModel(e.target.value)}
                  placeholder="gpt-4o-mini"
                  className="font-mono-meta w-full rounded-lg border border-hairline bg-paper px-3 py-1.5 text-[12px] text-ink placeholder:text-ink-3 focus:border-ink"
                />

                {fetchedModels.length > 0 && (
                  <div className="mt-2 rounded-lg border border-hairline bg-paper p-2">
                    {fetchedModels.length > 6 && (
                      <div className="mb-1.5 flex items-center gap-1.5 rounded-md border border-hairline bg-raised px-2 py-1">
                        <Search className="h-3 w-3 text-ink-3" />
                        <input
                          type="text"
                          value={modelFilter}
                          onChange={(e) => setModelFilter(e.target.value)}
                          placeholder="筛选已拉取的模型..."
                          className="w-full bg-transparent text-[11.5px] text-ink placeholder:text-ink-3"
                        />
                      </div>
                    )}
                    <div className="max-h-36 overflow-y-auto space-y-0.5">
                      {filteredModels.map((id) => {
                        const selected = id === llmModel;
                        return (
                          <button
                            key={id}
                            type="button"
                            onClick={() => setLlmModel(id)}
                            className={`font-mono-meta flex w-full items-center justify-between rounded-md px-2 py-1 text-left text-[11.5px] transition ${
                              selected
                                ? "bg-sunbeam-tint font-medium text-sunbeam-ink"
                                : "text-ink-2 hover:bg-chrome hover:text-ink"
                            }`}
                          >
                            <span className="truncate">{id}</span>
                            {selected && <CheckCircle2 className="h-3 w-3 shrink-0" />}
                          </button>
                        );
                      })}
                      {filteredModels.length === 0 && (
                        <div className="px-2 py-1.5 text-[11.5px] text-ink-3">无匹配模型</div>
                      )}
                    </div>
                  </div>
                )}
              </div>

              <div>
                <label className="mb-1 block text-[11.5px] font-medium text-ink-2">
                  Embedding 模型（可选）
                </label>
                <input
                  type="text"
                  value={embeddingModel}
                  onChange={(e) => setEmbeddingModel(e.target.value)}
                  placeholder="text-embedding-3-small"
                  className="font-mono-meta w-full rounded-lg border border-hairline bg-paper px-3 py-1.5 text-[12px] text-ink placeholder:text-ink-3 focus:border-ink"
                />
              </div>
            </section>
          </div>

          {/* Footer */}
          <div className="flex items-center justify-end gap-2 border-t border-hairline bg-paper px-5 py-3">
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg px-3 py-1.5 text-[12.5px] text-ink-2 transition hover:bg-chrome hover:text-ink"
            >
              取消
            </button>
            <button
              type="submit"
              disabled={saving || !baseUrl.trim() || !llmModel.trim()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-btn px-4 py-1.5 text-[12.5px] font-medium text-btn-fg transition hover:bg-btn-hover disabled:opacity-45"
            >
              {saving && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
              保存并生效
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
