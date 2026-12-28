import { useCallback, useState } from "react";
import { AjisaiApiClient, probeLocalGatewaysClient } from "../lib/api.ts";
import type {
  FetchModelsResponse,
  LocalGatewayInfo,
  ModelConfig,
  UpdateModelConfigRequest,
} from "../types/ajisai.ts";

const DEFAULT_MODEL_CONFIG: ModelConfig = {
  llm_provider: "openai",
  base_url: "https://api.openai.com/v1",
  llm_model: "gpt-4o-mini",
  embedding_provider: "openai",
  embedding_model: "text-embedding-3-small",
  has_api_key: false,
  api_key_preview: "",
};

interface UseModelGatewayOptions {
  api: AjisaiApiClient;
  demoMode: boolean;
}

export function useModelGateway({ api, demoMode }: UseModelGatewayOptions) {
  const [modelSettingsOpen, setModelSettingsOpen] = useState(false);
  const [modelConfig, setModelConfig] = useState<ModelConfig>(DEFAULT_MODEL_CONFIG);
  const [gateways, setGateways] = useState<LocalGatewayInfo[]>([]);
  const [isDiscoveringGateways, setIsDiscoveringGateways] = useState(false);
  const [magpieBannerDismissed, setMagpieBannerDismissed] = useState(false);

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

  const loadModelConfig = useCallback(() => {
    void api
      .getModelConfig()
      .then((cfg) => setModelConfig(cfg))
      .catch(() => {});
  }, [api]);

  const handleFetchModels = useCallback(
    async (baseUrl: string, apiKey: string | null): Promise<FetchModelsResponse> => {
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
    },
    [api, demoMode],
  );

  const handleSaveModelConfig = useCallback(
    async (req: UpdateModelConfigRequest) => {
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
    },
    [api, demoMode],
  );

  const handleQuickConnectMagpie = useCallback(
    async (gw: LocalGatewayInfo) => {
      const model = gw.models[0] || modelConfig.llm_model;
      await handleSaveModelConfig({
        llm_provider: "openai",
        base_url: gw.base_url,
        llm_model: model,
      });
      setMagpieBannerDismissed(true);
    },
    [handleSaveModelConfig, modelConfig.llm_model],
  );

  const magpieGateway = gateways.find((g) => g.id === "magpie" && g.reachable) ?? null;
  const usingMagpie = modelConfig.base_url.replace(/\/+$/, "") === "http://127.0.0.1:3425/v1";
  const showMagpieBanner =
    magpieGateway && !usingMagpie && !magpieBannerDismissed ? magpieGateway : null;

  return {
    modelSettingsOpen,
    setModelSettingsOpen,
    modelConfig,
    gateways,
    isDiscoveringGateways,
    showMagpieBanner,
    dismissMagpieBanner: () => setMagpieBannerDismissed(true),
    discoverGateways,
    loadModelConfig,
    handleFetchModels,
    handleSaveModelConfig,
    handleQuickConnectMagpie,
  };
}
