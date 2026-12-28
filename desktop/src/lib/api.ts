import type {
  DraftDocument,
  FetchModelsResponse,
  HealthStatus,
  IngestSyncResult,
  LocalGatewayInfo,
  ModelConfig,
  PaperRecord,
  Project,
  ResearchRunResult,
  ResearchTaskRequest,
  TraceEvent,
  TraceEventType,
  UpdateModelConfigRequest,
} from "../types/ajisai.ts";

const TRACE_EVENT_TYPES: TraceEventType[] = [
  "run_started",
  "plan_created",
  "tool_called",
  "tool_succeeded",
  "tool_failed",
  "paper_ingested",
  "evaluation_completed",
  "replan_triggered",
  "workflow_completed",
  "run_completed",
  "run_failed",
  "run_cancelled",
];

function normalizeBaseUrl(url: string): string {
  return url.trim().replace(/\/+$/, "");
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      // keep status text
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export class AjisaiApiClient {
  public readonly baseUrl: string;

  constructor(baseUrl: string) {
    this.baseUrl = normalizeBaseUrl(baseUrl);
  }

  async health(timeoutMs = 2500): Promise<HealthStatus> {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), timeoutMs);
    try {
      return await requestJson<HealthStatus>(`${this.baseUrl}/health`, {
        signal: controller.signal,
      });
    } finally {
      window.clearTimeout(timer);
    }
  }

  async listProjects(): Promise<Project[]> {
    const data = await requestJson<{ projects: Project[] }>(`${this.baseUrl}/v1/projects`);
    return data.projects;
  }

  async createProject(title: string, description = ""): Promise<Project> {
    return requestJson<Project>(`${this.baseUrl}/v1/projects`, {
      method: "POST",
      body: JSON.stringify({ title, description }),
    });
  }

  async listDrafts(projectId: string): Promise<DraftDocument[]> {
    const data = await requestJson<{ drafts: DraftDocument[] }>(
      `${this.baseUrl}/v1/projects/${encodeURIComponent(projectId)}/drafts`,
    );
    return data.drafts;
  }

  async uploadDraft(
    projectId: string,
    payload: { title?: string; content: string; format?: "markdown" | "text" },
  ): Promise<{ draft: DraftDocument; sync: IngestSyncResult }> {
    return requestJson<{ draft: DraftDocument; sync: IngestSyncResult }>(
      `${this.baseUrl}/v1/projects/${encodeURIComponent(projectId)}/drafts`,
      {
        method: "POST",
        body: JSON.stringify({
          title: payload.title,
          content: payload.content,
          format: payload.format ?? "markdown",
        }),
      },
    );
  }

  async importDraftFile(
    projectId: string,
    payload: { file_path: string; title?: string },
  ): Promise<{ draft: DraftDocument; sync: IngestSyncResult }> {
    return requestJson<{ draft: DraftDocument; sync: IngestSyncResult }>(
      `${this.baseUrl}/v1/projects/${encodeURIComponent(projectId)}/drafts/import-file`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
    );
  }

  async listRuns(projectId: string): Promise<ResearchRunResult[]> {
    const data = await requestJson<{ runs: ResearchRunResult[] }>(
      `${this.baseUrl}/v1/projects/${encodeURIComponent(projectId)}/runs`,
    );
    return data.runs;
  }

  async getRun(runId: string): Promise<ResearchRunResult> {
    return requestJson<ResearchRunResult>(
      `${this.baseUrl}/v1/runs/${encodeURIComponent(runId)}`,
    );
  }

  async getRunTrace(runId: string): Promise<TraceEvent[]> {
    const data = await requestJson<{ events: TraceEvent[] }>(
      `${this.baseUrl}/v1/runs/${encodeURIComponent(runId)}/trace`,
    );
    return data.events;
  }

  async cancelRun(runId: string): Promise<ResearchRunResult> {
    return requestJson<ResearchRunResult>(
      `${this.baseUrl}/v1/runs/${encodeURIComponent(runId)}/cancel`,
      { method: "POST" },
    );
  }

  async startRun(
    projectId: string,
    req: ResearchTaskRequest,
  ): Promise<ResearchRunResult> {
    return requestJson<ResearchRunResult>(
      `${this.baseUrl}/v1/projects/${encodeURIComponent(projectId)}/runs`,
      {
        method: "POST",
        body: JSON.stringify(req),
      },
    );
  }

  async listPapers(projectId: string): Promise<PaperRecord[]> {
    const data = await requestJson<{ papers: PaperRecord[] }>(
      `${this.baseUrl}/v1/projects/${encodeURIComponent(projectId)}/papers`,
    );
    return data.papers;
  }

  async searchPapers(
    projectId: string,
    query: string,
    maxResults = 6,
  ): Promise<{ count: number; warnings: string[]; papers: PaperRecord[] }> {
    return requestJson<{ count: number; warnings: string[]; papers: PaperRecord[] }>(
      `${this.baseUrl}/v1/projects/${encodeURIComponent(projectId)}/papers/search`,
      {
        method: "POST",
        body: JSON.stringify({ query, max_results: maxResults }),
      },
    );
  }

  async ingestPaper(projectId: string, paperId: string): Promise<Record<string, unknown>> {
    return requestJson<Record<string, unknown>>(
      `${this.baseUrl}/v1/projects/${encodeURIComponent(projectId)}/papers/ingest`,
      {
        method: "POST",
        body: JSON.stringify({ paper_id: paperId }),
      },
    );
  }

  async importLocalPaperFile(
    projectId: string,
    payload: { file_path: string; title?: string },
  ): Promise<{ paper: PaperRecord; sync: IngestSyncResult }> {
    return requestJson<{ paper: PaperRecord; sync: IngestSyncResult }>(
      `${this.baseUrl}/v1/projects/${encodeURIComponent(projectId)}/papers/import-file`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
    );
  }

  getPaperFileUrl(projectId: string, paperId: string, page?: number): string {
    const hash = page && page > 0 ? `#page=${page}` : "";
    return `${this.baseUrl}/v1/projects/${encodeURIComponent(projectId)}/paper-file/${encodeURIComponent(paperId)}${hash}`;
  }

  getDraftFileUrl(projectId: string, draftId: string, page?: number): string {
    const hash = page && page > 0 ? `#page=${page}` : "";
    return `${this.baseUrl}/v1/projects/${encodeURIComponent(projectId)}/draft-file/${encodeURIComponent(draftId)}${hash}`;
  }

  async getModelConfig(): Promise<ModelConfig> {
    return requestJson<ModelConfig>(`${this.baseUrl}/v1/settings/models`);
  }

  async updateModelConfig(req: UpdateModelConfigRequest): Promise<ModelConfig> {
    return requestJson<ModelConfig>(`${this.baseUrl}/v1/settings/models`, {
      method: "PUT",
      body: JSON.stringify(req),
    });
  }

  async fetchRemoteModels(
    baseUrl: string,
    apiKey?: string | null,
  ): Promise<FetchModelsResponse> {
    return requestJson<FetchModelsResponse>(`${this.baseUrl}/v1/settings/models/fetch`, {
      method: "POST",
      body: JSON.stringify({
        base_url: baseUrl,
        api_key: apiKey === undefined ? null : apiKey,
      }),
    });
  }

  async discoverLocalGateways(): Promise<LocalGatewayInfo[]> {
    const data = await requestJson<{ gateways: LocalGatewayInfo[] }>(
      `${this.baseUrl}/v1/settings/gateways/discover`,
    );
    return data.gateways;
  }
}

function extractModelIds(body: unknown): string[] {
  const ids = new Set<string>();
  if (body && typeof body === "object") {
    const obj = body as { data?: unknown; models?: unknown };
    if (Array.isArray(obj.data)) {
      for (const item of obj.data) {
        if (item && typeof item === "object" && "id" in item && item.id) {
          ids.add(String(item.id));
        }
      }
    }
    if (Array.isArray(obj.models)) {
      for (const item of obj.models) {
        if (item && typeof item === "object" && "name" in item && item.name) {
          ids.add(String(item.name));
        }
      }
    }
  }
  return Array.from(ids).sort();
}

/** Client-side fallback probe for Magpie/Ollama when the Python backend is offline. */
export async function probeLocalGatewaysClient(): Promise<LocalGatewayInfo[]> {
  const targets: Array<Pick<LocalGatewayInfo, "id" | "name" | "base_url" | "homepage">> = [
    {
      id: "magpie",
      name: "Magpie",
      base_url: "http://127.0.0.1:3425/v1",
      homepage: "https://github.com/yetone/magpie",
    },
    {
      id: "ollama",
      name: "Ollama",
      base_url: "http://127.0.0.1:11434/v1",
      homepage: "https://ollama.com",
    },
  ];
  return Promise.all(
    targets.map(async (item) => {
      const controller = new AbortController();
      const timer = window.setTimeout(() => controller.abort(), 1200);
      try {
        const res = await fetch(`${item.base_url}/models`, { signal: controller.signal });
        if (res.ok) {
          const models = extractModelIds(await res.json());
          return { ...item, reachable: true, models, model_count: models.length };
        }
      } catch {
        // unreachable or blocked by CORS
      } finally {
        window.clearTimeout(timer);
      }
      return { ...item, reachable: false, models: [], model_count: 0 };
    }),
  );
}

export function subscribeRunEvents(
  baseUrl: string,
  runId: string,
  onEvent: (event: TraceEvent) => void,
  onError?: (err: Event) => void,
): () => void {
  const url = `${normalizeBaseUrl(baseUrl)}/v1/runs/${encodeURIComponent(runId)}/events`;
  const source = new EventSource(url);
  let closed = false;

  const handleMessage = (raw: MessageEvent<string>) => {
    try {
      const evt = JSON.parse(raw.data) as TraceEvent;
      onEvent(evt);
      if (
        evt.event_type === "run_completed" ||
        evt.event_type === "run_failed" ||
        evt.event_type === "run_cancelled"
      ) {
        closed = true;
        source.close();
      }
    } catch {
      // ignore malformed frames
    }
  };

  for (const eventType of TRACE_EVENT_TYPES) {
    source.addEventListener(eventType, handleMessage as EventListener);
  }

  source.onerror = (err) => {
    if (!closed && onError) {
      onError(err);
    }
  };

  return () => {
    closed = true;
    source.close();
  };
}
