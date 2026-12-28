import type {
  DraftDocument,
  HealthStatus,
  IngestSyncResult,
  PaperRecord,
  Project,
  ResearchRunResult,
  ResearchTaskRequest,
  TraceEvent,
  TraceEventType,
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

  getPaperFileUrl(projectId: string, paperId: string, page?: number): string {
    const hash = page && page > 0 ? `#page=${page}` : "";
    return `${this.baseUrl}/v1/projects/${encodeURIComponent(projectId)}/paper-file/${encodeURIComponent(paperId)}${hash}`;
  }

  getDraftFileUrl(projectId: string, draftId: string, page?: number): string {
    const hash = page && page > 0 ? `#page=${page}` : "";
    return `${this.baseUrl}/v1/projects/${encodeURIComponent(projectId)}/draft-file/${encodeURIComponent(draftId)}${hash}`;
  }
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
      if (evt.event_type === "run_completed" || evt.event_type === "run_failed") {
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
