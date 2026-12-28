export type WorkflowAction = "augment" | "compare" | "rewrite";

export type TraceEventType =
  | "run_started"
  | "plan_created"
  | "tool_called"
  | "tool_succeeded"
  | "tool_failed"
  | "paper_ingested"
  | "evaluation_completed"
  | "replan_triggered"
  | "workflow_completed"
  | "run_completed"
  | "run_failed"
  | "run_cancelled";

export interface HealthStatus {
  status: string;
  llm_provider: string;
  llm_model: string;
  embedding_provider: string;
  embedding_model: string;
  db_path: string;
  powercontext: {
    reachable: boolean;
    base_url: string;
    error?: string | null;
  };
}

export interface Project {
  project_id: string;
  title: string;
  description: string;
  scope_id: string;
  created_at: string;
  updated_at: string;
}

export interface DraftSection {
  section_id: string;
  title: string;
  level: number;
  page_start: number;
  page_end: number;
  text: string;
  order_index: number;
}

export interface DraftDocument {
  draft_id: string;
  project_id: string;
  title: string;
  source_path: string | null;
  format: "markdown" | "pdf" | "text";
  raw_text: string;
  sections: DraftSection[];
  created_at: string;
  updated_at: string;
}

export interface IngestSyncResult {
  backend: string;
  total_anchors: number;
  synced_count: number;
  warning?: string | null;
}

export interface ResolvedCitation {
  source_id: string;
  doc_id: string;
  doc_title: string;
  section_path: string;
  page_start: number;
  page_end: number;
  bbox?: number[] | null;
  excerpt: string;
  verified: boolean;
  formatted: string;
}

export interface SubTask {
  subtask_id: string;
  goal: string;
  queries: string[];
  target_dimension: string;
  status: "pending" | "done" | "skipped";
}

export interface ResearchPlan {
  objective: string;
  draft_gaps_hypothesized: string[];
  subtasks: SubTask[];
  search_queries: string[];
  stop_criteria: string;
  revision: number;
}

export interface TraceEvent {
  event_id: string;
  run_id: string;
  project_id: string;
  seq: number;
  event_type: TraceEventType;
  timestamp: string;
  payload: Record<string, unknown>;
}

export interface AugmentSuggestion {
  target_section: string;
  gap_description: string;
  suggested_addition: string;
  recommended_papers: string[];
  citation_ids: string[];
  citations: ResolvedCitation[];
}

export interface AugmentOutput {
  summary: string;
  suggestions: AugmentSuggestion[];
  markdown: string;
}

export interface PaperComparisonRow {
  doc_id: string;
  title: string;
  is_user_draft: boolean;
  research_problem: string;
  method: string;
  metrics_and_results: string;
  innovations: string;
  limitations: string;
  citation_ids: string[];
  citations: ResolvedCitation[];
}

export interface CompareOutput {
  summary: string;
  rows: PaperComparisonRow[];
  key_differences_vs_draft: string[];
  markdown: string;
}

export interface RewriteEdit {
  target_section: string;
  original_excerpt: string;
  rewritten_text: string;
  rationale: string;
  citation_ids: string[];
  citations: ResolvedCitation[];
}

export interface RewriteOutput {
  summary: string;
  edits: RewriteEdit[];
  markdown: string;
}

export interface RunMetrics {
  total_tool_calls: number;
  successful_tool_calls: number;
  failed_tool_calls: number;
  tool_accuracy: number;
  replan_count: number;
  papers_found: number;
  papers_ingested: number;
  total_citations: number;
  verified_citations: number;
  traceability_rate: number;
  memory_backend: string;
  duration_ms: number;
  llm_ms?: number;
  search_io_ms?: number;
  pdf_ingest_ms?: number;
  memory_ms?: number;
  replan_new_papers?: number;
  replan_new_anchors?: number;
}

export interface ResearchRunResult {
  run_id: string;
  project_id: string;
  draft_id: string | null;
  task: string;
  actions: WorkflowAction[];
  status: "running" | "completed" | "failed" | "cancelled";
  plan: ResearchPlan | null;
  papers_used: string[];
  augment: AugmentOutput | null;
  compare: CompareOutput | null;
  rewrite: RewriteOutput | null;
  citations: ResolvedCitation[];
  metrics: RunMetrics;
  error: string | null;
  created_at: string;
  completed_at: string | null;
}

export interface ResearchTaskRequest {
  task: string;
  actions: WorkflowAction[];
  draft_id?: string | null;
  target_section?: string | null;
  max_papers?: number;
  max_replan_rounds?: number;
  locale?: "zh-CN" | "en-US";
  extract_evidence?: boolean;
}

export interface PaperRecord {
  paper_id: string;
  title: string;
  authors: string[];
  year: number | null;
  venue: string | null;
  abstract: string;
  url: string | null;
  pdf_url: string | null;
  citation_count: number | null;
  source_provider: string;
  local_pdf_path: string | null;
  ingested: boolean;
  anchor_count: number;
}

export interface ChatTurn {
  turn_id: string;
  task: string;
  focused_section: string | null;
  run: ResearchRunResult | null;
  events: TraceEvent[];
  status: "running" | "completed" | "failed" | "cancelled";
  error?: string | null;
}

export interface ModelConfig {
  llm_provider: "openai" | "local";
  base_url: string;
  llm_model: string;
  embedding_provider: "openai" | "local";
  embedding_model: string;
  has_api_key: boolean;
  api_key_preview: string;
}

export interface UpdateModelConfigRequest {
  llm_provider?: "openai" | "local";
  base_url?: string;
  api_key?: string | null;
  llm_model?: string;
  embedding_provider?: "openai" | "local";
  embedding_model?: string;
}

export interface FetchModelsResponse {
  ok: boolean;
  base_url: string;
  models: string[];
  error?: string | null;
}

export interface LocalGatewayInfo {
  id: "magpie" | "ollama";
  name: string;
  base_url: string;
  homepage: string;
  reachable: boolean;
  models: string[];
  model_count: number;
}
