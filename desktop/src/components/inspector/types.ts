import type { ResolvedCitation } from "../../types/ajisai.ts";

export type InspectorMode = "paper" | "papers" | "pdf" | "thinking" | "compare" | "citation";

export interface PdfPreviewTarget {
  title: string;
  url: string;
  page?: number;
  subtitle?: string;
  externalUrl?: string | null;
  citation?: ResolvedCitation | null;
}

export interface InspectorState {
  mode: InspectorMode;
  citation?: ResolvedCitation;
  pdfTarget?: PdfPreviewTarget;
  showImport?: boolean;
  highlightSection?: string | null;
  turnId?: string | null;
}

export const TOOL_LABELS: Record<string, string> = {
  inspect_user_draft: "检查草稿",
  search_papers: "学术检索",
  get_paper_details: "获取详情",
  download_and_ingest_paper: "解析与入库",
  recall_memory: "记忆召回",
  trace_paper_references: "引文回溯",
  compare_papers: "多文献对比",
};

export function asStringArray(value: unknown): string[] {
  return Array.isArray(value) ? value.map((v) => String(v)) : [];
}
