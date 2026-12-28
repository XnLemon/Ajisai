"""Agent planning, execution trace, workflow output, and evaluation models."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from ajisai.locales import Locale
from ajisai.models.domain import ResolvedCitation, utc_now
from ajisai.models.state import ResearchState

WorkflowAction = Literal["augment", "compare", "rewrite"]

EvidenceStatus = Literal[
    "sufficient",
    "insufficient_evidence",
    "conflicting_evidence",
    "coverage_gap",
]

ReplanAction = Literal[
    "stop",
    "expand_search",
    "trace_references",
    "cross_verify",
]

TraceEventType = Literal[
    "run_started",
    "plan_created",
    "plan_updated",
    "step_started",
    "step_completed",
    "tool_called",
    "tool_succeeded",
    "tool_failed",
    "paper_ingested",
    "evaluation_completed",
    "replan_triggered",
    "steering_applied",
    "delivery_rejected",
    "context_compacted",
    "workflow_completed",
    "run_completed",
    "run_failed",
    "run_cancelled",
]


class ResearchTaskRequest(BaseModel):
    """Input payload to start an autonomous research & paper-assistance run."""

    task: str = Field(..., min_length=1, description="Research goal or question.")
    actions: list[WorkflowAction] = Field(
        default_factory=lambda: ["augment", "compare", "rewrite"],
        description="Which paper-assistance outputs to generate.",
    )
    draft_id: str | None = Field(
        default=None,
        description="Optional user draft ID in the project to augment/compare/rewrite.",
    )
    target_section: str | None = Field(
        default=None,
        description="Optional section title/hint in the user's draft to focus on.",
    )
    max_papers: int = Field(default=5, ge=1, le=20)
    max_replan_rounds: int = Field(default=2, ge=0, le=6)
    locale: Locale | None = Field(
        default=None,
        description="Optional report/fallback label locale override (defaults to server locale).",
    )
    strict_llm: bool = Field(
        default=False,
        description="When true (benchmark mode), fail loudly instead of falling back on LLM errors.",
    )
    extract_evidence: bool | None = Field(
        default=None,
        description="When true, extract structured EvidenceItem facts before synthesis workflows.",
    )
    paper_ids: list[str] | None = Field(
        default=None,
        description="Explicit authorized paper ID subset. When provided, empty lists are rejected.",
    )
    allow_discovery: bool | None = Field(
        default=None,
        description=(
            "Whether the agent may search/discover papers beyond the current project/selection. "
            "Defaults to False when `paper_ids` is specified, else True."
        ),
    )
    max_model_steps: int | None = Field(
        default=None,
        ge=1,
        le=30,
        description="Harness-only cap on primary model sampling steps per turn.",
    )
    engine: Literal["legacy", "harness"] | None = Field(
        default=None,
        description="Deprecated compatibility field; the unified native Agent Harness is always used.",
    )
    find_evidence_mode: Literal["disabled", "rank", "verify"] | None = Field(
        default=None,
        description="Harness-only maximum mode allowed for the `find_evidence` tool.",
    )
    initial_evidence_preview: bool = Field(
        default=False,
        description="Experimental toggle to supply an automatic FTS preview at turn start.",
    )


class SubTask(BaseModel):
    """A structured subtask produced by the autonomous planner."""

    subtask_id: str
    goal: str
    queries: list[str] = Field(default_factory=list)
    target_dimension: str = "general"
    status: Literal["pending", "done", "skipped"] = "pending"


class ResearchPlan(BaseModel):
    """Structured plan driving search, ingestion, evaluation, and workflows."""

    objective: str
    draft_gaps_hypothesized: list[str] = Field(default_factory=list)
    subtasks: list[SubTask] = Field(default_factory=list)
    search_queries: list[str] = Field(default_factory=list)
    stop_criteria: str = "At least 3 relevant papers ingested with grounded evidence."
    revision: int = 1


class EvaluationResult(BaseModel):
    """Self-evaluation judgment deciding whether to stop, expand search, trace refs, or cross-verify."""

    sufficient: bool
    aspect_sources: dict[str, list[str]] = Field(default_factory=dict)
    status: EvidenceStatus | None = None
    recommended_action: ReplanAction | None = None
    coverage_score: float = Field(ge=0.0, le=1.0)
    missing_aspects: list[str] = Field(default_factory=list)
    conflicts_detected: list[str] = Field(default_factory=list)
    rewritten_queries: list[str] = Field(default_factory=list)
    seed_paper_ids: list[str] = Field(default_factory=list)
    reasoning: str = ""

    @model_validator(mode="after")
    def _normalize_decision(self) -> EvaluationResult:
        if self.status is None:
            if self.sufficient:
                self.status = "sufficient"
            elif self.conflicts_detected:
                self.status = "conflicting_evidence"
            elif self.missing_aspects:
                self.status = "coverage_gap"
            else:
                self.status = "insufficient_evidence"
        if self.recommended_action is None:
            if self.sufficient or self.status == "sufficient":
                self.recommended_action = "stop"
            elif self.status == "conflicting_evidence":
                self.recommended_action = "cross_verify"
            elif self.seed_paper_ids:
                self.recommended_action = "trace_references"
            else:
                self.recommended_action = "expand_search"
        return self


class EvidenceItem(BaseModel):
    """A structured verbatim fact extracted from a verified SourceAnchor."""

    source_id: str
    quote: str = ""
    extracted_fact: str
    relevant_aspect: str = ""
    qualifier: str = ""
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class RoundDecision(BaseModel):
    """Auditable per-round decision record quantifying marginal evidence gain."""

    round_index: int
    status: EvidenceStatus
    action: ReplanAction
    coverage_score: float = Field(ge=0.0, le=1.0)
    papers_before: int = 0
    papers_after: int = 0
    anchors_before: int = 0
    anchors_after: int = 0
    new_papers_delta: int = 0
    new_anchors_delta: int = 0
    missing_aspects: list[str] = Field(default_factory=list)
    conflicts_detected: list[str] = Field(default_factory=list)
    rewritten_queries: list[str] = Field(default_factory=list)
    seed_paper_ids: list[str] = Field(default_factory=list)
    reasoning: str = ""


class TraceEvent(BaseModel):
    """Structured observability event persisted to SQLite and streamed via SSE."""

    event_id: str
    run_id: str
    project_id: str
    seq: int
    event_type: TraceEventType
    timestamp: datetime = Field(default_factory=utc_now)
    payload: dict[str, Any] = Field(default_factory=dict)


class AugmentSuggestion(BaseModel):
    """A concrete literature/evidence supplementation item for the user's draft."""

    target_section: str
    gap_description: str
    suggested_addition: str
    recommended_papers: list[str] = Field(default_factory=list)
    citation_ids: list[str] = Field(default_factory=list)
    citations: list[ResolvedCitation] = Field(default_factory=list)


class AugmentOutput(BaseModel):
    """Output of the `augment` (补充) workflow."""

    summary: str
    suggestions: list[AugmentSuggestion] = Field(default_factory=list)
    markdown: str = ""


class PaperComparisonRow(BaseModel):
    """Structured comparison entry for either the user's draft or a reference paper."""

    doc_id: str
    title: str
    is_user_draft: bool = False
    research_problem: str
    method: str
    metrics_and_results: str
    innovations: str
    limitations: str
    citation_ids: list[str] = Field(default_factory=list)
    citations: list[ResolvedCitation] = Field(default_factory=list)


class CompareOutput(BaseModel):
    """Output of the `compare` (对比) workflow."""

    summary: str
    rows: list[PaperComparisonRow] = Field(default_factory=list)
    key_differences_vs_draft: list[str] = Field(default_factory=list)
    markdown: str = ""


class RewriteEdit(BaseModel):
    """A grounded paragraph-level rewrite suggestion for the user's draft."""

    target_section: str
    original_excerpt: str
    rewritten_text: str
    rationale: str
    citation_ids: list[str] = Field(default_factory=list)
    citations: list[ResolvedCitation] = Field(default_factory=list)


class RewriteOutput(BaseModel):
    """Output of the `rewrite` (改写) workflow."""

    summary: str
    edits: list[RewriteEdit] = Field(default_factory=list)
    markdown: str = ""


class RunMetrics(BaseModel):
    """Quantitative metrics captured per run for observability & thesis evaluation."""

    total_tool_calls: int = 0
    successful_tool_calls: int = 0
    failed_tool_calls: int = 0
    tool_accuracy: float = 0.0
    replan_count: int = 0
    evidence_replan_count: int = 0
    papers_found: int = 0
    papers_ingested: int = 0
    total_citations: int = 0
    verified_citations: int = 0
    traceability_rate: float = 0.0
    memory_backend: str = "powercontext"
    duration_ms: int = 0
    llm_ms: int = 0
    search_io_ms: int = 0
    pdf_ingest_ms: int = 0
    memory_ms: int = 0
    replan_new_papers: int = 0
    replan_new_anchors: int = 0
    model_requests: int = 0
    logical_llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    unknown_usage_calls: int = 0
    sub_tool_calls: int = 0
    verify_rounds_used: int = 0
    round_decisions: list[RoundDecision] = Field(default_factory=list)


class ResearchRunResult(BaseModel):
    """Complete persisted output of a research run."""

    run_id: str
    project_id: str
    draft_id: str | None = None
    task: str
    actions: list[WorkflowAction] = Field(default_factory=list)
    status: Literal["running", "completed", "failed", "cancelled"] = "running"
    plan: ResearchPlan | None = None
    papers_used: list[str] = Field(default_factory=list)
    answer: str | None = None
    augment: AugmentOutput | None = None
    compare: CompareOutput | None = None
    rewrite: RewriteOutput | None = None
    citations: list[ResolvedCitation] = Field(default_factory=list)
    metrics: RunMetrics = Field(default_factory=RunMetrics)
    research_state: ResearchState | None = None
    engine_used: Literal["legacy", "harness"] = "harness"
    stop_reason: str = ""
    error: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    completed_at: datetime | None = None
