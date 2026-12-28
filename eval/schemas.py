"""Shared Pydantic schemas for Ajisai evaluation benchmarks and reports."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from ajisai.models.domain import utc_now

EvalArm = Literal["naive_rag", "fixed_pipeline", "ajisai_agent"]
AblationStage = Literal[
    "single_query",
    "multi_query_rrf",
    "plus_rerank",
    "plus_replan",
    "plus_extraction",
    "conditional_replan",
    "plus_memory",
]
ArmName = EvalArm | AblationStage
SuiteName = Literal["citeme", "qasper", "peerqa", "scholarqa", "ablation"]
ScholarQASubset = Literal["cs", "multi", "both"]


class ALCEClaimCheck(BaseModel):
    """Per-claim entailment judgment for ALCE citation precision & recall."""

    claim: str
    has_citation: bool = False
    citation_ids: list[str] = Field(default_factory=list)
    supported_by_anchors: bool = False
    reason: str = ""


class ALCEJudgeOutput(BaseModel):
    """Structured LLM-as-a-judge output for ALCE citation attribution metrics."""

    claims: list[ALCEClaimCheck] = Field(default_factory=list)


class ALCEScores(BaseModel):
    """Aggregated ALCE citation grounding metrics for one generated answer/report."""

    total_claims: int = 0
    cited_claims: int = 0
    supported_claims: int = 0
    citation_precision: float = 0.0
    citation_recall: float = 0.0
    anchor_verification_rate: float = 0.0


class RubricCriterionCheck(BaseModel):
    """Per-criterion judgment for ScholarQA-CS weighted rubric coverage."""

    criterion: str
    covered: bool = False
    score: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str = ""


class RubricJudgeOutput(BaseModel):
    """Structured LLM-as-a-judge output for rubric evaluation."""

    checks: list[RubricCriterionCheck] = Field(default_factory=list)


class ReferenceAlignmentOutput(BaseModel):
    """Structured LLM-as-a-judge output comparing a synthesis against an expert reference answer."""

    coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    factual_consistency: float = Field(default=0.0, ge=0.0, le=1.0)
    citation_support: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str = ""


class CaseResult(BaseModel):
    """Outcome of evaluating one dataset item under one system arm."""

    case_id: str
    arm: ArmName
    completed: bool = True
    metrics: dict[str, float] = Field(default_factory=dict)
    duration_ms: int = 0
    tool_calls: int = 0
    successful_tool_calls: int = 0
    replan_count: int = 0
    error: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class ArmSummary(BaseModel):
    """Mean aggregated metrics for one system arm across a benchmark suite."""

    arm: ArmName
    case_count: int = 0
    completion_rate: float = 0.0
    tool_accuracy: float = 0.0
    avg_duration_ms: float = 0.0
    avg_replan_count: float = 0.0
    metrics: dict[str, float] = Field(default_factory=dict)


class SuiteReport(BaseModel):
    """Serializable benchmark report consumed directly by `eval.plotting`."""

    suite: SuiteName
    dataset_source: str
    model_name: str
    arms: list[ArmName]
    case_count: int
    created_at: datetime = Field(default_factory=utc_now)
    summaries: dict[ArmName, ArmSummary] = Field(default_factory=dict)
    cases: list[CaseResult] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
