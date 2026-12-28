"""Deterministic adaptive retrieval and memory routing policies."""

from __future__ import annotations

from ajisai.models.agent import ResearchTaskRequest
from ajisai.models.state import MemoryPolicy, RetrievalPolicy

__all__ = [
    "MemoryPolicy",
    "RetrievalPolicy",
    "route_memory_policy",
    "route_retrieval_policy",
]


def route_memory_policy(
    request: ResearchTaskRequest,
    *,
    has_prior_runs: bool,
    paper_count: int,
) -> MemoryPolicy:
    """Select how PowerContext scoped memory participates for the current research task."""
    # The desktop enables all outputs by default. A paper budget is not a scope.
    if request.actions == ["compare"] or paper_count > 1:
        return MemoryPolicy(
            scenario="multi_paper_research",
            use_for_planning=True,
            use_for_retrieval=True,
            use_for_generation=True,
            persist_findings=True,
        )
    if has_prior_runs:
        return MemoryPolicy(
            scenario="workspace_followup",
            use_for_planning=True,
            use_for_retrieval=True,
            use_for_generation=False,
            persist_findings=True,
        )
    return MemoryPolicy(
        scenario="single_paper_first_turn",
        use_for_planning=False,
        use_for_retrieval=False,
        use_for_generation=False,
        persist_findings=True,
    )


def route_retrieval_policy(
    query: str,
    *,
    multi_paper: bool = False,
    top_k: int = 5,
    explicit_extract: bool | None = None,
    pool_k_override: int | None = None,
    max_preview_chars: int = 1400,
    retrieval_prior_guard: bool = True,
    evidence_replan: bool = True,
    replan_acceptance_gate: bool = True,
) -> RetrievalPolicy:
    """Select adaptive retrieval parameters while preserving expansion and reranking."""
    del query  # Reserved for future task-complexity heuristics; kept explicit for callers.
    effective_pool_k = (
        pool_k_override if pool_k_override is not None else max(10, top_k * 2)
    )
    effective_extract = explicit_extract if explicit_extract is not None else multi_paper
    return RetrievalPolicy(
        profile="multi_paper_synthesis" if multi_paper else "single_paper_qa",
        top_k=top_k,
        pool_k=effective_pool_k,
        max_preview_chars=max_preview_chars,
        expand_queries=True,
        rerank=True,
        retrieval_prior_guard=retrieval_prior_guard,
        evidence_replan=evidence_replan,
        replan_acceptance_gate=replan_acceptance_gate,
        extract_evidence=effective_extract,
    )
