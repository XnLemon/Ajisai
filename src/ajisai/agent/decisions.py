"""LLM-backed planning, paper selection, and coverage evaluation helpers for the agent loop."""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, Field

from ajisai.locales import Locale, translate
from ajisai.models.agent import (
    EvaluationResult,
    ResearchPlan,
    ResearchTaskRequest,
    SubTask,
)
from ajisai.models.domain import DraftDocument
from ajisai.prompts.agent import (
    EVALUATOR_SYSTEM_PROMPT,
    PAPER_SELECTOR_SYSTEM_PROMPT,
    PLANNER_SYSTEM_PROMPT,
    build_evaluator_prompt,
    build_paper_selector_prompt,
    build_planner_prompt,
)
from ajisai.providers.base import ChatMessage, LLMProvider

logger = logging.getLogger(__name__)


class _PaperSelection(BaseModel):
    selected_paper_ids: list[str] = Field(default_factory=list)
    rationale: str = ""


def build_bilingual_recall_query(
    task: str,
    target_section: str | None,
    search_queries: list[str],
) -> str:
    """Combine English planned queries with the task prompt so cross-lingual recall works reliably."""
    parts: list[str] = []
    for q in search_queries[:3]:
        cleaned = q.strip()
        if cleaned:
            parts.append(cleaned)
    if target_section and target_section.strip():
        parts.append(target_section.strip())
    if task.strip():
        parts.append(task.strip())
    return " ".join(parts)


async def select_papers_to_ingest(
    llm: LLMProvider,
    *,
    objective: str,
    missing_aspects: list[str],
    round_candidates: list[dict[str, Any]],
    already_ingested: set[str],
    limit: int,
    strict_llm: bool = False,
) -> list[str]:
    """Select the most relevant un-ingested candidate papers, falling back to RRF order."""
    if limit <= 0:
        return []
    unique_candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in round_candidates:
        pid = item.get("paper_id")
        if not pid or pid in already_ingested or pid in seen:
            continue
        seen.add(pid)
        unique_candidates.append(item)

    if len(unique_candidates) <= limit:
        return [c["paper_id"] for c in unique_candidates]

    valid_ids = {c["paper_id"] for c in unique_candidates}
    try:
        selection = await llm.structured_output(
            [
                ChatMessage(role="system", content=PAPER_SELECTOR_SYSTEM_PROMPT),
                ChatMessage(
                    role="user",
                    content=build_paper_selector_prompt(
                        objective=objective,
                        missing_aspects=missing_aspects,
                        candidates=unique_candidates,
                        limit=limit,
                    ),
                ),
            ],
            _PaperSelection,
        )
        picked = [pid for pid in selection.selected_paper_ids if pid in valid_ids]
        picked = list(dict.fromkeys(picked))[:limit]
        if picked:
            return picked
    except Exception as exc:
        if strict_llm:
            raise
        logger.warning("Paper selection fallback to RRF order: %s", exc)

    return [c["paper_id"] for c in unique_candidates[:limit]]


async def create_research_plan(
    llm: LLMProvider,
    request: ResearchTaskRequest,
    draft: DraftDocument | None,
    draft_summary: dict[str, Any],
    *,
    strict_llm: bool = False,
) -> ResearchPlan:
    """Generate a structured research plan, falling back to a single deterministic task."""
    messages = [
        ChatMessage(role="system", content=PLANNER_SYSTEM_PROMPT),
        ChatMessage(
            role="user",
            content=build_planner_prompt(request, draft, draft_summary),
        ),
    ]
    try:
        plan = await llm.structured_output(messages, ResearchPlan)
        if not plan.search_queries:
            plan.search_queries = [request.task]
        return plan
    except Exception as exc:
        if strict_llm:
            raise
        logger.warning("Planner structured output failed; using deterministic fallback plan: %s", exc)
        return ResearchPlan(
            objective=request.task,
            subtasks=[
                SubTask(
                    subtask_id="st_1",
                    goal=request.task,
                    queries=[request.task],
                    target_dimension="literature_review",
                )
            ],
            search_queries=[request.task],
        )


async def evaluate_coverage(
    llm: LLMProvider,
    *,
    request: ResearchTaskRequest,
    plan: ResearchPlan,
    ingested_paper_ids: list[str],
    recalled_anchors: list[dict[str, Any]],
    locale: Locale,
    ingested_papers: list[dict[str, Any]] | None = None,
    strict_llm: bool = False,
) -> EvaluationResult:
    """Evaluate evidence sufficiency across the 4-state decision model."""
    if not ingested_paper_ids and not recalled_anchors:
        return EvaluationResult(
            sufficient=False,
            status="insufficient_evidence",
            recommended_action="expand_search",
            coverage_score=0.0,
            missing_aspects=[translate("evaluation.no_papers", locale=locale)],
            rewritten_queries=[f"{request.task} survey", f"{request.task} benchmark"],
            reasoning=translate("evaluation.empty", locale=locale),
        )

    messages = [
        ChatMessage(role="system", content=EVALUATOR_SYSTEM_PROMPT),
        ChatMessage(
            role="user",
            content=build_evaluator_prompt(
                objective=plan.objective,
                aspects={s.subtask_id: s.goal for s in plan.subtasks},
                count=len(ingested_paper_ids),
                max_papers=request.max_papers,
                anchors=recalled_anchors,
                ingested_papers=ingested_papers,
            ),
        ),
    ]
    try:
        return await llm.structured_output(messages, EvaluationResult)
    except Exception as exc:
        if strict_llm:
            raise
        logger.warning("Evaluator structured output failed; using heuristic coverage check: %s", exc)
        enough = len(ingested_paper_ids) >= min(2, request.max_papers)
        return EvaluationResult(
            sufficient=enough,
            status="sufficient" if enough else "coverage_gap",
            recommended_action="stop" if enough else "expand_search",
            coverage_score=min(1.0, len(ingested_paper_ids) / max(1, request.max_papers)),
            missing_aspects=[] if enough else [translate("evaluation.more", locale=locale)],
            rewritten_queries=[] if enough else [f"{request.task} method evaluation"],
            reasoning=translate("evaluation.heuristic", locale=locale),
        )


def summarize_tool_data(tool_name: str, data: dict[str, Any]) -> dict[str, Any]:
    """Keep SSE trace payloads compact while preserving key diagnostic metrics."""
    if tool_name == "search_papers":
        return {"query": data.get("query"), "count": data.get("count", 0)}
    if tool_name == "trace_paper_references":
        return {
            "seed_paper_ids": data.get("seed_paper_ids", []),
            "count": data.get("count", 0),
        }
    if tool_name == "download_and_ingest_paper":
        return {
            "paper_id": data.get("paper_id"),
            "mode": data.get("ingested_mode"),
            "anchor_count": data.get("anchor_count", 0),
        }
    if tool_name == "recall_memory":
        return {
            "backend": data.get("backend"),
            "memory_hit_count": data.get("memory_hit_count", 0),
            "anchor_count": data.get("anchor_count", 0),
        }
    return {k: v for k, v in data.items() if k in {"found", "draft_id", "compared_count"}}
