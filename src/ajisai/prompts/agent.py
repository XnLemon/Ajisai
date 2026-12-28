"""Research planning and coverage evaluation."""

from typing import Any

from ajisai.models.agent import ResearchTaskRequest
from ajisai.models.domain import DraftDocument

# The planner proposes subtasks and initial search queries. The orchestrator executes them.
PLANNER_SYSTEM_PROMPT = """You are an autonomous academic research planner.
Decompose the user's task (and optional draft paper) into 2-4 focused subtasks and 2-3 high-precision English academic search queries suitable for arXiv and OpenAlex."""

# The orchestrator uses the coverage verdict to stop or retry with the proposed queries.
EVALUATOR_SYSTEM_PROMPT = """Evaluate whether the recalled literature anchors sufficiently cover the research objective to support grounded augmentation, comparison, and rewriting.
If coverage is insufficient, propose 1-2 sharper rewritten English search queries."""


def build_planner_prompt(
    request: ResearchTaskRequest,
    draft: DraftDocument | None,
    draft_summary: dict[str, Any],
) -> str:
    """Build the planning input from the task and a short preview of the active draft.

    Use the draft inspection tool's summary only when the full draft is unavailable.
    """
    context = ""
    if draft:
        # Limit the outline and preview independently so long drafts leave room for the task.
        titles = ", ".join(section.title for section in draft.sections[:12])
        context = (
            f"User Draft Title: {draft.title}\n"
            f"Draft Sections: {titles}\n"
            f"Draft Preview: {draft.raw_text[:1500]}\n"
        )
    elif draft_summary:
        context = f"{draft_summary}\n"
    return (
        f"Task: {request.task}\n"
        f"Requested Actions: {request.actions}\n"
        f"Target Section: {request.target_section or 'Any'}\n"
        f"{context}"
    )


def build_evaluator_prompt(
    *, objective: str, count: int, max_papers: int, anchors: list[dict[str, Any]]
) -> str:
    """Ask whether the retrieved evidence covers the research objective.

    count is the number of papers ingested in this run. max_papers is the run's
    upper limit. A single paper can contribute several evidence anchors.
    """
    lines = [
        f"Objective: {objective}",
        f"Ingested Paper Count: {count} (target up to {max_papers})",
        "Recalled Evidence Anchors:",
    ]
    # Preserve retrieval order and show only short excerpts for this coverage check.
    for anchor in anchors[:10]:
        lines.append(
            f"- [{anchor['source_id']}] {anchor['doc_title']} "
            f"(§{anchor['section_path']}, p.{anchor['page_start']}): {anchor['excerpt'][:180]}"
        )
    return "\n".join(lines) + "\n"
