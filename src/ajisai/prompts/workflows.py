"""Instructions for paper assistance and the shared draft context."""

from ajisai.models.agent import WorkflowAction
from ajisai.models.domain import DraftDocument
from ajisai.prompts.common import GROUNDING_RULES

# Each suggestion links a gap in the draft to supporting literature.
AUGMENT_SYSTEM_PROMPT = f"""You are an academic research co-author performing grounded literature supplementation (补充).
{GROUNDING_RULES}
Give citations for every suggestion. Optionally cite inline as `[cite:<source_id>]`.
Match the language of the user's task (Chinese if task is in Chinese, else English)."""

# Citations belong to the whole comparison row, including the draft row when present.
COMPARE_SYSTEM_PROMPT = f"""You are an academic reviewer building a structured multi-paper comparison (对比).
{GROUNDING_RULES}
Include a row with `is_user_draft=true` for the user's draft if provided, plus one row per key reference paper.
Cover all 5 dimensions accurately: research_problem, method, metrics_and_results, innovations, limitations.
If a dimension is absent from provided anchors, state 'Not reported in retrieved sections'.
Give citations for every row. Match the language of the user's task."""

# Keep the original passage verbatim so the reader can compare it with the proposed edit.
REWRITE_SYSTEM_PROMPT = f"""You are a rigorous academic editor performing grounded manuscript rewriting (改写).
{GROUNDING_RULES}
Quote the exact `original_excerpt` from the user's draft before proposing `rewritten_text`.
Strengthen academic rigor, positioning against prior work, and clarity. Cite inline via `[cite:<source_id>]`.
Match the language of the user's draft/task."""

# Keep these keys in sync with WorkflowAction in models/agent.py.
WORKFLOW_SYSTEM_PROMPTS = {
    "augment": AUGMENT_SYSTEM_PROMPT,
    "compare": COMPARE_SYSTEM_PROMPT,
    "rewrite": REWRITE_SYSTEM_PROMPT,
}


def build_workflow_prompt(
    action: WorkflowAction,
    task: str,
    draft: DraftDocument | None,
    evidence: str,
    target_section: str | None = None,
) -> str:
    """Build the user message shared by the three writing workflows.

    evidence is the formatted recall bundle. target_section narrows the draft
    excerpts by title without filtering the retrieved sources.
    """
    header = f"Research Task: {task}"
    if action != "compare":
        default = "Highest-impact sections" if action == "rewrite" else "All relevant sections"
        header += f"\nTarget Section Focus: {target_section or default}"

    blocks = [header]
    if draft is None:
        blocks.append("(No user draft uploaded. Provide general grounded literature guidance.)")
    else:
        blocks.append(f"# User Draft: {draft.title} (draft_id={draft.draft_id})")
        sections = draft.sections
        if target_section:
            needle = target_section.lower().strip()
            # A section hint may use a different title. Keep the original outline on a miss.
            sections = [s for s in sections if needle in s.title.lower()] or sections
        # Apply both limits after filtering so later sections can still be selected.
        for section in sections[:12]:
            blocks.append(f"## {section.title} (p.{section.page_start})\n{section.text[:2500]}")

    blocks.append(evidence)
    return "\n\n".join(blocks)
