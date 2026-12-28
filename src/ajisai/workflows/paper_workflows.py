"""Grounded paper-assistance workflows: Augment (补充), Compare (对比), Rewrite (改写)."""

from __future__ import annotations

import re
from functools import partial

from pydantic import BaseModel, Field

from ajisai.locales import DEFAULT_LOCALE, Locale, translate
from ajisai.memory.local_index import LocalIndexStore
from ajisai.memory.powercontext_bridge import MemoryRecallBundle, PowerContextBridge
from ajisai.memory.selection import comparison_evidence
from ajisai.models.agent import (
    AugmentOutput,
    AugmentSuggestion,
    CompareOutput,
    PaperComparisonRow,
    RewriteEdit,
    RewriteOutput,
    WorkflowAction,
)
from ajisai.models.domain import DraftDocument, ResolvedCitation
from ajisai.prompts.workflows import WORKFLOW_SYSTEM_PROMPTS, build_workflow_prompt
from ajisai.providers.base import ChatMessage, LLMProvider

_INLINE_CITE_RE = re.compile(r"\[cite:([^\]]+)\]")


class _AugmentLLMResult(BaseModel):
    summary: str
    suggestions: list[AugmentSuggestion] = Field(default_factory=list)


class _CompareLLMResult(BaseModel):
    summary: str
    rows: list[PaperComparisonRow] = Field(default_factory=list)
    key_differences_vs_draft: list[str] = Field(default_factory=list)


class _RewriteLLMResult(BaseModel):
    summary: str
    edits: list[RewriteEdit] = Field(default_factory=list)


def _extract_inline_citation_ids(text: str) -> list[str]:
    return [m.group(1).strip() for m in _INLINE_CITE_RE.finditer(text)]


async def _resolve_inline_and_explicit(
    local_index: LocalIndexStore,
    explicit_ids: list[str],
    *texts: str,
) -> tuple[list[ResolvedCitation], dict[str, ResolvedCitation]]:
    all_ids = list(explicit_ids)
    for txt in texts:
        all_ids.extend(_extract_inline_citation_ids(txt))
    resolved = await local_index.resolve_citations(all_ids)
    by_id = {c.source_id: c for c in resolved}
    return resolved, by_id


def _replace_inline_citations(text: str, by_id: dict[str, ResolvedCitation]) -> str:
    def _sub(match: re.Match[str]) -> str:
        sid = match.group(1).strip()
        cit = by_id.get(sid)
        return cit.formatted if cit else f"[UNVERIFIED: {sid}]"

    return _INLINE_CITE_RE.sub(_sub, text)


def _workflow_messages(
    action: WorkflowAction,
    task: str,
    draft: DraftDocument | None,
    evidence: str,
    target_section: str | None = None,
) -> list[ChatMessage]:
    return [
        ChatMessage(role="system", content=WORKFLOW_SYSTEM_PROMPTS[action]),
        ChatMessage(
            role="user",
            content=build_workflow_prompt(action, task, draft, evidence, target_section),
        ),
    ]


async def run_augment_workflow(
    *,
    llm: LLMProvider,
    local_index: LocalIndexStore,
    memory_bridge: PowerContextBridge,
    project_id: str,
    scope_id: str,
    task: str,
    draft: DraftDocument | None = None,
    target_section: str | None = None,
    recall_bundle: MemoryRecallBundle | None = None,
    locale: Locale = DEFAULT_LOCALE,
) -> AugmentOutput:
    """Identify missing literature/evidence in the user's draft and propose grounded additions."""
    text = partial(translate, locale=locale)
    bundle = recall_bundle or await memory_bridge.recall(
        project_id,
        scope_id,
        f"{task} {target_section or ''} related work gaps evidence",
        limit=14,
    )
    raw = await llm.structured_output(
        _workflow_messages("augment", task, draft, bundle.format_for_prompt(max_anchors=14), target_section),
        _AugmentLLMResult,
    )

    resolved_suggestions: list[AugmentSuggestion] = []
    md_lines = [f"# {text('report.augment')}", "", raw.summary, ""]

    for idx, sug in enumerate(raw.suggestions, start=1):
        citations, by_id = await _resolve_inline_and_explicit(
            local_index, sug.citation_ids, sug.gap_description, sug.suggested_addition
        )
        rendered_addition = _replace_inline_citations(sug.suggested_addition, by_id)
        item = sug.model_copy(
            update={
                "suggested_addition": rendered_addition,
                "citation_ids": [c.source_id for c in citations],
                "citations": citations,
            }
        )
        resolved_suggestions.append(item)
        cite_str = " ".join(c.formatted for c in citations) or text("report.no_citation")
        md_lines.extend(
            [
                f"## {idx}. {item.target_section}",
                f"- **{text('report.gap')}** {item.gap_description}",
                f"- **{text('report.addition')}** {item.suggested_addition}",
                f"- **{text('report.sources')}** {cite_str}",
                "",
            ]
        )

    return AugmentOutput(
        summary=raw.summary,
        suggestions=resolved_suggestions,
        markdown="\n".join(md_lines).strip(),
    )


async def run_compare_workflow(
    *,
    llm: LLMProvider,
    local_index: LocalIndexStore,
    memory_bridge: PowerContextBridge,
    project_id: str,
    scope_id: str,
    task: str,
    search_queries: list[str] | None = None,
    excluded_ids: frozenset[str] = frozenset(),
    draft: DraftDocument | None = None,
    paper_ids: list[str] | None = None,
    recall_bundle: MemoryRecallBundle | None = None,
    locale: Locale = DEFAULT_LOCALE,
) -> CompareOutput:
    """Generate a structured multi-paper comparison matrix including the user's draft."""
    text = partial(translate, locale=locale)
    bundle = recall_bundle or await memory_bridge.recall(
        project_id,
        scope_id,
        f"{task} problem method evaluation metrics innovations limitations comparison",
        limit=16,
        doc_ids=paper_ids,
    )
    # Apply the evidence budget before formatting the comparison prompt.
    selected_papers = (
        [
            p
            for pid in paper_ids
            if (p := await local_index.get_paper(project_id, pid)) is not None
        ]
        if paper_ids
        else await local_index.list_papers(project_id, ingested_only=True)
    )
    selected = await comparison_evidence(
        local_index,
        project_id,
        selected_papers,
        task,
        bundle.anchors,
        memory_ids=bundle.referenced_source_ids(),
        explicit_scope=bool(paper_ids),
        search_queries=search_queries,
        excluded_ids=excluded_ids,
    )
    enriched_bundle = bundle.model_copy(update={"anchors": selected})
    raw = await llm.structured_output(
        _workflow_messages("compare", task, draft, enriched_bundle.format_for_prompt(max_anchors=20)),
        _CompareLLMResult,
    )

    resolved_rows: list[PaperComparisonRow] = []
    md_lines = [
        f"# {text('report.compare')}",
        "",
        raw.summary,
        "",
        text("report.columns"),
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for row in raw.rows:
        citations, by_id = await _resolve_inline_and_explicit(
            local_index,
            row.citation_ids,
            row.research_problem,
            row.method,
            row.metrics_and_results,
            row.innovations,
            row.limitations,
        )
        clean_row = row.model_copy(
            update={
                "research_problem": _replace_inline_citations(row.research_problem, by_id),
                "method": _replace_inline_citations(row.method, by_id),
                "metrics_and_results": _replace_inline_citations(row.metrics_and_results, by_id),
                "innovations": _replace_inline_citations(row.innovations, by_id),
                "limitations": _replace_inline_citations(row.limitations, by_id),
                "citation_ids": [c.source_id for c in citations],
                "citations": citations,
            }
        )
        resolved_rows.append(clean_row)
        tag = f"**[{text('report.draft')}] {clean_row.title}**" if clean_row.is_user_draft else clean_row.title
        cite_cell = "; ".join(c.formatted for c in citations) or "-"
        cells = [
            tag,
            clean_row.research_problem,
            clean_row.method,
            clean_row.metrics_and_results,
            clean_row.innovations,
            clean_row.limitations,
            cite_cell,
        ]
        safe_cells = [c.replace("|", "\\|").replace("\n", " ") for c in cells]
        md_lines.append("| " + " | ".join(safe_cells) + " |")

    if raw.key_differences_vs_draft:
        md_lines.extend(["", f"## {text('report.differences')}"])
        for diff in raw.key_differences_vs_draft:
            md_lines.append(f"- {diff}")

    return CompareOutput(
        summary=raw.summary,
        rows=resolved_rows,
        key_differences_vs_draft=raw.key_differences_vs_draft,
        markdown="\n".join(md_lines).strip(),
    )


async def run_rewrite_workflow(
    *,
    llm: LLMProvider,
    local_index: LocalIndexStore,
    memory_bridge: PowerContextBridge,
    project_id: str,
    scope_id: str,
    task: str,
    draft: DraftDocument | None = None,
    target_section: str | None = None,
    recall_bundle: MemoryRecallBundle | None = None,
    locale: Locale = DEFAULT_LOCALE,
) -> RewriteOutput:
    """Produce grounded paragraph-level rewrite suggestions for the user's draft."""
    text = partial(translate, locale=locale)
    if draft is None:
        return RewriteOutput(
            summary=text("report.no_draft"),
            edits=[],
            markdown=f"# {text('report.rewrite')}\n\n{text('report.no_draft')}",
        )

    bundle = recall_bundle or await memory_bridge.recall(
        project_id,
        scope_id,
        f"{task} {target_section or ''} refine rewrite academic expression evidence",
        limit=14,
    )
    raw = await llm.structured_output(
        _workflow_messages("rewrite", task, draft, bundle.format_for_prompt(max_anchors=14), target_section),
        _RewriteLLMResult,
    )

    resolved_edits: list[RewriteEdit] = []
    md_lines = [f"# {text('report.rewrite')}", "", raw.summary, ""]

    for idx, edit in enumerate(raw.edits, start=1):
        citations, by_id = await _resolve_inline_and_explicit(
            local_index, edit.citation_ids, edit.rewritten_text, edit.rationale
        )
        clean_edit = edit.model_copy(
            update={
                "rewritten_text": _replace_inline_citations(edit.rewritten_text, by_id),
                "rationale": _replace_inline_citations(edit.rationale, by_id),
                "citation_ids": [c.source_id for c in citations],
                "citations": citations,
            }
        )
        resolved_edits.append(clean_edit)
        cite_str = " ".join(c.formatted for c in citations) or text("report.no_external")
        md_lines.extend(
            [
                f"## {idx}. {clean_edit.target_section}",
                f"**{text('report.original')}**\n> {clean_edit.original_excerpt}",
                "",
                f"**{text('report.suggestion')}**\n{clean_edit.rewritten_text}",
                "",
                f"- **{text('report.reason')}** {clean_edit.rationale}",
                f"- **{text('report.sources')}** {cite_str}",
                "",
            ]
        )

    return RewriteOutput(
        summary=raw.summary,
        edits=resolved_edits,
        markdown="\n".join(md_lines).strip(),
    )
