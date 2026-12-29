"""Validated structured deliverable staging tools (`submit_augment`, `submit_compare`, `submit_rewrite`)."""

from __future__ import annotations

import re
from typing import Any

from ajisai.locales import Locale
from ajisai.models.agent import (
    AugmentOutput,
    AugmentSuggestion,
    CompareOutput,
    PaperComparisonRow,
    RewriteEdit,
    RewriteOutput,
)
from ajisai.models.domain import ResolvedCitation
from ajisai.prompts.tools import TOOL_DESCRIPTIONS
from ajisai.tools.registry import ControlledTool, ToolContext
from ajisai.workflows.rendering import (
    extract_inline_citation_ids,
    render_augment_markdown,
    render_compare_markdown,
    render_rewrite_markdown,
    replace_inline_citations,
)

_WS_RE = re.compile(r"\s+")


def _norm_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


async def validate_and_resolve_citations(
    ctx: ToolContext,
    explicit_ids: list[str],
    *texts: str,
    expected_doc_id: str | None = None,
    enforce_visibility: bool = True,
) -> tuple[list[ResolvedCitation], dict[str, ResolvedCitation]]:
    """Verify every cited handle/source_id exists in project, is authorized, was seen, and matches doc_id."""
    raw_tokens = list(
        dict.fromkeys(
            [*(s.strip() for s in explicit_ids if s.strip()), *extract_inline_citation_ids(*texts)]
        )
    )
    if not raw_tokens:
        return [], {}

    canonical_by_token: dict[str, str] = {}
    all_ids: list[str] = []
    seen_canonical: set[str] = set()
    for raw in raw_tokens:
        canonical = ctx.resolve_source_id(raw)
        if not canonical:
            continue
        canonical_by_token[raw] = canonical
        if canonical not in seen_canonical:
            seen_canonical.add(canonical)
            all_ids.append(canonical)
    if not all_ids:
        return [], {}

    anchor_map = await ctx.local_index.get_anchors_by_ids(all_ids)
    errors: list[str] = []
    for sid in all_ids:
        anchor = anchor_map.get(sid)
        if anchor is None or anchor.project_id != ctx.project_id:
            errors.append(f"unverified citation `{sid}` (not found in this project)")
            continue
        if (
            anchor.kind == "paper"
            and ctx.allowed_paper_ids is not None
            and anchor.doc_id not in ctx.allowed_paper_ids
        ):
            errors.append(
                f"out-of-scope citation `{sid}` (paper `{anchor.doc_id}` is not authorized)"
            )
            continue
        if enforce_visibility and sid not in ctx.visible_source_ids:
            errors.append(f"unseen citation `{sid}` (read or retrieve this passage first)")
            continue
        if expected_doc_id and anchor.doc_id != expected_doc_id:
            errors.append(
                f"cross-document citation mismatch: `{sid}` belongs to `{anchor.doc_id}`, expected `{expected_doc_id}`"
            )
    if errors:
        raise ValueError("Citation validation failed: " + "; ".join(errors))

    resolved = await ctx.local_index.resolve_citations(all_ids)
    by_id: dict[str, ResolvedCitation] = {}
    for cit in resolved:
        by_id[cit.source_id] = cit
        alias = ctx.source_to_alias.get(cit.source_id)
        if alias:
            by_id[alias] = cit
            by_id[alias.lower()] = cit
    for raw, canonical in canonical_by_token.items():
        cit = by_id.get(canonical)
        if cit is not None:
            by_id[raw] = cit
    return resolved, by_id


def _active_locale(ctx: ToolContext) -> Locale:
    return ctx.artifacts.locale


class SubmitAugmentTool(ControlledTool):
    """Validate and stage AugmentOutput suggestions."""

    name = "submit_augment"
    description = TOOL_DESCRIPTIONS[name]
    read_only = False
    parameters = {
        "type": "object",
        "properties": {
            "summary": {"type": "string"},
            "suggestions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "target_section": {"type": "string"},
                        "gap_description": {"type": "string"},
                        "suggested_addition": {"type": "string"},
                        "recommended_papers": {"type": "array", "items": {"type": "string"}},
                        "citation_ids": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["target_section", "gap_description", "suggested_addition"],
                },
            },
        },
        "required": ["summary", "suggestions"],
    }

    async def execute(self, ctx: ToolContext, **kwargs: Any) -> dict[str, Any]:
        summary = str(kwargs.get("summary") or "").strip()
        raw_suggestions = kwargs.get("suggestions") or []
        if not summary:
            raise ValueError("`summary` must be non-empty.")
        if not isinstance(raw_suggestions, list) or not raw_suggestions:
            raise ValueError("`suggestions` must contain at least one item.")

        _, sum_by_id = await validate_and_resolve_citations(ctx, [], summary)
        rendered_summary = replace_inline_citations(summary, sum_by_id)

        resolved_suggestions: list[AugmentSuggestion] = []
        for raw in raw_suggestions:
            sug = AugmentSuggestion.model_validate(raw)
            citations, by_id = await validate_and_resolve_citations(
                ctx, sug.citation_ids, sug.gap_description, sug.suggested_addition
            )
            item = sug.model_copy(
                update={
                    "gap_description": replace_inline_citations(sug.gap_description, by_id),
                    "suggested_addition": replace_inline_citations(sug.suggested_addition, by_id),
                    "citation_ids": [c.source_id for c in citations],
                    "citations": citations,
                }
            )
            resolved_suggestions.append(item)

        out = AugmentOutput(
            summary=rendered_summary,
            suggestions=resolved_suggestions,
            markdown=render_augment_markdown(
                rendered_summary, resolved_suggestions, locale=_active_locale(ctx)
            ),
        )
        ctx.staged_deliverables["augment"] = out
        return {
            "staged": "augment",
            "suggestion_count": len(resolved_suggestions),
            "citation_count": sum(len(s.citations) for s in resolved_suggestions),
        }


class SubmitCompareTool(ControlledTool):
    """Validate and stage CompareOutput rows with strict per-doc and draft citation matching."""

    name = "submit_compare"
    description = TOOL_DESCRIPTIONS[name]
    read_only = False
    parameters = {
        "type": "object",
        "properties": {
            "summary": {"type": "string"},
            "rows": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "doc_id": {"type": "string"},
                        "title": {"type": "string"},
                        "is_user_draft": {"type": "boolean", "default": False},
                        "research_problem": {"type": "string"},
                        "method": {"type": "string"},
                        "metrics_and_results": {"type": "string"},
                        "innovations": {"type": "string"},
                        "limitations": {"type": "string"},
                        "citation_ids": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": [
                        "doc_id",
                        "title",
                        "research_problem",
                        "method",
                        "metrics_and_results",
                        "innovations",
                        "limitations",
                    ],
                },
            },
            "key_differences_vs_draft": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["summary", "rows"],
    }

    async def execute(self, ctx: ToolContext, **kwargs: Any) -> dict[str, Any]:
        summary = str(kwargs.get("summary") or "").strip()
        raw_rows = kwargs.get("rows") or []
        raw_diffs = [
            str(d).strip() for d in (kwargs.get("key_differences_vs_draft") or []) if str(d).strip()
        ]
        if not summary:
            raise ValueError("`summary` must be non-empty.")
        if not isinstance(raw_rows, list) or not raw_rows:
            raise ValueError("`rows` must contain at least one comparison row.")

        _, sum_by_id = await validate_and_resolve_citations(ctx, [], summary, *raw_diffs)
        rendered_summary = replace_inline_citations(summary, sum_by_id)
        key_diffs = [replace_inline_citations(d, sum_by_id) for d in raw_diffs]

        seen_draft_row = False
        resolved_rows: list[PaperComparisonRow] = []
        for raw in raw_rows:
            row = PaperComparisonRow.model_validate(raw)
            if row.is_user_draft:
                if seen_draft_row:
                    raise ValueError("Only one row may set `is_user_draft=true`.")
                if ctx.draft_id is None or row.doc_id != ctx.draft_id:
                    raise ValueError(
                        f"Draft row doc_id `{row.doc_id}` does not match active project draft `{ctx.draft_id}`."
                    )
                seen_draft_row = True
                expected_doc_id = ctx.draft_id
            else:
                if ctx.allowed_paper_ids is not None and row.doc_id not in ctx.allowed_paper_ids:
                    raise ValueError(
                        f"Comparison row doc_id `{row.doc_id}` is outside authorized paper scope."
                    )
                if ctx.allowed_paper_ids is None:
                    paper = await ctx.local_index.get_paper(ctx.project_id, row.doc_id)
                    if paper is None:
                        raise ValueError(
                            f"Comparison row doc_id `{row.doc_id}` was not found in this project."
                        )
                expected_doc_id = row.doc_id

            citations, by_id = await validate_and_resolve_citations(
                ctx,
                row.citation_ids,
                row.research_problem,
                row.method,
                row.metrics_and_results,
                row.innovations,
                row.limitations,
                expected_doc_id=expected_doc_id,
            )
            clean_row = row.model_copy(
                update={
                    "research_problem": replace_inline_citations(row.research_problem, by_id),
                    "method": replace_inline_citations(row.method, by_id),
                    "metrics_and_results": replace_inline_citations(row.metrics_and_results, by_id),
                    "innovations": replace_inline_citations(row.innovations, by_id),
                    "limitations": replace_inline_citations(row.limitations, by_id),
                    "citation_ids": [c.source_id for c in citations],
                    "citations": citations,
                }
            )
            resolved_rows.append(clean_row)

        out = CompareOutput(
            summary=rendered_summary,
            rows=resolved_rows,
            key_differences_vs_draft=key_diffs,
            markdown=render_compare_markdown(
                rendered_summary, resolved_rows, key_diffs, locale=_active_locale(ctx)
            ),
        )
        ctx.staged_deliverables["compare"] = out
        return {
            "staged": "compare",
            "row_count": len(resolved_rows),
            "citation_count": sum(len(r.citations) for r in resolved_rows),
        }


class SubmitRewriteTool(ControlledTool):
    """Validate and stage RewriteOutput edits, verifying draft ownership, excerpts, and dedup."""

    name = "submit_rewrite"
    description = TOOL_DESCRIPTIONS[name]
    read_only = False
    parameters = {
        "type": "object",
        "properties": {
            "summary": {"type": "string"},
            "edits": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "target_section": {"type": "string"},
                        "original_excerpt": {"type": "string"},
                        "rewritten_text": {"type": "string"},
                        "rationale": {"type": "string"},
                        "citation_ids": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": [
                        "target_section",
                        "original_excerpt",
                        "rewritten_text",
                        "rationale",
                    ],
                },
            },
        },
        "required": ["summary", "edits"],
    }

    async def execute(self, ctx: ToolContext, **kwargs: Any) -> dict[str, Any]:
        summary = str(kwargs.get("summary") or "").strip()
        raw_edits = kwargs.get("edits") or []
        if not summary:
            raise ValueError("`summary` must be non-empty.")
        if not isinstance(raw_edits, list):
            raise ValueError("`edits` must be a list.")

        _, sum_by_id = await validate_and_resolve_citations(ctx, [], summary)
        rendered_summary = replace_inline_citations(summary, sum_by_id)

        draft = (
            await ctx.local_index.get_draft(ctx.draft_id, project_id=ctx.project_id)
            if ctx.draft_id
            else None
        )
        if draft is None and ctx.draft_id is None:
            drafts = await ctx.local_index.list_drafts(ctx.project_id)
            draft = drafts[0] if drafts else None
        if raw_edits and draft is None:
            raise ValueError("No draft found in this project; cannot stage rewrite edits.")
        draft_norm = _norm_ws(draft.raw_text) if draft is not None else ""

        seen_excerpts: set[str] = set()
        resolved_edits: list[RewriteEdit] = []
        for idx, raw in enumerate(raw_edits, start=1):
            edit = RewriteEdit.model_validate(raw)
            norm_exc = _norm_ws(edit.original_excerpt)
            if not norm_exc:
                raise ValueError(f"Edit #{idx} has empty `original_excerpt`.")
            if norm_exc in seen_excerpts:
                raise ValueError(
                    f"Duplicate rewrite edit targeting the same excerpt: `{edit.original_excerpt[:80]}`"
                )
            assert draft is not None
            if norm_exc not in draft_norm:
                raise ValueError(
                    f"Edit #{idx} `original_excerpt` does not exist verbatim in draft `{draft.draft_id}`: "
                    f"`{edit.original_excerpt[:80]}`"
                )
            seen_excerpts.add(norm_exc)

            citations, by_id = await validate_and_resolve_citations(
                ctx, edit.citation_ids, edit.rewritten_text, edit.rationale
            )
            clean_edit = edit.model_copy(
                update={
                    "rewritten_text": replace_inline_citations(edit.rewritten_text, by_id),
                    "rationale": replace_inline_citations(edit.rationale, by_id),
                    "citation_ids": [c.source_id for c in citations],
                    "citations": citations,
                }
            )
            resolved_edits.append(clean_edit)

        out = RewriteOutput(
            summary=rendered_summary,
            edits=resolved_edits,
            markdown=render_rewrite_markdown(
                rendered_summary, resolved_edits, locale=_active_locale(ctx)
            ),
        )
        ctx.staged_deliverables["rewrite"] = out
        return {
            "staged": "rewrite",
            "edit_count": len(resolved_edits),
            "citation_count": sum(len(e.citations) for e in resolved_edits),
        }
