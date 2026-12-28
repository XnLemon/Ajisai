"""Validated structured deliverable staging tools (`submit_augment`, `submit_compare`, `submit_rewrite`)."""

from __future__ import annotations

import re
from functools import partial
from typing import Any

from ajisai.locales import DEFAULT_LOCALE, Locale, translate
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

_INLINE_CITE_RE = re.compile(r"\[cite:([^\]]+)\]")
_WS_RE = re.compile(r"\s+")


def _extract_inline_ids(*texts: str) -> list[str]:
    found: list[str] = []
    for txt in texts:
        for match in _INLINE_CITE_RE.finditer(txt):
            sid = match.group(1).strip()
            if sid:
                found.append(sid)
    return found


def _replace_inline(text: str, by_id: dict[str, ResolvedCitation]) -> str:
    def _sub(match: re.Match[str]) -> str:
        sid = match.group(1).strip()
        cit = by_id.get(sid)
        return cit.formatted if cit else f"[UNVERIFIED: {sid}]"

    return _INLINE_CITE_RE.sub(_sub, text)


def _norm_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


async def validate_and_resolve_citations(
    ctx: ToolContext,
    explicit_ids: list[str],
    *texts: str,
    expected_doc_id: str | None = None,
) -> tuple[list[ResolvedCitation], dict[str, ResolvedCitation]]:
    """Verify every cited source_id exists in project, is authorized, was seen, and matches doc_id."""
    all_ids = list(dict.fromkeys([*(s.strip() for s in explicit_ids if s.strip()), *_extract_inline_ids(*texts)]))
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
        if ctx.visible_source_ids and sid not in ctx.visible_source_ids:
            errors.append(f"unseen citation `{sid}` (read or retrieve this passage first)")
            continue
        if expected_doc_id and anchor.doc_id != expected_doc_id:
            errors.append(
                f"cross-document citation mismatch: `{sid}` belongs to `{anchor.doc_id}`, expected `{expected_doc_id}`"
            )
    if errors:
        raise ValueError("Citation validation failed: " + "; ".join(errors))

    resolved = await ctx.local_index.resolve_citations(all_ids)
    return resolved, {c.source_id: c for c in resolved}


def _active_locale(ctx: ToolContext) -> Locale:
    return ctx.runtime_artifacts.get("locale") or DEFAULT_LOCALE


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

        text = partial(translate, locale=_active_locale(ctx))
        resolved_suggestions: list[AugmentSuggestion] = []
        md_lines = [f"# {text('report.augment')}", "", summary, ""]

        for idx, raw in enumerate(raw_suggestions, start=1):
            sug = AugmentSuggestion.model_validate(raw)
            citations, by_id = await validate_and_resolve_citations(
                ctx, sug.citation_ids, sug.gap_description, sug.suggested_addition
            )
            item = sug.model_copy(
                update={
                    "suggested_addition": _replace_inline(sug.suggested_addition, by_id),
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

        out = AugmentOutput(
            summary=summary,
            suggestions=resolved_suggestions,
            markdown="\n".join(md_lines).strip(),
        )
        ctx.staged_deliverables["augment"] = out
        return {
            "staged": "augment",
            "suggestion_count": len(resolved_suggestions),
            "citation_count": sum(len(s.citations) for s in resolved_suggestions),
        }


class SubmitCompareTool(ControlledTool):
    """Validate and stage CompareOutput rows with strict per-doc citation matching."""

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
        key_diffs = [str(d).strip() for d in (kwargs.get("key_differences_vs_draft") or []) if str(d).strip()]
        if not summary:
            raise ValueError("`summary` must be non-empty.")
        if not isinstance(raw_rows, list) or not raw_rows:
            raise ValueError("`rows` must contain at least one comparison row.")

        text = partial(translate, locale=_active_locale(ctx))
        resolved_rows: list[PaperComparisonRow] = []
        md_lines = [
            f"# {text('report.compare')}",
            "",
            summary,
            "",
            text("report.columns"),
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ]

        for raw in raw_rows:
            row = PaperComparisonRow.model_validate(raw)
            if (
                not row.is_user_draft
                and ctx.allowed_paper_ids is not None
                and row.doc_id not in ctx.allowed_paper_ids
            ):
                raise ValueError(
                    f"Comparison row doc_id `{row.doc_id}` is outside authorized paper scope."
                )
            citations, by_id = await validate_and_resolve_citations(
                ctx,
                row.citation_ids,
                row.research_problem,
                row.method,
                row.metrics_and_results,
                row.innovations,
                row.limitations,
                expected_doc_id=row.doc_id if not row.is_user_draft else None,
            )
            clean_row = row.model_copy(
                update={
                    "research_problem": _replace_inline(row.research_problem, by_id),
                    "method": _replace_inline(row.method, by_id),
                    "metrics_and_results": _replace_inline(row.metrics_and_results, by_id),
                    "innovations": _replace_inline(row.innovations, by_id),
                    "limitations": _replace_inline(row.limitations, by_id),
                    "citation_ids": [c.source_id for c in citations],
                    "citations": citations,
                }
            )
            resolved_rows.append(clean_row)
            tag = (
                f"**[{text('report.draft')}] {clean_row.title}**"
                if clean_row.is_user_draft
                else clean_row.title
            )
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

        if key_diffs:
            md_lines.extend(["", f"## {text('report.differences')}"])
            for diff in key_diffs:
                md_lines.append(f"- {diff}")

        out = CompareOutput(
            summary=summary,
            rows=resolved_rows,
            key_differences_vs_draft=key_diffs,
            markdown="\n".join(md_lines).strip(),
        )
        ctx.staged_deliverables["compare"] = out
        return {
            "staged": "compare",
            "row_count": len(resolved_rows),
            "citation_count": sum(len(r.citations) for r in resolved_rows),
        }


class SubmitRewriteTool(ControlledTool):
    """Validate and stage RewriteOutput edits, verifying draft excerpts exist and deduplicating."""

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

        text = partial(translate, locale=_active_locale(ctx))
        draft = await ctx.local_index.get_draft(ctx.draft_id) if ctx.draft_id else None
        if draft is None:
            drafts = await ctx.local_index.list_drafts(ctx.project_id)
            draft = drafts[0] if drafts else None
        draft_norm = _norm_ws(draft.raw_text) if draft is not None else ""

        seen_excerpts: set[str] = set()
        resolved_edits: list[RewriteEdit] = []
        md_lines = [f"# {text('report.rewrite')}", "", summary, ""]

        for idx, raw in enumerate(raw_edits, start=1):
            edit = RewriteEdit.model_validate(raw)
            norm_exc = _norm_ws(edit.original_excerpt)
            if not norm_exc:
                raise ValueError(f"Edit #{idx} has empty `original_excerpt`.")
            if norm_exc in seen_excerpts:
                raise ValueError(f"Duplicate rewrite edit targeting the same excerpt: `{edit.original_excerpt[:80]}`")
            if draft is not None and norm_exc not in draft_norm:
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
                    "rewritten_text": _replace_inline(edit.rewritten_text, by_id),
                    "rationale": _replace_inline(edit.rationale, by_id),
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

        out = RewriteOutput(
            summary=summary,
            edits=resolved_edits,
            markdown="\n".join(md_lines).strip(),
        )
        ctx.staged_deliverables["rewrite"] = out
        return {
            "staged": "rewrite",
            "edit_count": len(resolved_edits),
            "citation_count": sum(len(e.citations) for e in resolved_edits),
        }
