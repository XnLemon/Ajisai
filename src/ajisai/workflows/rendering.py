"""Shared citation parsing, replacement, and Markdown rendering for paper-assistance deliverables."""

from __future__ import annotations

import re
from functools import partial

from ajisai.locales import DEFAULT_LOCALE, Locale, translate
from ajisai.models.agent import AugmentSuggestion, PaperComparisonRow, RewriteEdit
from ajisai.models.domain import ResolvedCitation

INLINE_CITE_RE = re.compile(r"\[cite:([^\]]+)\]")


def _clean_cite_token(raw: str) -> str:
    return raw.strip().rstrip("\\").strip()


def extract_inline_citation_ids(*texts: str) -> list[str]:
    """Extract all inline `[cite:<source_id>]` identifiers across one or more text fields."""
    found: list[str] = []
    for text in texts:
        for match in INLINE_CITE_RE.finditer(text):
            sid = _clean_cite_token(match.group(1))
            if sid:
                found.append(sid)
    return found


def replace_inline_citations(text: str, by_id: dict[str, ResolvedCitation]) -> str:
    """Replace inline `[cite:<source_id>]` tags with deterministically resolved citations."""

    def _sub(match: re.Match[str]) -> str:
        raw = match.group(1).strip()
        cleaned = _clean_cite_token(raw)
        cit = by_id.get(cleaned) or by_id.get(raw) or by_id.get(cleaned.upper())
        return cit.formatted if cit else f"[UNVERIFIED: {cleaned or raw}]"

    return INLINE_CITE_RE.sub(_sub, text)


def render_augment_markdown(
    summary: str,
    suggestions: list[AugmentSuggestion],
    *,
    locale: Locale = DEFAULT_LOCALE,
) -> str:
    text = partial(translate, locale=locale)
    lines = [f"# {text('report.augment')}", "", summary, ""]
    for idx, item in enumerate(suggestions, start=1):
        cite_str = " ".join(c.formatted for c in item.citations) or text("report.no_citation")
        lines.extend(
            [
                f"## {idx}. {item.target_section}",
                f"- **{text('report.gap')}** {item.gap_description}",
                f"- **{text('report.addition')}** {item.suggested_addition}",
                f"- **{text('report.sources')}** {cite_str}",
                "",
            ]
        )
    return "\n".join(lines).strip()


def render_compare_markdown(
    summary: str,
    rows: list[PaperComparisonRow],
    key_differences_vs_draft: list[str],
    *,
    locale: Locale = DEFAULT_LOCALE,
) -> str:
    text = partial(translate, locale=locale)
    lines = [
        f"# {text('report.compare')}",
        "",
        summary,
        "",
        text("report.columns"),
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for row in rows:
        tag = f"**[{text('report.draft')}] {row.title}**" if row.is_user_draft else row.title
        cite_cell = "; ".join(c.formatted for c in row.citations) or "-"
        cells = [
            tag,
            row.research_problem,
            row.method,
            row.metrics_and_results,
            row.innovations,
            row.limitations,
            cite_cell,
        ]
        safe_cells = [c.replace("|", "\\|").replace("\n", " ") for c in cells]
        lines.append("| " + " | ".join(safe_cells) + " |")
    if key_differences_vs_draft:
        lines.extend(["", f"## {text('report.differences')}"])
        for diff in key_differences_vs_draft:
            lines.append(f"- {diff}")
    return "\n".join(lines).strip()


def render_rewrite_markdown(
    summary: str,
    edits: list[RewriteEdit],
    *,
    locale: Locale = DEFAULT_LOCALE,
) -> str:
    text = partial(translate, locale=locale)
    lines = [f"# {text('report.rewrite')}", "", summary, ""]
    for idx, edit in enumerate(edits, start=1):
        cite_str = " ".join(c.formatted for c in edit.citations) or text("report.no_external")
        lines.extend(
            [
                f"## {idx}. {edit.target_section}",
                f"**{text('report.original')}**\n> {edit.original_excerpt}",
                "",
                f"**{text('report.suggestion')}**\n{edit.rewritten_text}",
                "",
                f"- **{text('report.reason')}** {edit.rationale}",
                f"- **{text('report.sources')}** {cite_str}",
                "",
            ]
        )
    return "\n".join(lines).strip()
