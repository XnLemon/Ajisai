"""Shared citation rules and evidence formatting."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ajisai.models.domain import SourceAnchor

if TYPE_CHECKING:
    from ajisai.memory.powercontext_bridge import MemoryHit

# Extraction and writing share the same citation contract. The local index resolves
# each source_id in citation_ids back to a document, section, and page range.
GROUNDING_RULES = """Only cite facts supported by the provided source anchors. Never fabricate paper titles, authors, citations, datasets, metrics, baselines, or claims.
Populate `citation_ids` with exact `source_id` strings from the anchors."""


def build_evidence_prompt(prepared: str, hits: list[MemoryHit], anchors: list[SourceAnchor]) -> str:
    """Combine background memory with the source passages available for citation.

    prepared is the context assembled by PowerContext. hits are individual memory
    matches. anchors supply the verbatim text and stable IDs used in the report.
    """
    blocks = []
    if prepared:
        blocks.append(f"## PowerContext Prepared Memory\n{prepared}")

    if hits:
        lines = ["## Recalled Atomic Memories"]
        for hit in hits:
            refs = f" (refs: {', '.join(hit.source_ids)})" if hit.source_ids else ""
            lines.append(f"- [{hit.kind}, score={hit.score:.2f}] {hit.text}{refs}")
        blocks.append("\n".join(lines))

    if anchors:
        blocks.append("## Grounded Source Anchors (MUST cite using exact `source_id` values below)")
        for anchor in anchors:
            page = f"p.{anchor.page_start}"
            if anchor.page_end != anchor.page_start:
                page = f"pp.{anchor.page_start}-{anchor.page_end}"
            blocks.append(
                f"### source_id: `{anchor.source_id}`\n"
                f"- Document: {anchor.doc_title} (kind={anchor.kind}, doc_id={anchor.doc_id})\n"
                f"- Location: §{anchor.section_path}, {page}\n"
                f"- Verbatim Text:\n{anchor.text}"
            )

    return "\n\n".join(blocks).rstrip() or "(No evidence recalled yet.)"
