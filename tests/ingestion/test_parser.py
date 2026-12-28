"""Tests for Markdown, plain-text, and multi-page PDF parsing and SourceAnchor generation."""

from __future__ import annotations

from pathlib import Path

import pymupdf

from ajisai.ingestion.parser import build_source_anchors, parse_markdown, parse_pdf, parse_text


def test_parse_markdown_preserves_hierarchy_and_anchors() -> None:
    md = """# Memory-Augmented Research Agents

## 1. Introduction
Large language models struggle with long-horizon literature reviews.

## 2. Method
We introduce a scoped memory architecture.

### 2.1 Scoped Retrieval
Scoped retrieval isolates per-project evidence and cuts token overhead by 60%.
"""
    parsed = parse_markdown(md)
    assert parsed.title == "Memory-Augmented Research Agents"
    assert len(parsed.sections) == 3
    assert any("2.1 Scoped Retrieval" in s.title for s in parsed.sections)

    anchors = build_source_anchors(
        parsed,
        project_id="proj_test",
        scope_id="scope_test",
        kind="draft",
        doc_id="draft_01",
    )
    assert len(anchors) >= 3
    assert all(a.source_id.startswith("ajisai:draft:draft_01:p1:") for a in anchors)
    assert any("60%" in a.text for a in anchors)
    assert "[Memory-Augmented Research Agents," in anchors[0].format_citation()
    method_anchor = next(a for a in anchors if "scoped memory architecture" in a.text)
    assert method_anchor.section_path == "2. Method"
    assert method_anchor.format_citation().count("Memory-Augmented Research Agents") == 1


def test_parse_plain_text_detects_numbered_sections() -> None:
    raw = """1. Introduction
We investigate autonomous research planning for literature reviews.

2.1 Experimental Setup
We evaluate Recall@K and citation traceability on 50 multi-paper queries.
"""
    parsed = parse_text(raw, title="Plain Paper")
    assert parsed.format == "text"
    assert len(parsed.sections) == 2
    assert "Experimental Setup" in parsed.sections[1].title


def test_parse_multipage_pdf_preserves_page_numbers_and_sections(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample_paper.pdf"
    doc = pymupdf.open()
    page1 = doc.new_page()
    page1.insert_text(
        (72, 72),
        "1. Introduction\n\nAutonomous literature agents decompose complex research queries.",
        fontsize=12,
    )
    page2 = doc.new_page()
    page2.insert_text(
        (72, 72),
        "2. Experiments\n\nOur method achieves 91.4% citation traceability and 0.87 Recall@5.",
        fontsize=12,
    )
    doc.save(pdf_path)
    doc.close()

    parsed = parse_pdf(pdf_path, title="Sample Paper 2026")
    assert parsed.format == "pdf"
    assert parsed.page_count == 2
    assert len(parsed.chunks) >= 2

    pages = {c.page_start for c in parsed.chunks}
    assert pages == {1, 2}
    page2_chunks = [c for c in parsed.chunks if c.page_start == 2]
    assert any("91.4%" in c.text for c in page2_chunks)

    anchors = build_source_anchors(
        parsed,
        project_id="proj_1",
        scope_id="scope_1",
        kind="paper",
        doc_id="arxiv:2601.00001",
    )
    assert any("p.2]" in a.format_citation() for a in anchors)


async def test_pdf_dedupes_doc_title_and_locates_paragraph_bbox(tmp_path: Path) -> None:
    from ajisai.memory.local_index import LocalIndexStore

    pdf_path = tmp_path / "bbox_paper.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text(
        (72, 72),
        "SELF-RAG: LEARNING TO RETRIEVE, GENERATE, AND CRITIQUE",
        fontsize=18,
    )
    page.insert_text(
        (72, 160),
        "Abstract\nRetrieval-augmented generation improves factuality with adaptive reflection tokens and citation checks.",
        fontsize=11,
    )
    page.insert_text(
        (72, 420),
        "1. Introduction\nLarge language models often hallucinate references without grounded section-level provenance anchors.",
        fontsize=11,
    )
    doc.save(pdf_path)
    doc.close()

    parsed = parse_pdf(
        pdf_path,
        title="Self-RAG: Learning to Retrieve, Generate, and Critique",
    )
    assert parsed.chunks
    assert all(
        "LEARNING TO RETRIEVE" not in c.section_path.upper() for c in parsed.chunks
    )

    abs_chunk = next(c for c in parsed.chunks if "reflection tokens" in c.text)
    intro_chunk = next(c for c in parsed.chunks if "hallucinate references" in c.text)
    assert "Abstract" in abs_chunk.section_path or "Front Matter" in abs_chunk.section_path
    assert "Introduction" in intro_chunk.section_path

    # Both chunks should resolve to sub-page bboxes, with Introduction below Abstract
    assert abs_chunk.bbox is not None and intro_chunk.bbox is not None
    page_area = 612 * 792
    abs_area = (abs_chunk.bbox[2] - abs_chunk.bbox[0]) * (abs_chunk.bbox[3] - abs_chunk.bbox[1])
    intro_area = (intro_chunk.bbox[2] - intro_chunk.bbox[0]) * (intro_chunk.bbox[3] - intro_chunk.bbox[1])
    assert abs_area < page_area * 0.85
    assert intro_area < page_area * 0.85
    assert intro_chunk.bbox[1] > abs_chunk.bbox[1]

    # ResolvedCitation preserves anchor bbox end-to-end
    anchors = build_source_anchors(
        parsed,
        project_id="proj_bbox",
        scope_id="scope_bbox",
        kind="paper",
        doc_id="arxiv:2310.11511",
    )
    from ajisai.models.domain import Project

    store = LocalIndexStore(tmp_path / "idx.db")
    await store.init()
    await store.create_project(
        Project(project_id="proj_bbox", title="BBox Test", scope_id="scope_bbox")
    )
    await store.upsert_anchors(anchors)
    target_anchor = next(a for a in anchors if "hallucinate references" in a.text)
    resolved = await store.resolve_citations([target_anchor.source_id])
    assert len(resolved) == 1
    assert resolved[0].verified is True
    assert resolved[0].bbox == target_anchor.bbox
