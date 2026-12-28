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


def test_pdf_strips_title_with_empty_meta_and_keeps_level1_abstract(tmp_path: Path) -> None:
    # 1) Empty PDF metadata + leading Preprint line + # Document Title -> title stripped & promoted
    p1 = tmp_path / "arxiv_9999.00001.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 36), "Preprint.", fontsize=9)
    page.insert_text((72, 84), "Memory-Augmented Agents for Grounded Citation", fontsize=18)
    page.insert_text((72, 160), "ABSTRACT", fontsize=13)
    page.insert_text(
        (72, 185),
        "We propose a provenance-aware framework that anchors generated claims to exact PDF regions.",
        fontsize=10.5,
    )
    page.insert_text((72, 260), "1 INTRODUCTION", fontsize=13)
    page.insert_text(
        (72, 285),
        "Modern scientific assistants must cite verifiable paragraphs rather than whole pages.",
        fontsize=10.5,
    )
    doc.save(p1)
    doc.close()

    parsed = parse_pdf(p1)
    assert "Memory-Augmented Agents" in parsed.title
    assert all("MEMORY-AUGMENTED" not in c.section_path.upper() for c in parsed.chunks)
    assert any("ABSTRACT" in c.section_path.upper() for c in parsed.chunks)

    # 2) Level-1 # ABSTRACT as first heading is NOT stripped
    p2 = tmp_path / "abstract_first.pdf"
    doc2 = pymupdf.open()
    pg2 = doc2.new_page(width=612, height=792)
    pg2.insert_text((72, 80), "ABSTRACT", fontsize=18)
    pg2.insert_text(
        (72, 120),
        "This paper demonstrates that standard section headings should remain intact during parsing.",
        fontsize=11,
    )
    doc2.save(p2)
    doc2.close()

    parsed2 = parse_pdf(p2)
    assert any("ABSTRACT" in c.section_path.upper() for c in parsed2.chunks)


def test_locate_chunk_bbox_stays_single_column_and_splits_tall_para() -> None:
    from ajisai.ingestion.parser import _locate_chunk_bbox

    page_size = (600.0, 800.0)
    lines = [
        # Title line overlapping words with body
        (100.0, 70.0, 500.0, 92.0, "Active Retrieval Augmented Generation for Language Models"),
        # Left column abstract lines
        (70.0, 230.0, 280.0, 244.0, "Despite the remarkable ability of large language models"),
        (70.0, 248.0, 280.0, 262.0, "to comprehend and generate language, they still produce"),
        (70.0, 266.0, 280.0, 280.0, "factual hallucinations in knowledge-intensive reasoning."),
        # Right column unrelated text sharing common words
        (310.0, 230.0, 520.0, 244.0, "Retrieval augmented language models commonly use a"),
        (310.0, 248.0, 520.0, 262.0, "retrieve-and-generate setup where they retrieve passages"),
        (310.0, 266.0, 520.0, 280.0, "once before generation starts for each given prompt."),
        # Tall single-column paragraph spanning y=460..540
        (70.0, 460.0, 520.0, 474.0, "First half introduces adaptive planning with structured"),
        (70.0, 478.0, 520.0, 492.0, "reflection tokens across multi-step scholarly workflows."),
        (70.0, 500.0, 520.0, 514.0, "Second half evaluates citation precision, recall curves,"),
        (70.0, 518.0, 520.0, 532.0, "and bounding-box accuracy on thirty-page real preprints."),
    ]

    abs_bbox = _locate_chunk_bbox(
        "Despite the remarkable ability of large language models to comprehend and generate language, "
        "they still produce factual hallucinations in knowledge-intensive reasoning.",
        page_size,
        lines,
    )
    assert abs_bbox is not None
    # Must NOT bleed up to title (y0=70) or across to right column (x1=520)
    assert abs_bbox[1] >= 225.0
    assert abs_bbox[2] <= 290.0

    part1_bbox = _locate_chunk_bbox(
        "First half introduces adaptive planning with structured reflection tokens across multi-step scholarly workflows.",
        page_size,
        lines,
    )
    part2_bbox = _locate_chunk_bbox(
        "Second half evaluates citation precision, recall curves, and bounding-box accuracy on thirty-page real preprints.",
        page_size,
        lines,
    )
    assert part1_bbox is not None and part2_bbox is not None
    assert part2_bbox[1] > part1_bbox[1]
    assert part1_bbox[3] < 498.0
    assert part2_bbox[1] >= 498.0
