"""Layout-aware PDF, Markdown, and plain-text parser with page/section provenance."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import pymupdf

from ajisai.ingestion.pdf_bbox import PageLine, extract_page_lines, locate_chunk_bbox
from ajisai.ingestion.text_parser import (
    MD_HEADING_RE,
    NUM_HEADING_RE,
    ParsedChunk,
    ParsedDocument,
    make_excerpt,
    parse_markdown,
    parse_text,
    sha256_text,
    split_text_blocks,
    strip_markup,
    update_heading_stack,
)
from ajisai.models.domain import DraftSection, SourceAnchor

_SLUG_RE = re.compile(r"[^a-zA-Z0-9]+")
_STANDARD_SECTION_HEADINGS = frozenset(
    {
        "abstract",
        "introduction",
        "overview",
        "background",
        "related work",
        "preliminaries",
        "method",
        "methodology",
        "approach",
        "experiments",
        "results",
        "discussion",
        "conclusion",
        "conclusions",
        "acknowledgments",
        "acknowledgements",
        "references",
        "bibliography",
        "appendix",
        "preface",
        "contents",
        "summary",
        "摘要",
        "引言",
        "绪论",
        "背景",
        "相关工作",
        "方法",
        "实验",
        "结论",
        "致谢",
        "参考文献",
        "附录",
    }
)

# Back-compat alias used by tests/ingestion/test_parser.py
_locate_chunk_bbox = locate_chunk_bbox

__all__ = [
    "ParsedChunk",
    "ParsedDocument",
    "build_source_anchors",
    "parse_file",
    "parse_markdown",
    "parse_pdf",
    "parse_text",
]


def _parse_pymupdf4llm_chunks(
    doc: pymupdf.Document, raw_chunks: object
) -> list[tuple[int, str, list[float] | None]]:
    pages_out: list[tuple[int, str, list[float] | None]] = []
    if not isinstance(raw_chunks, list) or not raw_chunks:
        return pages_out
    for idx, item in enumerate(raw_chunks):
        if isinstance(item, dict):
            meta = item.get("metadata") or {}
            page_num = int(meta.get("page", idx + 1))
            md_text = str(item.get("text") or "").strip()
        else:
            page_num = idx + 1
            md_text = str(item).strip()
        bbox: list[float] | None = None
        if 1 <= page_num <= len(doc):
            rect = doc[page_num - 1].rect
            bbox = [round(rect.x0, 2), round(rect.y0, 2), round(rect.x1, 2), round(rect.y1, 2)]
        pages_out.append((page_num, md_text, bbox))
    return pages_out


def _extract_page_markdowns(doc: pymupdf.Document) -> list[tuple[int, str, list[float] | None]]:
    """Extract per-page layout-aware markdown via pymupdf4llm with OCR disabled on text PDFs."""
    pages_out: list[tuple[int, str, list[float] | None]] = []

    try:
        import pymupdf4llm  # type: ignore[import-untyped]

        try:
            raw_chunks = pymupdf4llm.to_markdown(doc, page_chunks=True, use_ocr=False)
        except TypeError:
            raw_chunks = pymupdf4llm.to_markdown(doc, page_chunks=True)
        pages_out = _parse_pymupdf4llm_chunks(doc, raw_chunks)

        # Only retry with OCR when a PDF yields virtually no selectable text (scanned document)
        total_chars = sum(len(text) for _, text, _ in pages_out)
        if total_chars < 40 and len(doc) > 0:
            raw_ocr_chunks = pymupdf4llm.to_markdown(doc, page_chunks=True)
            ocr_pages = _parse_pymupdf4llm_chunks(doc, raw_ocr_chunks)
            if sum(len(text) for _, text, _ in ocr_pages) > total_chars:
                pages_out = ocr_pages
    except Exception:
        pages_out = []

    if pages_out and any(text for _, text, _ in pages_out):
        return pages_out

    # Fallback: PyMuPDF text blocks ordered visually top-to-bottom, left-to-right
    fallback_pages: list[tuple[int, str, list[float] | None]] = []
    for idx, page in enumerate(doc):
        blocks = page.get_text("blocks")
        text_blocks = [b for b in blocks if len(b) >= 5 and str(b[4]).strip()]
        text_blocks.sort(key=lambda b: (round(float(b[1]) / 12.0), float(b[0])))
        page_text = "\n\n".join(str(b[4]).strip() for b in text_blocks)
        if text_blocks:
            x0 = min(float(b[0]) for b in text_blocks)
            y0 = min(float(b[1]) for b in text_blocks)
            x1 = max(float(b[2]) for b in text_blocks)
            y1 = max(float(b[3]) for b in text_blocks)
            bbox = [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)]
        else:
            bbox = None
        fallback_pages.append((idx + 1, page_text, bbox))
    return fallback_pages


def _normalize_heading_key(text: str) -> str:
    clean = strip_markup(text).replace("#", "").lower()
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", clean).strip()


def _is_standard_section_heading(heading: str) -> bool:
    stripped = strip_markup(heading)
    if NUM_HEADING_RE.match(stripped):
        return True
    key = _normalize_heading_key(stripped)
    if not key:
        return False
    if key in _STANDARD_SECTION_HEADINGS:
        return True
    for name in _STANDARD_SECTION_HEADINGS:
        if any("\u4e00" <= ch <= "\u9fff" for ch in name):
            if key.startswith(name):
                return True
        elif key.startswith(f"{name} "):
            return True
    return False


def _is_duplicate_doc_title(heading: str, doc_title: str) -> bool:
    hk = _normalize_heading_key(heading)
    tk = _normalize_heading_key(doc_title)
    if not hk or not tk:
        return False
    if hk == tk:
        return True
    if min(len(hk), len(tk)) >= 12 and (hk in tk or tk in hk):
        return True
    ht = set(hk.split())
    tt = set(tk.split())
    if not ht or not tt:
        return False
    return (len(ht & tt) / len(ht | tt)) >= 0.8


def parse_pdf(
    path: str | Path,
    *,
    title: str | None = None,
    max_chunk_chars: int = 1600,
) -> ParsedDocument:
    """Parse an academic PDF with layout-aware markdown and exact per-page/section provenance."""
    pdf_path = Path(path)
    doc = pymupdf.open(pdf_path)
    try:
        page_count = len(doc)
        meta_title = (doc.metadata or {}).get("title") or ""
        inferred_title = title or meta_title.strip() or pdf_path.stem
        page_markdowns = _extract_page_markdowns(doc)
        page_blocks: dict[int, tuple[tuple[float, float], list[PageLine]]] = {
            idx + 1: extract_page_lines(page) for idx, page in enumerate(doc)
        }
    finally:
        doc.close()

    stack: list[tuple[int, str]] = []
    active_section = "Front Matter"
    active_level = 1
    section_buffers: list[dict[str, object]] = []
    chunks: list[ParsedChunk] = []
    raw_pages: list[str] = []

    def append_to_section(sec_title: str, level: int, page_num: int, text_piece: str) -> None:
        if section_buffers and section_buffers[-1]["title"] == sec_title:
            buf = section_buffers[-1]
            buf["page_end"] = max(int(buf["page_end"]), page_num)
            lines_list = buf["texts"]
            assert isinstance(lines_list, list)
            lines_list.append(text_piece)
        else:
            section_buffers.append(
                {
                    "title": sec_title,
                    "level": level,
                    "page_start": page_num,
                    "page_end": page_num,
                    "texts": [text_piece],
                }
            )

    for page_num, page_md, page_bbox in page_markdowns:
        if not page_md.strip():
            continue
        raw_pages.append(f"<!-- page {page_num} -->\n{page_md}")
        segment_lines: list[str] = []

        def _flush_segment(
            lines_buf: list[str],
            sec_name: str,
            sec_level: int,
            p_num: int,
            p_bbox: list[float] | None,
        ) -> None:
            segment_text = "\n".join(lines_buf).strip()
            if not segment_text:
                return
            append_to_section(sec_name, sec_level, p_num, segment_text)
            for piece in split_text_blocks(segment_text, max_chars=max_chunk_chars):
                p_info = page_blocks.get(p_num)
                chunk_bbox = (
                    locate_chunk_bbox(piece, p_info[0], p_info[1])
                    if p_info is not None
                    else p_bbox
                )
                chunks.append(
                    ParsedChunk(
                        section_path=sec_name,
                        page_start=p_num,
                        page_end=p_num,
                        chunk_index=len(chunks),
                        bbox=chunk_bbox,
                        text=piece,
                        excerpt=make_excerpt(piece),
                        content_sha256=sha256_text(piece),
                    )
                )

        for line in page_md.splitlines():
            stripped = line.strip()
            md_match = MD_HEADING_RE.match(stripped)
            num_match = (
                NUM_HEADING_RE.match(stripped)
                if not md_match and len(stripped) < 90
                else None
            )
            if md_match:
                level = len(md_match.group(1))
                heading_text = strip_markup(md_match.group(2))
                only_front_matter = all(
                    buf["title"] == "Front Matter" for buf in section_buffers
                )
                is_page1_doc_title = (
                    page_num == 1
                    and level == 1
                    and not stack
                    and only_front_matter
                    and (
                        _is_duplicate_doc_title(heading_text, inferred_title)
                        or not _is_standard_section_heading(heading_text)
                    )
                )
                if is_page1_doc_title:
                    _flush_segment(segment_lines, active_section, active_level, page_num, page_bbox)
                    segment_lines = []
                    if not title and heading_text and (
                        not meta_title.strip()
                        or _is_duplicate_doc_title(heading_text, inferred_title)
                    ):
                        inferred_title = heading_text
                    active_section = "Front Matter"
                    active_level = 1
                    continue
                _flush_segment(segment_lines, active_section, active_level, page_num, page_bbox)
                segment_lines = []
                active_level = level
                active_section = update_heading_stack(stack, active_level, md_match.group(2))
            elif num_match:
                _flush_segment(segment_lines, active_section, active_level, page_num, page_bbox)
                segment_lines = []
                num_token = num_match.group(1).rstrip(".")
                active_level = min(num_token.count(".") + 2, 4) if num_token[0].isdigit() else 2
                active_section = update_heading_stack(stack, active_level, stripped)
            else:
                segment_lines.append(line)

        _flush_segment(segment_lines, active_section, active_level, page_num, page_bbox)

    sections = [
        DraftSection(
            section_id=f"sec_{idx + 1:03d}",
            title=str(buf["title"]),
            level=int(buf["level"]),
            page_start=int(buf["page_start"]),
            page_end=int(buf["page_end"]),
            text="\n\n".join(buf["texts"]),  # type: ignore[arg-type]
            order_index=idx,
        )
        for idx, buf in enumerate(section_buffers)
    ]

    return ParsedDocument(
        title=inferred_title,
        format="pdf",
        raw_text="\n\n".join(raw_pages),
        page_count=page_count,
        sections=sections,
        chunks=chunks,
    )


def parse_file(
    path: str | Path,
    *,
    title: str | None = None,
    max_chunk_chars: int = 1600,
) -> ParsedDocument:
    """Dispatch parsing based on file extension (`.pdf`, `.md`, or plain text)."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return parse_pdf(file_path, title=title, max_chunk_chars=max_chunk_chars)
    content = file_path.read_text(encoding="utf-8")
    if suffix in {".md", ".markdown"}:
        return parse_markdown(content, title=title or file_path.stem, max_chunk_chars=max_chunk_chars)
    return parse_text(content, title=title or file_path.stem, max_chunk_chars=max_chunk_chars)


def build_source_anchors(
    parsed: ParsedDocument,
    *,
    project_id: str,
    scope_id: str,
    kind: Literal["paper", "draft"],
    doc_id: str,
    doc_title: str | None = None,
) -> list[SourceAnchor]:
    """Convert parsed chunks into stable SourceAnchors paired 1:1 with PowerContext Sources."""
    slug = _SLUG_RE.sub("_", doc_id).strip("_").lower()[:36] or "doc"
    resolved_title = doc_title or parsed.title
    anchors: list[SourceAnchor] = []
    for chunk in parsed.chunks:
        source_id = f"ajisai:{kind}:{slug}:p{chunk.page_start}:c{chunk.chunk_index:04d}:{chunk.content_sha256[:8]}"
        anchors.append(
            SourceAnchor(
                source_id=source_id,
                project_id=project_id,
                scope_id=scope_id,
                kind=kind,
                doc_id=doc_id,
                doc_title=resolved_title,
                section_path=chunk.section_path,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                chunk_index=chunk.chunk_index,
                bbox=chunk.bbox,
                text=chunk.text,
                excerpt=chunk.excerpt,
                content_sha256=chunk.content_sha256,
            )
        )
    return anchors
