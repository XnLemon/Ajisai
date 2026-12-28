"""Layout-aware PDF, Markdown, and plain-text parser with page/section provenance."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Literal

import pymupdf
from pydantic import BaseModel, Field

from ajisai.models.domain import DraftSection, SourceAnchor

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_NUM_HEADING_RE = re.compile(
    r"^((?:\d+(?:\.\d+)*|[IVX]+)\.?)\s+([A-Z][^\n]{2,100}|[\u4e00-\u9fff][^\n]{1,60})$"
)
_SLUG_RE = re.compile(r"[^a-zA-Z0-9]+")


class ParsedChunk(BaseModel):
    """A section-aligned chunk carrying exact page and optional bbox provenance."""

    section_path: str
    page_start: int
    page_end: int
    chunk_index: int
    bbox: list[float] | None = None
    text: str
    excerpt: str
    content_sha256: str


class ParsedDocument(BaseModel):
    """Structured output of parsing a paper PDF or user draft."""

    title: str
    format: Literal["pdf", "markdown", "text"]
    raw_text: str
    page_count: int = 1
    sections: list[DraftSection] = Field(default_factory=list)
    chunks: list[ParsedChunk] = Field(default_factory=list)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_excerpt(text: str, limit: int = 240) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1].rstrip() + "…"


def _split_text_blocks(text: str, max_chars: int = 1600, overlap_chars: int = 160) -> list[str]:
    """Split long section text along paragraph boundaries while preserving coherence."""
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    if not paragraphs:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for para in paragraphs:
        if len(para) > max_chars:
            if current:
                chunks.append("\n\n".join(current))
                current = []
                current_len = 0
            # Hard-split oversized paragraph cleanly at sentence/word boundaries
            start = 0
            while start < len(para):
                end = min(len(para), start + max_chars)
                if end < len(para):
                    space_idx = para.rfind(" ", start + max_chars // 2, end)
                    if space_idx != -1:
                        end = space_idx
                piece = para[start:end].strip()
                if piece:
                    chunks.append(piece)
                if end >= len(para):
                    break
                start = max(end - overlap_chars, start + 1)
            continue

        added_len = len(para) + (2 if current else 0)
        if current and current_len + added_len > max_chars:
            joined = "\n\n".join(current)
            chunks.append(joined)
            tail = current[-1]
            if len(tail) <= overlap_chars:
                current = [tail, para]
                current_len = len(tail) + 2 + len(para)
            else:
                current = [para]
                current_len = len(para)
        else:
            current.append(para)
            current_len += added_len

    if current:
        chunks.append("\n\n".join(current))
    return chunks


def _update_heading_stack(stack: list[tuple[int, str]], level: int, heading: str) -> str:
    clean = re.sub(r"[*_`]+", "", heading).strip()
    while stack and stack[-1][0] >= level:
        stack.pop()
    stack.append((level, clean))
    return " > ".join(item[1] for item in stack)


def parse_markdown(
    text: str,
    *,
    title: str | None = None,
    max_chunk_chars: int = 1600,
) -> ParsedDocument:
    """Parse Markdown text into hierarchical sections and section-aware chunks."""
    lines = text.splitlines()
    stack: list[tuple[int, str]] = []
    sections: list[DraftSection] = []
    current_title = "Introduction"
    current_level = 1
    current_lines: list[str] = []
    inferred_title = title

    def flush_section() -> None:
        body = "\n".join(current_lines).strip()
        if not body:
            return
        idx = len(sections)
        sections.append(
            DraftSection(
                section_id=f"sec_{idx + 1:03d}",
                title=current_title,
                level=current_level,
                page_start=1,
                page_end=1,
                text=body,
                order_index=idx,
            )
        )

    for line in lines:
        match = _MD_HEADING_RE.match(line.strip())
        if match:
            level = len(match.group(1))
            heading = match.group(2).strip()
            is_doc_title = (
                level == 1
                and not sections
                and not any(line_item.strip() for line_item in current_lines)
                and not stack
            )
            if is_doc_title:
                if inferred_title is None:
                    inferred_title = heading
                current_title = "Overview"
                current_level = 1
                continue
            if level == 1 and inferred_title is None:
                inferred_title = heading
            flush_section()
            current_lines = []
            current_title = _update_heading_stack(stack, level, heading)
            current_level = level
        else:
            current_lines.append(line)

    flush_section()
    if not sections and text.strip():
        sections.append(
            DraftSection(
                section_id="sec_001",
                title="Document",
                level=1,
                page_start=1,
                page_end=1,
                text=text.strip(),
                order_index=0,
            )
        )

    chunks: list[ParsedChunk] = []
    for sec in sections:
        for piece in _split_text_blocks(sec.text, max_chars=max_chunk_chars):
            chunks.append(
                ParsedChunk(
                    section_path=sec.title,
                    page_start=sec.page_start,
                    page_end=sec.page_end,
                    chunk_index=len(chunks),
                    bbox=None,
                    text=piece,
                    excerpt=_make_excerpt(piece),
                    content_sha256=_sha256(piece),
                )
            )

    return ParsedDocument(
        title=inferred_title or "Untitled Draft",
        format="markdown",
        raw_text=text,
        page_count=1,
        sections=sections,
        chunks=chunks,
    )


def parse_text(
    text: str,
    *,
    title: str | None = None,
    max_chunk_chars: int = 1600,
) -> ParsedDocument:
    """Parse plain text, detecting numbered academic section headings when present."""
    md_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        match = _NUM_HEADING_RE.match(stripped)
        if match and len(stripped) < 90:
            num_token = match.group(1).rstrip(".")
            level = min(num_token.count(".") + 2, 4) if num_token[0].isdigit() else 2
            md_lines.append(f"{'#' * level} {stripped}")
        else:
            md_lines.append(line)
    parsed = parse_markdown("\n".join(md_lines), title=title, max_chunk_chars=max_chunk_chars)
    return parsed.model_copy(update={"format": "text", "raw_text": text})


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
    clean = re.sub(r"[*_`#]+", "", text).lower()
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", clean).strip()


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
    union = ht | tt
    return (len(ht & tt) / len(union)) >= 0.8


def _tokenize_for_bbox(text: str) -> set[str]:
    clean = re.sub(r"-\s*\n\s*", "", text)
    clean = re.sub(r"[#*_`>]+", " ", clean).lower()
    words = {w for w in re.findall(r"[a-z0-9]{2,}", clean)}
    cjk_runs = re.findall(r"[\u4e00-\u9fff]+", clean)
    for run in cjk_runs:
        if len(run) == 1:
            words.add(run)
        else:
            for idx in range(len(run) - 1):
                words.add(run[idx : idx + 2])
    return words


def _compact_alnum(text: str) -> str:
    clean = re.sub(r"-\s*\n\s*", "", text).lower()
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", clean)


def _locate_chunk_bbox(
    chunk_text: str,
    page_size: tuple[float, float],
    blocks: list[tuple[float, float, float, float, str]],
) -> list[float] | None:
    page_w, page_h = page_size
    if page_w <= 0 or page_h <= 0 or not blocks:
        return None
    chunk_tokens = _tokenize_for_bbox(chunk_text)
    chunk_compact = _compact_alnum(chunk_text)
    if not chunk_tokens and not chunk_compact:
        return None

    matched: list[tuple[float, float, float, float]] = []
    lead_probe = chunk_compact[:42] if len(chunk_compact) >= 18 else ""
    mid_start = len(chunk_compact) // 2
    mid_probe = (
        chunk_compact[mid_start : mid_start + 36]
        if len(chunk_compact) >= 80
        else ""
    )

    for x0, y0, x1, y1, b_text in blocks:
        if x1 <= x0 or y1 <= y0:
            continue
        b_tokens = _tokenize_for_bbox(b_text)
        b_compact = _compact_alnum(b_text)
        if not b_compact:
            continue
        hit = False
        if b_tokens and chunk_tokens:
            overlap_count = len(b_tokens & chunk_tokens)
            ratio = overlap_count / len(b_tokens)
            if (overlap_count >= 3 and ratio >= 0.45) or (
                len(b_tokens) <= 4 and overlap_count == len(b_tokens) and len(b_compact) >= 6
            ):
                hit = True
        if not hit and (
            (lead_probe and (lead_probe in b_compact or b_compact[:28] in chunk_compact and len(b_compact) >= 18))
            or (mid_probe and mid_probe in b_compact)
        ):
            hit = True
        if hit:
            matched.append((x0, y0, x1, y1))

    if not matched:
        return None

    mx0 = max(0.0, min(b[0] for b in matched))
    my0 = max(0.0, min(b[1] for b in matched))
    mx1 = min(page_w, max(b[2] for b in matched))
    my1 = min(page_h, max(b[3] for b in matched))
    if mx1 <= mx0 or my1 <= my0:
        return None

    area_ratio = ((mx1 - mx0) * (my1 - my0)) / (page_w * page_h)
    if area_ratio > 0.90:
        return None
    return [round(mx0, 2), round(my0, 2), round(mx1, 2), round(my1, 2)]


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
        page_blocks: dict[
            int,
            tuple[tuple[float, float], list[tuple[float, float, float, float, str]]],
        ] = {}
        for idx, page in enumerate(doc):
            raw_blocks = page.get_text("blocks")
            text_blocks = [
                (float(b[0]), float(b[1]), float(b[2]), float(b[3]), str(b[4]))
                for b in raw_blocks
                if len(b) >= 7 and int(b[6]) == 0 and str(b[4]).strip()
            ]
            page_blocks[idx + 1] = ((float(page.rect.width), float(page.rect.height)), text_blocks)
    finally:
        doc.close()

    stack: list[tuple[int, str]] = []
    active_section = "Front Matter"
    active_level = 1

    # Aggregate sections (across page boundaries) AND emit page-anchored chunks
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

        # Split page into section segments so each chunk keeps exact page_num + section_path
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
            for piece in _split_text_blocks(segment_text, max_chars=max_chunk_chars):
                p_info = page_blocks.get(p_num)
                chunk_bbox = (
                    _locate_chunk_bbox(piece, p_info[0], p_info[1])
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
                        excerpt=_make_excerpt(piece),
                        content_sha256=_sha256(piece),
                    )
                )

        for line in page_md.splitlines():
            stripped = line.strip()
            md_match = _MD_HEADING_RE.match(stripped)
            num_match = (
                _NUM_HEADING_RE.match(stripped)
                if not md_match and len(stripped) < 90
                else None
            )
            if md_match:
                level = len(md_match.group(1))
                heading_text = re.sub(r"[*_`]+", "", md_match.group(2)).strip()
                is_page1_dup_title = (
                    page_num == 1
                    and level == 1
                    and not stack
                    and not section_buffers
                    and _is_duplicate_doc_title(heading_text, inferred_title)
                )
                if is_page1_dup_title:
                    _flush_segment(segment_lines, active_section, active_level, page_num, page_bbox)
                    segment_lines = []
                    if not title and heading_text:
                        inferred_title = heading_text
                    active_section = "Front Matter"
                    active_level = 1
                    continue
                _flush_segment(segment_lines, active_section, active_level, page_num, page_bbox)
                segment_lines = []
                active_level = level
                active_section = _update_heading_stack(stack, active_level, md_match.group(2))
            elif num_match:
                _flush_segment(segment_lines, active_section, active_level, page_num, page_bbox)
                segment_lines = []
                num_token = num_match.group(1).rstrip(".")
                active_level = min(num_token.count(".") + 2, 4) if num_token[0].isdigit() else 2
                active_section = _update_heading_stack(stack, active_level, stripped)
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
