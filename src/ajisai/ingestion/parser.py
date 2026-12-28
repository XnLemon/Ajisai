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


_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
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


def _strip_markup(text: str) -> str:
    clean = _HTML_COMMENT_RE.sub(" ", text)
    clean = _HTML_TAG_RE.sub("", clean)
    return re.sub(r"[*_`]+", "", clean).strip()


def _update_heading_stack(stack: list[tuple[int, str]], level: int, heading: str) -> str:
    clean = _strip_markup(heading)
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
    clean = _strip_markup(text).replace("#", "").lower()
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", clean).strip()


def _is_standard_section_heading(heading: str) -> bool:
    stripped = _strip_markup(heading)
    if _NUM_HEADING_RE.match(stripped):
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
    union = ht | tt
    return (len(ht & tt) / len(union)) >= 0.8


def _clean_compact(text: str) -> str:
    clean = _HTML_COMMENT_RE.sub(" ", text)
    clean = _HTML_TAG_RE.sub("", clean)
    clean = re.sub(r"-\s*\n\s*", "", clean)
    clean = re.sub(r"[#*_`>]+", " ", clean).lower()
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", clean)


def _char_ngrams(compact: str, n: int = 6) -> set[str]:
    if len(compact) < n:
        return {compact} if compact else set()
    return {compact[i : i + n] for i in range(len(compact) - n + 1)}


def _horiz_overlap(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> bool:
    overlap = min(a[2], b[2]) - max(a[0], b[0])
    min_w = min(a[2] - a[0], b[2] - b[0])
    return min_w > 0 and overlap > 0.35 * min_w


def _vert_gap(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    return max(0.0, max(a[1], b[1]) - min(a[3], b[3]))


def _locate_chunk_bbox(
    chunk_text: str,
    page_size: tuple[float, float],
    lines: list[tuple[float, float, float, float, str]],
) -> list[float] | None:
    page_w, page_h = page_size
    if page_w <= 0 or page_h <= 0 or not lines:
        return None
    chunk_compact = _clean_compact(chunk_text)
    if not chunk_compact:
        return None

    # Very short chunks: match the single closest line
    if len(chunk_compact) < 14:
        best_line: tuple[float, float, float, float] | None = None
        best_ratio = 0.0
        for x0, y0, x1, y1, raw_text in lines:
            if x1 <= x0 or y1 <= y0:
                continue
            lc = _clean_compact(re.sub(r"-\s*$", "", raw_text))
            if not lc:
                continue
            if chunk_compact in lc or lc in chunk_compact:
                ratio = min(len(chunk_compact), len(lc)) / max(len(chunk_compact), len(lc))
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_line = (x0, y0, x1, y1)
        if best_line is None:
            return None
        mx0, my0 = max(0.0, best_line[0]), max(0.0, best_line[1])
        mx1, my1 = min(page_w, best_line[2]), min(page_h, best_line[3])
        if mx1 <= mx0 or my1 <= my0:
            return None
        if ((mx1 - mx0) * (my1 - my0)) / (page_w * page_h) > 0.85:
            return None
        return [round(mx0, 2), round(my0, 2), round(mx1, 2), round(my1, 2)]

    chunk_grams = _char_ngrams(chunk_compact, 6)
    strong: list[tuple[float, float, float, float, int, int]] = []
    short_candidates: list[tuple[float, float, float, float]] = []

    for x0, y0, x1, y1, raw_text in lines:
        if x1 <= x0 or y1 <= y0:
            continue
        lc = _clean_compact(re.sub(r"-\s*$", "", raw_text))
        if not lc:
            continue
        if len(lc) >= 14 and lc in chunk_compact:
            strong.append((x0, y0, x1, y1, chunk_compact.find(lc), len(lc)))
            continue
        if len(lc) >= 18:
            mid = len(lc) // 2
            probes = (lc[:16], lc[max(0, mid - 8) : max(0, mid - 8) + 16], lc[-16:])
            matched_pos = -1
            for probe in probes:
                if len(probe) == 16:
                    idx = chunk_compact.find(probe)
                    if idx != -1:
                        matched_pos = idx
                        break
            if matched_pos != -1:
                lg = _char_ngrams(lc, 6)
                if lg and (len(lg & chunk_grams) / len(lg)) >= 0.65:
                    strong.append((x0, y0, x1, y1, matched_pos, int(len(lc) * 0.85)))
                    continue
        if 3 <= len(lc) < 14 and lc in chunk_compact:
            short_candidates.append((x0, y0, x1, y1))

    if not strong:
        return None

    avg_line_h = sum(item[3] - item[1] for item in strong) / len(strong)
    max_gap = max(36.0, 3.0 * avg_line_h)

    # Cluster strong line matches by horizontal overlap + vertical proximity
    visited = [False] * len(strong)
    clusters: list[list[tuple[float, float, float, float, int, int]]] = []
    for i in range(len(strong)):
        if visited[i]:
            continue
        visited[i] = True
        queue = [i]
        comp: list[tuple[float, float, float, float, int, int]] = []
        while queue:
            cur = queue.pop()
            comp.append(strong[cur])
            cur_box = strong[cur][:4]
            for j in range(len(strong)):
                if visited[j]:
                    continue
                other_box = strong[j][:4]
                if _horiz_overlap(cur_box, other_box) and _vert_gap(cur_box, other_box) <= max_gap:
                    visited[j] = True
                    queue.append(j)
        clusters.append(comp)

    best_cluster = max(
        clusters,
        key=lambda comp: (sum(item[5] for item in comp), -min(item[4] for item in comp)),
    )
    selected_boxes: list[tuple[float, float, float, float]] = [item[:4] for item in best_cluster]

    short_gap = max(22.0, 2.2 * avg_line_h)
    for sc_box in short_candidates:
        if any(
            _horiz_overlap(sc_box, sel) and _vert_gap(sc_box, sel) <= short_gap
            for sel in selected_boxes
        ):
            selected_boxes.append(sc_box)

    mx0 = max(0.0, min(b[0] for b in selected_boxes))
    my0 = max(0.0, min(b[1] for b in selected_boxes))
    mx1 = min(page_w, max(b[2] for b in selected_boxes))
    my1 = min(page_h, max(b[3] for b in selected_boxes))
    if mx1 <= mx0 or my1 <= my0:
        return None

    area_ratio = ((mx1 - mx0) * (my1 - my0)) / (page_w * page_h)
    if area_ratio > 0.85:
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
            page_dict = page.get_text("dict")
            line_records: list[tuple[float, float, float, float, str]] = []
            for block in page_dict.get("blocks", []):
                if int(block.get("type", -1)) != 0:
                    continue
                for line in block.get("lines", []):
                    bbox = line.get("bbox")
                    if not bbox or len(bbox) < 4:
                        continue
                    line_text = "".join(
                        str(span.get("text", "")) for span in line.get("spans", [])
                    ).strip()
                    if line_text:
                        line_records.append(
                            (
                                float(bbox[0]),
                                float(bbox[1]),
                                float(bbox[2]),
                                float(bbox[3]),
                                line_text,
                            )
                        )
            page_blocks[idx + 1] = (
                (float(page.rect.width), float(page.rect.height)),
                line_records,
            )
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
                heading_text = _strip_markup(md_match.group(2))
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
