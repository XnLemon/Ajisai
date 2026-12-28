"""Markdown and plain-text parsing helpers plus shared chunking models."""

from __future__ import annotations

import hashlib
import re
from typing import Literal

from pydantic import BaseModel, Field

from ajisai.models.domain import DraftSection

MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
NUM_HEADING_RE = re.compile(
    r"^((?:\d+(?:\.\d+)*|[IVX]+)\.?)\s+([A-Z][^\n]{2,100}|[\u4e00-\u9fff][^\n]{1,60})$"
)
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
HTML_TAG_RE = re.compile(r"<[^>]+>")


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


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_excerpt(text: str, limit: int = 240) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1].rstrip() + "…"


def split_text_blocks(text: str, max_chars: int = 1600, overlap_chars: int = 160) -> list[str]:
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


def strip_markup(text: str) -> str:
    clean = HTML_COMMENT_RE.sub(" ", text)
    clean = HTML_TAG_RE.sub("", clean)
    return re.sub(r"[*_`]+", "", clean).strip()


def update_heading_stack(stack: list[tuple[int, str]], level: int, heading: str) -> str:
    clean = strip_markup(heading)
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
        match = MD_HEADING_RE.match(line.strip())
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
            current_title = update_heading_stack(stack, level, heading)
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
        for piece in split_text_blocks(sec.text, max_chars=max_chunk_chars):
            chunks.append(
                ParsedChunk(
                    section_path=sec.title,
                    page_start=sec.page_start,
                    page_end=sec.page_end,
                    chunk_index=len(chunks),
                    bbox=None,
                    text=piece,
                    excerpt=make_excerpt(piece),
                    content_sha256=sha256_text(piece),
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
        match = NUM_HEADING_RE.match(stripped)
        if match and len(stripped) < 90:
            num_token = match.group(1).rstrip(".")
            level = min(num_token.count(".") + 2, 4) if num_token[0].isdigit() else 2
            md_lines.append(f"{'#' * level} {stripped}")
        else:
            md_lines.append(line)
    parsed = parse_markdown("\n".join(md_lines), title=title, max_chunk_chars=max_chunk_chars)
    return parsed.model_copy(update={"format": "text", "raw_text": text})
