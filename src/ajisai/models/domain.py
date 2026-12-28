"""Core domain models for projects, papers, drafts, anchors, and citations."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(UTC)


class Project(BaseModel):
    """A research workspace bound to a single PowerContext Scope."""

    project_id: str
    title: str
    description: str = ""
    scope_id: str
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class DraftSection(BaseModel):
    """A parsed section of the user's own paper or draft."""

    section_id: str
    title: str
    level: int = 1
    page_start: int = 1
    page_end: int = 1
    text: str
    order_index: int = 0


class DraftDocument(BaseModel):
    """User's own manuscript / draft being augmented, compared, or rewritten."""

    draft_id: str
    project_id: str
    title: str
    source_path: str | None = None
    format: Literal["markdown", "pdf", "text"] = "markdown"
    raw_text: str
    sections: list[DraftSection] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class PaperRecord(BaseModel):
    """Normalized academic paper metadata across arXiv / OpenAlex / Semantic Scholar."""

    paper_id: str
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str | None = None
    abstract: str = ""
    doi: str | None = None
    arxiv_id: str | None = None
    openalex_id: str | None = None
    s2_paper_id: str | None = None
    url: str | None = None
    pdf_url: str | None = None
    citation_count: int | None = None
    source_provider: str = "unknown"
    local_pdf_path: str | None = None
    ingested: bool = False
    anchor_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class SourceAnchor(BaseModel):
    """Lightweight local provenance anchor paired 1:1 with a PowerContext Source."""

    source_id: str
    project_id: str
    scope_id: str
    kind: Literal["paper", "draft"]
    doc_id: str
    doc_title: str
    section_path: str = "Document"
    page_start: int = 1
    page_end: int = 1
    chunk_index: int = 0
    bbox: list[float] | None = None
    text: str
    excerpt: str
    content_sha256: str
    synced_to_powercontext: bool = False
    powercontext_ref: str | None = None
    created_at: datetime = Field(default_factory=utc_now)

    def format_citation(self) -> str:
        page_label = (
            f"p.{self.page_start}"
            if self.page_start == self.page_end
            else f"pp.{self.page_start}-{self.page_end}"
        )
        return f"[{self.doc_title}, §{self.section_path}, {page_label}]"


class ResolvedCitation(BaseModel):
    """A deterministically verified citation resolved from local anchor storage."""

    source_id: str
    kind: Literal["paper", "draft"] = "paper"
    doc_id: str
    doc_title: str
    section_path: str
    page_start: int
    page_end: int
    bbox: list[float] | None = None
    excerpt: str
    verified: bool = True
    formatted: str
