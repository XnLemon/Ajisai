"""Controlled tool registry (>=5 tools) with validation, exception handling, and metrics."""

from __future__ import annotations

import asyncio
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from ajisai.config import Settings
from ajisai.ingestion.parser import build_source_anchors, parse_pdf, parse_text
from ajisai.memory.local_index import LocalIndexStore
from ajisai.memory.powercontext_bridge import MemoryRecallBundle, PowerContextBridge
from ajisai.models.domain import PaperRecord
from ajisai.prompts.tools import (
    EXTRACT_PAPER_SYSTEM_PROMPT,
    TOOL_DESCRIPTIONS,
    build_extract_paper_prompt,
)
from ajisai.providers.base import ChatMessage, LLMProvider, ToolDefinition
from ajisai.tools.academic_clients import AcademicSearchAggregator, merge_and_deduplicate_papers

_SAFE_FILENAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")


class ToolResult(BaseModel):
    """Structured result emitted by every controlled tool call."""

    tool_name: str
    ok: bool
    data: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    duration_ms: int = 0


@dataclass
class ToolContext:
    """Shared runtime dependencies injected into controlled tools."""

    project_id: str
    scope_id: str
    settings: Settings
    local_index: LocalIndexStore
    memory_bridge: PowerContextBridge
    search_aggregator: AcademicSearchAggregator
    llm: LLMProvider | None = None
    draft_id: str | None = None
    http_client: httpx.AsyncClient | None = None
    local_recall_only: bool = False
    # Harness authorization, visibility, and runtime staging boundaries
    allowed_paper_ids: set[str] | None = None
    allow_discovery: bool = True
    scope_version: int = 1
    verify_rounds_remaining: int = 0
    find_evidence_mode: Literal["disabled", "rank", "verify"] = "rank"
    visible_source_ids: set[str] = field(default_factory=set)
    runtime_artifacts: dict[str, Any] = field(default_factory=dict)
    staged_deliverables: dict[str, Any] = field(default_factory=dict)


def resolve_authorized_doc_ids(
    ctx: ToolContext,
    requested_ids: list[str] | None,
    *,
    require_non_empty: bool = False,
) -> list[str] | None:
    """Validate requested paper IDs against `ctx.allowed_paper_ids` without broadening empty scopes."""
    cleaned = list(dict.fromkeys(str(pid).strip() for pid in (requested_ids or []) if str(pid).strip()))
    if requested_ids is not None and not cleaned:
        raise ValueError("`paper_ids` must be non-empty when explicitly provided.")
    if ctx.allowed_paper_ids is not None:
        if not ctx.allowed_paper_ids:
            raise ValueError("Authorized paper scope is empty; no papers may be queried.")
        if cleaned:
            unauthorized = [pid for pid in cleaned if pid not in ctx.allowed_paper_ids]
            if unauthorized:
                raise ValueError(
                    f"Unauthorized paper_ids outside current scope: {', '.join(unauthorized)}"
                )
            return cleaned
        return sorted(ctx.allowed_paper_ids)
    if require_non_empty and not cleaned:
        raise ValueError("`paper_ids` must contain at least one paper_id.")
    return cleaned or None


class ControlledTool(ABC):
    """Base contract for a controlled, auditable agent tool."""

    name: str
    description: str
    parameters: dict[str, Any]
    read_only: bool = True
    requires_discovery: bool = False

    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=self.parameters,
        )

    @abstractmethod
    async def execute(self, ctx: ToolContext, **kwargs: Any) -> dict[str, Any]:
        """Run tool logic and return JSON-serializable data."""


class SearchPapersTool(ControlledTool):
    """Tool 1: Federated academic search across arXiv, OpenAlex, and optional Semantic Scholar."""

    name = "search_papers"
    description = TOOL_DESCRIPTIONS[name]
    read_only = True
    requires_discovery = True
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Academic search query string."},
            "max_results": {"type": "integer", "default": 6, "minimum": 1, "maximum": 20},
            "providers": {
                "type": "array",
                "items": {"type": "string", "enum": ["arxiv", "openalex", "semantic_scholar"]},
            },
        },
        "required": ["query"],
    }

    async def execute(self, ctx: ToolContext, **kwargs: Any) -> dict[str, Any]:
        if not ctx.allow_discovery:
            raise ValueError("External paper discovery is disabled for the current scope.")
        query = str(kwargs["query"]).strip()
        if not query:
            raise ValueError("`query` must be non-empty.")
        max_results = int(kwargs.get("max_results", ctx.settings.max_papers_per_search))
        providers = kwargs.get("providers")

        papers, warnings = await ctx.search_aggregator.search(
            query, max_results=max_results, providers=providers
        )
        for paper in papers:
            await ctx.local_index.upsert_paper(ctx.project_id, paper)

        return {
            "query": query,
            "count": len(papers),
            "warnings": warnings,
            "papers": [
                {
                    "paper_id": p.paper_id,
                    "title": p.title,
                    "year": p.year,
                    "venue": p.venue,
                    "citation_count": p.citation_count,
                    "has_pdf": bool(p.pdf_url),
                    "abstract_preview": p.abstract[:300],
                }
                for p in papers
            ],
        }


class GetPaperDetailsTool(ControlledTool):
    """Tool 2: Inspect enriched metadata and ingestion state of a specific paper."""

    name = "get_paper_details"
    description = TOOL_DESCRIPTIONS[name]
    parameters = {
        "type": "object",
        "properties": {
            "paper_id": {"type": "string", "description": "Canonical paper_id (e.g. arxiv:2401.12345)."},
        },
        "required": ["paper_id"],
    }

    async def execute(self, ctx: ToolContext, **kwargs: Any) -> dict[str, Any]:
        paper_id = str(kwargs["paper_id"]).strip()
        if not ctx.allow_discovery and ctx.allowed_paper_ids is not None and paper_id not in ctx.allowed_paper_ids:
            raise ValueError(f"Paper `{paper_id}` is outside the authorized paper scope.")
        paper = await ctx.local_index.get_paper(ctx.project_id, paper_id)
        if paper is None:
            if not ctx.allow_discovery:
                raise ValueError(f"Paper not found in authorized project scope: {paper_id}")
            fetched = await ctx.search_aggregator.get_details(paper_id)
            if fetched is None:
                raise ValueError(f"Paper not found: {paper_id}")
            paper = await ctx.local_index.upsert_paper(ctx.project_id, fetched)
        return {"paper": paper.model_dump(mode="json")}


class DownloadAndIngestPaperTool(ControlledTool):
    """Tool 3: Download paper PDF, parse sections/pages, push Sources to PowerContext + local index."""

    name = "download_and_ingest_paper"
    description = TOOL_DESCRIPTIONS[name]
    read_only = False
    parameters = {
        "type": "object",
        "properties": {
            "paper_id": {"type": "string", "description": "Canonical paper_id to download and ingest."},
            "flush_memory": {"type": "boolean", "default": False},
        },
        "required": ["paper_id"],
    }

    async def execute(self, ctx: ToolContext, **kwargs: Any) -> dict[str, Any]:
        paper_id = str(kwargs["paper_id"]).strip()
        flush_memory = bool(kwargs.get("flush_memory", False))
        if not ctx.allow_discovery and ctx.allowed_paper_ids is not None and paper_id not in ctx.allowed_paper_ids:
            raise ValueError(f"Paper `{paper_id}` is outside the authorized paper scope.")

        paper = await ctx.local_index.get_paper(ctx.project_id, paper_id)
        if paper is None:
            if not ctx.allow_discovery:
                raise ValueError(f"Paper not found in authorized project scope: {paper_id}")
            fetched = await ctx.search_aggregator.get_details(paper_id)
            if fetched is None:
                raise ValueError(f"Paper not found in catalog or upstream: {paper_id}")
            paper = await ctx.local_index.upsert_paper(ctx.project_id, fetched)

        if paper.ingested and paper.anchor_count > 0:
            existing_anchors = await ctx.local_index.list_anchors(
                ctx.project_id, kind="paper", doc_id=paper.paper_id, limit=50
            )
            return {
                "paper_id": paper.paper_id,
                "title": paper.title,
                "already_ingested": True,
                "ingested_mode": "cached",
                "anchor_count": len(existing_anchors),
                "sample_source_ids": [a.source_id for a in existing_anchors[:5]],
            }

        ctx.settings.ensure_dirs()
        local_pdf_path: Path | None = None
        ingested_mode = "abstract_fallback"
        download_warning: str | None = None

        if paper.local_pdf_path and Path(paper.local_pdf_path).exists():
            local_pdf_path = Path(paper.local_pdf_path)
            ingested_mode = "pdf"
        elif paper.pdf_url:
            try:
                local_pdf_path = await self._download_pdf(ctx, paper)
                ingested_mode = "pdf"
            except Exception as exc:
                download_warning = f"PDF download failed ({exc}); fell back to abstract ingestion."

        if local_pdf_path is not None and local_pdf_path.exists():
            parsed = await asyncio.to_thread(parse_pdf, local_pdf_path, title=paper.title)
        else:
            fallback_text = (
                f"# {paper.title}\n\n"
                f"Authors: {', '.join(paper.authors)}\n"
                f"Year: {paper.year or 'N/A'} | Venue: {paper.venue or 'N/A'}\n\n"
                f"## Abstract\n\n{paper.abstract or 'No abstract available.'}"
            )
            parsed = parse_text(fallback_text, title=paper.title)

        anchors = build_source_anchors(
            parsed,
            project_id=ctx.project_id,
            scope_id=ctx.scope_id,
            kind="paper",
            doc_id=paper.paper_id,
            doc_title=paper.title,
        )
        sync_result = await ctx.memory_bridge.ingest_anchors(
            ctx.scope_id, anchors, flush=flush_memory
        )
        paper_card_remembered = await ctx.memory_bridge.remember_paper_card(
            ctx.scope_id, paper, anchors
        )
        await ctx.local_index.mark_paper_ingested(
            ctx.project_id,
            paper.paper_id,
            anchor_count=len(anchors),
            local_pdf_path=str(local_pdf_path) if local_pdf_path else None,
        )

        return {
            "paper_id": paper.paper_id,
            "title": paper.title,
            "already_ingested": False,
            "ingested_mode": ingested_mode,
            "page_count": parsed.page_count,
            "section_count": len(parsed.sections),
            "anchor_count": len(anchors),
            "synced_to_powercontext": sync_result.synced_to_powercontext,
            "paper_card_remembered": paper_card_remembered,
            "memory_backend": sync_result.backend,
            "warning": download_warning or sync_result.warning,
            "sample_source_ids": [a.source_id for a in anchors[:5]],
        }

    async def _download_pdf(self, ctx: ToolContext, paper: PaperRecord) -> Path:
        assert paper.pdf_url is not None
        safe_name = _SAFE_FILENAME_RE.sub("_", paper.paper_id).strip("_")[:80]
        dest = ctx.settings.papers_dir / f"{safe_name}.pdf"

        if ctx.http_client is not None:
            resp = await ctx.http_client.get(
                paper.pdf_url, timeout=ctx.settings.search_timeout_seconds
            )
            resp.raise_for_status()
            content = resp.content
        else:
            async with httpx.AsyncClient(
                timeout=ctx.settings.search_timeout_seconds, follow_redirects=True
            ) as client:
                resp = await client.get(
                    paper.pdf_url, headers={"User-Agent": "AjisaiResearchAgent/0.1"}
                )
                resp.raise_for_status()
                content = resp.content

        if not content.startswith(b"%PDF"):
            raise ValueError("Downloaded payload is not a valid PDF header.")
        dest.write_bytes(content)
        return dest


class RecallMemoryTool(ControlledTool):
    """Tool 4: Recall scoped context from PowerContext paired with local verbatim SourceAnchors."""

    name = "recall_memory"
    description = TOOL_DESCRIPTIONS[name]
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Natural-language recall query."},
            "limit": {"type": "integer", "default": 10, "minimum": 1, "maximum": 30},
            "kind": {"type": "string", "enum": ["paper", "draft"]},
            "doc_ids": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["query"],
    }

    async def execute(self, ctx: ToolContext, **kwargs: Any) -> dict[str, Any]:
        query = str(kwargs["query"]).strip()
        limit = int(kwargs.get("limit", 10))
        kind = kwargs.get("kind")
        raw_doc_ids = kwargs.get("doc_ids")
        if kind == "draft":
            doc_ids = list(raw_doc_ids) if raw_doc_ids is not None else None
        else:
            doc_ids = resolve_authorized_doc_ids(ctx, raw_doc_ids)

        if ctx.local_recall_only:
            anchors = await ctx.local_index.search_anchors_fts(
                ctx.project_id, query, limit=limit, kind=kind, doc_ids=doc_ids
            )
            bundle = MemoryRecallBundle(
                query=query, scope_id=ctx.scope_id, backend="local_fallback", anchors=anchors
            )
        else:
            bundle = await ctx.memory_bridge.recall(
                ctx.project_id, ctx.scope_id, query, limit=limit, kind=kind, doc_ids=doc_ids
            )
        if ctx.allowed_paper_ids is not None:
            filtered = [
                a for a in bundle.anchors if a.kind != "paper" or a.doc_id in ctx.allowed_paper_ids
            ]
            bundle = bundle.model_copy(update={"anchors": filtered})
        for anchor in bundle.anchors:
            ctx.visible_source_ids.add(anchor.source_id)
        return {
            "query": query,
            "backend": bundle.backend,
            "prepared_bytes": bundle.prepared_bytes,
            "memory_hit_count": len(bundle.memory_hits),
            "anchor_count": len(bundle.anchors),
            "warning": bundle.warning,
            "anchors": [
                {
                    "source_id": a.source_id,
                    "doc_id": a.doc_id,
                    "doc_title": a.doc_title,
                    "kind": a.kind,
                    "section_path": a.section_path,
                    "page_start": a.page_start,
                    "page_end": a.page_end,
                    "excerpt": a.excerpt,
                }
                for a in bundle.anchors
            ],
        }


class InspectUserDraftTool(ControlledTool):
    """Tool 5: Inspect the user's own paper draft sections and anchors."""

    name = "inspect_user_draft"
    description = TOOL_DESCRIPTIONS[name]
    parameters = {
        "type": "object",
        "properties": {
            "draft_id": {"type": "string", "description": "Draft ID (defaults to active run draft)."},
            "section_query": {
                "type": "string",
                "description": "Optional section title substring to focus on.",
            },
        },
    }

    async def execute(self, ctx: ToolContext, **kwargs: Any) -> dict[str, Any]:
        draft_id = kwargs.get("draft_id") or ctx.draft_id
        draft = None
        if draft_id:
            draft = await ctx.local_index.get_draft(str(draft_id))
        else:
            drafts = await ctx.local_index.list_drafts(ctx.project_id)
            draft = drafts[0] if drafts else None

        if draft is None:
            return {"found": False, "message": "No draft uploaded in this project."}

        section_query = str(kwargs.get("section_query") or "").strip().lower()
        sections = draft.sections
        if section_query:
            matched = [s for s in sections if section_query in s.title.lower()]
            if matched:
                sections = matched

        anchors = await ctx.local_index.list_anchors(
            ctx.project_id, kind="draft", doc_id=draft.draft_id, limit=60
        )
        for anchor in anchors[:15]:
            ctx.visible_source_ids.add(anchor.source_id)
        return {
            "found": True,
            "draft_id": draft.draft_id,
            "title": draft.title,
            "section_count": len(draft.sections),
            "sections": [
                {
                    "section_id": s.section_id,
                    "title": s.title,
                    "page_start": s.page_start,
                    "page_end": s.page_end,
                    "preview": s.text[:600],
                }
                for s in sections[:10]
            ],
            "anchor_ids": [a.source_id for a in anchors[:15]],
        }


class PaperDimensionExtract(BaseModel):
    research_problem: str
    method: str
    metrics_and_results: str
    innovations: str
    limitations: str
    citation_ids: list[str] = Field(default_factory=list)


class ComparePapersTool(ControlledTool):
    """Tool 6: Extract structured comparison dimensions across ingested papers & user draft."""

    name = "compare_papers"
    description = TOOL_DESCRIPTIONS[name]
    parameters = {
        "type": "object",
        "properties": {
            "paper_ids": {"type": "array", "items": {"type": "string"}},
            "focus_query": {"type": "string", "default": "method evaluation metrics limitations"},
        },
    }

    async def execute(self, ctx: ToolContext, **kwargs: Any) -> dict[str, Any]:
        paper_ids: list[str] = list(kwargs.get("paper_ids") or [])
        focus_query = str(kwargs.get("focus_query") or "research problem method metrics limitations")

        if not paper_ids:
            ingested = await ctx.local_index.list_papers(ctx.project_id, ingested_only=True)
            paper_ids = [p.paper_id for p in ingested[:6]]

        rows: list[dict[str, Any]] = []
        for pid in paper_ids:
            paper = await ctx.local_index.get_paper(ctx.project_id, pid)
            if paper is None:
                continue
            anchors = await ctx.local_index.search_anchors_fts(
                ctx.project_id, focus_query, kind="paper", doc_ids=[pid], limit=6
            )
            if ctx.llm is not None and anchors:
                extracted = await ctx.llm.structured_output(
                    [
                        ChatMessage(role="system", content=EXTRACT_PAPER_SYSTEM_PROMPT),
                        ChatMessage(
                            role="user",
                            content=build_extract_paper_prompt(paper.title, anchors),
                        ),
                    ],
                    PaperDimensionExtract,
                )
                rows.append(
                    {
                        "doc_id": paper.paper_id,
                        "title": paper.title,
                        **extracted.model_dump(),
                    }
                )
            else:
                rows.append(
                    {
                        "doc_id": paper.paper_id,
                        "title": paper.title,
                        "research_problem": paper.abstract[:220] or "See source anchors.",
                        "method": anchors[0].excerpt if anchors else "Not extracted (no LLM).",
                        "metrics_and_results": "See source anchors.",
                        "innovations": "See source anchors.",
                        "limitations": "See source anchors.",
                        "citation_ids": [a.source_id for a in anchors[:3]],
                    }
                )

        return {"compared_count": len(rows), "rows": rows}


class TracePaperReferencesTool(ControlledTool):
    """Tool 7: Backward-trace OpenAlex referenced_works from seed papers to catch foundational works."""

    name = "trace_paper_references"
    description = TOOL_DESCRIPTIONS[name]
    read_only = True
    requires_discovery = True
    parameters = {
        "type": "object",
        "properties": {
            "paper_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "1-3 seed canonical paper_ids whose bibliographies should be traced.",
            },
            "max_results": {"type": "integer", "default": 8, "minimum": 1, "maximum": 20},
        },
        "required": ["paper_ids"],
    }

    async def execute(self, ctx: ToolContext, **kwargs: Any) -> dict[str, Any]:
        if not ctx.allow_discovery:
            raise ValueError("External reference tracing is disabled for the current scope.")
        raw_ids = [str(pid).strip() for pid in (kwargs.get("paper_ids") or []) if str(pid).strip()]
        seed_ids = list(dict.fromkeys(raw_ids))[:3]
        if not seed_ids:
            raise ValueError("`paper_ids` must contain at least one seed paper_id.")
        max_results = int(kwargs.get("max_results", ctx.settings.max_papers_per_search))

        used_seeds: list[str] = []
        ref_lists: list[list[PaperRecord]] = []
        warnings: list[str] = []
        for pid in seed_ids:
            seed = await ctx.local_index.get_paper(ctx.project_id, pid)
            if seed is None:
                seed = await ctx.search_aggregator.get_details(pid)
                if seed is None:
                    warnings.append(f"seed_not_found: {pid}")
                    continue
                seed = await ctx.local_index.upsert_paper(ctx.project_id, seed)
            used_seeds.append(seed.paper_id)
            refs, ref_warns = await ctx.search_aggregator.get_references(
                seed, max_results=max_results
            )
            if refs:
                ref_lists.append(refs)
            warnings.extend(ref_warns)

        fused = merge_and_deduplicate_papers([], provider_lists=ref_lists)[:max_results]
        for paper in fused:
            await ctx.local_index.upsert_paper(ctx.project_id, paper)

        return {
            "seed_paper_ids": used_seeds,
            "count": len(fused),
            "warnings": warnings,
            "papers": [
                {
                    "paper_id": p.paper_id,
                    "title": p.title,
                    "year": p.year,
                    "venue": p.venue,
                    "citation_count": p.citation_count,
                    "has_pdf": bool(p.pdf_url),
                    "abstract_preview": p.abstract[:300],
                }
                for p in fused
            ],
        }


class ToolRegistry:
    """Registry that executes controlled tools with uniform error handling and latency metrics."""

    def __init__(self, tools: list[ControlledTool] | None = None) -> None:
        self._tools: dict[str, ControlledTool] = {}
        for tool in tools or self.default_tools():
            self.register(tool)

    @staticmethod
    def default_tools() -> list[ControlledTool]:
        return [
            SearchPapersTool(),
            GetPaperDetailsTool(),
            TracePaperReferencesTool(),
            DownloadAndIngestPaperTool(),
            RecallMemoryTool(),
            InspectUserDraftTool(),
            ComparePapersTool(),
        ]

    @staticmethod
    def harness_tools() -> list[ControlledTool]:
        """Tool suite exposed to the RFC 0001 native function-calling Agent Harness."""
        from ajisai.tools.delivery_tools import (
            SubmitAugmentTool,
            SubmitCompareTool,
            SubmitRewriteTool,
        )
        from ajisai.tools.research_tools import (
            ExtractEvidenceFactsTool,
            FindEvidenceTool,
            ReadPassageTool,
            SearchPassagesTool,
            UpdatePlanTool,
        )

        return [
            SearchPapersTool(),
            GetPaperDetailsTool(),
            TracePaperReferencesTool(),
            DownloadAndIngestPaperTool(),
            RecallMemoryTool(),
            InspectUserDraftTool(),
            SearchPassagesTool(),
            ReadPassageTool(),
            FindEvidenceTool(),
            ExtractEvidenceFactsTool(),
            UpdatePlanTool(),
            SubmitAugmentTool(),
            SubmitCompareTool(),
            SubmitRewriteTool(),
        ]

    def register(self, tool: ControlledTool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> ControlledTool | None:
        return self._tools.get(name)

    def list_definitions(self) -> list[ToolDefinition]:
        return [t.definition() for t in self._tools.values()]

    def definitions_for(self, names: Iterable[str]) -> list[ToolDefinition]:
        defs: list[ToolDefinition] = []
        for name in names:
            tool = self._tools.get(name)
            if tool is not None:
                defs.append(tool.definition())
        return defs

    def names(self) -> list[str]:
        return list(self._tools.keys())

    async def invoke(self, name: str, ctx: ToolContext, **kwargs: Any) -> ToolResult:
        started = time.perf_counter()
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(
                tool_name=name,
                ok=False,
                error=f"Unknown controlled tool: {name}",
                duration_ms=0,
            )
        try:
            data = await tool.execute(ctx, **kwargs)
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return ToolResult(tool_name=name, ok=True, data=data, duration_ms=elapsed_ms)
        except Exception as exc:
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return ToolResult(
                tool_name=name,
                ok=False,
                error=str(exc),
                duration_ms=elapsed_ms,
            )
