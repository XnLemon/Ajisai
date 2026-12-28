"""High-level AjisaiCoreService coordinating storage, PowerContext, ingestion, and agent runs."""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Any

from ajisai.agent.orchestrator import EventCallback, ResearchAgentOrchestrator
from ajisai.config import Settings, get_settings
from ajisai.ingestion.parser import (
    build_source_anchors,
    parse_file,
    parse_markdown,
    parse_text,
)
from ajisai.memory.local_index import LocalIndexStore
from ajisai.memory.powercontext_bridge import IngestSyncResult, PowerContextBridge
from ajisai.models.agent import ResearchRunResult, ResearchTaskRequest, TraceEvent
from ajisai.models.domain import DraftDocument, PaperRecord, Project
from ajisai.providers.base import EmbeddingProvider, LLMProvider
from ajisai.providers.factory import create_embedding_provider, create_llm_provider
from ajisai.tools.academic_clients import AcademicSearchAggregator
from ajisai.tools.registry import ToolRegistry


class AjisaiService:
    """Unified application service consumed by FastAPI, CLI, and evaluation harnesses."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        llm: LLMProvider | None = None,
        embedding: EmbeddingProvider | None = None,
        local_index: LocalIndexStore | None = None,
        memory_bridge: PowerContextBridge | None = None,
        search_aggregator: AcademicSearchAggregator | None = None,
        tool_registry: ToolRegistry | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_dirs()
        self.local_index = local_index or LocalIndexStore(self.settings.db_path)
        self.memory_bridge = memory_bridge or PowerContextBridge(self.settings, self.local_index)
        self.search_aggregator = search_aggregator or AcademicSearchAggregator(self.settings)
        self.llm = llm or create_llm_provider(self.settings)
        self.embedding = embedding or create_embedding_provider(self.settings)
        self.tool_registry = tool_registry or ToolRegistry()
        self.orchestrator = ResearchAgentOrchestrator(
            settings=self.settings,
            llm=self.llm,
            local_index=self.local_index,
            memory_bridge=self.memory_bridge,
            search_aggregator=self.search_aggregator,
            tool_registry=self.tool_registry,
        )
        # Live subscriber queues for SSE streaming (run_id -> set of asyncio.Queue)
        self._run_subscribers: dict[str, set[asyncio.Queue[TraceEvent | None]]] = {}
        self._background_tasks: dict[str, asyncio.Task[ResearchRunResult]] = {}

    async def init(self) -> None:
        await self.local_index.init()

    async def health(self) -> dict[str, Any]:
        pc = await self.memory_bridge.health()
        return {
            "status": "ok",
            "llm_provider": self.settings.llm_provider,
            "llm_model": self.llm.model_name,
            "embedding_provider": self.settings.embedding_provider,
            "embedding_model": self.embedding.model_name,
            "db_path": str(self.local_index.db_path),
            "powercontext": pc,
        }

    # --- Projects ---

    async def create_project(self, title: str, description: str = "") -> Project:
        project_id = f"proj_{uuid.uuid4().hex[:10]}"
        provisional_scope = self.settings.scope_id_for_project(project_id)
        project = Project(
            project_id=project_id,
            title=title.strip(),
            description=description.strip(),
            scope_id=provisional_scope,
        )
        await self.local_index.create_project(project)
        canonical_scope = await self.memory_bridge.ensure_project_scope(project)
        if canonical_scope != project.scope_id:
            project = project.model_copy(update={"scope_id": canonical_scope})
        return project

    async def get_project(self, project_id: str) -> Project | None:
        return await self.local_index.get_project(project_id)

    async def list_projects(self) -> list[Project]:
        return await self.local_index.list_projects()

    # --- User Draft Ingestion ---

    async def ingest_draft(
        self,
        project_id: str,
        *,
        title: str | None = None,
        content: str | None = None,
        file_path: str | Path | None = None,
        fmt: str = "markdown",
    ) -> tuple[DraftDocument, IngestSyncResult]:
        """Parse the user's own paper draft and sync its sections to PowerContext + local index."""
        project = await self.local_index.get_project(project_id)
        if project is None:
            raise ValueError(f"Project not found: {project_id}")

        if file_path is not None:
            parsed = parse_file(file_path, title=title)
            source_path_str = str(Path(file_path).resolve())
        elif content is not None:
            if fmt == "text":
                parsed = parse_text(content, title=title)
            else:
                parsed = parse_markdown(content, title=title)
            source_path_str = None
        else:
            raise ValueError("Either `content` or `file_path` must be supplied.")

        draft_id = f"draft_{uuid.uuid4().hex[:10]}"
        draft = DraftDocument(
            draft_id=draft_id,
            project_id=project_id,
            title=title or parsed.title,
            source_path=source_path_str,
            format=parsed.format,
            raw_text=parsed.raw_text,
            sections=parsed.sections,
        )
        await self.local_index.save_draft(draft)

        anchors = build_source_anchors(
            parsed,
            project_id=project_id,
            scope_id=project.scope_id,
            kind="draft",
            doc_id=draft_id,
            doc_title=draft.title,
        )
        sync_res = await self.memory_bridge.ingest_anchors(
            project.scope_id, anchors, flush=(len(anchors) <= 12)
        )
        return draft, sync_res

    # --- Local Reference Paper Ingestion ---

    async def ingest_local_paper(
        self,
        project_id: str,
        *,
        file_path: str | Path,
        title: str | None = None,
        authors: list[str] | None = None,
        year: int | None = None,
    ) -> tuple[PaperRecord, IngestSyncResult]:
        """Allow directly adding a local PDF/Markdown reference paper into a project."""
        project = await self.local_index.get_project(project_id)
        if project is None:
            raise ValueError(f"Project not found: {project_id}")

        path = Path(file_path)
        parsed = parse_file(path, title=title)
        paper_id = f"local:{uuid.uuid4().hex[:10]}"
        paper = PaperRecord(
            paper_id=paper_id,
            title=title or parsed.title,
            authors=authors or [],
            year=year,
            abstract=parsed.chunks[0].excerpt if parsed.chunks else "",
            source_provider="local",
            local_pdf_path=str(path.resolve()) if path.suffix.lower() == ".pdf" else None,
            ingested=True,
            anchor_count=len(parsed.chunks),
        )
        await self.local_index.upsert_paper(project_id, paper)
        anchors = build_source_anchors(
            parsed,
            project_id=project_id,
            scope_id=project.scope_id,
            kind="paper",
            doc_id=paper_id,
            doc_title=paper.title,
        )
        sync_res = await self.memory_bridge.ingest_anchors(project.scope_id, anchors, flush=False)
        await self.memory_bridge.remember_paper_card(project.scope_id, paper, anchors)
        return paper, sync_res

    # --- Research Runs & SSE Subscription ---

    async def run_research(
        self,
        project_id: str,
        request: ResearchTaskRequest,
        *,
        run_id: str | None = None,
        on_event: EventCallback | None = None,
    ) -> ResearchRunResult:
        project = await self.local_index.get_project(project_id)
        if project is None:
            raise ValueError(f"Project not found: {project_id}")

        rid = run_id or f"run_{uuid.uuid4().hex[:12]}"

        async def _broadcast(event: TraceEvent) -> None:
            for q in list(self._run_subscribers.get(rid, ())):
                await q.put(event)
            if on_event is not None:
                await on_event(event)

        try:
            return await self.orchestrator.run(project, request, run_id=rid, on_event=_broadcast)
        finally:
            for q in list(self._run_subscribers.get(rid, ())):
                await q.put(None)

    async def start_research_background(
        self,
        project_id: str,
        request: ResearchTaskRequest,
    ) -> ResearchRunResult:
        """Spawn a research run in the background and immediately return the initial running record."""
        project = await self.local_index.get_project(project_id)
        if project is None:
            raise ValueError(f"Project not found: {project_id}")

        rid = f"run_{uuid.uuid4().hex[:12]}"
        initial = ResearchRunResult(
            run_id=rid,
            project_id=project_id,
            draft_id=request.draft_id,
            task=request.task,
            actions=list(request.actions),
            status="running",
        )
        await self.local_index.save_run(initial)
        task = asyncio.create_task(self.run_research(project_id, request, run_id=rid))
        self._background_tasks[rid] = task
        task.add_done_callback(lambda _: self._background_tasks.pop(rid, None))
        return initial

    def subscribe_run_events(self, run_id: str) -> asyncio.Queue[TraceEvent | None]:
        queue: asyncio.Queue[TraceEvent | None] = asyncio.Queue()
        self._run_subscribers.setdefault(run_id, set()).add(queue)
        return queue

    def unsubscribe_run_events(
        self, run_id: str, queue: asyncio.Queue[TraceEvent | None]
    ) -> None:
        subs = self._run_subscribers.get(run_id)
        if subs:
            subs.discard(queue)
            if not subs:
                self._run_subscribers.pop(run_id, None)
