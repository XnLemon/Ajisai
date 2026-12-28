"""High-level AjisaiCoreService coordinating storage, PowerContext, ingestion, and agent runs."""

from __future__ import annotations

import asyncio
import contextlib
import json
import uuid
from pathlib import Path
from typing import Any, Literal

import httpx

from ajisai.agent.harness import AgentHarnessRunner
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
from ajisai.providers.metering import MeteredLLMProvider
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
        if llm is None and embedding is None:
            self._load_runtime_model_overrides()
        self.llm = llm or create_llm_provider(self.settings)
        self.embedding = embedding or create_embedding_provider(self.settings)
        self.tool_registry = tool_registry or ToolRegistry()
        self.harness_registry = ToolRegistry(ToolRegistry.harness_tools())
        self.orchestrator = ResearchAgentOrchestrator(
            settings=self.settings,
            llm=self.llm,
            local_index=self.local_index,
            memory_bridge=self.memory_bridge,
            search_aggregator=self.search_aggregator,
            tool_registry=self.tool_registry,
        )
        self.harness = AgentHarnessRunner(
            settings=self.settings,
            llm=self.llm,
            local_index=self.local_index,
            memory_bridge=self.memory_bridge,
            search_aggregator=self.search_aggregator,
            tool_registry=self.harness_registry,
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

    # --- Runtime Model Settings & Local Gateway Discovery ---

    @property
    def _runtime_model_config_path(self) -> Path:
        return self.settings.data_dir / "runtime_models.json"

    def _load_runtime_model_overrides(self) -> None:
        path = self._runtime_model_config_path
        if not path.is_file():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        allowed = {
            "llm_provider",
            "openai_base_url",
            "openai_api_key",
            "llm_model",
            "embedding_provider",
            "embedding_model",
            "local_llm_base_url",
            "local_llm_model",
            "local_llm_api_key",
        }
        for key, value in data.items():
            if key in allowed and value is not None:
                setattr(self.settings, key, value)

    @staticmethod
    def _mask_api_key(key: str) -> str:
        clean = key.strip()
        if not clean:
            return ""
        if len(clean) <= 8:
            return "***"
        return f"{clean[:3]}...{clean[-4:]}"

    def get_model_config(self) -> dict[str, Any]:
        is_local = self.settings.llm_provider == "local"
        base_url = (
            self.settings.local_llm_base_url if is_local else self.settings.openai_base_url
        )
        raw_key = (
            self.settings.local_llm_api_key if is_local else self.settings.openai_api_key
        )
        return {
            "llm_provider": self.settings.llm_provider,
            "base_url": base_url,
            "llm_model": self.llm.model_name,
            "embedding_provider": self.settings.embedding_provider,
            "embedding_model": self.embedding.model_name,
            "has_api_key": bool(raw_key and raw_key != "local"),
            "api_key_preview": self._mask_api_key(raw_key if raw_key != "local" else ""),
        }

    def update_model_config(
        self,
        *,
        llm_provider: Literal["openai", "local"] | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        llm_model: str | None = None,
        embedding_provider: Literal["openai", "local"] | None = None,
        embedding_model: str | None = None,
    ) -> dict[str, Any]:
        target_provider = llm_provider or self.settings.llm_provider
        self.settings.llm_provider = target_provider

        if target_provider == "local":
            if base_url is not None and base_url.strip():
                self.settings.local_llm_base_url = base_url.strip().rstrip("/")
            if llm_model is not None and llm_model.strip():
                self.settings.local_llm_model = llm_model.strip()
            if api_key is not None:
                self.settings.local_llm_api_key = api_key.strip() or "local"
        else:
            if base_url is not None and base_url.strip():
                self.settings.openai_base_url = base_url.strip().rstrip("/")
            if llm_model is not None and llm_model.strip():
                self.settings.llm_model = llm_model.strip()
            if api_key is not None:
                self.settings.openai_api_key = api_key.strip()

        if embedding_provider is not None:
            self.settings.embedding_provider = embedding_provider
        if embedding_model is not None and embedding_model.strip():
            self.settings.embedding_model = embedding_model.strip()

        self.llm = create_llm_provider(self.settings)
        self.embedding = create_embedding_provider(self.settings)
        self.orchestrator.llm = self.llm
        self.orchestrator.settings = self.settings

        payload = {
            "llm_provider": self.settings.llm_provider,
            "openai_base_url": self.settings.openai_base_url,
            "openai_api_key": self.settings.openai_api_key,
            "llm_model": self.settings.llm_model,
            "embedding_provider": self.settings.embedding_provider,
            "embedding_model": self.settings.embedding_model,
            "local_llm_base_url": self.settings.local_llm_base_url,
            "local_llm_model": self.settings.local_llm_model,
            "local_llm_api_key": self.settings.local_llm_api_key,
        }
        self.settings.ensure_dirs()
        self._runtime_model_config_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return self.get_model_config()

    @staticmethod
    def _extract_model_ids(body: Any) -> list[str]:
        ids: list[str] = []
        if isinstance(body, dict):
            data = body.get("data")
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict) and item.get("id"):
                        ids.append(str(item["id"]))
            ollama_models = body.get("models")
            if isinstance(ollama_models, list):
                for item in ollama_models:
                    if isinstance(item, dict) and item.get("name"):
                        ids.append(str(item["name"]))
        return sorted(set(ids))

    async def fetch_remote_models(
        self,
        *,
        base_url: str,
        api_key: str | None = None,
    ) -> dict[str, Any]:
        clean_url = base_url.strip().rstrip("/")
        if not clean_url:
            return {"ok": False, "base_url": "", "models": [], "error": "Base URL 不能为空"}

        key = api_key.strip() if api_key is not None else ""
        if api_key is None:
            active_url = (
                self.settings.local_llm_base_url
                if self.settings.llm_provider == "local"
                else self.settings.openai_base_url
            ).rstrip("/")
            if clean_url == active_url:
                saved = (
                    self.settings.local_llm_api_key
                    if self.settings.llm_provider == "local"
                    else self.settings.openai_api_key
                )
                if saved and saved != "local":
                    key = saved

        headers: dict[str, str] = {}
        if key:
            headers["Authorization"] = f"Bearer {key}"

        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.get(f"{clean_url}/models", headers=headers)
                if resp.status_code >= 400:
                    return {
                        "ok": False,
                        "base_url": clean_url,
                        "models": [],
                        "error": f"HTTP {resp.status_code}: {resp.text[:160]}",
                    }
                models = self._extract_model_ids(resp.json())
                return {"ok": True, "base_url": clean_url, "models": models}
        except Exception as exc:
            return {
                "ok": False,
                "base_url": clean_url,
                "models": [],
                "error": str(exc),
            }

    async def discover_local_gateways(self) -> list[dict[str, Any]]:
        candidates = [
            {
                "id": "magpie",
                "name": "Magpie",
                "base_url": "http://127.0.0.1:3425/v1",
                "homepage": "https://github.com/yetone/magpie",
            },
            {
                "id": "ollama",
                "name": "Ollama",
                "base_url": "http://127.0.0.1:11434/v1",
                "homepage": "https://ollama.com",
            },
        ]

        async def _probe(item: dict[str, str]) -> dict[str, Any]:
            try:
                async with httpx.AsyncClient(timeout=1.5) as client:
                    resp = await client.get(f"{item['base_url']}/models")
                    if resp.status_code < 400:
                        models = self._extract_model_ids(resp.json())
                        return {
                            **item,
                            "reachable": True,
                            "models": models,
                            "model_count": len(models),
                        }
            except Exception:
                pass
            return {
                **item,
                "reachable": False,
                "models": [],
                "model_count": 0,
            }

        return list(await asyncio.gather(*(_probe(c) for c in candidates)))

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
            parsed = await asyncio.to_thread(parse_file, file_path, title=title)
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
        parsed = await asyncio.to_thread(parse_file, path, title=title)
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
            raise LookupError(f"Project not found: {project_id}")

        rid = run_id or f"run_{uuid.uuid4().hex[:12]}"
        engine = request.engine or self.settings.agent_engine

        async def _broadcast(event: TraceEvent) -> None:
            for q in list(self._run_subscribers.get(rid, ())):
                await q.put(event)
            if on_event is not None:
                await on_event(event)

        try:
            if engine == "harness":
                return await self.harness.run(project, request, run_id=rid, on_event=_broadcast)

            metered = MeteredLLMProvider(self.llm)
            runner = ResearchAgentOrchestrator(
                settings=self.settings,
                llm=metered,
                local_index=self.local_index,
                memory_bridge=self.memory_bridge,
                search_aggregator=self.search_aggregator,
                tool_registry=self.tool_registry,
            )
            result = await runner.run(project, request, run_id=rid, on_event=_broadcast)
            usage = metered.summary()
            result.metrics.model_requests = usage.model_requests
            result.metrics.logical_llm_calls = usage.logical_llm_calls
            result.metrics.prompt_tokens = usage.prompt_tokens
            result.metrics.completion_tokens = usage.completion_tokens
            result.metrics.total_tokens = usage.total_tokens
            result.metrics.unknown_usage_calls = usage.unknown_usage_calls
            result.engine_used = "legacy"
            await self.local_index.save_run(result)
            return result
        finally:
            for q in list(self._run_subscribers.get(rid, ())):
                await q.put(None)

    def steer_run(
        self,
        run_id: str,
        instruction: str,
        *,
        paper_ids: list[str] | None = None,
        allow_discovery: bool | None = None,
    ) -> bool:
        """Queue a mid-turn steering update for an active harness run."""
        return self.harness.steer_run(
            run_id,
            instruction,
            paper_ids=paper_ids,
            allow_discovery=allow_discovery,
        )

    async def start_research_background(
        self,
        project_id: str,
        request: ResearchTaskRequest,
    ) -> ResearchRunResult:
        """Spawn a research run in the background and immediately return the initial running record."""
        project = await self.local_index.get_project(project_id)
        if project is None:
            raise LookupError(f"Project not found: {project_id}")

        rid = f"run_{uuid.uuid4().hex[:12]}"
        engine = request.engine or self.settings.agent_engine
        initial = ResearchRunResult(
            run_id=rid,
            project_id=project_id,
            draft_id=request.draft_id,
            task=request.task,
            actions=list(request.actions),
            status="running",
            engine_used=engine,
        )
        await self.local_index.save_run(initial)
        task = asyncio.create_task(self.run_research(project_id, request, run_id=rid))
        self._background_tasks[rid] = task
        task.add_done_callback(lambda _: self._background_tasks.pop(rid, None))
        return initial

    async def cancel_run(self, run_id: str) -> ResearchRunResult | None:
        """Cancel an active background research run and mark it cancelled idempotently."""
        run = await self.local_index.get_run(run_id)
        if run is None:
            return None
        if run.status != "running":
            return run

        task = self._background_tasks.get(run_id)
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, TimeoutError):
                await asyncio.wait_for(asyncio.shield(task), timeout=2.0)

        updated = await self.local_index.get_run(run_id)
        if updated is not None and updated.status == "running":
            from ajisai.models.domain import utc_now

            updated.status = "cancelled"
            updated.error = "Cancelled by user"
            updated.completed_at = utc_now()
            await self.local_index.save_run(updated)
            for q in list(self._run_subscribers.get(run_id, ())):
                await q.put(None)
        return updated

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
