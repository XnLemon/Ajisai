"""FastAPI HTTP + SSE application serving Ajisai Core to CLI and future Tauri clients."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from ajisai.config import Settings
from ajisai.models.agent import ResearchTaskRequest
from ajisai.service import AjisaiService


class CreateProjectRequest(BaseModel):
    title: str = Field(..., min_length=1)
    description: str = ""


class UploadDraftRequest(BaseModel):
    title: str | None = None
    content: str = Field(..., min_length=1)
    format: Literal["markdown", "text"] = "markdown"


class ImportDraftFileRequest(BaseModel):
    file_path: str = Field(..., min_length=1)
    title: str | None = None


class ImportPaperFileRequest(BaseModel):
    file_path: str = Field(..., min_length=1)
    title: str | None = None


class DirectSearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    max_results: int = Field(default=6, ge=1, le=20)
    providers: list[str] | None = None


class IngestPaperRequest(BaseModel):
    paper_id: str = Field(..., min_length=1)
    flush_memory: bool = False


class FetchModelsRequest(BaseModel):
    base_url: str = Field(..., min_length=1)
    api_key: str | None = None


class UpdateModelConfigRequest(BaseModel):
    llm_provider: Literal["openai", "local"] | None = None
    base_url: str | None = None
    api_key: str | None = None
    llm_model: str | None = None
    embedding_provider: Literal["openai", "local"] | None = None
    embedding_model: str | None = None


class SteerRunRequest(BaseModel):
    instruction: str = Field(..., min_length=1)
    paper_ids: list[str] | None = None
    allow_discovery: bool | None = None


def create_app(
    *,
    service: AjisaiService | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    """Create and configure the Ajisai FastAPI app."""
    svc = service or AjisaiService(settings=settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await svc.init()
        yield

    app = FastAPI(
        title="Ajisai Core API",
        version="0.1.0",
        description="Autonomous planning & tool-calling scientific literature agent backed by PowerContext.",
        lifespan=lifespan,
    )
    # Allow future Tauri Desktop / Android WebView origins cleanly
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.service = svc

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return await svc.health()

    @app.get("/v1/settings/models")
    async def get_model_settings() -> dict[str, Any]:
        return svc.get_model_config()

    @app.put("/v1/settings/models")
    async def update_model_settings(req: UpdateModelConfigRequest) -> dict[str, Any]:
        return svc.update_model_config(
            llm_provider=req.llm_provider,
            base_url=req.base_url,
            api_key=req.api_key,
            llm_model=req.llm_model,
            embedding_provider=req.embedding_provider,
            embedding_model=req.embedding_model,
        )

    @app.post("/v1/settings/models/fetch")
    async def fetch_models(req: FetchModelsRequest) -> dict[str, Any]:
        return await svc.fetch_remote_models(base_url=req.base_url, api_key=req.api_key)

    @app.get("/v1/settings/gateways/discover")
    async def discover_gateways() -> dict[str, Any]:
        gateways = await svc.discover_local_gateways()
        return {"gateways": gateways}

    @app.post("/v1/projects")
    async def create_project(req: CreateProjectRequest) -> dict[str, Any]:
        project = await svc.create_project(req.title, req.description)
        return project.model_dump(mode="json")

    @app.get("/v1/projects")
    async def list_projects() -> dict[str, Any]:
        projects = await svc.list_projects()
        return {"projects": [p.model_dump(mode="json") for p in projects]}

    @app.get("/v1/projects/{project_id}")
    async def get_project(project_id: str) -> dict[str, Any]:
        project = await svc.get_project(project_id)
        if project is None:
            raise HTTPException(status_code=404, detail="Project not found")
        drafts = await svc.local_index.list_drafts(project_id)
        papers = await svc.local_index.list_papers(project_id)
        return {
            "project": project.model_dump(mode="json"),
            "draft_count": len(drafts),
            "paper_count": len(papers),
            "ingested_paper_count": sum(1 for p in papers if p.ingested),
        }

    @app.post("/v1/projects/{project_id}/drafts")
    async def upload_draft(project_id: str, req: UploadDraftRequest) -> dict[str, Any]:
        try:
            draft, sync = await svc.ingest_draft(
                project_id,
                title=req.title,
                content=req.content,
                fmt=req.format,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            "draft": draft.model_dump(mode="json"),
            "sync": sync.model_dump(mode="json"),
        }

    @app.post("/v1/projects/{project_id}/drafts/import-file")
    async def import_draft_file(project_id: str, req: ImportDraftFileRequest) -> dict[str, Any]:
        if not Path(req.file_path).is_file():
            raise HTTPException(status_code=400, detail="File not found")
        try:
            draft, sync = await svc.ingest_draft(
                project_id,
                file_path=req.file_path,
                title=req.title,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            "draft": draft.model_dump(mode="json"),
            "sync": sync.model_dump(mode="json"),
        }

    @app.get("/v1/projects/{project_id}/drafts")
    async def list_drafts(project_id: str) -> dict[str, Any]:
        drafts = await svc.local_index.list_drafts(project_id)
        return {"drafts": [d.model_dump(mode="json") for d in drafts]}

    @app.get("/v1/projects/{project_id}/papers")
    async def list_papers(
        project_id: str, ingested_only: bool = Query(default=False)
    ) -> dict[str, Any]:
        papers = await svc.local_index.list_papers(project_id, ingested_only=ingested_only)
        return {"papers": [p.model_dump(mode="json") for p in papers]}

    @app.get("/v1/projects/{project_id}/paper-file/{paper_id:path}")
    async def get_paper_file(project_id: str, paper_id: str) -> FileResponse:
        paper = await svc.local_index.get_paper(project_id, paper_id)
        if paper is None or not paper.local_pdf_path or not Path(paper.local_pdf_path).is_file():
            raise HTTPException(status_code=404, detail="Local PDF file not available")
        return FileResponse(
            paper.local_pdf_path,
            media_type="application/pdf",
            content_disposition_type="inline",
        )

    @app.get("/v1/projects/{project_id}/draft-file/{draft_id}")
    async def get_draft_file(project_id: str, draft_id: str) -> FileResponse:
        draft = await svc.local_index.get_draft(draft_id)
        if (
            draft is None
            or draft.project_id != project_id
            or not draft.source_path
            or not Path(draft.source_path).is_file()
            or Path(draft.source_path).suffix.lower() != ".pdf"
        ):
            raise HTTPException(status_code=404, detail="Local PDF file not available")
        return FileResponse(
            draft.source_path,
            media_type="application/pdf",
            content_disposition_type="inline",
        )

    @app.post("/v1/projects/{project_id}/papers/search")
    async def search_papers(project_id: str, req: DirectSearchRequest) -> dict[str, Any]:
        project = await svc.get_project(project_id)
        if project is None:
            raise HTTPException(status_code=404, detail="Project not found")
        papers, warnings = await svc.search_aggregator.search(
            req.query, max_results=req.max_results, providers=req.providers
        )
        for p in papers:
            await svc.local_index.upsert_paper(project_id, p)
        return {
            "count": len(papers),
            "warnings": warnings,
            "papers": [p.model_dump(mode="json") for p in papers],
        }

    @app.post("/v1/projects/{project_id}/papers/ingest")
    async def ingest_paper(project_id: str, req: IngestPaperRequest) -> dict[str, Any]:
        project = await svc.get_project(project_id)
        if project is None:
            raise HTTPException(status_code=404, detail="Project not found")
        from ajisai.tools.registry import ToolContext

        ctx = ToolContext(
            project_id=project_id,
            scope_id=project.scope_id,
            settings=svc.settings,
            local_index=svc.local_index,
            memory_bridge=svc.memory_bridge,
            search_aggregator=svc.search_aggregator,
            llm=svc.llm,
        )
        res = await svc.tool_registry.invoke(
            "download_and_ingest_paper",
            ctx,
            paper_id=req.paper_id,
            flush_memory=req.flush_memory,
        )
        if not res.ok:
            raise HTTPException(status_code=400, detail=res.error or "Ingestion failed")
        return res.data

    @app.post("/v1/projects/{project_id}/papers/import-file")
    async def import_local_paper_file(
        project_id: str, req: ImportPaperFileRequest
    ) -> dict[str, Any]:
        if not Path(req.file_path).is_file():
            raise HTTPException(status_code=400, detail="File not found")
        try:
            paper, sync = await svc.ingest_local_paper(
                project_id,
                file_path=req.file_path,
                title=req.title,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            "paper": paper.model_dump(mode="json"),
            "sync": sync.model_dump(mode="json"),
        }

    @app.get("/v1/projects/{project_id}/anchors/{source_id:path}")
    async def get_anchor(project_id: str, source_id: str) -> dict[str, Any]:
        anchor = await svc.local_index.get_anchor(source_id)
        if anchor is None or anchor.project_id != project_id:
            raise HTTPException(status_code=404, detail="Anchor not found")
        return anchor.model_dump(mode="json")

    @app.post("/v1/projects/{project_id}/runs")
    async def create_run(
        project_id: str,
        req: ResearchTaskRequest,
        sync: bool = Query(default=False, description="Wait for run completion before returning."),
    ) -> dict[str, Any]:
        try:
            if sync:
                result = await svc.run_research(project_id, req)
            else:
                result = await svc.start_research_background(project_id, req)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return result.model_dump(mode="json")

    @app.get("/v1/projects/{project_id}/runs")
    async def list_runs(project_id: str) -> dict[str, Any]:
        runs = await svc.local_index.list_runs(project_id)
        return {"runs": [r.model_dump(mode="json") for r in runs]}

    @app.get("/v1/runs/{run_id}")
    async def get_run(run_id: str) -> dict[str, Any]:
        run = await svc.local_index.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        return run.model_dump(mode="json")

    @app.get("/v1/runs/{run_id}/trace")
    async def get_run_trace(run_id: str) -> dict[str, Any]:
        run = await svc.local_index.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        events = await svc.local_index.list_trace_events(run_id, after_seq=0)
        return {"events": [e.model_dump(mode="json") for e in events]}

    @app.post("/v1/runs/{run_id}/cancel")
    async def cancel_run(run_id: str) -> dict[str, Any]:
        run = await svc.cancel_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        return run.model_dump(mode="json")

    @app.post("/v1/runs/{run_id}/steer")
    async def steer_run(run_id: str, req: SteerRunRequest) -> dict[str, Any]:
        try:
            accepted = await svc.steer_run(
                run_id,
                req.instruction,
                paper_ids=req.paper_ids,
                allow_discovery=req.allow_discovery,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not accepted:
            raise HTTPException(status_code=409, detail="Run is not an active steerable harness session")
        return {"run_id": run_id, "queued": True}

    @app.get("/v1/runs/{run_id}/events")
    async def stream_run_events(
        run_id: str,
        after_seq: int = Query(default=0, ge=0),
    ) -> EventSourceResponse:
        run = await svc.local_index.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")

        async def event_generator() -> AsyncIterator[dict[str, str]]:
            queue = svc.subscribe_run_events(run_id)
            last_seq = after_seq
            try:
                history = await svc.local_index.list_trace_events(run_id, after_seq=last_seq)
                for evt in history:
                    last_seq = max(last_seq, evt.seq)
                    yield {
                        "id": str(evt.seq),
                        "event": evt.event_type,
                        "data": json.dumps(evt.model_dump(mode="json"), ensure_ascii=False),
                    }
                    if evt.event_type in {"run_completed", "run_failed", "run_cancelled"}:
                        return

                current_run = await svc.local_index.get_run(run_id)
                if current_run and current_run.status in {"completed", "failed", "cancelled"}:
                    return

                while True:
                    evt = await queue.get()
                    if evt is None:
                        break
                    if evt.seq <= last_seq:
                        continue
                    last_seq = evt.seq
                    yield {
                        "id": str(evt.seq),
                        "event": evt.event_type,
                        "data": json.dumps(evt.model_dump(mode="json"), ensure_ascii=False),
                    }
                    if evt.event_type in {"run_completed", "run_failed", "run_cancelled"}:
                        break
            finally:
                svc.unsubscribe_run_events(run_id, queue)

        return EventSourceResponse(event_generator(), ping=15)

    return app
