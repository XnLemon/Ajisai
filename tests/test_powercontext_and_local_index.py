"""Tests for LocalIndexStore and PowerContextBridge (with real powercontext HTTP models)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from powercontext.http import (
    CaptureContentSourcesRequest,
    CaptureContentSourcesResponse,
    CreateScopeRequest,
    FlushMemoryRequest,
    FlushMemoryResponse,
    MemoryMutationResponse,
    PrepareContextRequest,
    PreparedContext,
    RememberMemoryRequest,
    ScopeDescriptor,
    SearchMemoryRequest,
    SearchMemoryResponse,
)

from ajisai.config import Settings
from ajisai.ingestion.parser import build_source_anchors, parse_markdown
from ajisai.memory.local_index import LocalIndexStore
from ajisai.memory.powercontext_bridge import PowerContextBridge
from ajisai.models.domain import Project


class FakePowerContextClient:
    """In-memory mock matching the real `powercontext==1.6.4` PowerContextClient contract."""

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.created_scopes: list[CreateScopeRequest] = []
        self.captured_sources: list[dict[str, Any]] = []
        self.flushed_scopes: list[str] = []
        self.remembered: list[RememberMemoryRequest] = []

    async def create_scope(self, request: CreateScopeRequest) -> ScopeDescriptor:
        if self.fail:
            raise ConnectionError("PowerContext server offline")
        self.created_scopes.append(request)
        return ScopeDescriptor.model_validate(
            {
                "scope_id": "pc_scope_canonical_001",
                "title": request.title,
                "summary": request.summary,
                "parent_scope_id": None,
                "context_references": [],
                "external_references": [r.model_dump() for r in request.external_references],
                "version": 1,
            }
        )

    async def capture_content_sources(
        self, request: CaptureContentSourcesRequest
    ) -> CaptureContentSourcesResponse:
        if self.fail:
            raise ConnectionError("PowerContext server offline")
        captured = []
        for idx, item in enumerate(request.sources, start=1):
            self.captured_sources.append(item.model_dump())
            captured.append(
                {
                    "source": {
                        "name": f"scopes/{request.scope_id}/sources/content/{item.source_id}",
                        "source_id": item.source_id,
                        "locator": None,
                    },
                    "position": idx,
                }
            )
        return CaptureContentSourcesResponse.model_validate(
            {"status": "accepted", "sources": captured}
        )

    async def flush_memory(self, request: FlushMemoryRequest) -> FlushMemoryResponse:
        if self.fail:
            raise ConnectionError("PowerContext server offline")
        self.flushed_scopes.append(request.scope_id)
        return FlushMemoryResponse.model_validate(
            {
                "status": "processed",
                "previous_cursor": 0,
                "current_cursor": len(self.captured_sources),
                "high_watermark": len(self.captured_sources),
                "processed_source_count": len(self.captured_sources),
                "memory": None,
                "remaining_work": False,
                "held_count": 0,
                "hold_codes": [],
            }
        )

    async def prepare_context(self, request: PrepareContextRequest) -> PreparedContext:
        if self.fail:
            raise ConnectionError("PowerContext server offline")
        refs = [s["source_id"] for s in self.captured_sources[:3]]
        content = "Prepared PowerContext summary referencing " + ", ".join(refs)
        return PreparedContext.model_validate(
            {
                "schema": "powercontext.prepared-context.v1",
                "status": "ready",
                "content": content,
                "content_bytes": len(content.encode("utf-8")),
                "receipt": None,
            }
        )

    async def search_memory(self, request: SearchMemoryRequest) -> SearchMemoryResponse:
        if self.fail:
            raise ConnectionError("PowerContext server offline")
        sid = self.captured_sources[0]["source_id"] if self.captured_sources else "none"
        return SearchMemoryResponse.model_validate(
            {
                "mode": "hybrid",
                "hits": [
                    {
                        "memory": {
                            "artifact": {
                                "artifact_id": "art_001",
                                "family": "atomic_memory",
                                "revision": 1,
                            },
                            "kind": "fact",
                            "text": f"Key finding grounded in {sid}: hybrid memory cuts tokens.",
                            "state": "active",
                            "state_version": 1,
                            "merged_into_id": None,
                        },
                        "score": 0.93,
                        "matched_by": ["vector"],
                    }
                ],
            }
        )

    async def remember_memory(self, request: RememberMemoryRequest) -> MemoryMutationResponse:
        if self.fail:
            raise ConnectionError("PowerContext server offline")
        self.remembered.append(request)
        return MemoryMutationResponse.model_validate({"changed": True, "records": []})

    async def aclose(self) -> None:
        return None


async def test_powercontext_bridge_sync_recall_and_citation_resolution(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / ".ajisai")
    store = LocalIndexStore(settings.db_path)
    await store.init()

    fake_pc = FakePowerContextClient()
    bridge = PowerContextBridge(settings, store, client=fake_pc)  # type: ignore[arg-type]

    project = Project(
        project_id="proj_alpha",
        title="Agentic Literature Survey",
        description="Graduation thesis workspace",
        scope_id=settings.scope_id_for_project("proj_alpha"),
    )
    await store.create_project(project)

    canonical_scope = await bridge.ensure_project_scope(project)
    assert canonical_scope == "pc_scope_canonical_001"
    updated = await store.get_project("proj_alpha")
    assert updated is not None and updated.scope_id == "pc_scope_canonical_001"

    parsed = parse_markdown(
        "# Graph Agent Paper\n\n## 3. Results\nOur planner achieves 94% task completion rate."
    )
    anchors = build_source_anchors(
        parsed,
        project_id="proj_alpha",
        scope_id=canonical_scope,
        kind="paper",
        doc_id="arxiv:2501.99999",
    )
    sync_res = await bridge.ingest_anchors(canonical_scope, anchors, flush=True)
    assert sync_res.backend == "powercontext"
    assert sync_res.synced_to_powercontext == len(anchors)
    assert sync_res.flushed is True

    # Recall combines PowerContext prepared context + atomic memories + local grounded anchors
    bundle = await bridge.recall("proj_alpha", canonical_scope, "task completion rate")
    assert bundle.backend == "powercontext"
    assert bundle.prepared_bytes > 0
    assert len(bundle.memory_hits) == 1
    assert len(bundle.anchors) >= 1
    assert anchors[0].source_id in bundle.format_for_prompt()

    # Deterministic citation resolver catches hallucinated source IDs
    resolved = await store.resolve_citations([anchors[0].source_id, "ajisai:paper:fake:p99:c0000:deadbeef"])
    assert resolved[0].verified is True
    assert "Graph Agent Paper" in resolved[0].formatted
    assert resolved[1].verified is False
    assert "UNVERIFIED" in resolved[1].formatted

    # Remember synthesized finding in PowerContext
    changed = await bridge.remember_finding(canonical_scope, text="Planner beats fixed pipeline.")
    assert changed is True
    assert len(fake_pc.remembered) == 1


async def test_powercontext_bridge_fail_open_falls_back_to_local_index(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / ".ajisai", powercontext_fail_open=True)
    store = LocalIndexStore(settings.db_path)
    await store.init()

    offline_pc = FakePowerContextClient(fail=True)
    bridge = PowerContextBridge(settings, store, client=offline_pc)  # type: ignore[arg-type]

    project = Project(
        project_id="proj_offline",
        title="Offline Test",
        scope_id=settings.scope_id_for_project("proj_offline"),
    )
    await store.create_project(project)

    scope = await bridge.ensure_project_scope(project)
    assert scope == project.scope_id

    parsed = parse_markdown("# Offline Paper\n\n## Method\nUses citation grounding verification.")
    anchors = build_source_anchors(
        parsed, project_id="proj_offline", scope_id=scope, kind="paper", doc_id="arxiv:2401.11111"
    )
    sync_res = await bridge.ingest_anchors(scope, anchors)
    assert sync_res.backend == "local_fallback"
    assert sync_res.total_anchors == len(anchors)

    bundle = await bridge.recall("proj_offline", scope, "citation grounding")
    assert bundle.backend == "local_fallback"
    assert len(bundle.anchors) == 1
    assert "citation grounding" in bundle.anchors[0].text

    # Bilingual query (Chinese task + English planner terms) must still hit English paper anchors
    bilingual = await store.search_anchors_fts(
        "proj_offline",
        "针对相关工作章节调研文献智能体与引用核验 citation grounding verification",
        kind="paper",
        limit=5,
    )
    assert len(bilingual) == 1
    assert bilingual[0].kind == "paper"


async def test_section_aware_fts_downranks_references_and_appendix(tmp_path: Path) -> None:
    store = LocalIndexStore(tmp_path / "sections.db")
    await store.init()
    project = Project(project_id="proj_sec", title="Section Rank", scope_id="scope_sec")
    await store.create_project(project)

    parsed = parse_markdown(
        "# Memory Paper\n\n"
        "## References\n"
        "Hierarchical memory hierarchical memory hierarchical memory benchmark paper.\n\n"
        "## Appendix F Baseline Details\n"
        "Hierarchical memory benchmark implementation hyperparameters.\n\n"
        "## 3. Method\n"
        "Our hierarchical memory architecture separates episodic and note memory.\n"
    )
    anchors = build_source_anchors(
        parsed, project_id="proj_sec", scope_id="scope_sec", kind="paper", doc_id="arxiv:2601.1"
    )
    await store.upsert_anchors(anchors)

    ranked = await store.search_anchors_fts(
        "proj_sec", "hierarchical memory", kind="paper", limit=3
    )
    assert len(ranked) == 3
    assert "3. Method" in ranked[0].section_path
    assert "References" in ranked[-1].section_path or "Appendix" in ranked[-1].section_path
