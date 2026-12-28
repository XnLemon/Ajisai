"""Shared offline test doubles matching real external service contracts."""

from __future__ import annotations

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


class FakePowerContextClient:
    """In-memory double matching the real `powercontext==1.6.4` PowerContextClient contract."""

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
