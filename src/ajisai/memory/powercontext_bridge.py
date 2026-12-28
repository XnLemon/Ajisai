"""Bridge between Ajisai and an independent PowerContext server process."""

from __future__ import annotations

import logging
import re
from typing import Any, Literal

from powercontext.client import PowerContextClient
from powercontext.http import (
    CaptureContentSourceItem,
    CaptureContentSourcesRequest,
    CreateScopeRequest,
    FlushMemoryRequest,
    PrepareContextRequest,
    RememberMemoryRequest,
    ScopeExternalReference,
    SearchMemoryRequest,
)
from pydantic import BaseModel, Field

from ajisai.config import Settings
from ajisai.memory.local_index import LocalIndexStore
from ajisai.models.domain import PaperRecord, Project, SourceAnchor
from ajisai.prompts.common import build_evidence_prompt

logger = logging.getLogger(__name__)

_SOURCE_ID_RE = re.compile(r"ajisai:(?:paper|draft):[a-zA-Z0-9_]+:p\d+:c\d{4}:[a-f0-9]{8}")


class IngestSyncResult(BaseModel):
    """Summary of syncing parsed SourceAnchors to PowerContext + local index."""

    total_anchors: int = 0
    synced_to_powercontext: int = 0
    flushed: bool = False
    backend: Literal["powercontext", "local_fallback"] = "powercontext"
    warning: str | None = None


class MemoryHit(BaseModel):
    """Normalized atomic memory hit returned from PowerContext."""

    artifact_id: str
    kind: str
    text: str
    score: float = 0.0
    source_ids: list[str] = Field(default_factory=list)


class MemoryRecallBundle(BaseModel):
    """Combined PowerContext prepared context + atomic memories + local grounded anchors."""

    query: str
    scope_id: str
    backend: Literal["powercontext", "local_fallback"] = "powercontext"
    prepared_context: str = ""
    prepared_bytes: int = 0
    memory_hits: list[MemoryHit] = Field(default_factory=list)
    anchors: list[SourceAnchor] = Field(default_factory=list)
    warning: str | None = None

    def format_for_prompt(self, *, max_anchors: int = 12) -> str:
        """Render recall bundle with explicit `[cite:<source_id>]` handles for grounded generation."""
        return build_evidence_prompt(
            prepared=self.prepared_context.strip(),
            hits=self.memory_hits[:8],
            anchors=self.anchors[:max_anchors],
        )

    def referenced_source_ids(self) -> frozenset[str]:
        """Collect source_ids referenced in prepared context or atomic memory hits."""
        ids = set(_SOURCE_ID_RE.findall(self.prepared_context))
        for hit in self.memory_hits:
            ids.update(hit.source_ids)
        return frozenset(ids)


class PowerContextBridge:
    """Coordinates independent PowerContext Server (Sources + Memory) with LocalIndexStore."""

    def __init__(
        self,
        settings: Settings,
        local_index: LocalIndexStore,
        *,
        client: PowerContextClient | None = None,
    ) -> None:
        self._settings = settings
        self._local_index = local_index
        self._injected_client = client

    def _make_client(self) -> PowerContextClient:
        if self._injected_client is not None:
            return self._injected_client
        return PowerContextClient(
            base_url=self._settings.powercontext_base_url,
            token=self._settings.powercontext_auth_token or None,
            timeout=self._settings.powercontext_timeout_seconds,
            allow_insecure_http=True,
        )

    @staticmethod
    def _format_source_content(anchor: SourceAnchor) -> str:
        page_str = (
            f"p.{anchor.page_start}"
            if anchor.page_start == anchor.page_end
            else f"pp.{anchor.page_start}-{anchor.page_end}"
        )
        return (
            f"[AjisaiSource {anchor.source_id}]\n"
            f"Kind: {anchor.kind}\n"
            f"Document: {anchor.doc_title} ({anchor.doc_id})\n"
            f"Location: §{anchor.section_path}, {page_str}\n\n"
            f"{anchor.text}"
        )

    @staticmethod
    def _format_source_metadata(anchor: SourceAnchor) -> dict[str, Any]:
        return {
            "ajisai_source_id": anchor.source_id,
            "project_id": anchor.project_id,
            "kind": anchor.kind,
            "doc_id": anchor.doc_id,
            "doc_title": anchor.doc_title,
            "section_path": anchor.section_path,
            "page_start": anchor.page_start,
            "page_end": anchor.page_end,
            "chunk_index": anchor.chunk_index,
            "bbox": anchor.bbox,
            "content_sha256": anchor.content_sha256,
        }

    async def health(self) -> dict[str, Any]:
        """Check connectivity to the independent PowerContext server."""
        client: PowerContextClient | None = None
        close_after = self._injected_client is None
        try:
            client = self._make_client()
            liveness = await client.get_liveness()
            info = await client.get_server_info()
            return {
                "reachable": True,
                "base_url": self._settings.powercontext_base_url,
                "liveness": liveness.model_dump(mode="json"),
                "server_info": info.model_dump(mode="json"),
            }
        except Exception as exc:
            return {
                "reachable": False,
                "base_url": self._settings.powercontext_base_url,
                "error": str(exc),
            }
        finally:
            if close_after and client is not None:
                await client.aclose()

    async def ensure_project_scope(self, project: Project) -> str:
        """Ensure a PowerContext Scope exists for the project and persist its canonical scope_id."""
        client: PowerContextClient | None = None
        close_after = self._injected_client is None
        try:
            client = self._make_client()
            descriptor = await client.create_scope(
                CreateScopeRequest(
                    title=project.title,
                    summary=project.description or f"Ajisai research project {project.project_id}",
                    external_references=[
                        ScopeExternalReference(kind="ajisai_project", value=project.project_id)
                    ],
                    idempotency_key=f"ajisai-project-{project.project_id}",
                )
            )
            canonical_scope_id = descriptor.scope_id
            if canonical_scope_id and canonical_scope_id != project.scope_id:
                await self._local_index.update_project_scope(project.project_id, canonical_scope_id)
            return canonical_scope_id
        except Exception as exc:
            if not self._settings.powercontext_fail_open:
                raise
            logger.warning(
                "PowerContext create_scope unavailable for project %s; using local scope_id: %s",
                project.project_id,
                exc,
            )
            return project.scope_id
        finally:
            if close_after and client is not None:
                await client.aclose()

    async def ingest_anchors(
        self,
        scope_id: str,
        anchors: list[SourceAnchor],
        *,
        flush: bool = True,
        batch_size: int = 20,
    ) -> IngestSyncResult:
        """Persist anchors locally AND capture them as PowerContext Content Sources."""
        if not anchors:
            return IngestSyncResult(total_anchors=0, synced_to_powercontext=0)

        normalized = [a.model_copy(update={"scope_id": scope_id}) for a in anchors]
        await self._local_index.upsert_anchors(normalized)

        client: PowerContextClient | None = None
        close_after = self._injected_client is None
        synced_ids: list[str] = []
        refs: dict[str, str] = {}
        flushed = False

        try:
            client = self._make_client()
            for start in range(0, len(normalized), batch_size):
                batch = normalized[start : start + batch_size]
                req = CaptureContentSourcesRequest(
                    scope_id=scope_id,
                    sources=[
                        CaptureContentSourceItem(
                            source_id=anchor.source_id,
                            content=self._format_source_content(anchor),
                            metadata=self._format_source_metadata(anchor),
                        )
                        for anchor in batch
                    ],
                )
                resp = await client.capture_content_sources(req)
                for captured in resp.sources:
                    sid = captured.source.source_id
                    synced_ids.append(sid)
                    refs[sid] = captured.source.name

            await self._local_index.mark_anchors_synced(synced_ids, refs)

            if flush:
                try:
                    await client.flush_memory(FlushMemoryRequest(scope_id=scope_id))
                    flushed = True
                except Exception as flush_exc:
                    logger.info("PowerContext flush_memory skipped/deferred: %s", flush_exc)

            return IngestSyncResult(
                total_anchors=len(normalized),
                synced_to_powercontext=len(synced_ids),
                flushed=flushed,
                backend="powercontext",
            )
        except Exception as exc:
            if not self._settings.powercontext_fail_open:
                raise
            logger.warning(
                "PowerContext capture_content_sources failed (fail_open=True); kept in local index: %s",
                exc,
            )
            return IngestSyncResult(
                total_anchors=len(normalized),
                synced_to_powercontext=len(synced_ids),
                flushed=False,
                backend="local_fallback",
                warning=f"PowerContext unreachable: {exc}",
            )
        finally:
            if close_after and client is not None:
                await client.aclose()

    async def recall(
        self,
        project_id: str,
        scope_id: str,
        query: str,
        *,
        max_bytes: int | None = None,
        limit: int = 10,
        kind: Literal["paper", "draft"] | None = None,
        doc_ids: list[str] | None = None,
        extra_queries: list[str] | None = None,
    ) -> MemoryRecallBundle:
        """Recall context from PowerContext (`prepare_context` + `search_memory`) paired with local anchors."""
        budget = max_bytes or self._settings.prepared_context_max_bytes
        client: PowerContextClient | None = None
        close_after = self._injected_client is None

        prepared_content = ""
        prepared_bytes = 0
        memory_hits: list[MemoryHit] = []
        backend: Literal["powercontext", "local_fallback"] = "powercontext"
        warning: str | None = None
        referenced_source_ids: list[str] = []

        try:
            client = self._make_client()
            prepared = await client.prepare_context(
                PrepareContextRequest(
                    scope_id=scope_id,
                    query=query,
                    max_bytes=budget,
                    include_receipt=True,
                )
            )
            prepared_content = prepared.content or ""
            prepared_bytes = int(prepared.content_bytes or 0)
            referenced_source_ids.extend(_SOURCE_ID_RE.findall(prepared_content))

            try:
                search_resp = await client.search_memory(
                    SearchMemoryRequest(scope_id=scope_id, query=query, limit=limit)
                )
                for hit in search_resp.hits:
                    sids = _SOURCE_ID_RE.findall(hit.memory.text)
                    referenced_source_ids.extend(sids)
                    memory_hits.append(
                        MemoryHit(
                            artifact_id=hit.memory.artifact.artifact_id,
                            kind=hit.memory.kind,
                            text=hit.memory.text,
                            score=float(hit.score),
                            source_ids=list(dict.fromkeys(sids)),
                        )
                    )
            except Exception as search_exc:
                logger.info("PowerContext search_memory returned non-fatal error: %s", search_exc)
        except Exception as exc:
            if not self._settings.powercontext_fail_open:
                raise
            backend = "local_fallback"
            warning = f"PowerContext unreachable ({exc}); using local lightweight anchor index."
            logger.warning(warning)
        finally:
            if close_after and client is not None:
                await client.aclose()

        # Resolve any exact source_ids referenced by PowerContext first, then enrich via local FTS
        anchors_by_id: dict[str, SourceAnchor] = {}
        if referenced_source_ids:
            resolved_map = await self._local_index.get_anchors_by_ids(
                list(dict.fromkeys(referenced_source_ids))
            )
            for sid in referenced_source_ids:
                anchor = resolved_map.get(sid)
                if anchor is None:
                    continue
                if kind is not None and anchor.kind != kind:
                    continue
                if doc_ids is not None and anchor.doc_id not in doc_ids:
                    continue
                anchors_by_id[sid] = anchor

        if doc_ids is not None and not doc_ids:
            local_matches: list[SourceAnchor] = []
        elif extras := [q.strip() for q in (extra_queries or []) if q.strip()]:
            local_matches = await self._local_index.search_anchors_multi_rrf(
                project_id,
                [query, *extras],
                kind=kind,
                doc_ids=doc_ids,
                limit=limit,
                query_weights=[1.35, *([1.0] * len(extras))],
            )
        else:
            local_matches = await self._local_index.search_anchors_fts(
                project_id,
                query,
                kind=kind,
                doc_ids=doc_ids,
                limit=limit,
            )
        for anchor in local_matches:
            if len(anchors_by_id) >= limit:
                break
            anchors_by_id.setdefault(anchor.source_id, anchor)

        return MemoryRecallBundle(
            query=query,
            scope_id=scope_id,
            backend=backend,
            prepared_context=prepared_content,
            prepared_bytes=prepared_bytes,
            memory_hits=memory_hits,
            anchors=list(anchors_by_id.values()),
            warning=warning,
        )

    async def remember_finding(
        self,
        scope_id: str,
        *,
        text: str,
        kind: str = "fact",
        reason: str | None = None,
    ) -> bool:
        """Persist a synthesized research finding as an explicit PowerContext Atomic Memory."""
        client: PowerContextClient | None = None
        close_after = self._injected_client is None
        try:
            client = self._make_client()
            resp = await client.remember_memory(
                RememberMemoryRequest(
                    scope_id=scope_id,
                    kind=kind,
                    text=text,
                    reason=reason,
                )
            )
            return bool(resp.changed)
        except Exception as exc:
            if not self._settings.powercontext_fail_open:
                raise
            logger.warning("PowerContext remember_memory skipped (fail_open=True): %s", exc)
            return False
        finally:
            if close_after and client is not None:
                await client.aclose()

    async def remember_paper_card(
        self,
        scope_id: str,
        paper: PaperRecord,
        anchors: list[SourceAnchor],
    ) -> bool:
        """Store a concise, cited paper card as an explicit PowerContext Atomic Memory.

        Avoids expensive full-PDF synchronous `flush_memory` calls while making every
        ingested paper immediately discoverable via `search_memory` and `prepare_context`.
        """
        key_anchors = anchors[:3]
        ref_ids = ", ".join(a.source_id for a in key_anchors)
        meta_bits = [b for b in (str(paper.year) if paper.year else "", paper.venue or "") if b]
        meta_str = f" ({', '.join(meta_bits)})" if meta_bits else ""
        summary = (paper.abstract or (anchors[0].excerpt if anchors else "")).strip()
        summary = re.sub(r"\s+", " ", summary)[:520]
        card_text = (
            f"Paper [{paper.paper_id}] {paper.title}{meta_str}: {summary}"
            + (f" [refs: {ref_ids}]" if ref_ids else "")
        )
        return await self.remember_finding(
            scope_id,
            text=card_text,
            kind="fact",
            reason=f"Ajisai ingested paper card for {paper.paper_id}",
        )
