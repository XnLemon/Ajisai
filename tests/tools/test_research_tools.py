"""Tests for RFC 0001 research and delivery tools (scope locks, find_evidence, neighbors, validation)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from ajisai.agent.evidence import AnchorRerank, QueryProposal
from ajisai.config import Settings
from ajisai.ingestion.parser import build_source_anchors, parse_markdown
from ajisai.memory.local_index import LocalIndexStore
from ajisai.memory.powercontext_bridge import PowerContextBridge
from ajisai.models.domain import PaperRecord, Project
from ajisai.providers.base import ChatResponse
from ajisai.tools.academic_clients import AcademicSearchAggregator
from ajisai.tools.registry import ToolContext, ToolRegistry
from tests.fakes import FakePowerContextClient

T = TypeVar("T", bound=BaseModel)
_SID_RE = re.compile(r"ajisai:(?:paper|draft):[a-zA-Z0-9_:.-]+:p\d+:c\d{4}:[a-f0-9]{8}")


class _MockEvidenceLLM:
    model_name = "mock-ev-llm"

    def __init__(self) -> None:
        self.query_proposal_calls = 0

    async def chat(self, messages, *, tools=None, temperature=None, json_mode=False):
        return ChatResponse(content="ok", model=self.model_name)

    async def structured_output(self, messages, schema: type[T], *, temperature=None) -> T:
        joined = "\n".join(m.content for m in messages)
        sids = list(dict.fromkeys(_SID_RE.findall(joined)))
        if schema is QueryProposal:
            self.query_proposal_calls += 1
            return schema.model_validate({"queries": ["auto expanded query"]})
        if schema is AnchorRerank:
            return schema.model_validate({"ranked_source_ids": sids})
        raise AssertionError(f"Unexpected schema: {schema}")


async def _setup_two_papers(tmp_path: Path):
    settings = Settings(data_dir=tmp_path / ".ajisai", powercontext_fail_open=True)
    store = LocalIndexStore(settings.db_path)
    await store.init()
    proj = Project(project_id="p_tools", title="Tools Test", scope_id="sc_tools")
    await store.create_project(proj)

    p1 = PaperRecord(paper_id="paper:one", title="Paper One", year=2024, ingested=True)
    p2 = PaperRecord(paper_id="paper:two", title="Paper Two", year=2024, ingested=True)
    await store.upsert_paper(proj.project_id, p1)
    await store.upsert_paper(proj.project_id, p2)

    a1 = build_source_anchors(
        parse_markdown(
            "# Paper One\n\n## Intro\nFirst paragraph alpha.\n\n## Method\nTable 1 reports 92.4 F1 score on Dev.\n\n## Analysis\nNeighbor note about hyperparameters."
        ),
        project_id=proj.project_id,
        scope_id=proj.scope_id,
        kind="paper",
        doc_id=p1.paper_id,
        doc_title=p1.title,
    )
    a2 = build_source_anchors(
        parse_markdown("# Paper Two\n\n## Method\nPaper two uses RLHF and achieves 81.0 score."),
        project_id=proj.project_id,
        scope_id=proj.scope_id,
        kind="paper",
        doc_id=p2.paper_id,
        doc_title=p2.title,
    )
    await store.upsert_anchors([*a1, *a2])

    llm = _MockEvidenceLLM()
    ctx = ToolContext(
        project_id=proj.project_id,
        scope_id=proj.scope_id,
        settings=settings,
        local_index=store,
        memory_bridge=PowerContextBridge(settings, store, client=FakePowerContextClient()),
        search_aggregator=AcademicSearchAggregator(settings),
        llm=llm,
        allowed_paper_ids={"paper:one"},
        allow_discovery=False,
        find_evidence_mode="rank",
        verify_rounds_remaining=0,
    )
    registry = ToolRegistry(ToolRegistry.harness_tools())
    return store, proj, a1, a2, ctx, registry, llm


async def test_search_read_and_find_evidence_enforce_scope_and_queries(tmp_path: Path) -> None:
    _store, _proj, a1, a2, ctx, registry, llm = await _setup_two_papers(tmp_path)

    # 1. search_passages respects allowed_paper_ids and rejects unauthorized or empty paper_ids
    bad_empty = await registry.invoke("search_passages", ctx, query="F1", paper_ids=[])
    assert not bad_empty.ok
    bad_scope = await registry.invoke("search_passages", ctx, query="RLHF", paper_ids=["paper:two"])
    assert not bad_scope.ok

    ok_search = await registry.invoke("search_passages", ctx, query="Table 1", limit=5)
    assert ok_search.ok and ok_search.data["count"] >= 1
    assert all(p["doc_id"] == "paper:one" for p in ok_search.data["passages"])

    # 2. read_passage returns neighbor anchors with distinct IDs and blocks unauthorized paper:two
    bad_read = await registry.invoke("read_passage", ctx, source_id=a2[0].source_id, window=1)
    assert not bad_read.ok
    mid_anchor = a1[1] if len(a1) > 1 else a1[0]
    ok_read = await registry.invoke("read_passage", ctx, source_id=mid_anchor.source_id, window=1)
    assert ok_read.ok
    assert ok_read.data["count"] >= 2
    assert any(p["is_target"] for p in ok_read.data["passages"])

    # 3. find_evidence uses supplied queries directly (no internal expansion) and downgrades verify
    ev_res = await registry.invoke(
        "find_evidence",
        ctx,
        question="What F1 score is reported?",
        paper_ids=["paper:one"],
        queries=["Table 1 F1 Dev", "hyperparameters analysis"],
        mode="verify",
    )
    assert ev_res.ok
    assert ev_res.data["mode_executed"] == "rank"
    assert ev_res.data["downgraded_reason"] == "verify_mode_disallowed_by_policy"
    assert ev_res.data["queries_used"] == [
        "What F1 score is reported?",
        "Table 1 F1 Dev",
        "hyperparameters analysis",
    ]
    assert llm.query_proposal_calls == 0

    # 4. Discovery tools blocked when allow_discovery=False
    blocked_disc = await registry.invoke("search_papers", ctx, query="RAG agents")
    assert not blocked_disc.ok


async def test_delivery_tools_reject_cross_paper_and_duplicate_rewrites(tmp_path: Path) -> None:
    store, proj, a1, a2, ctx, registry, _llm = await _setup_two_papers(tmp_path)
    ctx.allowed_paper_ids = {"paper:one", "paper:two"}
    ctx.visible_source_ids = {a1[0].source_id, a2[0].source_id}

    # Draft setup for rewrite validation
    from ajisai.ingestion.parser import parse_text
    from ajisai.models.domain import DraftDocument

    draft = DraftDocument(
        draft_id="draft_01",
        project_id=proj.project_id,
        title="Draft",
        raw_text="Active RAG guarantees zero hallucinations everywhere.",
        sections=parse_text("Active RAG guarantees zero hallucinations everywhere.").sections,
    )
    await store.save_draft(draft)
    ctx.draft_id = draft.draft_id

    # Cross-paper citation inside compare row MUST fail
    bad_cmp = await registry.invoke(
        "submit_compare",
        ctx,
        summary="Compare two papers",
        rows=[
            {
                "doc_id": "paper:one",
                "title": "Paper One",
                "research_problem": "QA",
                "method": f"Uses X [cite:{a2[0].source_id}]",
                "metrics_and_results": "92.4",
                "innovations": "Fast",
                "limitations": "None",
                "citation_ids": [a2[0].source_id],
            }
        ],
    )
    assert not bad_cmp.ok
    assert "cross-document" in (bad_cmp.error or "")

    # Valid compare row passes
    ok_cmp = await registry.invoke(
        "submit_compare",
        ctx,
        summary="Compare two papers",
        rows=[
            {
                "doc_id": "paper:one",
                "title": "Paper One",
                "research_problem": "QA",
                "method": f"Uses X [cite:{a1[0].source_id}]",
                "metrics_and_results": "92.4",
                "innovations": "Fast",
                "limitations": "Short",
                "citation_ids": [a1[0].source_id],
            }
        ],
    )
    assert ok_cmp.ok
    assert "compare" in ctx.staged_deliverables

    # Duplicate rewrite excerpt rejected
    dup_rw = await registry.invoke(
        "submit_rewrite",
        ctx,
        summary="Rewrite claims",
        edits=[
            {
                "target_section": "Intro",
                "original_excerpt": "Active RAG guarantees zero hallucinations everywhere.",
                "rewritten_text": "Active RAG reduces hallucinations.",
                "rationale": "Narrow claim",
                "citation_ids": [a1[0].source_id],
            },
            {
                "target_section": "Intro",
                "original_excerpt": "Active RAG guarantees zero hallucinations everywhere.",
                "rewritten_text": "Duplicate edit.",
                "rationale": "Duplicate",
                "citation_ids": [a1[0].source_id],
            },
        ],
    )
    assert not dup_rw.ok
    assert "Duplicate rewrite" in (dup_rw.error or "")

    # Non-existent draft excerpt rejected
    missing_exc = await registry.invoke(
        "submit_rewrite",
        ctx,
        summary="Rewrite claims",
        edits=[
            {
                "target_section": "Intro",
                "original_excerpt": "Sentence absent from draft.",
                "rewritten_text": "New text.",
                "rationale": "Fix",
                "citation_ids": [a1[0].source_id],
            }
        ],
    )
    assert not missing_exc.ok
    assert "does not exist verbatim" in (missing_exc.error or "")
