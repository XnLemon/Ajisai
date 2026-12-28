"""Regression tests for ResearchState, evidence lifecycle, decoupled diff-only replan audit, and marginal-gain early stop."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from ajisai.agent.evidence import (
    AnchorRerank,
    EvidenceCheck,
    EvidencePipelineConfig,
    QueryProposal,
    ReplanAuditDecision,
    _normalize_audit_decision,
    audit_replan_acceptance,
    retrieve_and_extract_evidence,
)
from ajisai.agent.orchestrator import ResearchAgentOrchestrator
from ajisai.agent.state import ResearchState
from ajisai.config import Settings
from ajisai.ingestion.parser import build_source_anchors, parse_markdown
from ajisai.memory.local_index import LocalIndexStore
from ajisai.memory.powercontext_bridge import PowerContextBridge
from ajisai.models.agent import (
    EvaluationResult,
    ResearchPlan,
    ResearchTaskRequest,
    SubTask,
)
from ajisai.models.domain import PaperRecord, Project
from ajisai.providers.base import ChatMessage, ChatResponse, ToolDefinition
from ajisai.tools.academic_clients import AcademicSearchAggregator
from ajisai.workflows.paper_workflows import _AugmentLLMResult
from tests.fakes import FakePowerContextClient

T = TypeVar("T", bound=BaseModel)
_SID_RE = re.compile(r"ajisai:(?:paper|draft):[a-zA-Z0-9_]+:p\d+:c\d{4}:[a-f0-9]{8}")


class _GateLLM:
    model_name = "gate-test-llm"

    def __init__(
        self,
        *,
        accept: bool,
        promote_new_first: bool = False,
        replan_query: str = "manual labeling",
    ) -> None:
        self.accept = accept
        self.promote_new_first = promote_new_first
        self.replan_query = replan_query
        self.rerank_calls = 0
        self.gate_calls = 0

    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        tools: list[ToolDefinition] | None = None,
        temperature: float | None = None,
        json_mode: bool = False,
    ) -> ChatResponse:
        return ChatResponse(content="ok", model=self.model_name)

    async def structured_output(
        self,
        messages: list[ChatMessage],
        schema: type[T],
        *,
        temperature: float | None = None,
    ) -> T:
        joined = "\n".join(m.content for m in messages)
        sids = list(dict.fromkeys(_SID_RE.findall(joined)))

        if schema is QueryProposal:
            return schema.model_validate({"queries": ["overview intro"]})
        if schema is AnchorRerank:
            self.rerank_calls += 1
            ordered = list(sids)
            if self.rerank_calls >= 2 and self.promote_new_first and len(ordered) >= 2:
                ordered = list(reversed(ordered))
            return schema.model_validate({"ranked_source_ids": ordered})
        if schema is EvidenceCheck:
            return schema.model_validate(
                {
                    "sufficient": False,
                    "missing_info": "Need exact experimental or annotation detail",
                    "rewritten_queries": [self.replan_query],
                }
            )
        if schema is ReplanAuditDecision:
            self.gate_calls += 1
            added_text = joined.split("Added Passages", 1)[-1] if "Added Passages" in joined else ""
            added_sids = list(dict.fromkeys(_SID_RE.findall(added_text)))
            if self.accept and added_sids:
                return schema.model_validate(
                    {
                        "added_source_ids": added_sids[:1],
                        "new_support": f"{added_sids[0]} directly answers.",
                        "lost_support": "none",
                        "accept": True,
                    }
                )
            return schema.model_validate(
                {
                    "new_support": "none",
                    "lost_support": "none",
                    "accept": False,
                }
            )
        raise AssertionError(f"Unexpected schema: {schema}")


async def _seed_multi_section_paper(tmp_path: Path):
    store = LocalIndexStore(tmp_path / "gate.db")
    await store.init()
    proj = Project(project_id="proj_gate", title="Gate Paper", scope_id="scope_gate")
    await store.create_project(proj)
    parsed = parse_markdown(
        "# Gate Paper\n\n"
        "## Introduction\nOverview intro discussing benchmarks and motivation.\n\n"
        "## Background\nBackground intro covering prior neural architectures.\n\n"
        "## Related Work\nRelated work intro summarizing prior overview studies.\n\n"
        "## Data Sets\nWe hired undergraduate annotators for manual labeling of 5000 examples.\n\n"
        "## Experiments\nOur model achieves 94.2 F1 using manual labeling on the test split.\n"
    )
    anchors = build_source_anchors(
        parsed,
        project_id=proj.project_id,
        scope_id=proj.scope_id,
        kind="paper",
        doc_id="arxiv:2502.1",
    )
    await store.upsert_anchors(anchors)
    return store, proj, anchors


async def test_replan_gate_rejects_and_preserves_round1_accepted_anchors(tmp_path: Path) -> None:
    store, proj, _ = await _seed_multi_section_paper(tmp_path)
    llm = _GateLLM(accept=False, promote_new_first=True, replan_query="manual labeling")
    res = await retrieve_and_extract_evidence(
        query="overview benchmarks",
        project_id=proj.project_id,
        local_index=store,
        llm=llm,
        context_title="Gate Paper",
        config=EvidencePipelineConfig(
            top_k=2,
            pool_k=3,
            expand_queries=True,
            rerank=True,
            evidence_replan=True,
            replan_acceptance_gate=True,
        ),
    )
    assert res.replan_count == 1
    assert res.replan_accepted is False
    assert llm.gate_calls == 1
    assert [a.source_id for a in res.anchors] == [a.source_id for a in res.round1_anchors]
    status_by_id = {r.source_id: r.status for r in res.evidence_records}
    for r1 in res.round1_anchors:
        assert status_by_id[r1.source_id] == "accepted"
    assert any(r.status == "rejected" for r in res.evidence_records)


async def test_replan_gate_accepts_and_promotes_new_direct_evidence_to_rank1(
    tmp_path: Path,
) -> None:
    store, proj, anchors = await _seed_multi_section_paper(tmp_path)
    target = next(a for a in anchors if "undergraduate annotators" in a.text)
    llm = _GateLLM(
        accept=True, promote_new_first=True, replan_query="undergraduate manual labeling"
    )
    res = await retrieve_and_extract_evidence(
        query="overview benchmarks",
        project_id=proj.project_id,
        local_index=store,
        llm=llm,
        context_title="Gate Paper",
        config=EvidencePipelineConfig(
            top_k=2,
            pool_k=3,
            expand_queries=True,
            rerank=True,
            evidence_replan=True,
            replan_acceptance_gate=True,
        ),
    )
    assert res.replan_accepted is True
    assert llm.gate_calls == 1
    assert res.anchors[0].source_id != res.round1_anchors[0].source_id
    assert any(a.source_id == target.source_id for a in res.anchors) or res.anchors[
        0
    ].source_id in {r.source_id for r in res.evidence_records if r.status == "accepted"}


async def test_replan_gate_short_circuits_when_pool2_has_no_unseen_passages(tmp_path: Path) -> None:
    store = LocalIndexStore(tmp_path / "short.db")
    await store.init()
    proj = Project(project_id="proj_short", title="Short Paper", scope_id="scope_short")
    await store.create_project(proj)
    parsed = parse_markdown(
        "# Short Paper\n\n"
        "## Introduction\nOverview intro discussing benchmarks.\n\n"
        "## Method\nOverview intro of core method details.\n"
    )
    anchors = build_source_anchors(
        parsed,
        project_id=proj.project_id,
        scope_id=proj.scope_id,
        kind="paper",
        doc_id="arxiv:2502.2",
    )
    await store.upsert_anchors(anchors)
    llm = _GateLLM(accept=True, replan_query="overview intro")
    res = await retrieve_and_extract_evidence(
        query="overview intro",
        project_id=proj.project_id,
        local_index=store,
        llm=llm,
        context_title="Short Paper",
        config=EvidencePipelineConfig(
            top_k=2,
            pool_k=10,
            expand_queries=False,
            rerank=True,
            evidence_replan=True,
            replan_acceptance_gate=True,
        ),
    )
    assert llm.rerank_calls == 1
    assert llm.gate_calls == 0
    assert res.replan_accepted is False
    assert [a.source_id for a in res.anchors] == [a.source_id for a in res.round1_anchors]


async def test_audit_replan_normalizes_contradictions_and_skips_identical_sets(
    tmp_path: Path,
) -> None:
    for answer in (
        ReplanAuditDecision(new_support="No additional direct evidence.", accept=False),
        ReplanAuditDecision(new_support="New fact", added_source_ids=["wrong"], accept=True),
        ReplanAuditDecision(
            new_support="New fact",
            added_source_ids=["added"],
            dropped_source_ids=["lost"],
            accept=True,
        ),
    ):
        assert not _normalize_audit_decision(answer, {"added"}).accept

    # 2. Identical passage set short-circuits with 0 LLM calls
    store, _, anchors = await _seed_multi_section_paper(tmp_path)
    llm = _GateLLM(accept=True)
    decision = await audit_replan_acceptance(llm, "query", anchors[:2], list(reversed(anchors[:2])))
    assert decision.accept is False
    assert llm.gate_calls == 0


async def test_orchestrator_tracks_research_state_and_stops_on_zero_marginal_gain(
    tmp_path: Path,
) -> None:
    settings = Settings(
        data_dir=tmp_path / "data",
        db_path=tmp_path / "data" / "ajisai.db",
        llm_provider="local",
        max_replan_rounds=3,
    )
    store = LocalIndexStore(settings.db_path)
    await store.init()
    proj = Project(project_id="proj_st", title="State Test", scope_id="scope_st")
    await store.create_project(proj)

    parsed = parse_markdown("# Seed Paper\n\n## Method\nCore method details.")
    seed_paper = PaperRecord(
        paper_id="arxiv:2500.0001", title="Seed Paper", year=2025, ingested=True
    )
    await store.upsert_paper(proj.project_id, seed_paper)
    anchors = build_source_anchors(
        parsed,
        project_id=proj.project_id,
        scope_id=proj.scope_id,
        kind="paper",
        doc_id=seed_paper.paper_id,
    )
    await store.upsert_anchors(anchors)
    await store.mark_paper_ingested(proj.project_id, seed_paper.paper_id, anchor_count=len(anchors))

    class _NoGainSearch(AcademicSearchAggregator):
        async def search(
            self, query: str, *, max_results: int = 8, providers: list[str] | None = None
        ):
            return [seed_paper], []

    class _AlwaysGapLLM:
        model_name = "gap-llm"
        eval_calls = 0

        async def chat(self, messages, *, tools=None, temperature=None, json_mode=False):
            return ChatResponse(content="ok", model=self.model_name)

        async def structured_output(self, messages, schema: type[T], *, temperature=None) -> T:
            if schema is ResearchPlan:
                return schema.model_validate(
                    {
                        "objective": "Investigate method details",
                        "subtasks": [
                            SubTask(
                                subtask_id="a1", goal="Method overview", queries=["method"]
                            ).model_dump()
                        ],
                        "search_queries": ["method overview"],
                    }
                )
            if schema is EvaluationResult:
                self.eval_calls += 1
                return schema.model_validate(
                    {
                        "sufficient": False,
                        "status": "coverage_gap",
                        "recommended_action": "expand_search",
                        "coverage_score": 0.4,
                        "missing_aspects": ["Need latency numbers"],
                        "rewritten_queries": [f"latency benchmark round {self.eval_calls}"],
                        "reasoning": "Still missing latency.",
                    }
                )
            if schema is _AugmentLLMResult:
                return schema.model_validate({"summary": "Done.", "suggestions": []})
            raise AssertionError(f"Unexpected schema: {schema}")

    llm = _AlwaysGapLLM()
    bridge = PowerContextBridge(
        settings=settings,
        local_index=store,
        client=FakePowerContextClient(),
    )
    orch = ResearchAgentOrchestrator(
        settings=settings,
        llm=llm,
        local_index=store,
        memory_bridge=bridge,
        search_aggregator=_NoGainSearch(settings),
    )
    result = await orch.run(
        proj,
        ResearchTaskRequest(
            task="Investigate method details",
            actions=["augment"],
            max_papers=3,
            max_replan_rounds=3,
        ),
    )
    assert result.status == "completed"
    assert result.research_state is not None
    state = result.research_state
    assert len(state.aspects) == 1
    assert state.stop_reason == "no_marginal_gain"
    assert len(state.round_metrics) == 2
    assert llm.eval_calls == 2
    assert state.executed_queries


def test_research_state_transitions_are_deterministic() -> None:
    st = ResearchState(objective="Test")
    n1, d1 = st.register_candidates(["a", "b", "c"], round_idx=1)
    assert (n1, d1) == (3, 0.0)
    n2, d2 = st.register_candidates(["b", "c"], round_idx=2)
    assert (n2, d2) == (0, 1.0)
    chosen = st.apply_replan_decision(["a", "b"], ["b", "x"], accepted=False, round_idx=2)
    assert chosen == ["a", "b"]
    statuses = {r.source_id: r.status for r in st.evidence}
    assert statuses["a"] == "accepted"
    assert statuses["b"] == "accepted"
    assert statuses["x"] == "rejected"
