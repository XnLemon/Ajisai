"""Tests for deterministic adaptive retrieval and memory routing policies."""

from __future__ import annotations

from pathlib import Path
from typing import TypeVar

import pytest
from pydantic import BaseModel

from ajisai.agent.evidence import EvidencePipelineConfig, apply_retrieval_prior_guard
from ajisai.agent.orchestrator import ResearchAgentOrchestrator
from ajisai.agent.policy import route_memory_policy, route_retrieval_policy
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
from ajisai.models.domain import PaperRecord, Project, SourceAnchor
from ajisai.providers.base import ChatMessage, ChatResponse, ToolDefinition
from ajisai.tools.academic_clients import AcademicSearchAggregator
from ajisai.workflows.paper_workflows import _AugmentLLMResult, _CompareLLMResult
from tests.fakes import FakePowerContextClient

T = TypeVar("T", bound=BaseModel)


def test_route_memory_policy_covers_three_scenarios() -> None:
    default = ResearchTaskRequest(task="Explain this paper")
    assert (
        route_memory_policy(default, has_prior_runs=False, paper_count=1).scenario
        == "single_paper_first_turn"
    )
    assert (
        route_memory_policy(default, has_prior_runs=True, paper_count=1).scenario
        == "workspace_followup"
    )
    single_req = ResearchTaskRequest(
        task="What dataset does this paper use?",
        actions=["augment"],
        max_papers=1,
    )
    first_turn = route_memory_policy(single_req, has_prior_runs=False, paper_count=1)
    assert first_turn.scenario == "single_paper_first_turn"
    assert not first_turn.use_for_planning
    assert not first_turn.use_for_retrieval
    assert not first_turn.use_for_generation
    assert first_turn.persist_findings

    followup = route_memory_policy(single_req, has_prior_runs=True, paper_count=1)
    assert followup.scenario == "workspace_followup"
    assert followup.use_for_planning
    assert followup.use_for_retrieval
    assert not followup.use_for_generation
    assert followup.persist_findings

    compare_req = ResearchTaskRequest(
        task="Compare methods across papers",
        actions=["compare"],
        max_papers=1,
    )
    multi = route_memory_policy(compare_req, has_prior_runs=False, paper_count=1)
    assert multi.scenario == "multi_paper_research"
    assert multi.use_for_planning
    assert multi.use_for_retrieval
    assert multi.use_for_generation
    assert multi.persist_findings

    multi_by_count = route_memory_policy(single_req, has_prior_runs=False, paper_count=2)
    assert multi_by_count.scenario == "multi_paper_research"


def test_route_retrieval_policy_and_pipeline_config_overrides() -> None:
    single_policy = route_retrieval_policy("What dataset is used?")
    assert single_policy.profile == "single_paper_qa"
    assert single_policy.pool_k == 10
    assert single_policy.max_preview_chars == 1400
    assert single_policy.expand_queries is True
    assert single_policy.rerank is True
    assert single_policy.retrieval_prior_guard is True
    assert single_policy.extract_evidence is False

    multi_policy = route_retrieval_policy("Compare three methods", multi_paper=True)
    assert multi_policy.profile == "multi_paper_synthesis"
    assert multi_policy.extract_evidence is True

    override_policy = route_retrieval_policy(
        "What dataset is used?",
        multi_paper=False,
        explicit_extract=True,
        pool_k_override=12,
    )
    assert override_policy.extract_evidence is True
    assert override_policy.pool_k == 12

    cfg = EvidencePipelineConfig.from_policy(
        single_policy,
        conditional_expand=True,
        trace_retrieval=True,
        unknown_flag=True,
    )
    assert cfg.pool_k == 10
    assert cfg.retrieval_prior_guard is True
    assert cfg.extract_evidence is False
    assert cfg.conditional_expand is True
    assert cfg.trace_retrieval is True


def test_apply_retrieval_prior_guard_rescues_dropped_rank1_anchor() -> None:
    def _anchor(idx: int) -> SourceAnchor:
        return SourceAnchor(
            source_id=f"s{idx}",
            project_id="p",
            scope_id="sc",
            kind="paper",
            doc_id="d",
            doc_title="T",
            section_path="Sec",
            page_start=1,
            page_end=1,
            chunk_index=idx,
            text=f"text {idx}",
            excerpt=f"text {idx}",
            content_sha256=f"{idx:08x}",
        )

    a = [_anchor(i) for i in range(6)]
    orig_pool = [a[5], a[0], a[1], a[2], a[3], a[4]]
    llm_ranked = [a[0], a[1], a[2], a[3], a[4], a[5]]

    # 1. Rescues dropped orig_pool[0] (a5) into slot top_k (index 4), keeping LLM ranks 1..4 untouched
    guarded = apply_retrieval_prior_guard(llm_ranked, orig_pool, top_k=5)
    assert [x.source_id for x in guarded] == ["s0", "s1", "s2", "s3", "s5", "s4"]

    # 2. No-op when orig_pool[0] is already within top_k
    already_in = apply_retrieval_prior_guard(llm_ranked, [a[2], *orig_pool], top_k=5)
    assert [x.source_id for x in already_in] == [x.source_id for x in llm_ranked]

    # 3. No-op when top_k < 3
    small_k = apply_retrieval_prior_guard(llm_ranked, orig_pool, top_k=2)
    assert [x.source_id for x in small_k] == [x.source_id for x in llm_ranked]


@pytest.mark.parametrize("accept", [True, False])
async def test_orchestrator_isolates_first_turn_single_paper_from_unrelated_memory(
    tmp_path: Path,
    accept: bool,
) -> None:
    settings = Settings(
        data_dir=tmp_path / "data",
        db_path=tmp_path / "data" / "ajisai.db",
        llm_provider="local",
        max_replan_rounds=1,
    )
    store = LocalIndexStore(settings.db_path)
    await store.init()
    proj = Project(project_id="proj_mem", title="Memory Isolation", scope_id="scope_mem")
    await store.create_project(proj)

    parsed = parse_markdown("# Seed Paper\n\n## Method\nUses dual-encoder retrieval over passages.")
    seed_paper = PaperRecord(
        paper_id="arxiv:2501.0001", title="Seed Paper", year=2025, ingested=True
    )
    await store.upsert_paper(proj.project_id, seed_paper)
    anchors = build_source_anchors(
        parsed,
        project_id=proj.project_id,
        scope_id=proj.scope_id,
        kind="paper",
        doc_id=seed_paper.paper_id,
        doc_title=seed_paper.title,
    )
    anchors = [
        anchors[0].model_copy(
            update={
                "source_id": f"ajisai:paper:seed:p1:c{i:04d}:12345678",
                "chunk_index": i,
                "text": f"dual-encoder retrieval experiment {i}",
            }
        )
        for i in range(7)
    ]
    await store.upsert_anchors(anchors)
    pool = await store.search_anchors_multi_rrf(
        proj.project_id,
        ["Explain the method in this paper", "dual-encoder retrieval"],
        kind="paper",
        doc_ids=[seed_paper.paper_id],
        limit=10,
        query_weights=[1.35, 1.0],
    )
    await store.mark_paper_ingested(proj.project_id, seed_paper.paper_id, anchor_count=len(anchors))

    class _NoSearch(AcademicSearchAggregator):
        async def search(
            self, query: str, *, max_results: int = 8, providers: list[str] | None = None
        ):
            return [seed_paper], []

    class _RecordingLLM:
        model_name = "recording-llm"

        def __init__(self) -> None:
            self.second_pass = False
            self.plans: list[str] = []
            self.augment_prompts: list[str] = []
            self.compare_prompts: list[str] = []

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
            if schema.__name__ == "AnchorRerank":
                order = [pool[5], *pool[1:5]] if self.second_pass else pool[1:]
                return schema.model_validate({"ranked_source_ids": [a.source_id for a in order]})
            if schema.__name__ == "EvidenceCheck":
                self.second_pass = True
                return schema.model_validate(
                    {"sufficient": False, "rewritten_queries": ["experiment"]}
                )
            if schema.__name__ == "ReplanAuditDecision":
                self.second_pass = False
                return schema.model_validate(
                    {
                        "accept": accept,
                        "added_source_ids": [pool[5].source_id],
                        "new_support": "Explicit experimental result",
                    }
                )
            if schema.__name__ == "EvidenceExtractionResult":
                return schema.model_validate({"items": []})
            if schema is ResearchPlan:
                self.plans.append(joined)
                return schema.model_validate(
                    {
                        "objective": "Summarize method",
                        "subtasks": [
                            SubTask(
                                subtask_id="s1", goal="Method details", queries=["dual-encoder"]
                            ).model_dump()
                        ],
                        "search_queries": ["dual-encoder retrieval"],
                    }
                )
            if schema is EvaluationResult:
                return schema.model_validate(
                    {
                        "sufficient": True,
                        "status": "sufficient",
                        "recommended_action": "stop",
                        "aspect_sources": {"s1": [pool[0].source_id, "invalid"]},
                        "coverage_score": 1.0,
                        "reasoning": "Seed paper already covers method.",
                    }
                )
            if schema is _AugmentLLMResult:
                self.augment_prompts.append(joined)
                return schema.model_validate({"summary": "Augmented.", "suggestions": []})
            if schema is _CompareLLMResult:
                self.compare_prompts.append(joined)
                return schema.model_validate(
                    {"summary": "Compared.", "rows": [], "key_differences_vs_draft": []}
                )
            raise AssertionError(f"Unexpected schema: {schema}")

    class _PoisonedMemoryClient(FakePowerContextClient):
        reads = 0

        async def prepare_context(self, request):
            self.reads += 1
            from powercontext.http import PreparedContext

            content = "UNRELATED_PRIOR_MEMORY_TOKEN"
            return PreparedContext.model_validate(
                {
                    "schema": "powercontext.prepared-context.v1",
                    "status": "ready",
                    "content": content,
                    "content_bytes": len(content.encode("utf-8")),
                    "receipt": None,
                }
            )

    llm = _RecordingLLM()
    client = _PoisonedMemoryClient()
    bridge = PowerContextBridge(
        settings=settings,
        local_index=store,
        client=client,
    )
    orch = ResearchAgentOrchestrator(
        settings=settings,
        llm=llm,
        local_index=store,
        memory_bridge=bridge,
        search_aggregator=_NoSearch(settings),
    )

    # 1. First-turn single-paper run must NOT leak unrelated prepared_context into generation
    first_res = await orch.run(
        proj,
        ResearchTaskRequest(
            task="Explain the method in this paper",
            actions=["augment"],
            max_papers=5,
            max_replan_rounds=1,
            strict_llm=True,
        ),
    )
    assert first_res.status == "completed"
    assert first_res.research_state is not None
    assert first_res.research_state.memory_policy is not None
    assert first_res.research_state.memory_policy.scenario == "single_paper_first_turn"
    assert first_res.research_state.retrieval_policy is not None
    assert first_res.research_state.retrieval_policy.pool_k == 10
    assert first_res.research_state.retrieval_policy.retrieval_prior_guard is True
    assert llm.augment_prompts
    assert "UNRELATED_PRIOR_MEMORY_TOKEN" not in llm.augment_prompts[0]

    assert client.reads == 0
    state = first_res.research_state
    assert not state.evidence_fallback
    assert state.evidence_replan_accepted is accept
    expected = [pool[5], *pool[1:5]] if accept else [*pool[1:5], pool[0]]
    assert state.ranked_source_ids == [a.source_id for a in expected]
    assert state.aspects[0].evidence_ids == ([] if accept else [pool[0].source_id])
    assert (pool[0].source_id in llm.augment_prompts[0]) is not accept
    assert (pool[5].source_id in llm.augment_prompts[0]) is accept
    follow = await orch.run(
        proj,
        ResearchTaskRequest(
            task="What did they evaluate?", actions=["augment"], max_replan_rounds=0
        ),
    )
    assert follow.research_state.memory_policy.scenario == "workspace_followup"
    assert client.reads > 0
    assert first_res.task in llm.plans[-1]
    assert "UNRELATED_PRIOR_MEMORY_TOKEN" not in llm.augment_prompts[-1]

    # 2. Multi-paper compare run enables full memory routing including generation
    compare_res = await orch.run(
        proj,
        ResearchTaskRequest(
            task="Compare approaches",
            actions=["compare"],
            max_papers=2,
            max_replan_rounds=0,
        ),
    )
    assert compare_res.status == "completed"
    assert compare_res.research_state is not None
    assert compare_res.research_state.memory_policy is not None
    assert compare_res.research_state.memory_policy.scenario == "multi_paper_research"
    assert compare_res.research_state.memory_policy.use_for_generation is True
    assert llm.compare_prompts
    assert "UNRELATED_PRIOR_MEMORY_TOKEN" in llm.compare_prompts[0]
