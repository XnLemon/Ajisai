"""Tests for deterministic adaptive retrieval and memory routing policies."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ajisai.agent.evidence import EvidencePipelineConfig, apply_retrieval_prior_guard
from ajisai.agent.harness import AgentHarnessRunner
from ajisai.agent.policy import route_memory_policy, route_retrieval_policy
from ajisai.config import Settings
from ajisai.ingestion.parser import build_source_anchors, parse_markdown
from ajisai.memory.local_index import LocalIndexStore
from ajisai.memory.powercontext_bridge import PowerContextBridge
from ajisai.models.agent import ResearchTaskRequest
from ajisai.models.domain import PaperRecord, Project, SourceAnchor
from ajisai.providers.base import ChatMessage, ChatResponse, ToolDefinition
from ajisai.tools.academic_clients import AcademicSearchAggregator
from tests.fakes import FakePowerContextClient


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


async def test_harness_isolates_first_turn_single_paper_from_unrelated_memory(
    tmp_path: Path,
) -> None:
    settings = Settings(
        data_dir=tmp_path / "data",
        db_path=tmp_path / "data" / "ajisai.db",
        llm_provider="local",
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
    await store.upsert_anchors(anchors)
    await store.mark_paper_ingested(proj.project_id, seed_paper.paper_id, anchor_count=len(anchors))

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

    class _RecordingChatLLM:
        model_name = "recording-llm"

        def __init__(self) -> None:
            self.prompts: list[str] = []

        async def chat(
            self,
            messages: list[ChatMessage],
            *,
            tools: list[ToolDefinition] | None = None,
            temperature: float | None = None,
            json_mode: bool = False,
        ) -> ChatResponse:
            self.prompts.append("\n".join(m.content for m in messages))
            return ChatResponse(
                content=f"Uses dual-encoder retrieval [cite:{anchors[0].source_id}].",
                model=self.model_name,
                finish_reason="stop",
            )

        async def structured_output(self, messages: Any, schema: Any, *, temperature: Any = None) -> Any:
            raise AssertionError("Harness must not call structured_output here")

    llm = _RecordingChatLLM()
    client = _PoisonedMemoryClient()
    bridge = PowerContextBridge(settings=settings, local_index=store, client=client)
    runner = AgentHarnessRunner(
        settings=settings,
        llm=llm,
        local_index=store,
        memory_bridge=bridge,
        search_aggregator=AcademicSearchAggregator(settings),
    )

    first_res = await runner.run(
        proj,
        ResearchTaskRequest(
            task="Explain the method in this paper",
            actions=[],
            paper_ids=[seed_paper.paper_id],
            initial_evidence_preview=True,
        ),
    )
    assert first_res.status == "completed"
    assert first_res.research_state is not None
    assert first_res.research_state.memory_policy is not None
    assert first_res.research_state.memory_policy.scenario == "single_paper_first_turn"
    assert client.reads == 0
    assert "UNRELATED_PRIOR_MEMORY_TOKEN" not in llm.prompts[0]

    # Follow-up run enables memory for planning/retrieval, still keeps generation clean
    followup_res = await runner.run(
        proj,
        ResearchTaskRequest(
            task="What else does dual-encoder retrieval do?",
            actions=[],
            paper_ids=[seed_paper.paper_id],
            initial_evidence_preview=True,
        ),
    )
    assert followup_res.status == "completed"
    assert followup_res.research_state is not None
    assert followup_res.research_state.memory_policy is not None
    assert followup_res.research_state.memory_policy.scenario == "workspace_followup"
    assert client.reads > 0
    assert "UNRELATED_PRIOR_MEMORY_TOKEN" not in llm.prompts[-1]

    # Multi-paper mode enables memory injection in generation as well
    second_paper = PaperRecord(
        paper_id="arxiv:2501.0002", title="Second Paper", year=2025, ingested=True
    )
    await store.upsert_paper(proj.project_id, second_paper)
    multi_res = await runner.run(
        proj,
        ResearchTaskRequest(
            task="Compare dual-encoder retrieval approaches",
            actions=[],
            max_papers=2,
            initial_evidence_preview=True,
        ),
    )
    assert multi_res.status == "completed"
    assert multi_res.research_state is not None
    assert multi_res.research_state.memory_policy is not None
    assert multi_res.research_state.memory_policy.scenario == "multi_paper_research"
    assert multi_res.research_state.memory_policy.use_for_generation is True
    assert "UNRELATED_PRIOR_MEMORY_TOKEN" in llm.prompts[-1]
