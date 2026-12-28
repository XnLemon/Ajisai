"""Behavior tests for 4-state evidence-driven replanning, reference tracing, and strict LLM mode."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from ajisai.agent.orchestrator import ResearchAgentOrchestrator
from ajisai.config import Settings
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
from ajisai.workflows.paper_workflows import _CompareLLMResult
from tests.fakes import FakePowerContextClient

T = TypeVar("T", bound=BaseModel)
_SOURCE_ID_RE = re.compile(r"ajisai:(?:paper|draft):[a-zA-Z0-9_]+:p\d+:c\d{4}:[a-f0-9]{8}")


class _DecisionLLM:
    model_name = "decision-test-llm"

    def __init__(self, *, mode: str) -> None:
        self.mode = mode
        self.eval_calls = 0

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
        if self.mode == "outage":
            raise ConnectionError("HTTP 502 upstream outage")

        joined = "\n".join(m.content for m in messages)
        sids = list(dict.fromkeys(_SOURCE_ID_RE.findall(joined)))
        first_sid = sids[0] if sids else ""

        if schema is ResearchPlan:
            return schema.model_validate(
                {
                    "objective": "Find foundational reasoning-and-acting agent paper",
                    "subtasks": [
                        SubTask(
                            subtask_id="s1",
                            goal="Retrieve interleaved reasoning acting papers",
                            queries=["interleaved reasoning acting agents"],
                        ).model_dump()
                    ],
                    "search_queries": ["interleaved reasoning acting agents"],
                }
            )

        if schema is EvaluationResult:
            self.eval_calls += 1
            if self.mode == "trace_once" and self.eval_calls == 1:
                return schema.model_validate(
                    {
                        "sufficient": False,
                        "status": "insufficient_evidence",
                        "recommended_action": "trace_references",
                        "coverage_score": 0.35,
                        "missing_aspects": ["Need original foundational ReAct paper"],
                        "seed_paper_ids": ["arxiv:2401.99999"],
                        "reasoning": "Round 1 returned a follow-up paper likely citing the foundational work.",
                    }
                )
            return schema.model_validate(
                {
                    "sufficient": True,
                    "status": "sufficient",
                    "recommended_action": "stop",
                    "coverage_score": 0.95,
                    "reasoning": "Foundational evidence is now covered.",
                }
            )

        if schema is _CompareLLMResult:
            return schema.model_validate(
                {
                    "summary": "Compared retrieved papers.",
                    "rows": [
                        {
                            "doc_id": "arxiv:2210.03629",
                            "title": "ReAct",
                            "is_user_draft": False,
                            "research_problem": "Reasoning and acting",
                            "method": "Interleaved traces",
                            "metrics_and_results": "Improves HotpotQA",
                            "innovations": "Tool interleaving",
                            "limitations": "Context window",
                            "citation_ids": [first_sid] if first_sid else [],
                        }
                    ],
                    "key_differences_vs_draft": [],
                }
            )

        raise AssertionError(f"Unhandled schema: {schema}")


class _CitationGraphSearch(AcademicSearchAggregator):
    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.trace_calls: list[str] = []

    async def search(
        self,
        query: str,
        *,
        max_results: int = 8,
        providers: list[str] | None = None,
    ) -> tuple[list[PaperRecord], list[str]]:
        return [
            PaperRecord(
                paper_id="arxiv:2401.99999",
                title="Follow-Up Reasoning Tree Survey",
                authors=["Bob Followup"],
                year=2024,
                abstract="Builds on earlier interleaved reasoning and acting frameworks.",
                arxiv_id="2401.99999",
                openalex_id="W99999",
                source_provider="openalex",
                metadata={"referenced_works": ["W22100"]},
            )
        ][:max_results], []

    async def get_references(
        self, paper: PaperRecord, *, max_results: int = 8
    ) -> tuple[list[PaperRecord], list[str]]:
        self.trace_calls.append(paper.paper_id)
        return [
            PaperRecord(
                paper_id="arxiv:2210.03629",
                title="ReAct: Synergizing Reasoning and Acting in Language Models",
                authors=["Shunyu Yao"],
                year=2023,
                abstract="Interleaves verbal reasoning traces with tool actions.",
                arxiv_id="2210.03629",
                openalex_id="W22100",
                source_provider="openalex",
            )
        ][:max_results], []


async def _make_orchestrator(tmp_path: Path, mode: str):
    settings = Settings(data_dir=tmp_path / f".ajisai_{mode}")
    store = LocalIndexStore(settings.db_path)
    await store.init()
    project = Project(
        project_id=f"proj_{mode}",
        title="Decision Loop Test",
        scope_id=f"scope_{mode}",
    )
    await store.create_project(project)
    bridge = PowerContextBridge(settings, store, client=FakePowerContextClient())  # type: ignore[arg-type]
    search = _CitationGraphSearch(settings)
    orchestrator = ResearchAgentOrchestrator(
        settings=settings,
        llm=_DecisionLLM(mode=mode),
        local_index=store,
        memory_bridge=bridge,
        search_aggregator=search,
    )
    return orchestrator, project, search, store


async def test_early_stop_records_single_round_decision_and_stage_timings(tmp_path: Path) -> None:
    orchestrator, project, search, _ = await _make_orchestrator(tmp_path, "early_stop")
    result = await orchestrator.run(
        project,
        ResearchTaskRequest(
            task="Find foundational reasoning-and-acting paper",
            actions=["compare"],
            max_papers=3,
            max_replan_rounds=2,
        ),
    )
    assert result.status == "completed"
    assert result.metrics.replan_count == 0
    assert len(result.metrics.round_decisions) == 1
    assert result.metrics.round_decisions[0].status == "sufficient"
    assert result.metrics.round_decisions[0].action == "stop"
    assert result.metrics.replan_new_papers == 0
    assert search.trace_calls == []
    assert result.metrics.llm_ms >= 0
    assert result.metrics.search_io_ms >= 0
    assert result.metrics.memory_ms >= 0


async def test_trace_references_replan_recovers_foundational_paper(tmp_path: Path) -> None:
    orchestrator, project, search, store = await _make_orchestrator(tmp_path, "trace_once")
    result = await orchestrator.run(
        project,
        ResearchTaskRequest(
            task="Find foundational reasoning-and-acting paper",
            actions=["compare"],
            max_papers=3,
            max_replan_rounds=2,
        ),
    )
    assert result.status == "completed"
    assert result.metrics.replan_count == 1
    assert search.trace_calls == ["arxiv:2401.99999"]
    assert "arxiv:2210.03629" in result.papers_used
    assert result.metrics.replan_new_papers == 1
    assert result.metrics.replan_new_anchors >= 1
    assert len(result.metrics.round_decisions) == 2
    assert result.metrics.round_decisions[0].action == "trace_references"
    assert result.metrics.round_decisions[1].status == "sufficient"
    events = await store.list_trace_events(result.run_id)
    replan_evt = next(e for e in events if e.event_type == "replan_triggered")
    assert replan_evt.payload["action"] == "trace_references"
    assert replan_evt.payload["seed_paper_ids"] == ["arxiv:2401.99999"]


async def test_strict_llm_mode_fails_loudly_instead_of_fallback(tmp_path: Path) -> None:
    orchestrator, project, _, _ = await _make_orchestrator(tmp_path, "outage")
    result = await orchestrator.run(
        project,
        ResearchTaskRequest(
            task="Test strict mode failure",
            actions=["compare"],
            max_papers=2,
            max_replan_rounds=1,
            strict_llm=True,
        ),
    )
    assert result.status == "failed"
    assert "502" in (result.error or "")
