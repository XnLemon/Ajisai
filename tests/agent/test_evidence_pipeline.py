"""Behavior and regression tests for the unified Core evidence pipeline."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from ajisai.agent.evidence import (
    AnchorRerank,
    EvidenceCheck,
    EvidenceExtractionResult,
    EvidencePipelineConfig,
    QueryProposal,
    extract_evidence_items,
    retrieve_and_extract_evidence,
)
from ajisai.agent.orchestrator import ResearchAgentOrchestrator
from ajisai.config import Settings
from ajisai.ingestion.parser import build_source_anchors, parse_markdown
from ajisai.memory.local_index import LocalIndexStore
from ajisai.memory.powercontext_bridge import PowerContextBridge
from ajisai.models.agent import (
    EvaluationResult,
    EvidenceItem,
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


class _EvidenceLLM:
    model_name = "evidence-test-llm"

    def __init__(self, *, sufficient_round1: bool = True) -> None:
        self.sufficient_round1 = sufficient_round1
        self.seen_temperatures: list[float | None] = []
        self.workflow_prompt = ""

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
        self.seen_temperatures.append(temperature)
        joined = "\n".join(m.content for m in messages)
        sids = list(dict.fromkeys(_SOURCE_ID_RE.findall(joined)))
        first_sid = sids[0] if sids else ""

        if schema is QueryProposal:
            return schema.model_validate({"queries": ["annotation protocol", "data collection"]})

        if schema is AnchorRerank:
            return schema.model_validate({"ranked_source_ids": sids})

        if schema is EvidenceCheck:
            if self.sufficient_round1:
                return schema.model_validate(
                    {"sufficient": True, "missing_info": "", "rewritten_queries": []}
                )
            return schema.model_validate(
                {
                    "sufficient": False,
                    "missing_info": "Missing annotator hiring details",
                    "rewritten_queries": ["undergraduate students hired"],
                }
            )

        if schema is EvidenceExtractionResult:
            return schema.model_validate(
                {
                    "items": [
                        EvidenceItem(
                            source_id=first_sid,
                            quote="hired undergraduate students",
                            extracted_fact="No platform used; hired undergraduate students to annotate.",
                            relevant_aspect="annotation platform",
                            qualifier="manual annotation",
                        ).model_dump(),
                        EvidenceItem(
                            source_id="ajisai:paper:hallucinated:p99:c0000:deadbeef",
                            quote="invented",
                            extracted_fact="Should be dropped deterministically.",
                        ).model_dump(),
                    ]
                }
            )

        if schema is ResearchPlan:
            return schema.model_validate(
                {
                    "objective": "Verify annotation details",
                    "subtasks": [SubTask(subtask_id="s1", goal="Find dataset", queries=["undergraduate"]).model_dump()],
                    "search_queries": ["undergraduate annotation"],
                }
            )

        if schema is EvaluationResult:
            return schema.model_validate(
                {
                    "sufficient": True,
                    "coverage_score": 0.9,
                    "reasoning": "Covered.",
                }
            )

        if schema is _CompareLLMResult:
            self.workflow_prompt = joined
            return schema.model_validate(
                {
                    "summary": "Compared papers.",
                    "rows": [
                        {
                            "doc_id": "arxiv:2501.1",
                            "title": "NER Study",
                            "is_user_draft": False,
                            "research_problem": "NER",
                            "method": "Crowd",
                            "metrics_and_results": "F1",
                            "innovations": "Manual",
                            "limitations": "Small",
                            "citation_ids": [first_sid] if first_sid else [],
                        }
                    ],
                    "key_differences_vs_draft": [],
                }
            )

        raise AssertionError(f"Unhandled schema: {schema}")


async def _seed_index(tmp_path: Path):
    store = LocalIndexStore(tmp_path / "ev.db")
    await store.init()
    proj = Project(project_id="proj_ev", title="NER Study", scope_id="scope_ev")
    await store.create_project(proj)
    parsed = parse_markdown(
        "# NER Study\n\n"
        "## Introduction\nWe study Chinese named entity recognition across noisy text.\n\n"
        "## Related Work\nPrior work discusses annotation protocols and data collection pipelines.\n\n"
        "## Data Sets\nRather than any commercial platform, we hired undergraduate students for manual labeling.\n"
    )
    anchors = build_source_anchors(
        parsed, project_id=proj.project_id, scope_id=proj.scope_id, kind="paper", doc_id="arxiv:2501.1"
    )
    await store.upsert_anchors(anchors)
    return store, proj, anchors


async def test_replan_is_strictly_additive_and_recovers_missing_evidence(tmp_path: Path) -> None:
    store, proj, _ = await _seed_index(tmp_path)

    # 1. When round-1 is sufficient, +Replan matches +Rerank identically with 0 replans
    llm_ok = _EvidenceLLM(sufficient_round1=True)
    rerank_res = await retrieve_and_extract_evidence(
        query="crowdsourcing platform",
        project_id=proj.project_id,
        local_index=store,
        llm=llm_ok,
        config=EvidencePipelineConfig(top_k=2, expand_queries=True, rerank=True, evidence_replan=False),
    )
    replan_ok = await retrieve_and_extract_evidence(
        query="crowdsourcing platform",
        project_id=proj.project_id,
        local_index=store,
        llm=llm_ok,
        config=EvidencePipelineConfig(top_k=2, expand_queries=True, rerank=True, evidence_replan=True),
    )
    assert replan_ok.replan_count == 0
    assert [a.source_id for a in replan_ok.anchors] == [a.source_id for a in rerank_res.anchors]
    assert all(t == 0.0 for t in llm_ok.seen_temperatures)

    # 2. When round-1 misses the key section, gap-triggered replan recovers Data Sets via weighted RRF
    llm_miss = _EvidenceLLM(sufficient_round1=False)
    recovered = await retrieve_and_extract_evidence(
        query="noisy text named entity recognition",
        project_id=proj.project_id,
        local_index=store,
        llm=llm_miss,
        config=EvidencePipelineConfig(
            top_k=2, expand_queries=True, rerank=True, evidence_replan=True, extract_evidence=True
        ),
    )
    assert recovered.replan_count == 1
    assert any(a.section_path == "Data Sets" for a in recovered.anchors)
    assert len(recovered.evidence_items) == 1
    assert "Extracted Evidence Facts:" in recovered.format_for_synthesis()


async def test_extract_evidence_filters_hallucinated_ids_and_feeds_orchestrator(tmp_path: Path) -> None:
    store, proj, anchors = await _seed_index(tmp_path)
    llm = _EvidenceLLM()
    items = await extract_evidence_items(llm=llm, query="annotation platform", anchors=anchors)
    assert len(items) == 1
    assert items[0].source_id == anchors[0].source_id
    assert "undergraduate students" in items[0].extracted_fact

    class _SinglePaperSearch(AcademicSearchAggregator):
        async def search(self, query: str, *, max_results: int = 8, providers: list[str] | None = None):
            return [
                PaperRecord(
                    paper_id="arxiv:2501.1",
                    title="NER Study",
                    abstract="We hired undergraduate students for manual labeling.",
                    source_provider="openalex",
                )
            ][:max_results], []

    settings = Settings(data_dir=tmp_path / ".ajisai")
    bridge = PowerContextBridge(settings, store, client=FakePowerContextClient())  # type: ignore[arg-type]
    orch = ResearchAgentOrchestrator(
        settings=settings,
        llm=llm,
        local_index=store,
        memory_bridge=bridge,
        search_aggregator=_SinglePaperSearch(settings),
    )
    res = await orch.run(
        proj,
        ResearchTaskRequest(
            task="Compare annotation platform",
            actions=["compare"],
            max_papers=1,
            max_replan_rounds=0,
            extract_evidence=True,
        ),
    )
    assert res.status == "completed"
    assert "Extracted Evidence Facts:" in llm.workflow_prompt
