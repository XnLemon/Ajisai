"""Behavior tests for the 3-way evaluation suites (CiteME, QASPER, ScholarQA-CS + ALCE) and chart rendering."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from ajisai.agent.evidence import AnchorRerank as _AnchorRerank
from ajisai.agent.evidence import EvidenceCheck as _EvidenceCheck
from ajisai.agent.evidence import EvidenceExtractionResult
from ajisai.config import Settings
from ajisai.models.agent import EvaluationResult, EvidenceItem, ResearchPlan, SubTask
from ajisai.models.domain import PaperRecord
from ajisai.providers.base import ChatMessage, ChatResponse, ToolDefinition
from ajisai.tools.academic_clients import AcademicSearchAggregator
from ajisai.workflows.paper_workflows import _CompareLLMResult
from eval.benchmarks.citeme_eval import run_citeme_benchmark
from eval.benchmarks.qasper_eval import run_qasper_benchmark
from eval.benchmarks.scholarqa_eval import run_scholarqa_benchmark
from eval.datasets.citeme import load_citeme_cases
from eval.datasets.qasper import load_qasper_cases
from eval.datasets.scholarqa import load_scholarqa_cases
from eval.plotting import render_suite_charts
from eval.runners import (
    _GroundedAnswer,
    _QueryProposal,
    _ReplanQueries,
)
from eval.schemas import (
    ALCEClaimCheck,
    ALCEJudgeOutput,
    ReferenceAlignmentOutput,
    RubricCriterionCheck,
    RubricJudgeOutput,
)

T = TypeVar("T", bound=BaseModel)
_SOURCE_ID_RE = re.compile(r"ajisai:(?:paper|draft):[a-zA-Z0-9_]+:p\d+:c\d{4}:[a-f0-9]{8}")


class OfflineEvalLLM:
    """Offline LLM double exercising CiteME replanning, QASPER grounded QA, and ScholarQA+ALCE."""

    model_name = "offline-eval-llm"

    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        tools: list[ToolDefinition] | None = None,
        temperature: float | None = None,
        json_mode: bool = False,
    ) -> ChatResponse:
        # Native Agent Harness path (used by ScholarQA-CS `ajisai_agent` arm)
        if tools:
            import json as _json

            from ajisai.providers.base import ToolCall

            tool_msgs = [m for m in messages if m.role == "tool"]
            seen_tools = [m.name for m in tool_msgs]
            if "search_papers" not in seen_tools:
                return ChatResponse(
                    tool_calls=[
                        ToolCall(
                            id="sqa_1",
                            name="search_papers",
                            arguments={"query": "PaperQA scientific literature agent"},
                        )
                    ],
                    model=self.model_name,
                    finish_reason="tool_calls",
                )
            if "download_and_ingest_paper" not in seen_tools:
                return ChatResponse(
                    tool_calls=[
                        ToolCall(
                            id="sqa_2",
                            name="download_and_ingest_paper",
                            arguments={"paper_id": "arxiv:2312.07559"},
                        )
                    ],
                    model=self.model_name,
                    finish_reason="tool_calls",
                )
            if "recall_memory" not in seen_tools:
                return ChatResponse(
                    tool_calls=[
                        ToolCall(
                            id="sqa_3",
                            name="recall_memory",
                            arguments={"query": "PaperQA LitQA", "kind": "paper"},
                        )
                    ],
                    model=self.model_name,
                    finish_reason="tool_calls",
                )
            if "submit_compare" not in seen_tools:
                rec_msg = next(m for m in tool_msgs if m.name == "recall_memory")
                anchors = _json.loads(rec_msg.content).get("anchors") or []
                sid = anchors[0]["source_id"] if anchors else ""
                return ChatResponse(
                    tool_calls=[
                        ToolCall(
                            id="sqa_4",
                            name="submit_compare",
                            arguments={
                                "summary": "Compared PaperQA with baseline RAG.",
                                "rows": [
                                    {
                                        "doc_id": "arxiv:2312.07559",
                                        "title": "PaperQA: Retrieval-Augmented Generative Agent for Scientific Research",
                                        "is_user_draft": False,
                                        "research_problem": "Scientific literature QA",
                                        "method": "Full-text retrieval and passage scoring agent",
                                        "metrics_and_results": "Matches expert researchers on LitQA",
                                        "innovations": "Evidence-scored synthesis",
                                        "limitations": "No cross-session scoped memory",
                                        "citation_ids": [sid] if sid else [],
                                    }
                                ],
                                "key_differences_vs_draft": [],
                            },
                        )
                    ],
                    model=self.model_name,
                    finish_reason="tool_calls",
                )
            return ChatResponse(
                content="Comparison staged successfully.",
                model=self.model_name,
                finish_reason="stop",
            )

        # Naive RAG free-form answer with an unverified prose citation
        return ChatResponse(
            content=(
                "Section-aware memory indexing improves Recall@5 from 0.64 to 0.86 "
                "and reduces prompt tokens by 41% [Some Unverified Paper 2024]."
            ),
            model=self.model_name,
        )

    async def structured_output(
        self,
        messages: list[ChatMessage],
        schema: type[T],
        *,
        temperature: float | None = None,
    ) -> T:
        joined = "\n".join(m.content for m in messages)
        sids = list(dict.fromkeys(_SOURCE_ID_RE.findall(joined)))
        first_sid = sids[0] if sids else ""

        if schema is _QueryProposal:
            if "Recall@5" in joined or "AnchorCheck" in joined:
                return schema.model_validate(
                    {"queries": ["Experiments Recall@5 prompt tokens", "Results fabricated citations"]}
                )
            return schema.model_validate({"queries": ["interleaved reasoning acting agents"]})

        if schema is _EvidenceCheck:
            if "0.86" in joined or "41%" in joined or "99.9%" in joined or "0.0%" in joined:
                return schema.model_validate({"sufficient": True, "missing_info": "", "rewritten_queries": []})
            return schema.model_validate(
                {
                    "sufficient": False,
                    "missing_info": "Missing quantitative results section.",
                    "rewritten_queries": ["Experiments Recall@5 prompt tokens", "Results fabricated citations"],
                }
            )

        if schema is _AnchorRerank:
            return schema.model_validate({"ranked_source_ids": sids})

        if schema.__name__ == "ReplanAuditDecision":
            added_text = joined.split("Added Passages", 1)[-1] if "Added Passages" in joined else joined
            added_sids = list(dict.fromkeys(_SOURCE_ID_RE.findall(added_text)))
            return schema.model_validate(
                {
                    "added_source_ids": added_sids[:1],
                    "new_support": f"{added_sids[0]} adds direct quantitative support." if added_sids else "none",
                    "lost_support": "none",
                    "accept": bool(added_sids),
                }
            )

        if schema is EvidenceExtractionResult:
            return schema.model_validate(
                {
                    "items": [
                        EvidenceItem(
                            source_id=first_sid,
                            quote="improves Recall@5 from 0.64 to 0.86",
                            extracted_fact="Section-aware memory indexing improves Recall@5 to 0.86 and cuts tokens by 41%.",
                        ).model_dump()
                    ]
                    if first_sid
                    else []
                }
            )

        if schema is _ReplanQueries:
            # Trigger replan when ReAct is not yet in round-1 candidates
            if "ReAct: Synergizing Reasoning" in joined:
                return schema.model_validate({"sufficient": True, "rewritten_queries": []})
            return schema.model_validate(
                {"sufficient": False, "rewritten_queries": ["ReAct Synergizing Reasoning Acting"]}
            )

        if schema is _GroundedAnswer:
            # Return abstention when question asks about WMT14 BLEU absent from summarization paper
            if "wmt14" in joined.lower() or "bleu" in joined.lower():
                return schema.model_validate(
                    {
                        "answer": "The paper does not report a WMT14 BLEU score.",
                        "citation_ids": [],
                        "unanswerable": True,
                    }
                )
            return schema.model_validate(
                {
                    "answer": (
                        f"Section-aware memory indexing improves Recall@5 from 0.64 to 0.86 "
                        f"and lowers fabricated citations to 0.0% [cite:{first_sid}]."
                    ),
                    "citation_ids": [first_sid] if first_sid else [],
                    "unanswerable": False,
                }
            )

        if schema is ResearchPlan:
            return schema.model_validate(
                {
                    "objective": "Compare autonomous scientific literature agents",
                    "subtasks": [
                        SubTask(subtask_id="s1", goal="Find literature agent papers", queries=["PaperQA agent"]).model_dump()
                    ],
                    "search_queries": ["PaperQA scientific literature agent"],
                }
            )

        if schema is EvaluationResult:
            return schema.model_validate(
                {
                    "sufficient": True,
                    "coverage_score": 0.9,
                    "missing_aspects": [],
                    "rewritten_queries": [],
                    "reasoning": "Sufficient evidence.",
                }
            )

        if schema is _CompareLLMResult:
            return schema.model_validate(
                {
                    "summary": "Compared PaperQA with baseline RAG.",
                    "rows": [
                        {
                            "doc_id": "arxiv:2312.07559",
                            "title": "PaperQA: Retrieval-Augmented Generative Agent for Scientific Research",
                            "is_user_draft": False,
                            "research_problem": "Scientific literature QA",
                            "method": "Full-text retrieval and passage scoring agent",
                            "metrics_and_results": "Matches expert researchers on LitQA",
                            "innovations": "Evidence-scored synthesis",
                            "limitations": "No cross-session scoped memory",
                            "citation_ids": [first_sid] if first_sid else [],
                        }
                    ],
                    "key_differences_vs_draft": [],
                }
            )

        if schema is ALCEJudgeOutput:
            has_grounded = bool(sids) and ("[PaperQA" in joined or "p.1]" in joined)
            return schema.model_validate(
                {
                    "claims": [
                        ALCEClaimCheck(
                            claim="PaperQA matches expert researchers on LitQA.",
                            has_citation=True,
                            citation_ids=[first_sid] if has_grounded else [],
                            supported_by_anchors=has_grounded,
                        ).model_dump()
                    ]
                }
            )

        if schema is RubricJudgeOutput:
            # Count numbered criteria lines under "Criteria:"
            after = joined.split("Criteria:\n", 1)[-1]
            count = sum(1 for ln in after.splitlines() if re.match(r"^\d+\.\s", ln.strip()))
            return schema.model_validate(
                {
                    "checks": [
                        RubricCriterionCheck(
                            criterion=f"criterion_{i}",
                            covered=True,
                            score=1.0 if i == 1 else 0.5,
                            reason="Verified offline.",
                        ).model_dump()
                        for i in range(1, max(1, count) + 1)
                    ]
                }
            )

        if schema is ReferenceAlignmentOutput:
            return schema.model_validate(
                {
                    "coverage": 0.9,
                    "factual_consistency": 0.8,
                    "citation_support": 0.7,
                    "reason": "Well aligned.",
                }
            )

        # Fallback for inner _RankOrder schema in CiteME reranking
        if "ranked_paper_ids" in schema.model_fields:
            ids = re.findall(r"- (arxiv:[0-9.]+):", joined)
            # Put ReAct first when present
            ordered = sorted(ids, key=lambda pid: 0 if pid == "arxiv:2210.03629" else 1)
            return schema.model_validate({"ranked_paper_ids": ordered})

        raise AssertionError(f"Unhandled schema in OfflineEvalLLM: {schema}")


class OfflineEvalSearch(AcademicSearchAggregator):
    """Offline search double demonstrating CiteME replan recovery and ScholarQA retrieval."""

    async def search(
        self,
        query: str,
        *,
        max_results: int = 8,
        providers: list[str] | None = None,
    ) -> tuple[list[PaperRecord], list[str]]:
        q_low = query.lower()
        if "react" in q_low:
            return [
                PaperRecord(
                    paper_id="arxiv:2210.03629",
                    title="ReAct: Synergizing Reasoning and Acting in Language Models",
                    authors=["Shunyu Yao"],
                    year=2023,
                    abstract="Interleaves reasoning traces and task-specific tool actions.",
                    arxiv_id="2210.03629",
                    source_provider="arxiv",
                )
            ][:max_results], []

        if "paperqa" in q_low or "literature" in q_low or "autonomous" in q_low:
            return [
                PaperRecord(
                    paper_id="arxiv:2312.07559",
                    title="PaperQA: Retrieval-Augmented Generative Agent for Scientific Research",
                    authors=["Jakub Lála"],
                    year=2024,
                    abstract="Full-text retrieval agent matching expert researchers on LitQA.",
                    arxiv_id="2312.07559",
                    source_provider="openalex",
                )
            ][:max_results], []

        return [
            PaperRecord(
                paper_id="arxiv:2400.99999",
                title="Generic Reasoning Survey",
                authors=["Someone"],
                year=2024,
                abstract="Unrelated survey.",
                arxiv_id="2400.99999",
                source_provider="arxiv",
            )
        ][:max_results], []


async def test_citeme_qasper_and_scholarqa_3way_suites_and_charts(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / ".ajisai", powercontext_fail_open=True)
    llm = OfflineEvalLLM()
    search = OfflineEvalSearch(settings)
    arms = ["naive_rag", "fixed_pipeline", "ajisai_agent"]

    # 1. CiteME: Ajisai replan rescues a miss from round 1 -> Recall@1 = 1.0 & replan_recovery = 1.0
    citeme_cases, citeme_src = load_citeme_cases(use_sample=True, limit=1)
    citeme_report = await run_citeme_benchmark(
        cases=citeme_cases,
        dataset_source=citeme_src,
        arms=arms,  # type: ignore[arg-type]
        llm=llm,
        search=search,
    )
    assert citeme_report.summaries["naive_rag"].metrics["recall@1"] == 0.0
    assert citeme_report.summaries["ajisai_agent"].metrics["recall@1"] == 1.0
    assert citeme_report.summaries["ajisai_agent"].metrics["replan_recovery"] == 1.0

    # 2. QASPER: section-aware Ajisai hits gold sections & verifies citations unlike flat naive_rag
    qasper_cases, qasper_src = load_qasper_cases(use_sample=True, limit=2)
    qasper_report = await run_qasper_benchmark(
        cases=qasper_cases,
        dataset_source=qasper_src,
        arms=arms,  # type: ignore[arg-type]
        llm=llm,
        base_settings=settings,
    )
    assert qasper_report.summaries["ajisai_agent"].metrics["recall@5"] == 1.0
    assert qasper_report.summaries["ajisai_agent"].metrics["section_attribution"] == 1.0
    assert qasper_report.summaries["ajisai_agent"].metrics["traceability"] == 1.0
    assert qasper_report.summaries["naive_rag"].metrics["traceability"] == 0.0
    # Round-1 already retrieved the gold quantitative answer, so evidence gate skips replanning
    qasper_agent_cases = [c for c in qasper_report.cases if c.arm == "ajisai_agent"]
    assert qasper_agent_cases[0].replan_count == 0

    # Rendering the same answer with long titles and page numbers must not lower body F1.
    agent_case = next(case for case in qasper_report.cases if case.arm == "ajisai_agent")
    assert agent_case.metrics["answer_f1"] > agent_case.metrics["answer_f1_with_citations"]
    assert agent_case.details["answer_body"] != agent_case.details["answer_with_citations"]

    # 3. ScholarQA-CS + ALCE: Ajisai achieves verified anchor attribution vs ungrounded naive_rag
    sqa_cases, sqa_src = load_scholarqa_cases(use_sample=True, limit=1)
    sqa_report = await run_scholarqa_benchmark(
        cases=sqa_cases,
        dataset_source=sqa_src,
        arms=arms,  # type: ignore[arg-type]
        llm=llm,
        search=search,
        base_settings=settings,
        max_papers=1,
    )
    assert sqa_report.summaries["ajisai_agent"].completion_rate == 1.0
    assert sqa_report.summaries["ajisai_agent"].metrics["anchor_verification"] == 1.0
    assert sqa_report.summaries["ajisai_agent"].metrics["alce_precision"] == 1.0
    assert sqa_report.summaries["naive_rag"].metrics["anchor_verification"] == 0.0

    # 4. Hydrangea Ink chart rendering works end-to-end across all 3 SuiteReports (SVG + PNG)
    fig_dir = tmp_path / "figures"
    for rep in (citeme_report, qasper_report, sqa_report):
        paths = render_suite_charts(rep, out_dir=fig_dir, theme="print", export_png=True, dpi=144)
        assert any(p.suffix == ".svg" and p.exists() for p in paths)
        assert any(p.suffix == ".png" and p.exists() for p in paths)


def test_proxy_outage_does_not_publish_fallback_scores(tmp_path, monkeypatch):
    """A lost model connection must not silently produce a successful keyword-only run."""
    import json

    from typer.testing import CliRunner

    from eval import run

    class OfflineProxy(OfflineEvalLLM):
        async def structured_output(self, *args, **kwargs):
            raise ConnectionError("HTTP 502")

    monkeypatch.setattr(run, "create_llm_provider", lambda settings: OfflineProxy())
    monkeypatch.setattr(run, "AcademicSearchAggregator", OfflineEvalSearch)
    previous = tmp_path / "citeme.json"
    previous.write_text("previous report")
    figures = tmp_path / "figures"
    result = CliRunner().invoke(
        run.app,
        [
            "citeme", "--sample", "-n", "1", "--arms", "fixed_pipeline,ajisai_agent",
            "-o", str(previous), "--plot-dir", str(figures),
        ],
    )
    assert result.exit_code == 1
    assert previous.read_text() == "previous report"
    assert not figures.exists()
    diagnostic, = tmp_path.glob("*.failed.json")
    cases = json.loads(diagnostic.read_text())["cases"]
    assert len(cases) == 2
    assert all(not case["completed"] and "502" in case["error"] for case in cases)


def test_flat_citations_preserve_numeric_intervals() -> None:
    from eval.runners import _CHUNK_CITE_RE

    text = "Range [0, 1] [Chunks 2–3, 5] [Chunk 1] [2]"
    assert _CHUNK_CITE_RE.sub("", text).strip() == "Range [0, 1]"


async def test_citeme_arxiv_outage_is_not_a_retrieval_miss() -> None:
    from unittest.mock import AsyncMock

    import pytest

    from eval.runners import run_citeme_naive_rag

    search = AsyncMock(spec=AcademicSearchAggregator)
    search.search.return_value = ([], ["arxiv: ReadTimeout"])
    with pytest.raises(RuntimeError, match="ReadTimeout"):
        await run_citeme_naive_rag(excerpt="citation retrieval", search=search)
    search.search.return_value = ([], [])
    miss = await run_citeme_naive_rag(excerpt="citation retrieval", search=search)
    assert not miss.ranked_papers
    assert miss.successful_tool_calls == 1


async def test_qasper_replan_triggers_only_when_round1_misses_evidence(tmp_path: Path) -> None:
    from eval.datasets.qasper import QasperCase

    settings = Settings(data_dir=tmp_path / ".ajisai", powercontext_fail_open=True)
    case = QasperCase(
        case_id="qasper_miss_01",
        paper_id="2501.00001",
        paper_title="Evidence Gating Study",
        sections=[
            ("Introduction", ["Overview of our evaluation benchmark and study goals."]),
            ("Discussion", ["Additional qualitative remarks without exact numbers."]),
            ("Extra 1", ["Background topic alpha beta gamma."]),
            ("Extra 2", ["Background topic delta epsilon zeta."]),
            ("Extra 3", ["Background topic eta theta iota."]),
            ("Data Sets", ["The corpus uses 41% fewer tokens and reaches 0.86 Recall@5."]),
        ],
        question="overview qualitative benchmark goals remarks alpha beta gamma delta epsilon",
        gold_answers=["It uses 41% fewer tokens and reaches 0.86 Recall@5."],
        gold_evidences=["The corpus uses 41% fewer tokens and reaches 0.86 Recall@5."],
        gold_sections=["Data Sets"],
    )
    class _MissRound1LLM(OfflineEvalLLM):
        async def structured_output(self, messages, schema, *, temperature=None):
            if schema is _QueryProposal:
                return schema.model_validate({"queries": ["overview benchmark", "remarks qualitative"]})
            if schema is _AnchorRerank:
                joined = "\n".join(m.content for m in messages)
                lines = [ln for ln in joined.splitlines() if ln.startswith("[ajisai:")]
                ordered = sorted(lines, key=lambda ln: 0 if "0.86" in ln else 1)
                ids = [ln[1:].split("]", 1)[0] for ln in ordered]
                return schema.model_validate({"ranked_source_ids": ids})
            if schema is _EvidenceCheck:
                joined = "\n".join(m.content for m in messages)
                if "0.86" in joined:
                    return schema.model_validate(
                        {"sufficient": True, "missing_info": "", "rewritten_queries": []}
                    )
                return schema.model_validate(
                    {
                        "sufficient": False,
                        "missing_info": "Missing quantitative results section.",
                        "rewritten_queries": ["corpus tokens Recall"],
                    }
                )
            return await super().structured_output(messages, schema, temperature=temperature)

    report = await run_qasper_benchmark(
        cases=[case],
        dataset_source="test",
        arms=["ajisai_agent"],
        llm=_MissRound1LLM(),
        base_settings=settings,
        top_k=3,
    )
    agent_res = report.cases[0]
    assert agent_res.replan_count == 1
    assert agent_res.metrics["replan_recovery"] == 1.0
    assert agent_res.metrics["recall@5"] == 1.0
    assert "Missing quantitative" in agent_res.details["replan_reason"]

    baseline = await run_qasper_benchmark(
        cases=[case],
        dataset_source="test",
        arms=["ajisai_agent"],
        llm=_MissRound1LLM(),
        base_settings=settings,
        top_k=3,
        evidence_replan=False,
        extract_evidence=False,
    )
    first = baseline.cases[0]
    assert first.completed and first.replan_count == 0
    assert first.metrics["recall@5"] == 0.0
    assert "extracted_evidence_count" not in first.details
    assert first.details["retrieval_trace"]["stages"]["final"] == (
        agent_res.details["retrieval_trace"]["stages"]["round1_top"]
    )


async def test_citeme_backward_reference_trace_recovers_foundational_paper() -> None:
    from eval.runners import run_citeme_ajisai_agent

    class FollowUpOnlySearch(AcademicSearchAggregator):
        async def search(
            self,
            query: str,
            *,
            max_results: int = 8,
            providers: list[str] | None = None,
        ) -> tuple[list[PaperRecord], list[str]]:
            return [
                PaperRecord(
                    paper_id="arxiv:2401.88888",
                    title="Follow-Up Agent Tree Search",
                    authors=["Bob"],
                    year=2024,
                    abstract="Extends interleaved reasoning frameworks.",
                    arxiv_id="2401.88888",
                    source_provider="openalex",
                    metadata={"referenced_works": ["W22100"]},
                )
            ][:max_results], []

        async def get_references(
            self, paper: PaperRecord, *, max_results: int = 8
        ) -> tuple[list[PaperRecord], list[str]]:
            return [
                PaperRecord(
                    paper_id="arxiv:2210.03629",
                    title="ReAct: Synergizing Reasoning and Acting in Language Models",
                    authors=["Shunyu Yao"],
                    year=2023,
                    abstract="Interleaves reasoning traces and tool actions.",
                    arxiv_id="2210.03629",
                    source_provider="openalex",
                )
            ][:max_results], []

    citeme_cases, _ = load_citeme_cases(use_sample=True, limit=1)
    outcome = await run_citeme_ajisai_agent(
        excerpt=citeme_cases[0].excerpt,
        llm=OfflineEvalLLM(),
        search=FollowUpOnlySearch(Settings()),
        max_results=5,
    )
    assert outcome.replan_count == 1
    assert outcome.ranked_papers[0].paper_id == "arxiv:2210.03629"
    assert not any(p.paper_id == "arxiv:2210.03629" for p in outcome.round1_papers)


async def test_qasper_5stage_ablation_and_charts(tmp_path: Path) -> None:
    from eval.benchmarks.ablation_eval import run_qasper_ablation
    from tests.fakes import FakePowerContextClient

    settings = Settings(data_dir=tmp_path / ".ajisai")
    cases, source = load_qasper_cases(use_sample=True, limit=1)
    report = await run_qasper_ablation(
        cases=cases,
        dataset_source=source,
        llm=OfflineEvalLLM(),
        base_settings=settings,
        powercontext_client=FakePowerContextClient(),
    )
    assert report.suite == "ablation"
    assert list(report.arms) == [
        "single_query",
        "multi_query_rrf",
        "plus_rerank",
        "plus_replan",
        "plus_extraction",
    ]
    for stage in report.arms:
        assert report.summaries[stage].completion_rate == 1.0
        assert report.summaries[stage].metrics["traceability"] == 1.0
    ext_cases = [c for c in report.cases if c.arm == "plus_extraction"]
    replan_by_id = {c.case_id: c for c in report.cases if c.arm == "plus_replan"}
    assert all(c.details["extracted_evidence_count"] == 1 for c in ext_cases)
    for ext_case in ext_cases:
        rep_case = replan_by_id[ext_case.case_id]
        assert ext_case.details["reused_from_stage"] == "plus_replan"
        for metric_key in ("recall@1", "recall@3", "recall@5"):
            assert ext_case.metrics[metric_key] == rep_case.metrics[metric_key]

    # Optional PowerContext memory stage remains wired cleanly
    mem_report = await run_qasper_ablation(
        cases=cases,
        dataset_source=source,
        stages=["plus_memory"],
        llm=OfflineEvalLLM(),
        base_settings=settings,
        powercontext_client=FakePowerContextClient(),
    )
    assert all(c.details["memory_backend"] == "powercontext" for c in mem_report.cases)

    fig_dir = tmp_path / "ablation_figs"
    paths = render_suite_charts(report, out_dir=fig_dir, theme="light", export_png=True, dpi=144)
    names = {p.name for p in paths}
    assert {
        "ablation-progression.svg",
        "ablation-progression.png",
        "ablation-summary.svg",
        "ablation-summary.png",
    } <= names


async def test_eval_search_cache_skips_degraded_responses_and_audits_warnings(
    tmp_path: Path,
) -> None:
    from eval.runners import CachedAcademicSearchAggregator

    class CountingSearch(AcademicSearchAggregator):
        def __init__(self, settings: Settings) -> None:
            super().__init__(settings)
            self.calls = 0
            self.fail_next = False

        async def search(
            self,
            query: str,
            *,
            max_results: int = 8,
            providers: list[str] | None = None,
        ) -> tuple[list[PaperRecord], list[str]]:
            self.calls += 1
            if self.fail_next:
                self.provider_warning_counts["openalex"] = (
                    self.provider_warning_counts.get("openalex", 0) + 1
                )
                return [], ["openalex: 429 Too Many Requests"]
            return [
                PaperRecord(
                    paper_id="arxiv:2210.03629",
                    title="ReAct: Synergizing Reasoning and Acting in Language Models",
                    source_provider="openalex",
                )
            ], []

    base = CountingSearch(Settings(data_dir=tmp_path / ".ajisai"))
    cached = CachedAcademicSearchAggregator(base, cache_path=tmp_path / "search_cache.json")

    # Degraded response must NOT be cached
    base.fail_next = True
    papers, warns = await cached.search("react agents", max_results=3)
    assert not papers and warns
    assert cached.provider_warning_counts == {"openalex": 1}

    # Clean response IS cached on subsequent calls
    base.fail_next = False
    p1, w1 = await cached.search("react agents", max_results=3)
    p2, w2 = await cached.search("react agents", max_results=3)
    assert len(p1) == len(p2) == 1 and not w1 and not w2
    assert base.calls == 2  # 1 failed + 1 clean; third call served from disk cache

    # Benchmark metadata carries provider_warnings for publish/audit
    citeme_cases, src = load_citeme_cases(use_sample=True, limit=1)
    base.fail_next = True
    report = await run_citeme_benchmark(
        cases=citeme_cases,
        dataset_source=src,
        arms=["fixed_pipeline"],
        llm=OfflineEvalLLM(),
        search=cached,
    )
    assert report.metadata["provider_warnings"] == {"openalex": 1}


async def test_peerqa_suite_answerable_unanswerable_and_charts(tmp_path: Path) -> None:
    import json

    from eval.benchmarks.peerqa_eval import run_peerqa_benchmark
    from eval.datasets.peerqa import load_peerqa_cases

    # 1. Verify GROBID pidx/sidx/last_heading reconstruction from local qa.jsonl + papers.jsonl
    papers_rows = [
        {"paper_id": "p1", "idx": 0, "pidx": 0, "sidx": 0, "type": "title", "content": "Peer Review QA Study", "last_heading": ""},
        {"paper_id": "p1", "idx": 1, "pidx": 1, "sidx": 0, "type": "heading", "content": "Experiments", "last_heading": "Experiments"},
        {"paper_id": "p1", "idx": 2, "pidx": 1, "sidx": 0, "type": "sentence", "content": "Section prepending raises Recall@5 from 0.61 to 0.74.", "last_heading": "Experiments"},
        {"paper_id": "p1", "idx": 3, "pidx": 1, "sidx": 1, "type": "sentence", "content": "Average paper length is 12k tokens.", "last_heading": "Experiments"},
    ]
    qa_rows = [
        {
            "paper_id": "p1",
            "question_id": "q_ans",
            "question": "How much does section prepending improve Recall@5?",
            "answerable": True,
            "answer_free_form": "From 0.61 to 0.74.",
            "answer_evidence_sent": ["Section prepending raises Recall@5 from 0.61 to 0.74."],
        },
        {
            "paper_id": "p1",
            "question_id": "q_unans",
            "question": "What is the WMT14 BLEU score?",
            "answerable": False,
            "answer_free_form": "",
            "answer_evidence_sent": [],
        },
    ]
    qa_file = tmp_path / "qa.jsonl"
    papers_file = tmp_path / "papers.jsonl"
    qa_file.write_text("\n".join(json.dumps(r) for r in qa_rows), encoding="utf-8")
    papers_file.write_text("\n".join(json.dumps(r) for r in papers_rows), encoding="utf-8")

    local_cases, src = load_peerqa_cases(dataset_path=qa_file, papers_path=papers_file, limit=5)
    assert src.startswith("peerqa:local:")
    assert len(local_cases) == 2
    ans_case = next(c for c in local_cases if c.answerable)
    assert ans_case.paper_title == "Peer Review QA Study"
    assert ans_case.sections[0][0] == "Experiments"
    assert "0.61 to 0.74" in ans_case.sections[0][1][0]
    assert ans_case.gold_sections == ["Experiments"]

    # 2. Run benchmark over built-in sample (2 answerable + 1 unanswerable)
    settings = Settings(data_dir=tmp_path / ".ajisai", powercontext_fail_open=True)
    sample_cases, sample_src = load_peerqa_cases(use_sample=True, limit=3)
    report = await run_peerqa_benchmark(
        cases=sample_cases,
        dataset_source=sample_src,
        arms=["fixed_pipeline", "ajisai_agent"],
        llm=OfflineEvalLLM(),
        base_settings=settings,
    )
    assert report.suite == "peerqa"
    assert report.metadata["answerable_count"] == 2
    assert report.metadata["unanswerable_count"] == 1

    # Unanswerable case must NOT emit recall@5 (no artificial 1.0 inflation)
    unans_res = next(c for c in report.cases if c.case_id == "peerqa_sample_03" and c.arm == "ajisai_agent")
    assert "recall@5" not in unans_res.metrics
    assert unans_res.details["predicted_unanswerable"] is True
    assert unans_res.metrics["answerability_correct"] == 1.0

    summary = report.summaries["ajisai_agent"]
    assert summary.metrics["answerability_accuracy"] == 1.0
    assert summary.metrics["unanswerable_f1"] == 1.0
    assert summary.metrics["recall@5"] == 1.0

    fig_dir = tmp_path / "peerqa_figs"
    paths = render_suite_charts(report, out_dir=fig_dir, theme="light", export_png=True, dpi=144)
    names = {p.name for p in paths}
    assert {
        "peerqa-recall-curve.svg",
        "peerqa-recall-curve.png",
        "peerqa-summary.svg",
        "peerqa-summary.png",
    } <= names


async def test_scholarqa_cs_rubrics_and_multi_reference_alignment(tmp_path: Path) -> None:
    import json

    from eval.datasets.scholarqa import load_scholarqa_cases

    # 1. CS rubrics JSON (test_configs_snippets.json schema)
    cs_file = tmp_path / "test_configs_snippets.json"
    cs_file.write_text(
        json.dumps(
            [
                {
                    "case_id": "cs_01",
                    "initial_prompt": "Compare autonomous scientific literature review agents.",
                    "metric_config": {
                        "name": "rubric_corpusqa_generic",
                        "config": {
                            "other_properties": [
                                {"name": "p0", "criterion": "Discuss planning.", "weight": 0.6},
                                {"name": "p1", "criterion": "Discuss citations.", "weight": 0.4},
                            ]
                        },
                    },
                }
            ]
        ),
        encoding="utf-8",
    )
    cs_cases, cs_src = load_scholarqa_cases(subset="cs", dataset_path=cs_file, limit=5)
    assert cs_src.startswith("scholarqa-cs:local:")
    assert len(cs_cases) == 1 and len(cs_cases[0].rubrics) == 2

    # 2. Multi JSON (human_answers.json schema)
    multi_file = tmp_path / "human_answers.json"
    multi_file.write_text(
        json.dumps(
            [
                {
                    "id": "m_01",
                    "subject": "Biomedicine",
                    "input": "How do lipid nanoparticles form a protein corona?",
                    "output": "Serum proteins adsorb via electrostatic and hydrophobic interactions.",
                    "ctxs": [{"title": "Protein Corona Dynamics", "text": "..."}],
                }
            ]
        ),
        encoding="utf-8",
    )
    multi_cases, multi_src = load_scholarqa_cases(subset="multi", dataset_path=multi_file, limit=5)
    assert multi_src.startswith("scholarqa-multi:local:")
    assert len(multi_cases) == 1
    assert multi_cases[0].subset == "multi"
    assert multi_cases[0].subject == "Biomedicine"
    assert multi_cases[0].reference_citations == ["Protein Corona Dynamics"]

    # 3. subset="both" built-in sample + separate judge_llm
    class _SeparateJudgeLLM(OfflineEvalLLM):
        model_name = "separate-judge-llm"

    both_cases, both_src = load_scholarqa_cases(subset="both", use_sample=True, limit=2)
    assert both_src == "scholarqa-cs+multi:builtin-sample"
    assert {c.subset for c in both_cases} == {"cs", "multi"}

    settings = Settings(data_dir=tmp_path / ".ajisai", powercontext_fail_open=True)
    report = await run_scholarqa_benchmark(
        cases=both_cases,
        dataset_source=both_src,
        arms=["ajisai_agent"],
        llm=OfflineEvalLLM(),
        judge_llm=_SeparateJudgeLLM(),
        search=OfflineEvalSearch(settings),
        base_settings=settings,
        max_papers=1,
    )
    assert report.metadata["judge_model"] == "separate-judge-llm"
    assert set(report.metadata["subsets"]) == {"cs", "multi"}
    summary = report.summaries["ajisai_agent"]
    assert "rubric_coverage" in summary.metrics
    assert "reference_alignment" in summary.metrics
    assert summary.metrics["reference_alignment"] == 0.8

    fig_dir = tmp_path / "sqa_figs"
    paths = render_suite_charts(report, out_dir=fig_dir, theme="light", export_png=True, dpi=144)
    assert {p.name for p in paths} == {"scholarqa-alce-summary.svg", "scholarqa-alce-summary.png"}
