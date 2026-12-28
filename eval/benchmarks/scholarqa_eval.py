"""ScholarQA-CS + ALCE end-to-end 3-way synthesis and citation attribution runner."""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path

from ajisai.config import Settings
from ajisai.providers.base import LLMProvider
from ajisai.service import AjisaiService
from ajisai.tools.academic_clients import AcademicSearchAggregator
from eval.datasets.scholarqa import ScholarQACase
from eval.metrics import evaluate_alce_grounding, summarize_arm
from eval.runners import run_scholarqa_arm
from eval.schemas import CaseResult, EvalArm, SuiteReport


async def run_scholarqa_benchmark(
    *,
    cases: list[ScholarQACase],
    dataset_source: str,
    arms: list[EvalArm],
    llm: LLMProvider,
    search: AcademicSearchAggregator,
    base_settings: Settings,
    max_papers: int = 3,
    judge_llm: LLMProvider | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> SuiteReport:
    """Evaluate naive_rag vs fixed_pipeline vs ajisai_agent on ScholarQA-CS + ALCE grounding."""
    all_results: list[CaseResult] = []
    by_arm: dict[EvalArm, list[CaseResult]] = {arm: [] for arm in arms}
    alce_judge = judge_llm if judge_llm is not None else llm
    if hasattr(search, "reset_provider_stats"):
        search.reset_provider_stats()

    with tempfile.TemporaryDirectory(prefix="ajisai_scholarqa_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for idx, case in enumerate(cases, start=1):
            for arm in arms:
                if on_progress:
                    on_progress(f"[ScholarQA-CS {idx}/{len(cases)}] arm={arm} case={case.case_id}")
                arm_settings = base_settings.model_copy(
                    update={"data_dir": tmp_root / f"{arm}_{idx}"}
                )
                service = AjisaiService(
                    settings=arm_settings,
                    llm=llm,
                    search_aggregator=search,
                )
                await service.init()
                try:
                    outcome = await run_scholarqa_arm(
                        arm=arm,
                        question=case.question,
                        service=service,
                        max_papers=max_papers,
                    )
                    alce = await evaluate_alce_grounding(
                        llm=alce_judge,
                        report_text=outcome.answer_text,
                        citations=outcome.citations,
                        anchors=outcome.recalled_anchors,
                    )
                    res = CaseResult(
                        case_id=case.case_id,
                        arm=arm,
                        completed=outcome.completed,
                        metrics={
                            "anchor_verification": alce.anchor_verification_rate,
                            "alce_precision": alce.citation_precision,
                            "alce_recall": alce.citation_recall,
                            "verified_citations": float(sum(1 for c in outcome.citations if c.verified)),
                        },
                        duration_ms=outcome.duration_ms,
                        tool_calls=outcome.tool_calls,
                        successful_tool_calls=outcome.successful_tool_calls,
                        replan_count=outcome.replan_count,
                        error=outcome.error,
                        details={
                            "question": case.question,
                            "alce": alce.model_dump(),
                        },
                    )
                except Exception as exc:
                    res = CaseResult(
                        case_id=case.case_id,
                        arm=arm,
                        completed=False,
                        metrics={
                            "anchor_verification": 0.0,
                            "alce_precision": 0.0,
                            "alce_recall": 0.0,
                            "verified_citations": 0.0,
                        },
                        error=str(exc),
                    )
                all_results.append(res)
                by_arm[arm].append(res)

    prov_warns = dict(getattr(search, "provider_warning_counts", {}))
    return SuiteReport(
        suite="scholarqa",
        dataset_source=dataset_source,
        model_name=llm.model_name,
        arms=arms,
        case_count=len(cases),
        summaries={arm: summarize_arm(arm, by_arm[arm]) for arm in arms},
        cases=all_results,
        metadata={"provider_warnings": prov_warns} if prov_warns else {},
    )
