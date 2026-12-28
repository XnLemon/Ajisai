"""CiteME 3-way benchmark runner (Recall@1/@3/@5, MRR, tool accuracy, replan recovery)."""

from __future__ import annotations

from collections.abc import Callable

from ajisai.providers.base import LLMProvider
from ajisai.tools.academic_clients import AcademicSearchAggregator
from eval.datasets.citeme import CiteMECase
from eval.metrics import recall_at_k_and_mrr, summarize_arm
from eval.runners import (
    run_citeme_ajisai_agent,
    run_citeme_fixed_pipeline,
    run_citeme_naive_rag,
)
from eval.schemas import CaseResult, EvalArm, SuiteReport


async def run_citeme_benchmark(
    *,
    cases: list[CiteMECase],
    dataset_source: str,
    arms: list[EvalArm],
    llm: LLMProvider,
    search: AcademicSearchAggregator,
    max_results: int = 5,
    on_progress: Callable[[str], None] | None = None,
) -> SuiteReport:
    """Evaluate all requested arms on CiteME paper-citation retrieval."""
    all_results: list[CaseResult] = []
    by_arm: dict[EvalArm, list[CaseResult]] = {arm: [] for arm in arms}
    if hasattr(search, "reset_provider_stats"):
        search.reset_provider_stats()

    for idx, case in enumerate(cases, start=1):
        for arm in arms:
            if on_progress:
                on_progress(f"[CiteME {idx}/{len(cases)}] arm={arm} case={case.case_id}")
            try:
                if arm == "naive_rag":
                    outcome = await run_citeme_naive_rag(
                        excerpt=case.excerpt, search=search, max_results=max_results
                    )
                elif arm == "fixed_pipeline":
                    outcome = await run_citeme_fixed_pipeline(
                        excerpt=case.excerpt, llm=llm, search=search, max_results=max_results
                    )
                else:
                    outcome = await run_citeme_ajisai_agent(
                        excerpt=case.excerpt, llm=llm, search=search, max_results=max_results
                    )

                scores = recall_at_k_and_mrr(
                    outcome.ranked_papers,
                    target_title=case.target_paper_title,
                    target_url=case.target_paper_url,
                )
                r1_scores = recall_at_k_and_mrr(
                    outcome.round1_papers,
                    target_title=case.target_paper_title,
                    target_url=case.target_paper_url,
                )
                replan_gain = max(0.0, scores["recall@5"] - r1_scores["recall@5"])
                scores["replan_recovery"] = replan_gain

                res = CaseResult(
                    case_id=case.case_id,
                    arm=arm,
                    completed=bool(outcome.ranked_papers),
                    metrics=scores,
                    duration_ms=outcome.duration_ms,
                    tool_calls=outcome.tool_calls,
                    successful_tool_calls=outcome.successful_tool_calls,
                    replan_count=outcome.replan_count,
                    details={
                        "target": case.target_paper_title,
                        "top_candidates": [p.title for p in outcome.ranked_papers[:5]],
                    },
                )
            except Exception as exc:
                res = CaseResult(
                    case_id=case.case_id,
                    arm=arm,
                    completed=False,
                    metrics={"recall@1": 0.0, "recall@3": 0.0, "recall@5": 0.0, "mrr": 0.0, "replan_recovery": 0.0},
                    error=str(exc),
                )
            all_results.append(res)
            by_arm[arm].append(res)

    prov_warns = dict(getattr(search, "provider_warning_counts", {}))
    return SuiteReport(
        suite="citeme",
        dataset_source=dataset_source,
        model_name=llm.model_name,
        arms=arms,
        case_count=len(cases),
        summaries={arm: summarize_arm(arm, by_arm[arm]) for arm in arms},
        cases=all_results,
        metadata={"provider_warnings": prov_warns} if prov_warns else {},
    )
