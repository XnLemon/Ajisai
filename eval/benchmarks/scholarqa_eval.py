"""ScholarQA-CS (rubrics) & ScholarQA-Multi (cross-domain) + ALCE citation attribution runner."""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path

from ajisai.config import Settings
from ajisai.providers.base import LLMProvider
from ajisai.service import AjisaiService
from ajisai.tools.academic_clients import AcademicSearchAggregator
from eval.datasets.scholarqa import ScholarQACase
from eval.metrics import (
    evaluate_alce_grounding,
    evaluate_reference_alignment,
    evaluate_rubric_coverage,
    summarize_arm,
)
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
    """Evaluate naive_rag vs fixed_pipeline vs ajisai_agent on ScholarQA-CS/Multi + ALCE."""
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
                    label = "ScholarQA-Multi" if case.subset == "multi" else "ScholarQA-CS"
                    on_progress(f"[{label} {idx}/{len(cases)}] arm={arm} case={case.case_id}")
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
                    metrics: dict[str, float] = {
                        "anchor_verification": alce.anchor_verification_rate,
                        "alce_precision": alce.citation_precision,
                        "alce_recall": alce.citation_recall,
                        "verified_citations": float(sum(1 for c in outcome.citations if c.verified)),
                    }
                    details: dict[str, object] = {
                        "question": case.question,
                        "subset": case.subset,
                        "subject": case.subject,
                        "alce": alce.model_dump(),
                    }

                    rubric_pairs = (
                        [(r.criterion, r.weight) for r in case.rubrics]
                        if case.rubrics
                        else [(k, 1.0) for k in case.key_ingredients]
                    )
                    if rubric_pairs:
                        rubric_score, rubric_checks = await evaluate_rubric_coverage(
                            llm=alce_judge,
                            question=case.question,
                            report_text=outcome.answer_text,
                            rubrics=rubric_pairs,
                        )
                        metrics["rubric_coverage"] = rubric_score
                        details["rubric_checks"] = rubric_checks

                    if case.reference_answer.strip():
                        ref_scores = await evaluate_reference_alignment(
                            llm=alce_judge,
                            question=case.question,
                            report_text=outcome.answer_text,
                            reference_answer=case.reference_answer,
                            reference_citations=case.reference_citations,
                        )
                        metrics.update(ref_scores)

                    res = CaseResult(
                        case_id=case.case_id,
                        arm=arm,
                        completed=outcome.completed,
                        metrics=metrics,
                        duration_ms=outcome.duration_ms,
                        tool_calls=outcome.tool_calls,
                        successful_tool_calls=outcome.successful_tool_calls,
                        replan_count=outcome.replan_count,
                        error=outcome.error,
                        details=details,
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
    subsets_present = sorted({c.subset for c in cases})
    metadata: dict[str, object] = {
        "judge_model": alce_judge.model_name,
        "subsets": subsets_present,
    }
    if prov_warns:
        metadata["provider_warnings"] = prov_warns

    return SuiteReport(
        suite="scholarqa",
        dataset_source=dataset_source,
        model_name=llm.model_name,
        arms=arms,
        case_count=len(cases),
        summaries={arm: summarize_arm(arm, by_arm[arm]) for arm in arms},
        cases=all_results,
        metadata=metadata,
    )
