"""QASPER 3-way full-text evidence Recall@K, section attribution, and answer F1 runner."""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path

from ajisai.config import Settings
from ajisai.providers.base import LLMProvider
from eval.datasets.qasper import QasperCase
from eval.metrics import (
    best_token_f1,
    evidence_ranking_scores,
    evidence_recall_at_k,
    summarize_arm,
)
from eval.runners import run_qasper_arm
from eval.schemas import CaseResult, EvalArm, SuiteReport


async def run_qasper_benchmark(
    *,
    cases: list[QasperCase],
    dataset_source: str,
    arms: list[EvalArm],
    llm: LLMProvider,
    base_settings: Settings,
    top_k: int = 5,
    pool_k: int | None = None,
    conditional_expand: bool = False,
    evidence_replan: bool = True,
    retrieval_prior_guard: bool = True,
    extract_evidence: bool | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> SuiteReport:
    """Evaluate naive_rag vs fixed_pipeline vs ajisai_agent over QASPER CS full-text papers."""
    all_results: list[CaseResult] = []
    by_arm: dict[EvalArm, list[CaseResult]] = {arm: [] for arm in arms}

    with tempfile.TemporaryDirectory(prefix="ajisai_qasper_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for idx, case in enumerate(cases, start=1):
            for arm in arms:
                if on_progress:
                    on_progress(f"[QASPER {idx}/{len(cases)}] arm={arm} paper={case.paper_id}")
                arm_settings = base_settings.model_copy(
                    update={"data_dir": tmp_root / f"{arm}_{idx}"}
                )
                try:
                    outcome = await run_qasper_arm(
                        arm=arm,
                        paper_id=case.paper_id,
                        paper_title=case.paper_title,
                        sections=case.sections,
                        question=case.question,
                        llm=llm,
                        settings=arm_settings,
                        top_k=top_k,
                        pool_k=pool_k,
                        conditional_expand=conditional_expand,
                        evidence_replan=evidence_replan,
                        retrieval_prior_guard=retrieval_prior_guard,
                        extract_evidence=extract_evidence,
                    )
                    rec_scores = evidence_recall_at_k(
                        outcome.recalled_anchors, case.gold_evidences, ks=(1, 3, 5)
                    )
                    # Keep the same prediction for both scores so citation verbosity is measurable.
                    body = outcome.answer_body if outcome.answer_body is not None else outcome.answer_text
                    ans_f1 = best_token_f1(body, case.gold_answers)
                    total_c = len(outcome.citations)
                    verified_c = sum(1 for c in outcome.citations if c.verified)
                    trace_rate = round(verified_c / total_c, 4) if total_c > 0 else 0.0

                    # Section attribution accuracy: did top-k recalled anchors hit any gold section?
                    gold_sec_low = {s.lower() for s in case.gold_sections}
                    if gold_sec_low:
                        sec_hit = 1.0 if any(
                            any(gs in a.section_path.lower() for gs in gold_sec_low)
                            for a in outcome.recalled_anchors[:top_k]
                        ) else 0.0
                    else:
                        sec_hit = 1.0

                    metrics = {
                        **rec_scores,
                        **evidence_ranking_scores(outcome.recalled_anchors, case.gold_evidences),
                        "section_attribution": sec_hit,
                        "answer_f1": ans_f1,
                        "answer_f1_with_citations": best_token_f1(outcome.answer_text, case.gold_answers),
                        "traceability": trace_rate,
                    }
                    details: dict[str, object] = {
                        "paper_title": case.paper_title,
                        "answer_body": body,
                        "answer_with_citations": outcome.answer_text,
                        "recalled_sections": [a.section_path for a in outcome.recalled_anchors],
                        "gold_sections": case.gold_sections,
                    }
                    if stages := outcome.retrieval_stages:
                        details["retrieval_trace"] = {
                            "queries": outcome.retrieval_queries,
                            "stages": {k: [a.source_id for a in v] for k, v in stages.items()},
                            "sections": {a.source_id: a.section_path for v in stages.values() for a in v},
                            "scores": {
                                k: {
                                    **evidence_recall_at_k(v, case.gold_evidences, ks=(1, 3, 5, len(v))),
                                    **evidence_ranking_scores(v, case.gold_evidences),
                                }
                                for k, v in stages.items() if v
                            },
                        }
                    if outcome.round1_anchors:
                        r1_scores = evidence_recall_at_k(
                            outcome.round1_anchors, case.gold_evidences, ks=(5,)
                        )
                        metrics["replan_recovery"] = (
                            1.0
                            if outcome.replan_count > 0
                            and rec_scores["recall@5"] > r1_scores["recall@5"]
                            else 0.0
                        )
                        details["round1_recall@5"] = r1_scores["recall@5"]
                        if outcome.replan_reason:
                            details["replan_reason"] = outcome.replan_reason
                    if outcome.extracted_evidence_count:
                        details["extracted_evidence_count"] = outcome.extracted_evidence_count
                    res = CaseResult(
                        case_id=case.case_id,
                        arm=arm,
                        completed=bool(body.strip()),
                        metrics=metrics,
                        duration_ms=outcome.duration_ms,
                        tool_calls=outcome.tool_calls,
                        successful_tool_calls=outcome.successful_tool_calls,
                        replan_count=outcome.replan_count,
                        details=details,
                    )
                except Exception as exc:
                    res = CaseResult(
                        case_id=case.case_id,
                        arm=arm,
                        completed=False,
                        metrics={
                            "recall@1": 0.0,
                            "recall@3": 0.0,
                            "recall@5": 0.0,
                            "section_attribution": 0.0,
                            "answer_f1": 0.0,
                            "answer_f1_with_citations": 0.0,
                            "traceability": 0.0,
                        },
                        error=str(exc),
                    )
                all_results.append(res)
                by_arm[arm].append(res)

    return SuiteReport(
        suite="qasper",
        metadata={
            "answer_f1": "answer body excluding inline citation markers (v2)",
            "pool_k": pool_k if pool_k is not None else max(10, top_k * 2),
            "retrieval_prior_guard": retrieval_prior_guard and not conditional_expand,
            "conditional_expand": conditional_expand,
            "evidence_replan": evidence_replan,
            "extract_evidence": extract_evidence if extract_evidence is not None else False,
            "adaptive_policy": True,
        },
        dataset_source=dataset_source,
        model_name=llm.model_name,
        arms=arms,
        case_count=len(cases),
        summaries={arm: summarize_arm(arm, by_arm[arm]) for arm in arms},
        cases=all_results,
    )
