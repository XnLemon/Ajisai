"""PeerQA (NAACL 2025) 3-way full-text evidence Recall@K and unanswerable abstention runner."""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path

from ajisai.config import Settings
from ajisai.providers.base import LLMProvider
from eval.datasets.peerqa import PeerQACase
from eval.metrics import (
    best_token_f1,
    compute_unanswerable_metrics,
    evidence_ranking_scores,
    evidence_recall_at_k,
    summarize_arm,
)
from eval.runners import run_qasper_arm
from eval.schemas import CaseResult, EvalArm, SuiteReport


async def run_peerqa_benchmark(
    *,
    cases: list[PeerQACase],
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
    """Evaluate naive_rag vs fixed_pipeline vs ajisai_agent over PeerQA full-text papers."""
    all_results: list[CaseResult] = []
    by_arm: dict[EvalArm, list[CaseResult]] = {arm: [] for arm in arms}
    ans_pairs: dict[EvalArm, list[tuple[bool, bool]]] = {arm: [] for arm in arms}

    with tempfile.TemporaryDirectory(prefix="ajisai_peerqa_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for idx, case in enumerate(cases, start=1):
            for arm in arms:
                if on_progress:
                    on_progress(
                        f"[PeerQA {idx}/{len(cases)}] arm={arm} paper={case.paper_id} "
                        f"answerable={case.answerable}"
                    )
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
                        allow_unanswerable=True,
                    )
                    body = outcome.answer_body if outcome.answer_body is not None else outcome.answer_text
                    gold_unans = not case.answerable
                    pred_unans = bool(outcome.predicted_unanswerable)
                    ans_pairs[arm].append((gold_unans, pred_unans))

                    metrics: dict[str, float] = {
                        "answerability_correct": 1.0 if gold_unans == pred_unans else 0.0,
                    }
                    details: dict[str, object] = {
                        "paper_title": case.paper_title,
                        "answer_body": body,
                        "answer_with_citations": outcome.answer_text,
                        "recalled_sections": [a.section_path for a in outcome.recalled_anchors],
                        "gold_answerable": case.answerable,
                        "predicted_unanswerable": pred_unans,
                    }

                    if case.answerable:
                        rec_scores = evidence_recall_at_k(
                            outcome.recalled_anchors, case.gold_evidences, ks=(1, 3, 5)
                        )
                        total_c = len(outcome.citations)
                        verified_c = sum(1 for c in outcome.citations if c.verified)
                        trace_rate = round(verified_c / total_c, 4) if total_c > 0 else 0.0
                        gold_sec_low = {s.lower() for s in case.gold_sections}
                        sec_hit = (
                            1.0
                            if (
                                not gold_sec_low
                                or any(
                                    any(gs in a.section_path.lower() for gs in gold_sec_low)
                                    for a in outcome.recalled_anchors[:top_k]
                                )
                            )
                            else 0.0
                        )
                        metrics.update(
                            {
                                **rec_scores,
                                **evidence_ranking_scores(
                                    outcome.recalled_anchors, case.gold_evidences
                                ),
                                "section_attribution": sec_hit,
                                "answer_f1": best_token_f1(body, case.gold_answers),
                                "answer_f1_with_citations": best_token_f1(
                                    outcome.answer_text, case.gold_answers
                                ),
                                "traceability": trace_rate,
                            }
                        )
                        details["gold_sections"] = case.gold_sections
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
                        completed=bool(body.strip()) or pred_unans,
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
                        metrics={"answerability_correct": 0.0},
                        error=str(exc),
                    )
                all_results.append(res)
                by_arm[arm].append(res)

    summaries = {}
    for arm in arms:
        summary = summarize_arm(arm, by_arm[arm])
        summary.metrics.update(compute_unanswerable_metrics(ans_pairs[arm]))
        summaries[arm] = summary

    return SuiteReport(
        suite="peerqa",
        metadata={
            "answer_f1": "answer body excluding inline citation markers (answerable cases only)",
            "pool_k": pool_k if pool_k is not None else max(10, top_k * 2),
            "retrieval_prior_guard": retrieval_prior_guard and not conditional_expand,
            "conditional_expand": conditional_expand,
            "evidence_replan": evidence_replan,
            "extract_evidence": extract_evidence if extract_evidence is not None else False,
            "adaptive_policy": True,
            "answerable_count": sum(1 for c in cases if c.answerable),
            "unanswerable_count": sum(1 for c in cases if not c.answerable),
        },
        dataset_source=dataset_source,
        model_name=llm.model_name,
        arms=arms,
        case_count=len(cases),
        summaries=summaries,
        cases=all_results,
    )
