"""Main-chain RFC 0001 Agent Harness evaluation on real cached PeerQA and QASPER benchmarks.

Every arm enters strictly through `AjisaiService.run_research(..., engine="harness")` with
`actions=[]` (direct free-QA delivery), `paper_ids=[case.paper_id]`, and `allow_discovery=False`.
No gold passages or QA-prompt shortcuts are injected; metrics score the exact `ResearchRunResult`.

Run with:
    uv run python -m eval.benchmarks.harness_main_eval --suite peerqa --limit 12 --arms N,A,AV --workers 4
    uv run python -m eval.benchmarks.harness_main_eval --suite qasper --limit 12 --arms N,A --workers 4
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import statistics
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

from ajisai.config import Settings, get_settings
from ajisai.ingestion.parser import build_source_anchors, parse_text
from ajisai.models.agent import ResearchTaskRequest
from ajisai.models.domain import PaperRecord, ResolvedCitation
from ajisai.providers.factory import create_llm_provider
from ajisai.service import AjisaiService
from eval.datasets.peerqa import load_peerqa_cases
from eval.datasets.qasper import load_qasper_cases
from eval.metrics import (
    best_token_f1,
    compute_unanswerable_metrics,
    evidence_recall_at_k,
)
from eval.runners import _is_abstention_text

CACHE_DIR = Path("eval/results/rfc0001/main_eval")
REPORT_PATH = Path("eval/results/rfc0001/main_eval_report.json")


def _strip_formatted_citations(answer: str, citations: list[ResolvedCitation]) -> str:
    body = answer
    for cit in sorted(citations, key=lambda c: len(c.formatted), reverse=True):
        if cit.formatted:
            body = body.replace(cit.formatted, " ")
    return " ".join(body.split()).strip()


def _mode_for_arm(arm: str) -> str:
    if arm == "N":
        return "disabled"
    if arm == "A":
        return "rank"
    if arm == "AV":
        return "verify"
    raise ValueError(f"Unsupported harness arm `{arm}`. Use N, A, or AV.")


def _build_case_markdown(title: str, sections: list[tuple[str, list[str]]]) -> str:
    return f"# {title}\n\n" + "\n\n".join(
        f"## {sec}\n\n" + "\n\n".join(paras) for sec, paras in sections if paras
    )


async def _run_one_case(
    *,
    suite: str,
    idx: int,
    case: Any,
    arm: str,
    base_settings: Settings,
    llm: Any,
    sem: asyncio.Semaphore,
    tmp_root: Path,
) -> dict[str, Any]:
    model_slug = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(llm.model_name))
    cache_file = CACHE_DIR / f"{suite}_{idx:02d}_{arm}_{model_slug}_v2.json"
    if cache_file.exists():
        saved = json.loads(cache_file.read_text(encoding="utf-8"))
        if (
            saved.get("case_id") == case.case_id
            and saved.get("arm") == arm
            and saved.get("model_name") == llm.model_name
        ):
            return saved

    answerable = bool(getattr(case, "answerable", True))
    mode = _mode_for_arm(arm)
    settings = base_settings.model_copy(
        update={
            "data_dir": tmp_root / f"{suite}_{idx:02d}_{arm}",
            "powercontext_fail_open": True,
        }
    )
    service = AjisaiService(settings=settings, llm=llm)
    await service.init()
    project = await service.create_project(
        title=f"MainEval {suite} #{idx} ({arm})",
        description=case.question[:120],
    )

    md_text = _build_case_markdown(case.paper_title, case.sections)
    parsed = parse_text(md_text, title=case.paper_title, max_chunk_chars=1400)
    paper = PaperRecord(
        paper_id=case.paper_id,
        title=case.paper_title,
        source_provider="local",
        ingested=True,
        anchor_count=len(parsed.chunks),
    )
    await service.local_index.upsert_paper(project.project_id, paper)
    anchors = build_source_anchors(
        parsed,
        project_id=project.project_id,
        scope_id=project.scope_id,
        kind="paper",
        doc_id=case.paper_id,
        doc_title=case.paper_title,
    )
    await service.local_index.upsert_anchors(anchors)
    anchor_by_id = {a.source_id: a for a in anchors}

    req = ResearchTaskRequest(
        task=case.question,
        actions=[],
        paper_ids=[case.paper_id],
        allow_discovery=False,
        max_papers=1,
        max_replan_rounds=1,
        engine="harness",
        find_evidence_mode=mode,  # type: ignore[arg-type]
    )

    async with sem:
        t0 = time.perf_counter()
        run = await service.run_research(project.project_id, req)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)

    events = await service.local_index.list_trace_events(run.run_id)
    tool_counts: Counter[str] = Counter()
    trajectory: list[str] = []
    delivery_rejections = 0
    for evt in events:
        if evt.event_type == "tool_called":
            name = str(evt.payload.get("tool") or "")
            tool_counts[name] += 1
            trajectory.append(name)
        elif evt.event_type == "delivery_rejected":
            delivery_rejections += 1

    raw_answer = (run.answer or "").strip()
    answer_body = _strip_formatted_citations(raw_answer, run.citations)
    cited_anchors = [
        anchor_by_id[c.source_id]
        for c in run.citations
        if c.verified and c.source_id in anchor_by_id
    ]
    visible_ids = (
        list(run.research_state.visible_source_ids) if run.research_state is not None else []
    )
    visible_anchors = [anchor_by_id[sid] for sid in visible_ids if sid in anchor_by_id]

    pred_unans = _is_abstention_text(answer_body)
    metrics: dict[str, float] = {}
    if suite == "peerqa":
        metrics["answerability_correct"] = 1.0 if (not answerable) == pred_unans else 0.0

    if answerable:
        cited_rec = (
            evidence_recall_at_k(cited_anchors, case.gold_evidences, ks=(len(cited_anchors),))
            if cited_anchors
            else {}
        )
        cited_recall = float(next(iter(cited_rec.values()), 0.0)) if cited_rec else 0.0
        visible_rec = (
            evidence_recall_at_k(visible_anchors, case.gold_evidences, ks=(len(visible_anchors),))
            if visible_anchors
            else {}
        )
        visible_recall = float(next(iter(visible_rec.values()), 0.0)) if visible_rec else 0.0
        gold_sec_low = {s.lower() for s in case.gold_sections}
        cited_sec_hit = (
            1.0
            if (
                not gold_sec_low
                or any(any(gs in a.section_path.lower() for gs in gold_sec_low) for a in cited_anchors)
            )
            else 0.0
        )
        visible_sec_hit = (
            1.0
            if (
                not gold_sec_low
                or any(any(gs in a.section_path.lower() for gs in gold_sec_low) for a in visible_anchors)
            )
            else 0.0
        )
        trace_rate = (
            run.metrics.traceability_rate if run.metrics.total_citations > 0 else 0.0
        )
        metrics.update(
            {
                "cited_recall": round(cited_recall, 4),
                "visible_recall": round(visible_recall, 4),
                "cited_section_attribution": cited_sec_hit,
                "visible_section_attribution": visible_sec_hit,
                "answer_f1": round(best_token_f1(answer_body, case.gold_answers), 4),
                "traceability": round(trace_rate, 4),
            }
        )

    rec: dict[str, Any] = {
        "suite": suite,
        "idx": idx,
        "case_id": case.case_id,
        "paper_id": case.paper_id,
        "paper_title": case.paper_title,
        "question": case.question,
        "answerable": answerable,
        "predicted_unanswerable": pred_unans,
        "arm": arm,
        "model_name": llm.model_name,
        "status": run.status,
        "completed": run.status == "completed" and bool(answer_body),
        "stop_reason": run.stop_reason,
        "error": run.error,
        "duration_ms": elapsed_ms,
        "model_requests": run.metrics.model_requests,
        "logical_llm_calls": run.metrics.logical_llm_calls,
        "total_tokens": run.metrics.total_tokens,
        "prompt_tokens": run.metrics.prompt_tokens,
        "completion_tokens": run.metrics.completion_tokens,
        "unknown_usage_calls": run.metrics.unknown_usage_calls,
        "tool_calls": run.metrics.total_tool_calls,
        "successful_tool_calls": run.metrics.successful_tool_calls,
        "failed_tool_calls": run.metrics.failed_tool_calls,
        "tool_accuracy": run.metrics.tool_accuracy,
        "sub_tool_calls": run.metrics.sub_tool_calls,
        "verify_rounds_used": run.metrics.verify_rounds_used,
        "delivery_rejections": delivery_rejections,
        "tool_counts": dict(tool_counts),
        "trajectory": trajectory,
        "used_find_evidence": int(tool_counts.get("find_evidence", 0) > 0),
        "cited_count": len(cited_anchors),
        "visible_count": len(visible_anchors),
        "cited_sections": [a.section_path for a in cited_anchors],
        "gold_sections": list(case.gold_sections),
        "gold_answers": list(case.gold_answers),
        "answer": raw_answer,
        "answer_body": answer_body,
        "metrics": metrics,
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    tag = (
        f"F1={metrics.get('answer_f1', 0):.2f} cRec={metrics.get('cited_recall', 0):.2f} "
        f"vRec={metrics.get('visible_recall', 0):.2f}"
        if answerable
        else f"unans_pred={pred_unans}"
    )
    print(
        f"[{suite} #{idx:02d}/{arm}] {run.status} {run.stop_reason:15s} | "
        f"{tag} | reqs={rec['model_requests']} tok={rec['total_tokens']} "
        f"tools={trajectory} ms={elapsed_ms}",
        flush=True,
    )
    return rec


def _summarize_arm(suite: str, arm: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    ans = [r for r in records if r["answerable"]]
    summary: dict[str, Any] = {
        "suite": suite,
        "arm": arm,
        "n": n,
        "answerable_n": len(ans),
        "completion_rate": round(sum(1 for r in records if r["completed"]) / n, 4) if n else 0.0,
        "tool_accuracy": round(
            sum(r["successful_tool_calls"] for r in records)
            / max(1, sum(r["tool_calls"] for r in records)),
            4,
        ),
        "find_evidence_rate": round(sum(r["used_find_evidence"] for r in records) / n, 4) if n else 0.0,
        "avg_model_requests": round(statistics.mean(r["model_requests"] for r in records), 2),
        "avg_total_tokens": round(statistics.mean(r["total_tokens"] for r in records), 1),
        "avg_tool_calls": round(statistics.mean(r["tool_calls"] for r in records), 2),
        "avg_sub_tool_calls": round(statistics.mean(r["sub_tool_calls"] for r in records), 2),
        "avg_duration_ms": round(statistics.mean(r["duration_ms"] for r in records), 1),
        "p50_duration_ms": round(statistics.median(r["duration_ms"] for r in records), 1),
        "stop_reasons": dict(Counter(r["stop_reason"] for r in records)),
        "delivery_rejections_total": sum(r["delivery_rejections"] for r in records),
        "metrics": {},
    }
    if ans:
        for k in (
            "cited_recall",
            "visible_recall",
            "cited_section_attribution",
            "visible_section_attribution",
            "answer_f1",
            "traceability",
        ):
            summary["metrics"][k] = round(statistics.mean(r["metrics"][k] for r in ans), 4)
    if suite == "peerqa":
        pairs = [(not r["answerable"], bool(r["predicted_unanswerable"])) for r in records]
        summary["metrics"].update(compute_unanswerable_metrics(pairs))
    return summary


def _load_batch8_baselines(limit: int) -> dict[str, Any]:
    baselines: dict[str, Any] = {}
    p_path = Path("eval/results/batch8/peerqa_12.json")
    if p_path.exists():
        d = json.loads(p_path.read_text(encoding="utf-8"))
        s = d["summaries"]["ajisai_agent"]
        baselines["peerqa"] = {
            "source": str(p_path),
            "avg_duration_ms": s["avg_duration_ms"],
            "metrics": s["metrics"],
        }
    q_path = Path("eval/results/batch8/qasper50_b8_guard.csv")
    if q_path.exists():
        with q_path.open("r", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if int(r["n"]) <= limit]
        if rows:
            baselines["qasper"] = {
                "source": f"{q_path} (n={len(rows)})",
                "metrics": {
                    "recall@1": round(statistics.mean(float(r["b8_r1"]) for r in rows), 4),
                    "recall@3": round(statistics.mean(float(r["b8_r3"]) for r in rows), 4),
                    "recall@5": round(statistics.mean(float(r["b8_r5"]) for r in rows), 4),
                    "hit@1": round(statistics.mean(float(r["b8_hit1"]) for r in rows), 4),
                    "mrr@5": round(statistics.mean(float(r["b8_mrr5"]) for r in rows), 4),
                    "answer_f1": round(statistics.mean(float(r["b8_f1"]) for r in rows), 4),
                },
            }
    return baselines


def _print_comparison(summaries: list[dict[str, Any]], baselines: dict[str, Any]) -> None:
    by_suite: dict[str, list[dict[str, Any]]] = {}
    for s in summaries:
        by_suite.setdefault(s["suite"], []).append(s)
    for suite, items in by_suite.items():
        print(f"\n=== {suite.upper()} Main-Chain Harness Evaluation ===")
        base = baselines.get(suite)
        if base:
            bm = base["metrics"]
            if suite == "peerqa":
                print(
                    f"  [Batch 8 pipeline] R@5={bm['recall@5']*100:5.2f}% | "
                    f"SecAttr={bm['section_attribution']*100:5.1f}% | "
                    f"F1={bm['answer_f1']*100:5.2f}% | "
                    f"UnansAcc={bm['answerability_accuracy']*100:5.2f}% | "
                    f"UnansF1={bm['unanswerable_f1']*100:5.2f}% | "
                    f"Trace={bm['traceability']*100:5.1f}% | "
                    f"avg_ms={base['avg_duration_ms']:.0f}"
                )
            else:
                print(
                    f"  [Batch 8 pipeline] R@5={bm['recall@5']*100:5.2f}% | "
                    f"R@3={bm['recall@3']*100:5.2f}% | "
                    f"F1={bm['answer_f1']*100:5.2f}% | MRR@5={bm['mrr@5']:.3f}"
                )
        for s in items:
            m = s["metrics"]
            extra = (
                f" | UnansAcc={m.get('answerability_accuracy', 0)*100:5.2f}% "
                f"UnansF1={m.get('unanswerable_f1', 0)*100:5.2f}%"
                if suite == "peerqa"
                else ""
            )
            print(
                f"  [Harness {s['arm']:2s}]       "
                f"cRec={m.get('cited_recall', 0)*100:5.2f}% | "
                f"vRec={m.get('visible_recall', 0)*100:5.2f}% | "
                f"cSec={m.get('cited_section_attribution', 0)*100:5.1f}% | "
                f"F1={m.get('answer_f1', 0)*100:5.2f}%{extra} | "
                f"Trace={m.get('traceability', 0)*100:5.1f}% | "
                f"FE%={s['find_evidence_rate']*100:4.0f}% | "
                f"reqs={s['avg_model_requests']:.2f} tok={s['avg_total_tokens']:.0f} "
                f"tools={s['avg_tool_calls']:.2f} sub={s['avg_sub_tool_calls']:.2f} "
                f"avg_ms={s['avg_duration_ms']:.0f} p50={s['p50_duration_ms']:.0f} "
                f"stops={s['stop_reasons']}"
            )


async def run_main_eval(
    *,
    suites: list[str],
    limit: int,
    arms: list[str],
    workers: int,
    output: Path,
) -> dict[str, Any]:
    base_settings = get_settings()
    llm = create_llm_provider(base_settings)
    sem = asyncio.Semaphore(workers)
    all_records: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    print(
        f"Running main-chain harness eval: suites={suites} limit={limit} arms={arms} "
        f"workers={workers} model={llm.model_name}",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="ajisai_main_eval_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for suite in suites:
            if suite == "peerqa":
                cases, src = load_peerqa_cases(limit=limit)
            elif suite == "qasper":
                cases, src = load_qasper_cases(limit=limit)
            else:
                raise ValueError(f"Unknown suite `{suite}`. Use peerqa, qasper, or both.")
            print(f"\n--- Suite: {suite} ({src}, n={len(cases)}) ---", flush=True)
            tasks = [
                _run_one_case(
                    suite=suite,
                    idx=idx,
                    case=case,
                    arm=arm,
                    base_settings=base_settings,
                    llm=llm,
                    sem=sem,
                    tmp_root=tmp_root,
                )
                for idx, case in enumerate(cases, start=1)
                for arm in arms
            ]
            suite_records = await asyncio.gather(*tasks)
            all_records.extend(suite_records)
            for arm in arms:
                arm_recs = [r for r in suite_records if r["arm"] == arm]
                summaries.append(_summarize_arm(suite, arm, arm_recs))

    baselines = _load_batch8_baselines(limit)
    _print_comparison(summaries, baselines)

    report = {
        "model": llm.model_name,
        "suites": suites,
        "limit": limit,
        "arms": arms,
        "baselines": baselines,
        "summaries": summaries,
        "records": all_records,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved report: {output}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Main-chain RFC 0001 Agent Harness evaluation.")
    parser.add_argument("--suite", default="both", choices=["peerqa", "qasper", "both"])
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--arms", default="N,A,AV")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=REPORT_PATH)
    args = parser.parse_args()
    suites = ["peerqa", "qasper"] if args.suite == "both" else [args.suite]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    asyncio.run(
        run_main_eval(
            suites=suites,
            limit=args.limit,
            arms=arms,
            workers=args.workers,
            output=args.output,
        )
    )


if __name__ == "__main__":
    main()
