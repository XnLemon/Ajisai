"""Resumable 4-way evaluation harness comparing:
1. `naive_rag`           — Flat fixed-window chunking + FTS top-5 + free-form chat.
2. `fixed_pipeline`      — Section-aware anchors + FTS top-5 + structured grounded QA.
3. `ajisai_agent_legacy` — Batch 8 evidence pipeline (Multi-RRF + rerank + tail guard + replan gate).
4. `ajisai_agent_now`    — RFC 0001 native function-calling Agent Harness (`find_evidence` rank mode).

All four arms run against the exact same LLM provider, dataset papers, and per-case
`MeteredLLMProvider` accounting. Clean results (`error is None`) are cached per case on disk
so preliminary runs (e.g., n=20) seamlessly scale up to full datasets (QASPER n=276, PeerQA n=210).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import tempfile
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ajisai.config import Settings, get_settings
from ajisai.ingestion.parser import build_source_anchors, parse_text
from ajisai.models.agent import ResearchTaskRequest
from ajisai.models.domain import PaperRecord, ResolvedCitation
from ajisai.providers.factory import create_llm_provider
from ajisai.providers.metering import MeteredLLMProvider
from ajisai.service import AjisaiService
from eval.datasets.peerqa import load_peerqa_cases
from eval.datasets.qasper import load_qasper_cases
from eval.metrics import (
    best_token_f1,
    compute_unanswerable_metrics,
    evidence_ranking_scores,
    evidence_recall_at_k,
    normalize_tokens,
)
from eval.runners import run_qasper_arm

DEFAULT_ARMS = ("naive_rag", "fixed_pipeline", "ajisai_agent_legacy", "ajisai_agent_now")
DEFAULT_CACHE_DIR = Path("eval/results/four_way/cache")
DEFAULT_OUTPUT = Path("eval/results/four_way/report.json")

_MD_STRIP_RE = re.compile(r"(\*\*|__|\*|`|^\s*#+\s*)", re.MULTILINE)
_NORMALIZED_ABSTENTION_PHRASES = (
    "unanswerable",
    "not specified",
    "does not specify",
    "do not specify",
    "does not mention",
    "do not mention",
    "not mentioned",
    "not stated",
    "does not state",
    "do not state",
    "cannot be determined",
    "no information",
    "not reported",
    "does not report",
    "do not report",
    "does not describe",
    "do not describe",
    "not described",
    "does not demonstrate",
    "do not demonstrate",
    "does not provide",
    "do not provide",
    "does not contain",
    "do not contain",
    "does not give",
    "do not give",
    "does not evaluate",
    "does not empirically evaluate",
    "isn't answered",
    "is not answered",
    "not answered",
    "found no",
    "no such",
    "cannot find",
    "could not find",
)


def _is_abstention_normalized(text: str) -> bool:
    """Arm-agnostic abstention detector over normalized lead text (strips markdown emphasis)."""
    cleaned = _MD_STRIP_RE.sub("", text or "")
    cleaned = cleaned.replace("\u2019", "'").replace("\u2018", "'")
    lead = " ".join(cleaned.lower().split())[:400]
    return any(phrase in lead for phrase in _NORMALIZED_ABSTENTION_PHRASES)


def _best_token_recall(prediction: str, references: list[str]) -> float:
    """Maximum bag-of-tokens recall across gold references (diagnostic alongside F1)."""
    pred_toks = normalize_tokens(prediction)
    if not pred_toks or not references:
        return 0.0
    pred_counts = Counter(pred_toks)
    best = 0.0
    for ref in references:
        ref_toks = normalize_tokens(ref)
        if not ref_toks:
            continue
        overlap = sum((pred_counts & Counter(ref_toks)).values())
        best = max(best, overlap / len(ref_toks))
    return round(best, 4)


def _model_slug(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(name))


def _strip_formatted_citations(answer: str, citations: list[ResolvedCitation]) -> str:
    body = answer
    for cit in sorted(citations, key=lambda c: len(c.formatted), reverse=True):
        if cit.formatted:
            body = body.replace(cit.formatted, " ")
    return " ".join(body.split()).strip()


def _build_case_markdown(title: str, sections: list[tuple[str, list[str]]]) -> str:
    return f"# {title}\n\n" + "\n\n".join(
        f"## {sec}\n\n" + "\n\n".join(paras) for sec, paras in sections if paras
    )


def _load_cached(cache_file: Path, *, case_id: str, arm: str, model_name: str) -> dict[str, Any] | None:
    if not cache_file.exists():
        return None
    try:
        saved = json.loads(cache_file.read_text(encoding="utf-8"))
    except Exception:
        return None
    if (
        saved.get("error") is None
        and saved.get("case_id") == case_id
        and saved.get("arm") == arm
        and saved.get("model_name") == model_name
    ):
        return saved
    return None


async def _run_pipeline_arm(
    *,
    suite: str,
    idx: int,
    case: Any,
    arm: str,
    base_settings: Settings,
    llm: Any,
    tmp_root: Path,
    top_k: int = 5,
) -> dict[str, Any]:
    runner_arm = "ajisai_agent" if arm == "ajisai_agent_legacy" else arm
    answerable = bool(getattr(case, "answerable", True))
    metered = MeteredLLMProvider(llm)
    arm_settings = base_settings.model_copy(
        update={
            "data_dir": tmp_root / f"{suite}_{idx:03d}_{arm}",
            "powercontext_fail_open": True,
        }
    )

    t0 = time.perf_counter()
    outcome = await run_qasper_arm(
        arm=runner_arm,
        paper_id=case.paper_id,
        paper_title=case.paper_title,
        sections=case.sections,
        question=case.question,
        llm=metered,
        settings=arm_settings,
        top_k=top_k,
        allow_unanswerable=(suite == "peerqa"),
    )
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    usage = metered.summary()

    body = outcome.answer_body if outcome.answer_body is not None else outcome.answer_text
    text_pred_unans = _is_abstention_normalized(body)
    pred_unans = (
        (bool(outcome.predicted_unanswerable) or text_pred_unans)
        if (suite == "peerqa" and arm in {"fixed_pipeline", "ajisai_agent_legacy"})
        else (text_pred_unans if suite == "peerqa" else False)
    )

    metrics: dict[str, float] = {}
    if suite == "peerqa":
        metrics["answerability_correct"] = 1.0 if (not answerable) == pred_unans else 0.0
        metrics["text_answerability_correct"] = 1.0 if (not answerable) == text_pred_unans else 0.0

    if answerable:
        rec_scores = evidence_recall_at_k(outcome.recalled_anchors, case.gold_evidences, ks=(1, 3, 5))
        rank_scores = evidence_ranking_scores(outcome.recalled_anchors, case.gold_evidences)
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
                **rank_scores,
                "evidence_recall": rec_scores["recall@5"],
                "section_attribution": sec_hit,
                "answer_f1": best_token_f1(body, case.gold_answers),
                "token_recall": _best_token_recall(body, case.gold_answers),
                "traceability": trace_rate,
            }
        )

    return {
        "suite": suite,
        "idx": idx,
        "case_id": case.case_id,
        "paper_id": case.paper_id,
        "arm": arm,
        "model_name": llm.model_name,
        "answerable": answerable,
        "predicted_unanswerable": pred_unans,
        "text_predicted_unanswerable": text_pred_unans,
        "answer_words": len(body.split()),
        "completed": bool(body.strip()) or pred_unans,
        "stop_reason": "completed",
        "error": None,
        "duration_ms": elapsed_ms,
        "model_requests": usage.model_requests,
        "logical_llm_calls": usage.logical_llm_calls,
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "unknown_usage_calls": usage.unknown_usage_calls,
        "tool_calls": outcome.tool_calls,
        "successful_tool_calls": outcome.successful_tool_calls,
        "replan_count": outcome.replan_count,
        "used_find_evidence": 0,
        "cited_count": sum(1 for c in outcome.citations if c.verified),
        "visible_count": len(outcome.recalled_anchors),
        "metrics": metrics,
        "answer_body": body,
    }


async def _run_harness_arm(
    *,
    suite: str,
    idx: int,
    case: Any,
    base_settings: Settings,
    llm: Any,
    tmp_root: Path,
) -> dict[str, Any]:
    answerable = bool(getattr(case, "answerable", True))
    settings = base_settings.model_copy(
        update={
            "data_dir": tmp_root / f"{suite}_{idx:03d}_ajisai_agent_now",
            "powercontext_fail_open": True,
        }
    )
    service = AjisaiService(settings=settings, llm=llm)
    await service.init()
    project = await service.create_project(
        title=f"FourWay {suite} #{idx}",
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
        find_evidence_mode="rank",
    )

    t0 = time.perf_counter()
    run = await service.run_research(project.project_id, req)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    if run.status == "failed" and run.error:
        raise RuntimeError(run.error)

    events = await service.local_index.list_trace_events(run.run_id)
    tool_counts: Counter[str] = Counter()
    for evt in events:
        if evt.event_type == "tool_called":
            tool_counts[str(evt.payload.get("tool") or "")] += 1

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

    pred_unans = _is_abstention_normalized(answer_body)
    metrics: dict[str, float] = {}
    if suite == "peerqa":
        metrics["answerability_correct"] = 1.0 if (not answerable) == pred_unans else 0.0
        metrics["text_answerability_correct"] = metrics["answerability_correct"]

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
        trace_rate = run.metrics.traceability_rate if run.metrics.total_citations > 0 else 0.0
        metrics.update(
            {
                "cited_recall": round(cited_recall, 4),
                "visible_recall": round(visible_recall, 4),
                "evidence_recall": round(visible_recall, 4),
                "cited_section_attribution": cited_sec_hit,
                "visible_section_attribution": visible_sec_hit,
                "section_attribution": cited_sec_hit,
                "answer_f1": round(best_token_f1(answer_body, case.gold_answers), 4),
                "token_recall": _best_token_recall(answer_body, case.gold_answers),
                "traceability": round(trace_rate, 4),
            }
        )

    return {
        "suite": suite,
        "idx": idx,
        "case_id": case.case_id,
        "paper_id": case.paper_id,
        "arm": "ajisai_agent_now",
        "model_name": llm.model_name,
        "answerable": answerable,
        "predicted_unanswerable": pred_unans,
        "text_predicted_unanswerable": pred_unans,
        "answer_words": len(answer_body.split()),
        "completed": run.status == "completed" and bool(answer_body),
        "stop_reason": run.stop_reason,
        "error": None,
        "duration_ms": elapsed_ms,
        "model_requests": run.metrics.model_requests,
        "logical_llm_calls": run.metrics.logical_llm_calls,
        "prompt_tokens": run.metrics.prompt_tokens,
        "completion_tokens": run.metrics.completion_tokens,
        "total_tokens": run.metrics.total_tokens,
        "unknown_usage_calls": run.metrics.unknown_usage_calls,
        "tool_calls": run.metrics.total_tool_calls,
        "successful_tool_calls": run.metrics.successful_tool_calls,
        "replan_count": run.metrics.verify_rounds_used,
        "used_find_evidence": int(tool_counts.get("find_evidence", 0) > 0),
        "cited_count": len(cited_anchors),
        "visible_count": len(visible_anchors),
        "metrics": metrics,
        "answer_body": answer_body,
    }


async def _run_one(
    *,
    suite: str,
    idx: int,
    total: int,
    case: Any,
    arm: str,
    base_settings: Settings,
    llm: Any,
    sem: asyncio.Semaphore,
    tmp_root: Path,
    cache_dir: Path,
) -> dict[str, Any]:
    cache_file = cache_dir / f"{suite}_{idx:03d}_{arm}_{_model_slug(llm.model_name)}.json"
    cached = _load_cached(cache_file, case_id=case.case_id, arm=arm, model_name=llm.model_name)
    if cached is not None:
        return cached

    async with sem:
        try:
            if arm == "ajisai_agent_now":
                rec = await _run_harness_arm(
                    suite=suite,
                    idx=idx,
                    case=case,
                    base_settings=base_settings,
                    llm=llm,
                    tmp_root=tmp_root,
                )
            else:
                rec = await _run_pipeline_arm(
                    suite=suite,
                    idx=idx,
                    case=case,
                    arm=arm,
                    base_settings=base_settings,
                    llm=llm,
                    tmp_root=tmp_root,
                )
        except Exception as exc:
            rec = {
                "suite": suite,
                "idx": idx,
                "case_id": case.case_id,
                "paper_id": case.paper_id,
                "arm": arm,
                "model_name": llm.model_name,
                "answerable": bool(getattr(case, "answerable", True)),
                "predicted_unanswerable": False,
                "text_predicted_unanswerable": False,
                "completed": False,
                "stop_reason": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "duration_ms": 0,
                "model_requests": 0,
                "logical_llm_calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "unknown_usage_calls": 0,
                "tool_calls": 0,
                "successful_tool_calls": 0,
                "replan_count": 0,
                "used_find_evidence": 0,
                "cited_count": 0,
                "visible_count": 0,
                "metrics": {},
                "answer_body": "",
            }
            print(
                f"[{suite} {idx:03d}/{total} {arm:19s}] ERROR: {rec['error'][:160]}",
                flush=True,
            )
            return rec

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    m = rec["metrics"]
    if rec["answerable"]:
        tag = f"evRec={m.get('evidence_recall', 0):.2f} F1={m.get('answer_f1', 0):.2f}"
    else:
        tag = f"unans={rec['predicted_unanswerable']}"
    if idx <= 20 or idx % 20 == 0 or idx == total:
        print(
            f"[{suite} {idx:03d}/{total} {arm:19s}] {tag} | req={rec['model_requests']} "
            f"tok={rec['total_tokens']} ms={rec['duration_ms']}",
            flush=True,
        )
    return rec


def _summarize(suite: str, arm: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    clean = [r for r in records if r.get("error") is None]
    errors = n - len(clean)
    ans = [r for r in clean if r["answerable"]]
    tool_total = sum(r["tool_calls"] for r in clean)
    tool_ok = sum(r["successful_tool_calls"] for r in clean)

    summary: dict[str, Any] = {
        "suite": suite,
        "arm": arm,
        "n": n,
        "clean_n": len(clean),
        "error_count": errors,
        "answerable_n": len(ans),
        "completion_rate": round(sum(1 for r in clean if r["completed"]) / n, 4) if n else 0.0,
        "tool_accuracy": round(tool_ok / tool_total, 4) if tool_total else 0.0,
        "find_evidence_rate": round(sum(r["used_find_evidence"] for r in clean) / len(clean), 4)
        if clean
        else 0.0,
        "avg_model_requests": round(statistics.mean(r["model_requests"] for r in clean), 2)
        if clean
        else 0.0,
        "avg_prompt_tokens": round(statistics.mean(r["prompt_tokens"] for r in clean), 1)
        if clean
        else 0.0,
        "avg_completion_tokens": round(statistics.mean(r["completion_tokens"] for r in clean), 1)
        if clean
        else 0.0,
        "avg_total_tokens": round(statistics.mean(r["total_tokens"] for r in clean), 1)
        if clean
        else 0.0,
        "avg_tool_calls": round(statistics.mean(r["tool_calls"] for r in clean), 2)
        if clean
        else 0.0,
        "avg_duration_ms": round(statistics.mean(r["duration_ms"] for r in clean), 1)
        if clean
        else 0.0,
        "p50_duration_ms": round(statistics.median(r["duration_ms"] for r in clean), 1)
        if clean
        else 0.0,
        "avg_cited_count": round(statistics.mean(r["cited_count"] for r in ans), 2) if ans else 0.0,
        "avg_visible_count": round(statistics.mean(r["visible_count"] for r in ans), 2)
        if ans
        else 0.0,
        "avg_answer_words": round(
            statistics.mean(r.get("answer_words", len((r.get("answer_body") or "").split())) for r in ans),
            1,
        )
        if ans
        else 0.0,
        "stop_reasons": dict(Counter(r["stop_reason"] for r in records)),
        "metrics": {},
    }
    metric_keys = (
        "recall@1",
        "recall@3",
        "recall@5",
        "hit@1",
        "mrr@5",
        "cited_recall",
        "visible_recall",
        "evidence_recall",
        "cited_section_attribution",
        "visible_section_attribution",
        "section_attribution",
        "answer_f1",
        "token_recall",
        "traceability",
    )
    if ans:
        for k in metric_keys:
            vals = [r["metrics"][k] for r in ans if k in r["metrics"]]
            if vals:
                summary["metrics"][k] = round(statistics.mean(vals), 4)
    if suite == "peerqa" and clean:
        # Rescore abstention uniformly from stored answer_body so cached records stay comparable.
        structured_arm = arm in {"fixed_pipeline", "ajisai_agent_legacy"}
        pairs = []
        text_pairs = []
        for r in clean:
            norm_pred = _is_abstention_normalized(r.get("answer_body") or "")
            eff_pred = (bool(r.get("predicted_unanswerable")) or norm_pred) if structured_arm else norm_pred
            pairs.append((not r["answerable"], eff_pred))
            text_pairs.append((not r["answerable"], norm_pred))
        summary["metrics"].update(compute_unanswerable_metrics(pairs))
        text_u = compute_unanswerable_metrics(text_pairs)
        summary["metrics"]["text_only_answerability_accuracy"] = text_u["answerability_accuracy"]
        summary["metrics"]["text_only_unanswerable_f1"] = text_u["unanswerable_f1"]
    return summary


def _print_table(summaries: list[dict[str, Any]]) -> None:
    by_suite: dict[str, list[dict[str, Any]]] = {}
    for s in summaries:
        by_suite.setdefault(s["suite"], []).append(s)
    for suite, items in by_suite.items():
        print(f"\n=== {suite.upper()} 4-Way Summary ===")
        for s in items:
            m = s["metrics"]
            rec_str = (
                f"vRec={m.get('visible_recall', 0)*100:5.2f}% cRec={m.get('cited_recall', 0)*100:5.2f}%"
                if "visible_recall" in m
                else f"R@1={m.get('recall@1', 0)*100:5.2f}% R@5={m.get('recall@5', 0)*100:5.2f}%"
            )
            extra = (
                f" | UnansAcc={m.get('answerability_accuracy', 0)*100:5.2f}% "
                f"UnansF1={m.get('unanswerable_f1', 0)*100:5.2f}% "
                f"(txtAcc={m.get('text_only_answerability_accuracy', 0)*100:5.2f}% "
                f"txtF1={m.get('text_only_unanswerable_f1', 0)*100:5.2f}%)"
                if suite == "peerqa"
                else ""
            )
            print(
                f"  [{s['arm']:19s}] n={s['clean_n']}/{s['n']} err={s['error_count']} | "
                f"{rec_str} | Sec={m.get('section_attribution', 0)*100:5.1f}% | "
                f"F1={m.get('answer_f1', 0)*100:5.2f}% tRec={m.get('token_recall', 0)*100:5.2f}% "
                f"({s['avg_answer_words']:.0f}w) | "
                f"Trace={m.get('traceability', 0)*100:5.1f}%{extra} | "
                f"FE={s['find_evidence_rate']*100:4.1f}% | "
                f"req={s['avg_model_requests']:.2f} tok={s['avg_total_tokens']:.0f} "
                f"ms={s['avg_duration_ms']:.0f} p50={s['p50_duration_ms']:.0f}"
            )


async def run_four_way_eval(
    *,
    suites: list[str],
    limit: int,
    arms: list[str],
    workers: int,
    cache_dir: Path,
    output: Path,
) -> dict[str, Any]:
    base_settings = get_settings()
    llm = create_llm_provider(base_settings)
    sem = asyncio.Semaphore(workers)
    effective_limit = 100000 if limit <= 0 else limit

    dataset_sources: dict[str, str] = {}
    all_records: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    print(
        f"Running 4-way eval: suites={suites} limit={effective_limit} arms={arms} "
        f"workers={workers} model={llm.model_name} cache={cache_dir}",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="ajisai_four_way_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for suite in suites:
            if suite == "qasper":
                cases, src = load_qasper_cases(limit=effective_limit)
            elif suite == "peerqa":
                cases, src = load_peerqa_cases(limit=effective_limit)
            else:
                raise ValueError(f"Unknown suite `{suite}`. Use qasper, peerqa, or both.")
            dataset_sources[suite] = src
            print(f"\n--- Suite: {suite} ({src}, n={len(cases)}) ---", flush=True)
            tasks = [
                _run_one(
                    suite=suite,
                    idx=idx,
                    total=len(cases),
                    case=case,
                    arm=arm,
                    base_settings=base_settings,
                    llm=llm,
                    sem=sem,
                    tmp_root=tmp_root,
                    cache_dir=cache_dir,
                )
                for idx, case in enumerate(cases, start=1)
                for arm in arms
            ]
            suite_records = await asyncio.gather(*tasks)
            # Backfill answer_words and token_recall for records loaded from older cache entries.
            case_by_id = {c.case_id: c for c in cases}
            for r in suite_records:
                if r.get("error") is not None:
                    continue
                body = r.get("answer_body") or ""
                if "answer_words" not in r:
                    r["answer_words"] = len(body.split())
                if r["answerable"] and "token_recall" not in r["metrics"]:
                    c = case_by_id.get(r["case_id"])
                    if c is not None:
                        r["metrics"]["token_recall"] = _best_token_recall(body, c.gold_answers)
            all_records.extend(suite_records)
            for arm in arms:
                arm_recs = [r for r in suite_records if r["arm"] == arm]
                summaries.append(_summarize(suite, arm, arm_recs))

    _print_table(summaries)

    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "model": llm.model_name,
        "suites": suites,
        "dataset_sources": dataset_sources,
        "limit": limit,
        "arms": arms,
        "summaries": summaries,
        "records": all_records,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved report: {output}", flush=True)
    return report


def export_paired_snapshot(
    *,
    source_path: Path,
    suite: str,
    output_path: Path,
) -> dict[str, Any]:
    """Build a strictly paired 4-arm clean snapshot from an existing report JSON (no LLM calls)."""
    raw = json.loads(source_path.read_text(encoding="utf-8"))
    arms: list[str] = list(raw["arms"])
    suite_recs = [r for r in raw["records"] if r["suite"] == suite]
    by_idx: dict[int, dict[str, dict[str, Any]]] = {}
    for r in suite_recs:
        by_idx.setdefault(int(r["idx"]), {})[str(r["arm"])] = r
    paired_indices = [
        idx
        for idx in sorted(by_idx)
        if all(arm in by_idx[idx] and by_idx[idx][arm].get("error") is None for arm in arms)
    ]
    paired_records = [by_idx[idx][arm] for idx in paired_indices for arm in arms]
    summaries = [
        _summarize(suite, arm, [r for r in paired_records if r["arm"] == arm])
        for arm in arms
    ]
    _print_table(summaries)
    snapshot = {
        "created_at": raw.get("created_at") or datetime.now(UTC).isoformat(),
        "model": raw["model"],
        "suites": [suite],
        "dataset_sources": {
            suite: raw.get("dataset_sources", {}).get(suite, suite),
        },
        "paired_from": str(source_path),
        "paired_case_count": len(paired_indices),
        "arms": arms,
        "summaries": summaries,
        "records": paired_records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved paired snapshot (n={len(paired_indices)}): {output_path}", flush=True)
    return snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable 4-way Ajisai evaluation harness.")
    parser.add_argument("--suite", default="both", choices=["qasper", "peerqa", "both"])
    parser.add_argument("--limit", type=int, default=20, help="Cases per suite (0 = full dataset).")
    parser.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--paired-from",
        type=Path,
        default=None,
        help="Offline mode: extract strictly paired clean records from an existing report JSON.",
    )
    args = parser.parse_args()
    if args.paired_from is not None:
        if args.suite not in ("qasper", "peerqa"):
            raise SystemExit("--paired-from requires --suite qasper or --suite peerqa.")
        export_paired_snapshot(
            source_path=args.paired_from,
            suite=args.suite,
            output_path=args.output,
        )
        return
    suites = ["qasper", "peerqa"] if args.suite == "both" else [args.suite]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    asyncio.run(
        run_four_way_eval(
            suites=suites,
            limit=args.limit,
            arms=arms,
            workers=args.workers,
            cache_dir=args.cache_dir,
            output=args.output,
        )
    )


if __name__ == "__main__":
    main()
