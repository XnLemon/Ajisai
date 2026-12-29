"""Arm-blind, resumable offline LLM-as-a-Judge evaluation over paired 4-way benchmark reports.

Evaluates:
1. Semantic correctness (`correct=1.0`, `partial=0.5`, `incorrect=0.0`) on all answerable
   QASPER and PeerQA records against gold reference answer(s), without penalizing extra
   accurate context, structure, or citations.
2. Abstention classification (`abstained: bool`) on ALL PeerQA records (answerable and
   unanswerable) to replace brittle phrase-matching regexes.

Never exposes arm names, model names, or gold answerability flags to the judge model.
Caches clean verdicts per record under `eval/results/four_way/judge_cache/`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from ajisai.config import get_settings
from ajisai.providers.base import ChatMessage
from ajisai.providers.factory import create_llm_provider
from eval.datasets.peerqa import load_peerqa_cases
from eval.datasets.qasper import load_qasper_cases
from eval.metrics import compute_unanswerable_metrics

DEFAULT_QASPER = Path("eval/results/four_way/qasper_paired_213_deepseek_flash.json")
DEFAULT_PEERQA = Path("eval/results/four_way/peerqa_paired_20_deepseek_flash.json")
DEFAULT_CACHE_DIR = Path("eval/results/four_way/judge_cache")
DEFAULT_OUTPUT = Path("eval/results/four_way/judged_four_way_deepseek_flash.json")

_SEMANTIC_SYSTEM_PROMPT = (
    "You are a strict, impartial scientific QA evaluator. "
    "Given a research question, one or more gold reference answers, and a candidate answer, "
    "classify the candidate's semantic/factual correctness:\n"
    "- `correct` (1.0): Accurately captures the core facts/conclusion of at least one gold "
    "reference answer, with no material contradiction or fabrication.\n"
    "- `partial` (0.5): Captures some key facts accurately, but omits an important part of the "
    "answer or mixes in minor ambiguity/imprecision.\n"
    "- `incorrect` (0.0): Wrong, contradicts the reference, fabricates unsupported claims, "
    "or falsely abstains/claims the paper does not report the answer when it is answerable.\n\n"
    "Rules:\n"
    "- Do NOT penalize extra accurate context, explanations, formatting, or inline citations.\n"
    "- Ignore minor wording, spelling, or unit-formatting differences when meaning matches.\n"
    "- Keep `reason` to one concise sentence."
)

_ABSTENTION_SYSTEM_PROMPT = (
    "You are a strict, impartial evaluator checking whether a candidate answer abstains from "
    "answering a question based on a scientific paper.\n"
    "- Set `abstained=true` ONLY if the candidate's primary conclusion is that the paper/excerpts "
    "do not report, specify, evaluate, contain, or provide enough information to answer the "
    "question (including saying something is only proposed as future work with no empirical "
    "evaluation).\n"
    "- Set `abstained=false` if the candidate directly answers the question, even if it includes "
    "a minor caveat, approximation note, or states an explicit alternative found in the paper.\n"
    "- Keep `reason` to one concise sentence."
)

_SCORE_MAP: dict[str, float] = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}
_BACKOFF_SECONDS = (1.0, 2.0, 4.0, 8.0)


class SemanticJudgeVerdict(BaseModel):
    verdict: Literal["correct", "partial", "incorrect"]
    reason: str = Field(default="")


class AbstentionJudgeVerdict(BaseModel):
    abstained: bool
    reason: str = Field(default="")


def _model_slug(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(name))


def _load_cached(cache_file: Path) -> dict[str, Any] | None:
    if not cache_file.exists():
        return None
    try:
        saved = json.loads(cache_file.read_text(encoding="utf-8"))
    except Exception:
        return None
    if saved.get("error") is None:
        return saved
    return None


def _is_retryable(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    if any(k in msg for k in ("401", "403", "invalid api key", "unauthorized", "authentication")):
        return False
    if any(k in msg for k in ("429", "rate limit", "too many requests", "concurrency", "timeout", "502", "503", "504", "connection")):
        return True
    return any(k in name for k in ("ratelimit", "timeout", "connection", "apierror"))


async def _call_with_backoff(
    llm: Any,
    messages: list[ChatMessage],
    schema: type[BaseModel],
) -> BaseModel:
    last_exc: Exception | None = None
    for attempt in range(len(_BACKOFF_SECONDS) + 1):
        try:
            return await llm.structured_output(messages, schema, temperature=0.0)
        except Exception as exc:
            last_exc = exc
            if attempt >= len(_BACKOFF_SECONDS) or not _is_retryable(exc):
                raise
            await asyncio.sleep(_BACKOFF_SECONDS[attempt])
    assert last_exc is not None
    raise last_exc


async def _judge_one(
    *,
    task: Literal["semantic", "abstention"],
    rec: dict[str, Any],
    question: str,
    gold_answers: list[str],
    llm: Any,
    sem: asyncio.Semaphore,
    cache_dir: Path,
    total: int,
    counter: list[int],
) -> dict[str, Any]:
    suite = rec["suite"]
    idx = int(rec["idx"])
    arm = rec["arm"]
    slug = _model_slug(llm.model_name)
    cache_file = cache_dir / f"{suite}_{idx:03d}_{arm}_{task}_{slug}.json"
    cached = _load_cached(cache_file)
    if cached is not None:
        counter[0] += 1
        return cached

    answer_body = (rec.get("answer_body") or "").strip()
    if task == "semantic":
        if not answer_body:
            out: dict[str, Any] = {
                "suite": suite,
                "idx": idx,
                "case_id": rec["case_id"],
                "arm": arm,
                "task": task,
                "judge_model": llm.model_name,
                "verdict": "incorrect",
                "score": 0.0,
                "reason": "Empty candidate answer.",
                "error": None,
            }
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
            counter[0] += 1
            return out
        refs = "\n".join(f"- {g}" for g in gold_answers)
        messages = [
            ChatMessage(role="system", content=_SEMANTIC_SYSTEM_PROMPT),
            ChatMessage(
                role="user",
                content=(
                    f"Question:\n{question}\n\n"
                    f"Gold Reference Answer(s):\n{refs}\n\n"
                    f"Candidate Answer:\n{answer_body[:4000]}"
                ),
            ),
        ]
        schema: type[BaseModel] = SemanticJudgeVerdict
    else:
        if not answer_body:
            out = {
                "suite": suite,
                "idx": idx,
                "case_id": rec["case_id"],
                "arm": arm,
                "task": task,
                "judge_model": llm.model_name,
                "abstained": False,
                "reason": "Empty candidate answer.",
                "error": None,
            }
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
            counter[0] += 1
            return out
        messages = [
            ChatMessage(role="system", content=_ABSTENTION_SYSTEM_PROMPT),
            ChatMessage(
                role="user",
                content=(
                    f"Question:\n{question}\n\n"
                    f"Candidate Answer:\n{answer_body[:4000]}"
                ),
            ),
        ]
        schema = AbstentionJudgeVerdict

    async with sem:
        try:
            res = await _call_with_backoff(llm, messages, schema)
        except Exception as exc:
            counter[0] += 1
            print(
                f"[judge {counter[0]:03d}/{total}] ERROR {suite} #{idx:03d} {arm} {task}: "
                f"{type(exc).__name__}: {str(exc)[:140]}",
                flush=True,
            )
            return {
                "suite": suite,
                "idx": idx,
                "case_id": rec["case_id"],
                "arm": arm,
                "task": task,
                "judge_model": llm.model_name,
                "error": f"{type(exc).__name__}: {exc}",
            }

    if task == "semantic":
        assert isinstance(res, SemanticJudgeVerdict)
        out = {
            "suite": suite,
            "idx": idx,
            "case_id": rec["case_id"],
            "arm": arm,
            "task": task,
            "judge_model": llm.model_name,
            "verdict": res.verdict,
            "score": _SCORE_MAP[res.verdict],
            "reason": res.reason.strip(),
            "error": None,
        }
    else:
        assert isinstance(res, AbstentionJudgeVerdict)
        out = {
            "suite": suite,
            "idx": idx,
            "case_id": rec["case_id"],
            "arm": arm,
            "task": task,
            "judge_model": llm.model_name,
            "abstained": bool(res.abstained),
            "reason": res.reason.strip(),
            "error": None,
        }

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    counter[0] += 1
    if counter[0] % 50 == 0 or counter[0] == total:
        print(f"[judge {counter[0]:03d}/{total}] progress ok", flush=True)
    return out


def _summarize_suite(
    suite: str,
    report: dict[str, Any],
    sem_map: dict[tuple[str, str], dict[str, Any]],
    abs_map: dict[tuple[str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    orig_by_arm = {s["arm"]: s for s in report["summaries"] if s["suite"] == suite}
    records = [r for r in report["records"] if r["suite"] == suite]
    summaries: list[dict[str, Any]] = []

    for arm in report["arms"]:
        orig = orig_by_arm[arm]
        arm_recs = [r for r in records if r["arm"] == arm]
        ans_recs = [r for r in arm_recs if r["answerable"]]

        sem_clean = [
            sem_map[(r["case_id"], arm)]
            for r in ans_recs
            if (r["case_id"], arm) in sem_map and sem_map[(r["case_id"], arm)].get("error") is None
        ]
        sem_errors = len(ans_recs) - len(sem_clean)
        n_sem = len(sem_clean)

        judge_score = round(statistics.mean(v["score"] for v in sem_clean), 4) if n_sem else 0.0
        judge_correct = round(sum(1 for v in sem_clean if v["verdict"] == "correct") / n_sem, 4) if n_sem else 0.0
        judge_partial = round(sum(1 for v in sem_clean if v["verdict"] == "partial") / n_sem, 4) if n_sem else 0.0
        judge_incorrect = round(sum(1 for v in sem_clean if v["verdict"] == "incorrect") / n_sem, 4) if n_sem else 0.0
        judge_lenient = round(judge_correct + judge_partial, 4) if n_sem else 0.0

        metrics: dict[str, float] = {
            **orig["metrics"],
            "judge_score": judge_score,
            "judge_correct_rate": judge_correct,
            "judge_partial_rate": judge_partial,
            "judge_lenient_rate": judge_lenient,
            "judge_incorrect_rate": judge_incorrect,
        }
        abs_errors = 0
        if suite == "peerqa":
            abs_clean_pairs: list[tuple[bool, bool]] = []
            for r in arm_recs:
                v = abs_map.get((r["case_id"], arm))
                if v is not None and v.get("error") is None:
                    abs_clean_pairs.append((not r["answerable"], bool(v["abstained"])))
                else:
                    abs_errors += 1
            if abs_clean_pairs:
                jm = compute_unanswerable_metrics(abs_clean_pairs)
                metrics["judge_answerability_accuracy"] = jm["answerability_accuracy"]
                metrics["judge_unanswerable_precision"] = jm["unanswerable_precision"]
                metrics["judge_unanswerable_recall"] = jm["unanswerable_recall"]
                metrics["judge_unanswerable_f1"] = jm["unanswerable_f1"]

        summaries.append(
            {
                "suite": suite,
                "arm": arm,
                "n": len(arm_recs),
                "answerable_n": len(ans_recs),
                "judge_sem_clean": n_sem,
                "judge_sem_errors": sem_errors,
                "judge_abs_errors": abs_errors,
                "avg_answer_words": orig.get("avg_answer_words", 0.0),
                "avg_duration_ms": orig.get("avg_duration_ms", 0.0),
                "avg_total_tokens": orig.get("avg_total_tokens", 0.0),
                "find_evidence_rate": orig.get("find_evidence_rate", 0.0),
                "metrics": metrics,
            }
        )
    return summaries


def _print_summary(summaries: list[dict[str, Any]]) -> None:
    for suite in ("qasper", "peerqa"):
        rows = [s for s in summaries if s["suite"] == suite]
        if not rows:
            continue
        print(f"\n=== {suite.upper()} Judged 4-Way Summary ===")
        for s in rows:
            m = s["metrics"]
            rec_str = (
                f"vRec={m.get('visible_recall', 0)*100:5.2f}% cRec={m.get('cited_recall', 0)*100:5.2f}%"
                if "visible_recall" in m
                else f"R@5={m.get('recall@5', 0)*100:5.2f}%"
            )
            extra = ""
            if suite == "peerqa":
                extra = (
                    f" | regUnans={m.get('answerability_accuracy', 0)*100:5.1f}%/"
                    f"{m.get('unanswerable_f1', 0)*100:5.1f}%"
                    f" | J-Unans={m.get('judge_answerability_accuracy', 0)*100:5.1f}%/"
                    f"{m.get('judge_unanswerable_f1', 0)*100:5.1f}%"
                    f" (P={m.get('judge_unanswerable_precision', 0)*100:4.1f}% "
                    f"R={m.get('judge_unanswerable_recall', 0)*100:4.1f}%)"
                )
            print(
                f"  [{s['arm']:19s}] sem={s['judge_sem_clean']}/{s['answerable_n']} "
                f"err={s['judge_sem_errors']}+{s['judge_abs_errors']} | "
                f"{rec_str} | F1={m.get('answer_f1', 0)*100:5.2f}% "
                f"tRec={m.get('token_recall', 0)*100:5.2f}% ({s['avg_answer_words']:5.1f}w) | "
                f"J-Score={m.get('judge_score', 0)*100:5.2f}% "
                f"Corr={m.get('judge_correct_rate', 0)*100:5.2f}% "
                f"Part={m.get('judge_partial_rate', 0)*100:4.1f}% "
                f"Len={m.get('judge_lenient_rate', 0)*100:5.2f}%{extra}"
            )


def _print_diagnostics(
    q_rep: dict[str, Any] | None,
    p_rep: dict[str, Any] | None,
    q_cases: dict[str, Any],
    sem_map: dict[tuple[str, str], dict[str, Any]],
    abs_map: dict[tuple[str, str], dict[str, Any]],
) -> None:
    if q_rep is not None:
        print("\n=== Diagnostic A: QASPER Ajisai Now low-F1 (<0.20) yet Judge=correct ===")
        shown = 0
        for r in q_rep["records"]:
            if r["arm"] != "ajisai_agent_now" or not r["answerable"]:
                continue
            v = sem_map.get((r["case_id"], "ajisai_agent_now"))
            f1 = r["metrics"].get("answer_f1", 1.0)
            if v and v.get("verdict") == "correct" and f1 < 0.20:
                c = q_cases[r["case_id"]]
                leg_v = sem_map.get((r["case_id"], "ajisai_agent_legacy"), {})
                print(
                    f"  #{r['idx']:03d} now_F1={f1:.2f} ({r.get('answer_words', 0)}w) "
                    f"now_J={v['verdict']} | leg_J={leg_v.get('verdict')} | Q: {c.question[:80]}"
                )
                print(f"       Gold: {c.gold_answers[0][:90]!r} | Reason: {v['reason'][:110]}")
                shown += 1
                if shown >= 5:
                    break
        total_low_f1_corr = sum(
            1
            for r in q_rep["records"]
            if r["arm"] == "ajisai_agent_now"
            and r["answerable"]
            and r["metrics"].get("answer_f1", 1.0) < 0.20
            and sem_map.get((r["case_id"], "ajisai_agent_now"), {}).get("verdict") == "correct"
        )
        print(f"  (Total QASPER Ajisai Now cases with F1<0.20 & Judge=correct: {total_low_f1_corr})")

    if p_rep is not None:
        print("\n=== Diagnostic B: PeerQA Judge vs Regex / Gold disagreements ===")
        dis = 0
        shown = 0
        for r in p_rep["records"]:
            v = abs_map.get((r["case_id"], r["arm"]))
            if not v or v.get("error") is not None:
                continue
            gold_unans = not r["answerable"]
            j_abs = bool(v["abstained"])
            reg_abs = bool(r.get("predicted_unanswerable"))
            if j_abs != gold_unans or j_abs != reg_abs:
                dis += 1
                if shown < 15:
                    print(
                        f"  #{r['idx']:03d} {r['arm']:19s} gold_unans={str(gold_unans):5s} "
                        f"regex={str(reg_abs):5s} judge={str(j_abs):5s} | {v['reason'][:100]}"
                    )
                    shown += 1
        if dis == 0:
            print("  (Zero disagreements between Judge, Regex, and Gold!)")
        elif dis > shown:
            print(f"  ... ({dis - shown} more disagreements omitted; total={dis})")


async def run_judge(
    *,
    suite: Literal["both", "qasper", "peerqa"] = "both",
    qasper_path: Path,
    peerqa_path: Path,
    workers: int,
    cache_dir: Path,
    output: Path,
) -> dict[str, Any]:
    settings = get_settings()
    llm = create_llm_provider(settings)

    run_q = suite in ("both", "qasper")
    run_p = suite in ("both", "peerqa")

    q_rep: dict[str, Any] | None = None
    p_rep: dict[str, Any] | None = None
    q_cases: dict[str, Any] = {}
    p_cases: dict[str, Any] = {}
    src_info: list[str] = []
    source_reports: dict[str, str] = {}
    jobs: list[tuple[Literal["semantic", "abstention"], dict[str, Any], str, list[str]]] = []

    if run_q:
        q_rep = json.loads(qasper_path.read_text(encoding="utf-8"))
        q_loaded, q_src = load_qasper_cases(limit=10000)
        q_cases = {c.case_id: c for c in q_loaded}
        missing_q = [r["case_id"] for r in q_rep["records"] if r["case_id"] not in q_cases]
        if missing_q:
            raise RuntimeError(f"case_id join mismatch: missing_q={len(missing_q)}")
        for r in q_rep["records"]:
            c = q_cases[r["case_id"]]
            if r["answerable"]:
                jobs.append(("semantic", r, c.question, c.gold_answers))
        src_info.append(f"qasper_src={q_src}")
        source_reports["qasper"] = str(qasper_path)

    if run_p:
        p_rep = json.loads(peerqa_path.read_text(encoding="utf-8"))
        p_loaded, p_src = load_peerqa_cases(limit=10000)
        p_cases = {c.case_id: c for c in p_loaded}
        missing_p = [r["case_id"] for r in p_rep["records"] if r["case_id"] not in p_cases]
        if missing_p:
            raise RuntimeError(f"case_id join mismatch: missing_p={len(missing_p)}")
        for r in p_rep["records"]:
            c = p_cases[r["case_id"]]
            if r["answerable"]:
                jobs.append(("semantic", r, c.question, c.gold_answers))
            jobs.append(("abstention", r, c.question, c.gold_answers))
        src_info.append(f"peerqa_src={p_src}")
        source_reports["peerqa"] = str(peerqa_path)

    print(
        f"Running arm-blind LLM judge: suite={suite} model={llm.model_name} workers={workers} "
        f"jobs={len(jobs)} ({', '.join(src_info)}) cache={cache_dir}",
        flush=True,
    )

    sem = asyncio.Semaphore(workers)
    counter = [0]
    results = await asyncio.gather(
        *[
            _judge_one(
                task=task,
                rec=rec,
                question=q,
                gold_answers=gold,
                llm=llm,
                sem=sem,
                cache_dir=cache_dir,
                total=len(jobs),
                counter=counter,
            )
            for task, rec, q, gold in jobs
        ]
    )

    q_sem_map: dict[tuple[str, str], dict[str, Any]] = {}
    p_sem_map: dict[tuple[str, str], dict[str, Any]] = {}
    p_abs_map: dict[tuple[str, str], dict[str, Any]] = {}
    error_count = 0
    for res in results:
        if res.get("error") is not None:
            error_count += 1
        key = (res["case_id"], res["arm"])
        if res["suite"] == "qasper" and res["task"] == "semantic":
            q_sem_map[key] = res
        elif res["suite"] == "peerqa" and res["task"] == "semantic":
            p_sem_map[key] = res
        elif res["suite"] == "peerqa" and res["task"] == "abstention":
            p_abs_map[key] = res

    summaries: list[dict[str, Any]] = []
    if q_rep is not None:
        summaries.extend(_summarize_suite("qasper", q_rep, q_sem_map, {}))
    if p_rep is not None:
        summaries.extend(_summarize_suite("peerqa", p_rep, p_sem_map, p_abs_map))
    _print_summary(summaries)
    _print_diagnostics(q_rep, p_rep, q_cases, q_sem_map, p_abs_map)

    out_report = {
        "created_at": datetime.now(UTC).isoformat(),
        "judge_model": llm.model_name,
        "suite": suite,
        "source_reports": source_reports,
        "total_jobs": len(jobs),
        "error_count": error_count,
        "summaries": summaries,
        "verdicts": results,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(out_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved judged report: {output} (errors={error_count})", flush=True)
    return out_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Arm-blind offline LLM-as-a-Judge for 4-way evals.")
    parser.add_argument("--suite", choices=["both", "qasper", "peerqa"], default="both")
    parser.add_argument("--qasper", type=Path, default=DEFAULT_QASPER)
    parser.add_argument("--peerqa", type=Path, default=DEFAULT_PEERQA)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    asyncio.run(
        run_judge(
            suite=args.suite,
            qasper_path=args.qasper,
            peerqa_path=args.peerqa,
            workers=args.workers,
            cache_dir=args.cache_dir,
            output=args.output,
        )
    )


if __name__ == "__main__":
    main()
