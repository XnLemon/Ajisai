"""Paired QASPER-50 evaluation of Batch 8 Retrieval-Prior Tail Guard (`pool_k=10`).

Compares `Batch 7` (decoupled diff-only replan acceptance gate, `pool_k=10`) directly against
`Batch 8` (identical `pool_k=10` + Batch 7 gate + `apply_retrieval_prior_guard` on round 1).
Generates fresh `_GroundedAnswer` outputs only for cases whose final top-5 anchor list changed.

Run with:
    WORKERS=5 uv run python -m eval.benchmarks.adaptive_policy_eval
"""

from __future__ import annotations

import asyncio
import csv
import json
import os
import statistics
import tempfile
import time
from pathlib import Path

from ajisai.agent.evidence import (
    EvidencePipelineConfig,
    EvidencePipelineResult,
    apply_retrieval_prior_guard,
    retrieve_and_extract_evidence,
)
from ajisai.ingestion.parser import build_source_anchors, parse_text
from ajisai.memory.local_index import LocalIndexStore
from ajisai.models.domain import Project
from ajisai.providers.base import ChatMessage
from eval.datasets.qasper import QasperCase, load_qasper_cases
from eval.metrics import best_token_f1, evidence_ranking_scores, evidence_recall_at_k
from eval.run import create_llm_provider, get_settings
from eval.runners import _CITE_ID_RE, GROUNDED_QA_SYSTEM_PROMPT, _GroundedAnswer


def _build_anchors(case: QasperCase) -> dict:
    md = f"# {case.paper_title}\n\n" + "\n\n".join(
        f"## {sec}\n\n" + "\n\n".join(paras) for sec, paras in case.sections if paras
    )
    return {
        a.source_id: a
        for a in build_source_anchors(
            parse_text(md, title=case.paper_title, max_chunk_chars=1400),
            project_id="q",
            scope_id="q",
            kind="paper",
            doc_id=case.paper_id,
        )
    }


async def _evaluate_all() -> None:
    bidir_dir = Path("eval/results/bidir50")
    b7_dir = Path("eval/results/batch7/structured/qasper50")
    b7_csv_path = Path("eval/results/batch7/structured/qasper50_b7.csv")
    out_dir = Path("eval/results/batch8/structured/qasper50_guard")
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = Path("eval/results/batch8/structured/qasper50_b8_guard.csv")

    b7_rows_by_n: dict[int, dict[str, str]] = {}
    with b7_csv_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            b7_rows_by_n[int(r["n"])] = r

    cases, _ = load_qasper_cases(limit=50)
    assert len(cases) == 50, f"Expected 50 cases, got {len(cases)}"
    llm = create_llm_provider(get_settings())
    sem = asyncio.Semaphore(int(os.getenv("WORKERS", "5")))
    top_k = 5
    print(
        f"Running Batch 8 QASPER-50 Retrieval-Prior Tail Guard eval with model={llm.model_name}",
        flush=True,
    )

    async def one(n: int, case: QasperCase) -> dict:
        r_b6 = json.loads((bidir_dir / "replan" / f"{n:02}.json").read_text(encoding="utf-8"))
        ans_cache = json.loads((bidir_dir / "data" / f"{n:02}_answers.json").read_text(encoding="utf-8"))
        b7_cache_path = b7_dir / f"{n:02}.json"
        b7_cache = (
            json.loads(b7_cache_path.read_text(encoding="utf-8"))
            if b7_cache_path.exists()
            else {}
        )
        b7_row = b7_rows_by_n[n]
        anchors = _build_anchors(case)

        first_ids: list[str] = list(r_b6["stages"]["round1_top"])
        base_ids: list[str] = list(r_b6["stages"]["final"])
        if r_b6["case"] != case.case_id or b7_row["case"] != case.case_id:
            raise ValueError(f"Stale input for case {n}")
        rrf_ids: list[str] = list(r_b6["stages"]["initial_pool"])
        accepted_flag = bool(b7_cache.get("decision", {}).get("accept", False)) if r_b6["replan"] else False

        b7_ids = base_ids if (r_b6["replan"] and accepted_flag) else first_ids
        guarded_r1 = [
            a.source_id
            for a in apply_retrieval_prior_guard(
                [anchors[i] for i in first_ids],
                [anchors[i] for i in rrf_ids],
                top_k=top_k,
            )
        ][:top_k]
        b8_ids = b7_ids
        if guarded_r1 != first_ids:
            async with sem:
                with tempfile.TemporaryDirectory() as tmp:
                    store = LocalIndexStore(Path(tmp) / "replay.db")
                    await store.init()
                    await store.create_project(Project(project_id="q",scope_id="q",title="Replay"))
                    await store.upsert_anchors(list(anchors.values()))
                    replay = await retrieve_and_extract_evidence(
                        query=case.question, project_id="q", local_index=store, llm=llm,
                        context_title=case.paper_title,
                        config=EvidencePipelineConfig(
                            top_k=top_k, pool_k=10, rerank=True, evidence_replan=True,
                            retrieval_prior_guard=True, decision_temperature=0.0,
                        ),
                        initial_pool=[anchors[i] for i in rrf_ids],
                        planner_queries=r_b6["queries"]["initial"][1:],
                        initial_ranking=first_ids,
                    )
                    b8_ids = [a.source_id for a in replay.anchors]
        changed = b8_ids != b7_ids

        out_file = out_dir / f"{n:02}.json"
        cached = (
            json.loads(out_file.read_text(encoding="utf-8"))
            if out_file.exists()
            else {"case": case.case_id}
        )

        if b8_ids == base_ids:
            body = str(r_b6["body"])
        elif b8_ids == first_ids:
            body = str(ans_cache["forward_plain"])
        elif cached.get("ans_ids") == b8_ids and "body" in cached:
            body = str(cached["body"])
        else:
            async with sem:
                ev = EvidencePipelineResult(anchors=[anchors[i] for i in b8_ids])
                t0 = time.monotonic()
                z = await llm.structured_output(
                    [
                        ChatMessage(role="system", content=GROUNDED_QA_SYSTEM_PROMPT),
                        ChatMessage(
                            role="user",
                            content=(
                                f"Paper: {case.paper_title}\n"
                                f"Question: {case.question}\n\n"
                                f"{ev.format_for_synthesis()}"
                            ),
                        ),
                    ],
                    _GroundedAnswer,
                    temperature=0.0,
                )
                body = _CITE_ID_RE.sub(" ", z.answer).strip()
                cached.update(
                    ans_ids=b8_ids,
                    body=body,
                    answer_s=round(time.monotonic() - t0, 3),
                )
                out_file.write_text(
                    json.dumps(cached, ensure_ascii=False, indent=2), encoding="utf-8"
                )

        ev_list = [anchors[i] for i in b8_ids]
        rec = evidence_recall_at_k(ev_list, case.gold_evidences)
        rk = evidence_ranking_scores(ev_list, case.gold_evidences)
        f1 = best_token_f1(body, case.gold_answers)

        row = {
            "n": n,
            "case": case.case_id,
            "changed": int(changed),
            "b7_r1": float(b7_row["b7_r1"]),
            "b7_r3": float(b7_row["b7_r3"]),
            "b7_r5": float(b7_row["b7_r5"]),
            "b7_hit1": float(b7_row["b7_hit1"]),
            "b7_mrr5": float(b7_row["b7_mrr5"]),
            "b7_f1": float(b7_row["b7_f1"]),
            "b8_r1": rec["recall@1"],
            "b8_r3": rec["recall@3"],
            "b8_r5": rec["recall@5"],
            "b8_hit1": rk["hit@1"],
            "b8_mrr5": rk["mrr@5"],
            "b8_f1": f1,
        }
        if changed:
            print(
                f"#{n:02d} GUARDED | "
                f"R5 {row['b7_r5']:.2f}->{row['b8_r5']:.2f} | "
                f"MRR5 {row['b7_mrr5']:.3f}->{row['b8_mrr5']:.3f} | "
                f"F1 {row['b7_f1']:.2f}->{row['b8_f1']:.2f} | "
                f"{anchors[b7_ids[4]].section_path!r} -> {anchors[b8_ids[4]].section_path!r}",
                flush=True,
            )
        return row

    rows = await asyncio.gather(*(one(n, c) for n, c in enumerate(cases, 1)))
    rows.sort(key=lambda x: x["n"])
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== QASPER-50 Paired Summary (Batch 7 vs Batch 8 Tail Guard, pool_k=10) ===", flush=True)
    print(f"Changed cases: {sum(r['changed'] for r in rows)}")
    for arm in ("b7", "b8"):
        r1 = statistics.mean(r[f"{arm}_r1"] for r in rows) * 100
        r3 = statistics.mean(r[f"{arm}_r3"] for r in rows) * 100
        r5 = statistics.mean(r[f"{arm}_r5"] for r in rows) * 100
        hit1 = statistics.mean(r[f"{arm}_hit1"] for r in rows) * 100
        mrr5 = statistics.mean(r[f"{arm}_mrr5"] for r in rows)
        f1 = statistics.mean(r[f"{arm}_f1"] for r in rows) * 100
        print(
            f"  {arm:4s}: R@1={r1:5.2f}% | R@3={r3:5.2f}% | R@5={r5:5.2f}% | "
            f"Hit@1={hit1:5.1f}% | MRR@5={mrr5:.3f} | F1={f1:5.2f}%"
        )


def main() -> None:
    asyncio.run(_evaluate_all())


if __name__ == "__main__":
    main()
