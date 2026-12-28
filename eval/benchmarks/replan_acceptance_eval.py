"""Paired QASPER-50 evaluation of the decoupled diff-only Batch 7 Replan Acceptance Gate.

Reuses the cached `(round1_top, base_final)` pairs in `eval/results/bidir50/replan/` so the
ONLY variable vs. the baseline `Ajisai Core (replan on)` arm is the production
`audit_replan_acceptance` + `ResearchState` gate.

Run with:
    uv run python -m eval.benchmarks.replan_acceptance_eval
"""

from __future__ import annotations

import asyncio
import csv
import json
import os
import statistics
import time
from collections import Counter
from pathlib import Path

from ajisai.agent.evidence import EvidencePipelineResult, audit_replan_acceptance
from ajisai.agent.state import ResearchState
from ajisai.ingestion.parser import build_source_anchors, parse_text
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
    out_dir = Path("eval/results/batch7/structured/qasper50")
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = Path("eval/results/batch7/structured/qasper50_b7.csv")

    cases, _ = load_qasper_cases(limit=50)
    assert len(cases) == 50, f"Expected 50 cases, got {len(cases)}"
    llm = create_llm_provider(get_settings())
    sem = asyncio.Semaphore(int(os.getenv("WORKERS", "5")))
    print(f"Running Batch 7 QASPER-50 diff-only audit eval with model={llm.model_name}", flush=True)

    async def one(n: int, case: QasperCase) -> dict:
        r = json.loads((bidir_dir / "replan" / f"{n:02}.json").read_text(encoding="utf-8"))
        assert r["done"] and r["case"] == case.case_id
        ans_cache = json.loads((bidir_dir / "data" / f"{n:02}_answers.json").read_text(encoding="utf-8"))
        anchors = _build_anchors(case)
        first_ids: list[str] = list(r["stages"]["round1_top"])
        base_ids: list[str] = list(r["stages"]["final"])

        state = ResearchState(objective=case.question)
        state.register_candidates(first_ids, round_idx=1)
        state.promote_accepted(first_ids, round_idx=1)

        out_file = out_dir / f"{n:02}.json"
        cached = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else {"case": case.case_id}

        accepted_ids = base_ids
        decision_label = "skip"
        new_support = ""
        lost_support = ""
        audit_s = 0.0

        if r["replan"]:
            missing_info = str(r.get("check", {}).get("missing_info", ""))
            state.register_candidates(base_ids, round_idx=2)
            if "decision" not in cached:
                async with sem:
                    t0 = time.monotonic()
                    decision = await audit_replan_acceptance(
                        llm,
                        case.question,
                        [anchors[i] for i in first_ids],
                        [anchors[i] for i in base_ids],
                        context_title=case.paper_title,
                        missing_info=missing_info,
                        temperature=0.0,
                    )
                    audit_s = round(time.monotonic() - t0, 3)
                cached.update(decision=decision.model_dump(), audit_s=audit_s)
                out_file.write_text(json.dumps(cached, ensure_ascii=False, indent=2), encoding="utf-8")

            dec = cached["decision"]
            new_support = str(dec.get("new_support", ""))
            lost_support = str(dec.get("lost_support", ""))
            accepted_flag = bool(dec.get("accept", False))
            decision_label = "accept" if accepted_flag else "reject"
            audit_s = float(cached.get("audit_s", 0.0))
            accepted_ids = state.apply_replan_decision(
                first_ids, base_ids, accepted=accepted_flag, round_idx=2
            )

        async def get_answer(id_list: list[str]) -> str:
            if id_list == base_ids:
                return str(r["body"])
            if id_list == first_ids:
                return str(ans_cache["forward_plain"])
            if cached.get("ans_ids") == id_list and "body" in cached:
                return str(cached["body"])
            async with sem:
                ev = EvidencePipelineResult(anchors=[anchors[i] for i in id_list])
                t0 = time.monotonic()
                z = await llm.structured_output(
                    [
                        ChatMessage(role="system", content=GROUNDED_QA_SYSTEM_PROMPT),
                        ChatMessage(
                            role="user",
                            content=f"Paper: {case.paper_title}\nQuestion: {case.question}\n\n{ev.format_for_synthesis()}",
                        ),
                    ],
                    _GroundedAnswer,
                    temperature=0.0,
                )
                body = _CITE_ID_RE.sub(" ", z.answer).strip()
                cached.update(ans_ids=id_list, body=body, answer_s=round(time.monotonic() - t0, 3))
                out_file.write_text(json.dumps(cached, ensure_ascii=False, indent=2), encoding="utf-8")
                return body

        row: dict = {
            "n": n,
            "case": case.case_id,
            "replan": int(bool(r["replan"])),
            "decision": decision_label,
            "audit_s": audit_s,
            "new_support": new_support,
            "lost_support": lost_support,
        }
        for label, id_list in (("first", first_ids), ("base", base_ids), ("b7", accepted_ids)):
            body = await get_answer(id_list)
            ev_list = [anchors[i] for i in id_list]
            rec = evidence_recall_at_k(ev_list, case.gold_evidences)
            rk = evidence_ranking_scores(ev_list, case.gold_evidences)
            f1 = best_token_f1(body, case.gold_answers)
            row[f"{label}_r1"] = rec["recall@1"]
            row[f"{label}_r3"] = rec["recall@3"]
            row[f"{label}_r5"] = rec["recall@5"]
            row[f"{label}_hit1"] = rk["hit@1"]
            row[f"{label}_mrr5"] = rk["mrr@5"]
            row[f"{label}_f1"] = f1

        if r["replan"]:
            print(
                f"#{n:02d} {decision_label:6s} ({audit_s:.2f}s) | "
                f"R1 {row['base_r1']:.2f}->{row['b7_r1']:.2f} | "
                f"R3 {row['base_r3']:.2f}->{row['b7_r3']:.2f} | "
                f"R5 {row['base_r5']:.2f}->{row['b7_r5']:.2f} | "
                f"F1 {row['base_f1']:.2f}->{row['b7_f1']:.2f} | new={new_support[:55]!r}",
                flush=True,
            )
        return row

    rows = await asyncio.gather(*(one(n, c) for n, c in enumerate(cases, 1)))
    rows.sort(key=lambda x: x["n"])
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== QASPER-50 Paired Summary (Decoupled Diff-Only Audit) ===", flush=True)
    replan_rows = [r for r in rows if r["replan"]]
    print(f"Replan cases: {len(replan_rows)} | decisions={dict(Counter(r['decision'] for r in replan_rows))}")
    for arm in ("first", "base", "b7"):
        r1 = statistics.mean(r[f"{arm}_r1"] for r in rows) * 100
        r3 = statistics.mean(r[f"{arm}_r3"] for r in rows) * 100
        r5 = statistics.mean(r[f"{arm}_r5"] for r in rows) * 100
        hit1 = statistics.mean(r[f"{arm}_hit1"] for r in rows) * 100
        mrr5 = statistics.mean(r[f"{arm}_mrr5"] for r in rows)
        f1 = statistics.mean(r[f"{arm}_f1"] for r in rows) * 100
        print(f"  {arm:6s}: R@1={r1:5.2f}% | R@3={r3:5.2f}% | R@5={r5:5.2f}% | Hit@1={hit1:5.1f}% | MRR@5={mrr5:.3f} | F1={f1:5.2f}%")


def main() -> None:
    asyncio.run(_evaluate_all())


if __name__ == "__main__":
    main()
