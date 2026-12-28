"""Compare retrieval for one Chinese question shared across five papers."""

import asyncio
import json
import re
import tempfile
from pathlib import Path
from statistics import mean

from ajisai.memory.selection import comparison_evidence
from eval.benchmarks.multi_paper_selection import build_index, candidate_pool
from eval.datasets.qasper import DEFAULT_CACHE_DIR, _extract_qasper_cases, load_qasper_cases
from eval.metrics import evidence_passage_matches

TASK = "请对比这五篇论文，各自使用了哪些数据集？"
QUERIES = ["datasets used", "evaluation datasets", "training data corpora"]
DATASET_QUESTION = re.compile(
    r"^(?:what|which) (?:\w+ )?(?:datasets?|data sets?|corpora) (?:are|do|were|did|is|was|have|has|used)",
    re.I,
)


def dataset_cases(pattern):
    load_qasper_cases(limit=1)
    raw = json.loads((DEFAULT_CACHE_DIR / "qasper-dev-v0.3.json").read_text())
    for entry in raw.values():
        entry["qas"] = [q for q in entry["qas"] if pattern.match(q["question"])]
    return _extract_qasper_cases(raw, limit=len(raw))


async def evaluate(cases, db, task, queries):
    store = await build_index(cases, db)
    docs = [c.paper_id for c in cases]
    papers = [await store.get_paper("p", doc) for doc in docs]
    shared = await candidate_pool(store, "p", docs, task, queries)
    old = shared.copy()
    for doc in docs:
        old.extend(await store.list_anchors("p", kind="paper", doc_id=doc, limit=3))
    arms = {
        "fts_en": await store.search_anchors_fts("p", " ".join(queries), kind="paper", limit=20),
        "per_doc_en": [
            a
            for doc in docs
            for a in await store.search_anchors_fts(
                "p", " ".join(queries), kind="paper", doc_ids=[doc], limit=4
            )
        ],
        "prefix": list({a.source_id: a for a in old}.values())[:20],
        "compare": await comparison_evidence(
            store, "p", papers, task, shared, search_queries=queries
        ),
        "punctuation": await comparison_evidence(
            store, "p", papers, task.replace("，", "？"), shared, search_queries=queries
        ),
    }
    rows = []
    for case in cases:
        for arm, anchors in arms.items():
            hits = [a for a in anchors if a.doc_id == case.paper_id]
            first = next((a for a in shared if a.doc_id == case.paper_id), None)
            matched = [
                any(evidence_passage_matches(a.text, g) for a in hits) for g in case.gold_evidences
            ]
            rows.append(
                dict(
                    case=case.case_id,
                    question=case.question,
                    arm=arm,
                    ids=[a.source_id for a in hits],
                    recall=mean(matched),
                    supported=any(matched),
                    retained=first in hits,
                )
            )
    return rows


async def run(name, pattern, task, queries):
    cases = dataset_cases(pattern)
    assert cases and len(cases) % 5 == 0
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(0, len(cases), 5):
            rows.extend(await evaluate(cases[i : i + 5], Path(tmp) / f"{i}.db", task, queries))
    out = Path("eval/results/multi-paper")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(rows, indent=2))
    for arm in dict.fromkeys(r["arm"] for r in rows):
        group = [r for r in rows if r["arm"] == arm]
        print(
            name,
            arm,
            len(group),
            {
                key: round(mean(r[key] for r in group), 5)
                for key in ("recall", "supported", "retained")
            },
        )


async def main():
    await run("shared", DATASET_QUESTION, TASK, QUERIES)
    await run(
        "metrics",
        re.compile(r"^(?:what|which) (?:\w+ )?(?:metrics?|evaluation measures?)\b", re.I),
        "请对比这五篇论文，各自使用了哪些评测指标？",
        ["evaluation metrics", "metrics used", "performance measures"],
    )


if __name__ == "__main__":
    asyncio.run(main())
