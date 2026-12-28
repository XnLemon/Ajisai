"""Offline selection benchmark. Run with python -m eval.benchmarks.multi_paper_selection."""

import asyncio
import json
import tempfile
from pathlib import Path
from statistics import mean

from ajisai.agent.orchestrator import _build_bilingual_recall_query
from ajisai.ingestion.parser import build_source_anchors, parse_text
from ajisai.memory.local_index import LocalIndexStore
from ajisai.memory.selection import comparison_evidence, select_evidence
from ajisai.models.domain import PaperRecord, Project, SourceAnchor
from eval.datasets.qasper import QasperCase, load_qasper_cases
from eval.metrics import evidence_passage_matches


async def candidate_pool(
    store: LocalIndexStore, project_id: str, docs: list[str], task: str, queries: list[str]
) -> list[SourceAnchor]:
    """Approximate Step 4 with the local branch of the memory bridge."""
    ranked = await store.search_anchors_multi_rrf(
        project_id,
        [task, *queries[:3]],
        kind="paper",
        limit=16,
        query_weights=[1.35, *([1.0] * len(queries[:3]))],
    )
    query = _build_bilingual_recall_query(task, None, queries)
    for doc in docs:
        ranked.extend(
            await store.search_anchors_fts(project_id, query, kind="paper", doc_ids=[doc], limit=3)
        )
    return list({a.source_id: a for a in ranked}.values())


async def build_index(cases: list[QasperCase], db: Path) -> LocalIndexStore:
    store = LocalIndexStore(db)
    await store.init()
    await store.create_project(Project(project_id="p", scope_id="s", title="QASPER"))
    for c in cases:
        await store.upsert_paper(
            "p", PaperRecord(paper_id=c.paper_id, title=c.paper_title, ingested=True)
        )
        text = f"# {c.paper_title}\n\n" + "\n\n".join(
            f"## {section}\n\n" + "\n\n".join(paras) for section, paras in c.sections if paras
        )
        parsed = parse_text(text, title=c.paper_title, max_chunk_chars=1400)
        await store.upsert_anchors(
            build_source_anchors(
                parsed,
                project_id="p",
                scope_id="s",
                kind="paper",
                doc_id=c.paper_id,
                doc_title=c.paper_title,
            )
        )

    return store


async def group(cases: list[QasperCase], db: Path) -> list[dict]:
    store = await build_index(cases, db)
    # Rotate the five subquestions through the planner's three expansion slots.
    return [await evaluate(store, cases[i:] + cases[:i]) for i in range(len(cases))]


async def evaluate(store: LocalIndexStore, cases: list[QasperCase]) -> dict:
    gold = {c.paper_id: c.gold_evidences for c in cases}
    questions = [c.question for c in cases]
    docs = list(gold)
    ranked = await candidate_pool(store, "p", docs, " ".join(questions), questions)
    papers = [PaperRecord(paper_id=c.paper_id, title=c.paper_title) for c in cases]
    task = " ".join(questions)
    addressed = "\n".join(f"{c.paper_id}: {c.question}" for c in cases)
    results = {}
    for k in (14, 20):
        pool = ranked.copy()
        if k == 20:
            # Compare additionally appends up to three opening passages per paper.
            for doc in docs:
                pool.extend(await store.list_anchors("p", kind="paper", doc_id=doc, limit=3))
            pool = list({a.source_id: a for a in pool}.values())
        selections = {
            "prefix": pool[:k],
            "coverage": select_evidence(pool, max_anchors=k, required_doc_ids=docs),
        }
        if k == 20:
            selections["fts"] = await store.search_anchors_fts("p", task, kind="paper", limit=k)
            for name, request in (("multi_question", task), ("addressed", addressed)):
                selections[name] = await comparison_evidence(store, "p", papers, request, ranked)
        # Compute labels after selection, including any newly retrieved passages.
        union = {a.source_id: a for a in pool}
        for selected in selections.values():
            union.update((a.source_id, a) for a in selected)
        matches = {
            a.source_id: [
                i for i, g in enumerate(gold[a.doc_id]) if evidence_passage_matches(a.text, g)
            ]
            for a in union.values()
        }
        arms = {}
        for name, chosen in selections.items():
            assert len(chosen) <= k and len({a.source_id for a in chosen}) == len(chosen)
            by_doc = {doc: [a for a in chosen if a.doc_id == doc] for doc in docs}
            hits = {
                doc: sorted({i for a in anchors for i in matches[a.source_id]})
                for doc, anchors in by_doc.items()
            }
            arms[name] = {
                "ids": [a.source_id for a in chosen],
                "hits": hits,
                "coverage": mean(bool(v) for v in by_doc.values()),
                "full": int(all(by_doc.values())),
                "supported": mean(bool(v) for v in hits.values()),
                "recall": mean(len(v) / len(gold[doc]) for doc, v in hits.items()),
                "chars": sum(len(a.text) for a in chosen),
            }
        results[str(k)] = {"original_pool": [a.source_id for a in pool], "matches": matches, **arms}
    return {
        "cases": [c.case_id for c in cases],
        "gold_counts": {k: len(v) for k, v in gold.items()},
        "budgets": results,
    }


async def main() -> None:
    cases, source = load_qasper_cases(limit=250)
    assert len({c.paper_id for c in cases}) == 250
    output = Path("eval/results/multi-paper")
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        groups = []
        for i in range(0, 250, 5):
            groups.extend(await group(cases[i : i + 5], Path(tmp) / f"{i}.db"))
    (output / "pools.json").write_text(json.dumps({"dataset": source, "groups": groups}, indent=2))
    for k in ("14", "20"):
        pairs = [g["budgets"][k] for g in groups]
        for name in pairs[0]:
            if name in {"original_pool", "matches"}:
                continue
            print(
                k,
                name,
                {
                    key: round(mean(pair[name][key] for pair in pairs), 5)
                    for key in ("coverage", "full", "supported", "recall", "chars")
                },
            )


if __name__ == "__main__":
    asyncio.run(main())
