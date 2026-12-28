"""Run the 25-question generation comparison with the configured gpt-6-luna proxy."""

import asyncio
import json
import tempfile
import time
from pathlib import Path
from statistics import mean

from ajisai.config import get_settings
from ajisai.memory.powercontext_bridge import MemoryRecallBundle
from ajisai.memory.selection import comparison_evidence
from ajisai.providers.factory import create_llm_provider
from ajisai.workflows.paper_workflows import (
    _CompareLLMResult,
    _workflow_messages,
    run_compare_workflow,
)
from eval.benchmarks.multi_paper_selection import build_index, candidate_pool
from eval.datasets.qasper import load_qasper_cases
from eval.metrics import best_token_f1, evidence_passage_matches

OUTPUT = Path("eval/results/multi-paper-live")
ARMS = ("fts", "old", "new")


async def pools(s, cs, papers):
    qs = [c.question for c in cs]
    docs = [c.paper_id for c in cs]
    task = (
        "Compare these papers. Include exactly one row for each doc_id below. Answer each paper's question in metrics_and_results with only the short answer (or 'Unknown'). Keep other cells under 10 words. Cite supporting passages in citation_ids.\n"
        + "\n".join(f"{c.paper_id}: {c.question}" for c in cs)
    )
    q = " ".join(qs)
    raw = await s.search_anchors_fts("p", q, kind="paper", limit=20)
    shared = await candidate_pool(s, "p", docs, q, qs)
    old = list(shared)
    for doc in docs:
        old.extend(await s.list_anchors("p", kind="paper", doc_id=doc, limit=3))
    old = list({a.source_id: a for a in old}.values())[:20]
    new = await comparison_evidence(s, "p", papers, task, shared)
    return task, shared, dict(fts=raw, old=old, new=new)


async def trial(i, arm, cs, llm, sem):
    path = OUTPUT / f"{i}_{arm}.json"
    with tempfile.TemporaryDirectory() as t:
        s = await build_index(cs, Path(t) / "db")
        papers = [await s.get_paper("p", c.paper_id) for c in cs]
        task, shared, variants = await pools(s, cs, papers)
        anchors = variants[arm]
        if path.exists():
            saved = json.loads(path.read_text())
            if saved["pool"] != [a.source_id for a in anchors]:
                raise ValueError(f"Stale evidence in {path}, move the previous run before retrying")
            return saved
        bundle = MemoryRecallBundle(
            query=task,
            scope_id="s",
            backend="local_fallback",
            anchors=shared if arm == "new" else anchors,
        )

        class Recorder:
            async def structured_output(self, messages, schema, **kw):
                assert (
                    messages[-1].content
                    == _workflow_messages(
                        "compare",
                        task,
                        None,
                        bundle.model_copy(update={"anchors": anchors}).format_for_prompt(
                            max_anchors=20
                        ),
                    )[-1].content
                )
                self.raw = await llm.structured_output(messages, schema, temperature=0.0)
                return self.raw

        proxy = Recorder()
        async with sem:
            start = time.monotonic()
            if arm == "new":
                result = await run_compare_workflow(
                    llm=proxy,
                    local_index=s,
                    memory_bridge=None,
                    project_id="p",
                    scope_id="s",
                    task=task,
                    paper_ids=[c.paper_id for c in cs],
                    recall_bundle=bundle,
                )
                assert result.markdown
            else:
                await proxy.structured_output(
                    _workflow_messages(
                        "compare", task, None, bundle.format_for_prompt(max_anchors=20)
                    ),
                    _CompareLLMResult,
                )
            elapsed = time.monotonic() - start
        rows = []
        for c in cs:
            row = next((r for r in proxy.raw.rows if r.doc_id == c.paper_id), None)
            answer = row.metrics_and_results if row else ""
            v = [a for a in anchors if a.doc_id == c.paper_id]
            cited = set(row.citation_ids) if row else set()
            hits = {
                a.source_id
                for a in v
                if any(evidence_passage_matches(a.text, g) for g in c.gold_evidences)
            }
            rows.append(
                dict(
                    case=c.case_id,
                    question=c.question,
                    answer=answer,
                    match=bool(hits),
                    covered=bool(v),
                    row=bool(row),
                    support=bool(cited & hits),
                    same_doc=bool(cited) and cited <= set(a.source_id for a in v),
                    f1=best_token_f1(answer, c.gold_answers),
                )
            )
        path.write_text(
            json.dumps(
                dict(
                    arm=arm,
                    seconds=elapsed,
                    pool=[a.source_id for a in anchors],
                    rows=rows,
                    output=proxy.raw.model_dump(),
                ),
                indent=2,
            )
        )
        return json.loads(path.read_text())


async def main():
    llm = create_llm_provider(get_settings())
    if llm.model_name != "gpt-6-luna":
        raise ValueError("Configure gpt-6-luna before running the comparison.")
    cases = load_qasper_cases(limit=275)[0]
    assert len({c.paper_id for c in cases}) == 275
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(3)
    results = await asyncio.gather(
        *(trial(i, arm, cases[i : i + 5], llm, sem) for i in range(250, 275, 5) for arm in ARMS)
    )
    for arm in ARMS:
        groups = [g for g in results if g["arm"] == arm]
        rows = [r for g in groups for r in g["rows"]]
        print(
            arm,
            {k: round(mean(r[k] for r in rows), 4) for k in ("f1", "support", "same_doc")},
            "unknown",
            sum("unknown" in r["answer"].lower() or not r["answer"] for r in rows),
            "seconds",
            round(mean(g["seconds"] for g in groups), 2),
        )


if __name__ == "__main__":
    asyncio.run(main())
