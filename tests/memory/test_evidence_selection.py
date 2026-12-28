"""Regression tests for papers lost at the prompt cutoff."""

from ajisai.memory.selection import select_evidence
from ajisai.models.domain import SourceAnchor


def anchor(doc: str, index: int) -> SourceAnchor:
    return SourceAnchor(
        source_id=f"{doc}-{index}",
        project_id="p",
        scope_id="s",
        kind="paper",
        doc_id=doc,
        doc_title=doc,
        text="sample",
        excerpt="sample",
        content_sha256="hash",
    )


def test_late_papers_survive_truncation_without_reordering_the_rest() -> None:
    a, b, c = anchor("a", 1), anchor("b", 1), anchor("c", 1)
    ranked = [a, a, anchor("a", 2), anchor("a", 3), b, c]
    required = ["c", "a", "b", "missing"]
    assert select_evidence(iter(ranked), max_anchors=4, required_doc_ids=required) == [
        a,
        ranked[2],
        b,
        c,
    ]
    assert select_evidence(ranked, max_anchors=2, required_doc_ids=required) == [a, b]
    assert select_evidence(ranked, max_anchors=0, required_doc_ids=required) == []


def test_draft_cannot_replace_paper_with_same_doc_id() -> None:
    paper = anchor("a", 1)
    draft = paper.model_copy(update={"source_id": "draft", "kind": "draft"})
    assert select_evidence([draft, paper], max_anchors=1, required_doc_ids=["a"]) == [paper]
    assert select_evidence([draft, paper], max_anchors=1, required_doc_ids=[]) == [draft]


async def test_compare_recovers_late_paper_and_keeps_draft_citable(tmp_path) -> None:
    from ajisai.memory.local_index import LocalIndexStore
    from ajisai.memory.powercontext_bridge import MemoryRecallBundle
    from ajisai.models.domain import PaperRecord, Project
    from ajisai.workflows.paper_workflows import run_compare_workflow

    store = LocalIndexStore(tmp_path / "index.db")
    await store.init()
    await store.create_project(Project(project_id="p", scope_id="s", title="Comparison"))
    for doc in ("alpha", "beta"):
        await store.upsert_paper("p", PaperRecord(paper_id=doc, title=doc, ingested=True))
    dominant = [anchor("alpha", i) for i in range(24)]
    hidden = anchor("beta", 11).model_copy(update={"text": "Cobalt achieves 94 percent."})
    draft = anchor("draft", 0).model_copy(update={"kind": "draft"})
    await store.upsert_anchors([*dominant, *[anchor("beta", i) for i in range(10)], hidden, draft])

    class Reader:
        async def structured_output(self, messages, schema):
            context = messages[-1].content
            assert hidden.source_id in context and draft.source_id in context
            assert "unrelated-0" not in context
            assert context.count("### source_id:") == 20
            return schema(summary="ok")

    result = await run_compare_workflow(
        llm=Reader(),
        local_index=store,
        memory_bridge=None,
        project_id="p",
        scope_id="s",
        paper_ids=["alpha", "beta"],
        task="alpha: which dataset?\nbeta：Cobalt accuracy?",
        recall_bundle=MemoryRecallBundle(
            query="test",
            scope_id="s",
            backend="local_fallback",
            anchors=[*dominant, anchor("unrelated", 0), draft],
        ),
    )
    assert result.summary == "ok"


async def test_cross_language_comparison_is_stable_with_partial_questions(tmp_path) -> None:
    from ajisai.memory.local_index import LocalIndexStore
    from ajisai.memory.selection import comparison_evidence
    from ajisai.models.domain import PaperRecord, Project

    store = LocalIndexStore(tmp_path / "index.db")
    await store.init()
    await store.create_project(Project(project_id="p", scope_id="s", title="Comparison"))
    papers = [PaperRecord(paper_id=x, title=f"Can {x} Reason?") for x in ("alpha", "beta")]
    shared = []
    for p in papers:
        await store.upsert_paper("p", p)
        hits = [
            anchor(p.paper_id, i).model_copy(update={"section_path": section, "text": body})
            for i, (section, body) in enumerate(
                [
                    ("Introduction", "opening"),
                    ("Abstract", "proposed method"),
                    ("Appendix > Results", "accuracy 99%"),
                    ("4 Experiments > HotpotQA", "results on test data"),
                    ("3 Method > Training", "framework"),
                    ("Limitations", "limitations on transfer"),
                    ("Discussion", "upstream semantic hit"),
                ]
            )
        ]
        await store.upsert_anchors(hits)
        shared.append(hits[-1])
    for task in (
        "对比这两篇论文",
        "方法如何？实验结果如何？",
        "Can alpha Reason?：效果如何？\n对比这两篇论文",
    ):
        chosen = await comparison_evidence(store, "p", papers, task, shared, max_anchors=8)
        assert {a.source_id for a in chosen} == {
            f"{doc}-{i}" for doc in ("alpha", "beta") for i in (3, 4, 5, 6)
        }


async def test_large_library_preserves_memory_draft_and_translated_hit(tmp_path) -> None:
    from ajisai.memory.local_index import LocalIndexStore
    from ajisai.memory.selection import comparison_evidence
    from ajisai.models.domain import PaperRecord, Project

    store = LocalIndexStore(tmp_path / "index.db")
    await store.init()
    await store.create_project(Project(project_id="p", scope_id="s", title="Library"))
    papers = [PaperRecord(paper_id=f"doc{i}", title=f"Study {i}") for i in range(25)]
    await store.upsert_paper("p", papers[-1])
    opening, memory, translated = [anchor("doc24", i) for i in range(3)]
    translated = translated.model_copy(update={"text": "Xenon benchmark"})
    draft = anchor("draft", 0).model_copy(update={"kind": "draft"})
    await store.upsert_anchors([opening, memory, translated, draft])
    chosen = await comparison_evidence(
        store,
        "p",
        papers,
        "对比研究使用的基准",
        [opening, memory, draft],
        max_anchors=3,
        explicit_scope=False,
        memory_ids=frozenset([memory.source_id]),
        search_queries=["Xenon"],
    )
    assert {a.source_id for a in chosen} == {
        draft.source_id,
        memory.source_id,
        translated.source_id,
    }

    # A targeted lexical hit must not undo the preceding evidence audit.
    filtered = await comparison_evidence(
        store,
        "p",
        [papers[-1]],
        "doc24: Xenon?",
        [memory, translated],
        excluded_ids=frozenset([translated.source_id]),
    )
    assert memory.source_id in {a.source_id for a in filtered}
    assert translated.source_id not in {a.source_id for a in filtered}


async def test_empty_papers_preserves_upstream_candidates(tmp_path) -> None:
    from ajisai.memory.local_index import LocalIndexStore
    from ajisai.memory.selection import comparison_evidence
    from ajisai.models.domain import Project

    store = LocalIndexStore(tmp_path / "index.db")
    await store.init()
    await store.create_project(Project(project_id="p", scope_id="s", title="Empty"))
    items = [anchor("alpha", 0), anchor("beta", 1), anchor("gamma", 2)]
    assert await comparison_evidence(store, "p", [], "对比方法", items, max_anchors=2) == items[:2]


async def test_focus_filters_stopwords_uses_multi_rrf_and_leaves_dimension_room(tmp_path) -> None:
    from ajisai.memory.local_index import LocalIndexStore
    from ajisai.memory.selection import comparison_evidence
    from ajisai.models.domain import PaperRecord, Project

    store = LocalIndexStore(tmp_path / "index.db")
    await store.init()
    await store.create_project(Project(project_id="p", scope_id="s", title="Focus"))
    paper = PaperRecord(paper_id="p1", title="Study 1", ingested=True)
    await store.upsert_paper("p", paper)
    items = [
        anchor("p1", 0).model_copy(update={"section_path": "Overview", "text": "intro overview"}),
        anchor("p1", 1).model_copy(
            update={"section_path": "Fused Layers", "text": "layer normalization"}
        ),
        anchor("p1", 2).model_copy(
            update={"section_path": "Method", "text": "adaptive routing mechanism"}
        ),
        anchor("p1", 3).model_copy(
            update={"section_path": "Experiments", "text": "zirconium accuracy 91.2%"}
        ),
        anchor("p1", 4).model_copy(
            update={"section_path": "Limitations", "text": "high latency overhead"}
        ),
    ]
    # Add filler docs for extra paper slots so budget=19 across 5 papers allows <=3 per extra pass
    others = [PaperRecord(paper_id=f"o{i}", title=f"Other {i}", ingested=True) for i in range(4)]
    for other in others:
        await store.upsert_paper("p", other)
        await store.upsert_anchors(
            [
                anchor(other.paper_id, j).model_copy(
                    update={"section_path": sec, "text": f"{sec} sample {j}"}
                )
                for j, sec in enumerate(("Method", "Experiments", "Limitations", "Discussion"))
            ]
        )
    await store.upsert_anchors(items)
    # Put 20+ ASCII words before "zirconium" so single-string FTS (18-term cap) would drop query 3
    long_queries = [
        "using alpha bravo charlie delta echo foxtrot golf hotel over used",
        "using india juliet kilo lima mike november oscar papa over used",
        "zirconium evaluation results",
    ]
    chosen = await comparison_evidence(
        store,
        "p",
        [paper, *others],
        "对比各篇论文的方法、实验和局限",
        [items[0]],
        max_anchors=20,
        search_queries=long_queries,
    )
    p1_ids = [a.source_id for a in chosen if a.doc_id == "p1"]
    assert "p1-3" in p1_ids
    assert "p1-4" in p1_ids or "p1-2" in p1_ids
    assert "p1-1" not in p1_ids


async def test_compare_protects_prepared_context_ref_and_prefers_core_fallback(tmp_path) -> None:
    from ajisai.memory.local_index import LocalIndexStore
    from ajisai.memory.powercontext_bridge import MemoryRecallBundle
    from ajisai.models.domain import PaperRecord, Project
    from ajisai.workflows.paper_workflows import run_compare_workflow

    store = LocalIndexStore(tmp_path / "index.db")
    await store.init()
    await store.create_project(Project(project_id="p", scope_id="s", title="Prepared"))
    p1 = PaperRecord(paper_id="p1", title="First Paper", ingested=True)
    p2 = PaperRecord(paper_id="p2", title="Second Paper", ingested=True)
    await store.upsert_paper("p", p1)
    await store.upsert_paper("p", p2)

    p1_top = anchor("p1", 0).model_copy(
        update={
            "source_id": "ajisai:paper:p1:p1:c0000:11111111",
            "section_path": "Introduction",
            "text": "opening text",
        }
    )
    p1_ref = anchor("p1", 1).model_copy(
        update={
            "source_id": "ajisai:paper:p1:p2:c0001:22222222",
            "section_path": "Discussion",
            "text": "prepared context cited fact",
        }
    )
    p2_front = anchor("p2", 0).model_copy(
        update={
            "source_id": "ajisai:paper:p2:p1:c0000:33333333",
            "section_path": "Front Matter",
            "chunk_index": 0,
            "text": "copyright notice",
        }
    )
    p2_abs = anchor("p2", 1).model_copy(
        update={
            "source_id": "ajisai:paper:p2:p1:c0001:44444444",
            "section_path": "Abstract",
            "chunk_index": 1,
            "text": "core summary without query keywords",
        }
    )
    await store.upsert_anchors([p1_top, p1_ref, p2_front, p2_abs])

    class Reader:
        async def structured_output(self, messages, schema):
            context = messages[-1].content
            assert p1_ref.source_id in context
            assert p2_abs.source_id in context
            assert p2_front.source_id not in context
            return schema(summary="ok")

    result = await run_compare_workflow(
        llm=Reader(),
        local_index=store,
        memory_bridge=None,
        project_id="p",
        scope_id="s",
        paper_ids=["p1", "p2"],
        task="量子纠错对比",
        recall_bundle=MemoryRecallBundle(
            query="test",
            scope_id="s",
            backend="local_fallback",
            prepared_context=f"Key note [{p1_ref.source_id}]",
            anchors=[p1_top, p1_ref],
        ),
    )
    assert result.summary == "ok"
