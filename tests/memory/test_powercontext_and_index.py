"""Behavior and regression tests for LocalIndexStore and PowerContextBridge."""

from __future__ import annotations

from pathlib import Path

from ajisai.config import Settings
from ajisai.ingestion.parser import build_source_anchors, parse_markdown
from ajisai.memory.local_index import LocalIndexStore
from ajisai.memory.powercontext_bridge import PowerContextBridge
from ajisai.models.domain import Project
from tests.fakes import FakePowerContextClient


async def test_powercontext_bridge_sync_recall_and_citation_resolution(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / ".ajisai")
    store = LocalIndexStore(settings.db_path)
    await store.init()

    fake_pc = FakePowerContextClient()
    bridge = PowerContextBridge(settings, store, client=fake_pc)  # type: ignore[arg-type]

    project = Project(
        project_id="proj_alpha",
        title="Agentic Literature Survey",
        description="Graduation thesis workspace",
        scope_id=settings.scope_id_for_project("proj_alpha"),
    )
    await store.create_project(project)

    canonical_scope = await bridge.ensure_project_scope(project)
    assert canonical_scope == "pc_scope_canonical_001"
    updated = await store.get_project("proj_alpha")
    assert updated is not None and updated.scope_id == "pc_scope_canonical_001"

    parsed = parse_markdown(
        "# Graph Agent Paper\n\n## 3. Results\nOur planner achieves 94% task completion rate."
    )
    anchors = build_source_anchors(
        parsed,
        project_id="proj_alpha",
        scope_id=canonical_scope,
        kind="paper",
        doc_id="arxiv:2501.99999",
    )
    sync_res = await bridge.ingest_anchors(canonical_scope, anchors, flush=True)
    assert sync_res.backend == "powercontext"
    assert sync_res.synced_to_powercontext == len(anchors)
    assert sync_res.flushed is True

    # Recall combines PowerContext prepared context + atomic memories + local grounded anchors
    bundle = await bridge.recall("proj_alpha", canonical_scope, "task completion rate")
    assert bundle.backend == "powercontext"
    assert bundle.prepared_bytes > 0
    assert len(bundle.memory_hits) == 1
    assert len(bundle.anchors) >= 1
    assert anchors[0].source_id in bundle.format_for_prompt()

    # Deterministic citation resolver catches hallucinated source IDs
    resolved = await store.resolve_citations([anchors[0].source_id, "ajisai:paper:fake:p99:c0000:deadbeef"])
    assert resolved[0].verified is True
    assert "Graph Agent Paper" in resolved[0].formatted
    assert resolved[1].verified is False
    assert "UNVERIFIED" in resolved[1].formatted

    # Remember synthesized finding in PowerContext
    changed = await bridge.remember_finding(canonical_scope, text="Planner beats fixed pipeline.")
    assert changed is True
    assert len(fake_pc.remembered) == 1


async def test_powercontext_bridge_fail_open_falls_back_to_local_index(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / ".ajisai", powercontext_fail_open=True)
    store = LocalIndexStore(settings.db_path)
    await store.init()

    offline_pc = FakePowerContextClient(fail=True)
    bridge = PowerContextBridge(settings, store, client=offline_pc)  # type: ignore[arg-type]

    project = Project(
        project_id="proj_offline",
        title="Offline Test",
        scope_id=settings.scope_id_for_project("proj_offline"),
    )
    await store.create_project(project)

    scope = await bridge.ensure_project_scope(project)
    assert scope == project.scope_id

    parsed = parse_markdown("# Offline Paper\n\n## Method\nUses citation grounding verification.")
    anchors = build_source_anchors(
        parsed, project_id="proj_offline", scope_id=scope, kind="paper", doc_id="arxiv:2401.11111"
    )
    sync_res = await bridge.ingest_anchors(scope, anchors)
    assert sync_res.backend == "local_fallback"
    assert sync_res.total_anchors == len(anchors)

    bundle = await bridge.recall("proj_offline", scope, "citation grounding")
    assert bundle.backend == "local_fallback"
    assert len(bundle.anchors) == 1
    assert "citation grounding" in bundle.anchors[0].text

    # Bilingual query (Chinese task + English planner terms) must still hit English paper anchors
    bilingual = await store.search_anchors_fts(
        "proj_offline",
        "针对相关工作章节调研文献智能体与引用核验 citation grounding verification",
        kind="paper",
        limit=5,
    )
    assert len(bilingual) == 1
    assert bilingual[0].kind == "paper"


async def test_section_aware_fts_downranks_references_and_appendix(tmp_path: Path) -> None:
    store = LocalIndexStore(tmp_path / "sections.db")
    await store.init()
    project = Project(project_id="proj_sec", title="Section Rank", scope_id="scope_sec")
    await store.create_project(project)

    parsed = parse_markdown(
        "# Memory Paper\n\n"
        "## References\n"
        "Hierarchical memory hierarchical memory hierarchical memory benchmark paper.\n\n"
        "## Appendix F Baseline Details\n"
        "Hierarchical memory benchmark implementation hyperparameters.\n\n"
        "## 3. Method\n"
        "Our hierarchical memory architecture separates episodic and note memory.\n"
    )
    anchors = build_source_anchors(
        parsed, project_id="proj_sec", scope_id="scope_sec", kind="paper", doc_id="arxiv:2601.1"
    )
    await store.upsert_anchors(anchors)

    ranked = await store.search_anchors_fts(
        "proj_sec", "hierarchical memory", kind="paper", limit=3
    )
    assert len(ranked) == 3
    assert "3. Method" in ranked[0].section_path
    assert "References" in ranked[-1].section_path or "Appendix" in ranked[-1].section_path


async def test_multi_rrf_preserves_original_query_and_boosts_data_sections(tmp_path: Path) -> None:
    store = LocalIndexStore(tmp_path / "rrf.db")
    await store.init()
    project = Project(project_id="proj_rrf", title="RRF Rank", scope_id="scope_rrf")
    await store.create_project(project)

    parsed = parse_markdown(
        "# Dogmatism Study\n\n"
        "## Data Sets\n"
        "We collect Reddit posts on guns, LGBT issues, abortion, and climate change.\n\n"
        "## References\n"
        "Prior survey on Reddit posts and crowd annotations dataset.\n\n"
        "## Appendix A Extra\n"
        "Miscellaneous appendix table with crowd annotations and ablation notes.\n\n"
        "## Related Work\n"
        "Earlier research discusses crowd annotations in social media.\n\n"
        "## Models\n"
        "Our neural classifier predicts dogmatic language across topics.\n"
    )
    anchors = build_source_anchors(
        parsed, project_id="proj_rrf", scope_id="scope_rrf", kind="paper", doc_id="arxiv:2601.2"
    )
    await store.upsert_anchors(anchors)

    # Even when expanded queries focus on unrelated distractors, the weighted original query stays on top
    fused = await store.search_anchors_multi_rrf(
        "proj_rrf",
        ["Reddit posts guns abortion climate change", "crowd annotations", "neural classifier"],
        kind="paper",
        limit=3,
        query_weights=[1.35, 1.0, 1.0],
    )
    assert len(fused) == 3
    assert fused[0].section_path == "Data Sets"
    assert all("References" not in a.section_path and "Appendix" not in a.section_path for a in fused)
