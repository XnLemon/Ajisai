"""5-stage controlled QASPER ablation suite isolating multi-query RRF, rerank, replan, and memory."""

from __future__ import annotations

import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ajisai.config import Settings
from ajisai.ingestion.parser import build_source_anchors, parse_text
from ajisai.memory.local_index import LocalIndexStore
from ajisai.memory.powercontext_bridge import PowerContextBridge
from ajisai.models.domain import PaperRecord, Project, SourceAnchor
from ajisai.providers.base import ChatMessage, LLMProvider
from eval.datasets.qasper import QasperCase
from eval.metrics import best_token_f1, evidence_recall_at_k, summarize_arm
from eval.runners import (
    _CITE_ID_RE,
    _AnchorRerank,
    _EvidenceCheck,
    _GroundedAnswer,
    _QueryProposal,
)
from eval.schemas import AblationStage, CaseResult, SuiteReport

DEFAULT_ABLATION_STAGES: tuple[AblationStage, ...] = (
    "single_query",
    "multi_query_rrf",
    "plus_rerank",
    "plus_replan",
    "plus_memory",
)


async def _propose_queries(llm: LLMProvider, paper_title: str, question: str) -> list[str]:
    plan = await llm.structured_output(
        [
            ChatMessage(
                role="system",
                content=(
                    "Propose 2 distinct concise 3-6 keyword search queries (section names, metrics, "
                    "method terms) to locate exact evidence passages answering the question."
                ),
            ),
            ChatMessage(role="user", content=f"Paper: {paper_title}\nQuestion: {question}"),
        ],
        _QueryProposal,
    )
    return [q.strip() for q in plan.queries if q.strip()][:2]


async def _rerank_anchors(
    llm: LLMProvider,
    paper_title: str,
    question: str,
    candidates: list[SourceAnchor],
    top_k: int,
) -> list[SourceAnchor]:
    if len(candidates) <= 1:
        return candidates[:top_k]
    pool = candidates[: max(top_k * 2, 10)]
    preview = "\n\n".join(
        f"[{a.source_id}] (§{a.section_path}): {a.text[:360]}" for a in pool
    )
    reranked = await llm.structured_output(
        [
            ChatMessage(
                role="system",
                content=(
                    "Rank the candidate evidence passages from most directly answering the question "
                    "to least relevant. Return exact `source_id` strings in `ranked_source_ids`."
                ),
            ),
            ChatMessage(
                role="user",
                content=f"Paper: {paper_title}\nQuestion: {question}\n\nCandidates:\n{preview}",
            ),
        ],
        _AnchorRerank,
    )
    by_id = {a.source_id: a for a in pool}
    seen: set[str] = set()
    ordered: list[SourceAnchor] = []
    for sid in reranked.ranked_source_ids:
        if sid in by_id and sid not in seen:
            ordered.append(by_id[sid])
            seen.add(sid)
    for anchor in pool:
        if anchor.source_id not in seen:
            ordered.append(anchor)
    return ordered[:top_k]


async def _check_evidence(
    llm: LLMProvider,
    paper_title: str,
    question: str,
    top_anchors: list[SourceAnchor],
) -> _EvidenceCheck:
    preview = "\n\n".join(
        f"[{a.source_id}] (§{a.section_path}): {a.text[:360]}" for a in top_anchors
    )
    return await llm.structured_output(
        [
            ChatMessage(
                role="system",
                content=(
                    "Check whether the retrieved passages already contain the concrete factual details "
                    "needed to answer the question. If yes, set `sufficient=true`. "
                    "If not, set `sufficient=false`, explain briefly in `missing_info`, and propose "
                    "1-2 concise 3-6 keyword `rewritten_queries` targeting missing sections or terms."
                ),
            ),
            ChatMessage(
                role="user",
                content=(
                    f"Paper: {paper_title}\nQuestion: {question}\n\n"
                    f"Passages:\n{preview or '(none)'}"
                ),
            ),
        ],
        _EvidenceCheck,
    )


async def _run_single_ablation_case(
    *,
    stage: AblationStage,
    case: QasperCase,
    llm: LLMProvider,
    settings: Settings,
    top_k: int,
    powercontext_client: Any | None = None,
) -> CaseResult:
    started = time.perf_counter()
    store = LocalIndexStore(settings.db_path)
    await store.init()

    proj = Project(
        project_id=f"abl_{stage}_{case.paper_id[:8]}",
        title=case.paper_title,
        scope_id=f"eval:ablation:{stage}:{case.paper_id}",
    )
    await store.create_project(proj)

    # Identical section-aware chunking and anchor creation across all 5 stages
    md_text = f"# {case.paper_title}\n\n" + "\n\n".join(
        f"## {sec}\n\n" + "\n\n".join(paras) for sec, paras in case.sections if paras
    )
    parsed = parse_text(md_text, title=case.paper_title, max_chunk_chars=1400)
    anchors = build_source_anchors(
        parsed,
        project_id=proj.project_id,
        scope_id=proj.scope_id,
        kind="paper",
        doc_id=case.paper_id,
        doc_title=case.paper_title,
    )

    bridge: PowerContextBridge | None = None
    scope_id = proj.scope_id
    memory_backend = "local_only"
    prepared_context = ""
    memory_hits_text = ""

    if stage == "plus_memory":
        bridge = PowerContextBridge(settings, store, client=powercontext_client)
        scope_id = await bridge.ensure_project_scope(proj)
        sync = await bridge.ingest_anchors(scope_id, anchors, flush=False)
        memory_backend = sync.backend
        await bridge.remember_paper_card(
            scope_id,
            PaperRecord(
                paper_id=case.paper_id,
                title=case.paper_title,
                abstract=anchors[0].excerpt if anchors else "",
                source_provider="qasper",
            ),
            anchors,
        )
    else:
        await store.upsert_anchors(anchors)

    pool_k = max(top_k * 2, 10)
    tool_calls = 1
    ok_calls = 1
    replan_count = 0
    replan_reason = ""
    round1_top: list[SourceAnchor] = []

    if stage == "single_query":
        recalled = await store.search_anchors_fts(
            proj.project_id, case.question, kind="paper", limit=top_k
        )
    elif stage == "multi_query_rrf":
        queries = await _propose_queries(llm, case.paper_title, case.question)
        tool_calls += len(queries)
        ok_calls += len(queries)
        recalled = await store.search_anchors_multi_rrf(
            proj.project_id,
            [case.question, *queries],
            kind="paper",
            limit=top_k,
            per_query_limit=pool_k,
            query_weights=[1.35, *([1.0] * len(queries))],
        )
    elif stage == "plus_rerank":
        queries = await _propose_queries(llm, case.paper_title, case.question)
        tool_calls += len(queries)
        ok_calls += len(queries)
        pool = await store.search_anchors_multi_rrf(
            proj.project_id,
            [case.question, *queries],
            kind="paper",
            limit=pool_k,
            per_query_limit=pool_k,
            query_weights=[1.35, *([1.0] * len(queries))],
        )
        recalled = await _rerank_anchors(llm, case.paper_title, case.question, pool, top_k)
    else:
        # `plus_replan` and `plus_memory` share the exact same evidence-gated loop;
        # `plus_memory` adds PowerContext scoped recall + paper card memory context.
        round1_pool = await store.search_anchors_fts(
            proj.project_id, case.question, kind="paper", limit=pool_k
        )
        round1_top = round1_pool[:top_k]
        check = await _check_evidence(llm, case.paper_title, case.question, round1_top)
        rewritten = [q.strip() for q in check.rewritten_queries if q.strip()][:2]

        if not check.sufficient and rewritten:
            replan_count = 1
            replan_reason = check.missing_info.strip()
            tool_calls += len(rewritten)
            ok_calls += len(rewritten)
            if bridge is not None:
                bundle = await bridge.recall(
                    proj.project_id,
                    scope_id,
                    case.question,
                    kind="paper",
                    limit=pool_k,
                    extra_queries=rewritten,
                )
                pool = bundle.anchors
                memory_backend = bundle.backend
                prepared_context = bundle.prepared_context
                memory_hits_text = "\n".join(h.text for h in bundle.memory_hits[:4])
            else:
                pool = await store.search_anchors_multi_rrf(
                    proj.project_id,
                    [case.question, *rewritten],
                    kind="paper",
                    limit=pool_k,
                    per_query_limit=pool_k,
                    query_weights=[1.35, *([1.0] * len(rewritten))],
                )
        elif bridge is not None:
            bundle = await bridge.recall(
                proj.project_id,
                scope_id,
                case.question,
                kind="paper",
                limit=pool_k,
            )
            pool = bundle.anchors
            memory_backend = bundle.backend
            prepared_context = bundle.prepared_context
            memory_hits_text = "\n".join(h.text for h in bundle.memory_hits[:4])
        else:
            pool = round1_pool

        recalled = await _rerank_anchors(llm, case.paper_title, case.question, pool, top_k)

    # Identical grounded generator and citation verifier across all 5 stages
    evidence_block = "\n\n".join(
        f"[{a.source_id}] (§{a.section_path}, p.{a.page_start})\n{a.text}" for a in recalled
    )
    memory_prefix = ""
    if stage == "plus_memory" and (prepared_context or memory_hits_text):
        mem_parts = [p for p in (prepared_context.strip(), memory_hits_text.strip()) if p]
        memory_prefix = "Scoped Memory:\n" + "\n".join(mem_parts) + "\n\n"

    structured = await llm.structured_output(
        [
            ChatMessage(
                role="system",
                content=(
                    "Answer the research question strictly from the provided source anchors. "
                    "Populate `citation_ids` with exact `source_id` strings and cite inline as `[cite:<source_id>]`."
                ),
            ),
            ChatMessage(
                role="user",
                content=(
                    f"Paper: {case.paper_title}\nQuestion: {case.question}\n\n"
                    f"{memory_prefix}Anchors:\n{evidence_block}"
                ),
            ),
        ],
        _GroundedAnswer,
    )
    answer_body = _CITE_ID_RE.sub(" ", structured.answer).strip()
    all_ids = [*structured.citation_ids, *_CITE_ID_RE.findall(structured.answer)]
    citations = await store.resolve_citations(all_ids)
    by_id = {c.source_id: c for c in citations}
    answer_text = _CITE_ID_RE.sub(
        lambda m: by_id[m.group(1)].formatted if m.group(1) in by_id else m.group(0),
        structured.answer,
    )

    rec_scores = evidence_recall_at_k(recalled, case.gold_evidences, ks=(1, 3, 5))
    ans_f1 = best_token_f1(answer_body, case.gold_answers)
    ans_f1_cit = best_token_f1(answer_text, case.gold_answers)
    total_c = len(citations)
    verified_c = sum(1 for c in citations if c.verified)
    trace_rate = round(verified_c / total_c, 4) if total_c > 0 else 0.0

    gold_sec_low = {s.lower() for s in case.gold_sections}
    sec_hit = (
        1.0
        if (
            not gold_sec_low
            or any(
                any(gs in a.section_path.lower() for gs in gold_sec_low)
                for a in recalled[:top_k]
            )
        )
        else 0.0
    )

    metrics: dict[str, float] = {
        **rec_scores,
        "section_attribution": sec_hit,
        "answer_f1": ans_f1,
        "answer_f1_with_citations": ans_f1_cit,
        "traceability": trace_rate,
    }
    details: dict[str, Any] = {
        "paper_title": case.paper_title,
        "memory_backend": memory_backend,
        "recalled_sections": [a.section_path for a in recalled],
        "gold_sections": case.gold_sections,
        "answer_body": answer_body,
    }
    if round1_top:
        r1_scores = evidence_recall_at_k(round1_top, case.gold_evidences, ks=(5,))
        metrics["replan_recovery"] = (
            1.0
            if replan_count > 0 and rec_scores["recall@5"] > r1_scores["recall@5"]
            else 0.0
        )
        details["round1_recall@5"] = r1_scores["recall@5"]
        if replan_reason:
            details["replan_reason"] = replan_reason

    elapsed = int((time.perf_counter() - started) * 1000)
    return CaseResult(
        case_id=case.case_id,
        arm=stage,
        completed=bool(answer_body.strip()),
        metrics=metrics,
        duration_ms=elapsed,
        tool_calls=tool_calls,
        successful_tool_calls=ok_calls,
        replan_count=replan_count,
        details=details,
    )


async def run_qasper_ablation(
    *,
    cases: list[QasperCase],
    dataset_source: str,
    stages: list[AblationStage] | None = None,
    llm: LLMProvider,
    base_settings: Settings,
    top_k: int = 5,
    powercontext_client: Any | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> SuiteReport:
    """Run controlled 5-stage QASPER ablation keeping model, chunking, and generator fixed."""
    selected = list(stages or DEFAULT_ABLATION_STAGES)
    all_results: list[CaseResult] = []
    by_stage: dict[AblationStage, list[CaseResult]] = {s: [] for s in selected}

    with tempfile.TemporaryDirectory(prefix="ajisai_ablation_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for idx, case in enumerate(cases, start=1):
            for stage in selected:
                if on_progress:
                    on_progress(f"[Ablation {idx}/{len(cases)}] stage={stage} paper={case.paper_id}")
                stage_settings = base_settings.model_copy(
                    update={"data_dir": tmp_root / f"{stage}_{idx}"}
                )
                try:
                    res = await _run_single_ablation_case(
                        stage=stage,
                        case=case,
                        llm=llm,
                        settings=stage_settings,
                        top_k=top_k,
                        powercontext_client=powercontext_client,
                    )
                except Exception as exc:
                    res = CaseResult(
                        case_id=case.case_id,
                        arm=stage,
                        completed=False,
                        metrics={
                            "recall@1": 0.0,
                            "recall@3": 0.0,
                            "recall@5": 0.0,
                            "section_attribution": 0.0,
                            "answer_f1": 0.0,
                            "answer_f1_with_citations": 0.0,
                            "traceability": 0.0,
                        },
                        error=str(exc),
                    )
                all_results.append(res)
                by_stage[stage].append(res)

    return SuiteReport(
        suite="ablation",
        dataset_source=dataset_source,
        model_name=llm.model_name,
        arms=list(selected),
        case_count=len(cases),
        summaries={stage: summarize_arm(stage, by_stage[stage]) for stage in selected},
        cases=all_results,
        metadata={
            "controlled_variables": "same_model,same_section_anchors,same_grounded_generator"
        },
    )
