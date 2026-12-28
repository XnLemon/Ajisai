"""Strictly additive 5-stage QASPER ablation powered by the shared Core evidence pipeline."""

from __future__ import annotations

import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ajisai.agent.evidence import (
    EvidencePipelineConfig,
    EvidencePipelineResult,
    extract_evidence_items,
    retrieve_and_extract_evidence,
)
from ajisai.config import Settings
from ajisai.ingestion.parser import build_source_anchors, parse_text
from ajisai.memory.local_index import LocalIndexStore
from ajisai.memory.powercontext_bridge import PowerContextBridge
from ajisai.models.domain import PaperRecord, Project
from ajisai.providers.base import ChatMessage, LLMProvider
from eval.datasets.qasper import QasperCase
from eval.metrics import best_token_f1, evidence_recall_at_k, summarize_arm
from eval.runners import _CITE_ID_RE, GROUNDED_QA_SYSTEM_PROMPT, _GroundedAnswer
from eval.schemas import AblationStage, CaseResult, SuiteReport

DEFAULT_ABLATION_STAGES: tuple[AblationStage, ...] = (
    "single_query",
    "multi_query_rrf",
    "plus_rerank",
    "plus_replan",
    "plus_extraction",
)


def _stage_config(stage: AblationStage, top_k: int) -> EvidencePipelineConfig:
    pool_k = max(top_k * 2, 10)
    mapping: dict[AblationStage, EvidencePipelineConfig] = {
        "single_query": EvidencePipelineConfig(top_k=top_k, pool_k=pool_k),
        "multi_query_rrf": EvidencePipelineConfig(top_k=top_k, pool_k=pool_k, expand_queries=True),
        "plus_rerank": EvidencePipelineConfig(
            top_k=top_k, pool_k=pool_k, expand_queries=True, rerank=True
        ),
        "plus_replan": EvidencePipelineConfig(
            top_k=top_k,
            pool_k=pool_k,
            expand_queries=True,
            rerank=True,
            evidence_replan=True,
        ),
        "plus_extraction": EvidencePipelineConfig(
            top_k=top_k,
            pool_k=pool_k,
            expand_queries=True,
            rerank=True,
            evidence_replan=True,
            extract_evidence=True,
        ),
        "conditional_replan": EvidencePipelineConfig(
            top_k=top_k,
            pool_k=pool_k,
            conditional_expand=True,
            rerank=True,
            evidence_replan=True,
            extract_evidence=True,
        ),
        "plus_memory": EvidencePipelineConfig(
            top_k=top_k,
            pool_k=pool_k,
            expand_queries=True,
            rerank=True,
            evidence_replan=True,
            extract_evidence=True,
            use_memory_bridge=True,
        ),
    }
    return mapping[stage]


async def _run_single_ablation_case(
    *,
    stage: AblationStage,
    case: QasperCase,
    llm: LLMProvider,
    settings: Settings,
    top_k: int,
    powercontext_client: Any | None = None,
    reused_retrieval: tuple[EvidencePipelineResult, int] | None = None,
) -> tuple[CaseResult, EvidencePipelineResult, int]:
    started = time.perf_counter()
    store = LocalIndexStore(settings.db_path)
    await store.init()

    proj = Project(
        project_id=f"abl_{stage}_{case.paper_id[:8]}",
        title=case.paper_title,
        scope_id=f"eval:ablation:{stage}:{case.paper_id}",
    )
    await store.create_project(proj)

    # Identical section-aware chunking and anchor creation across all stages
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
    cfg = _stage_config(stage, top_k)

    if cfg.use_memory_bridge:
        bridge = PowerContextBridge(settings, store, client=powercontext_client)
        scope_id = await bridge.ensure_project_scope(proj)
        await bridge.ingest_anchors(scope_id, anchors, flush=False)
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

    reused_from_stage: str | None = None
    extra_retrieval_ms = 0
    if stage == "plus_extraction" and reused_retrieval is not None:
        base_res, extra_retrieval_ms = reused_retrieval
        pipe_res = EvidencePipelineResult(
            anchors=list(base_res.anchors),
            round1_anchors=list(base_res.round1_anchors),
            evidence_items=[],
            prepared_context=base_res.prepared_context,
            memory_hits_text=base_res.memory_hits_text,
            memory_backend=base_res.memory_backend,
            tool_calls=base_res.tool_calls,
            ok_calls=base_res.ok_calls,
            replan_count=base_res.replan_count,
            replan_reason=base_res.replan_reason,
        )
        if pipe_res.anchors:
            pipe_res.evidence_items = await extract_evidence_items(
                llm=llm,
                query=case.question,
                anchors=pipe_res.anchors,
                context_title=case.paper_title,
                temperature=cfg.decision_temperature,
            )
        retrieval_ms = extra_retrieval_ms
        reused_from_stage = "plus_replan"
    else:
        ret_started = time.perf_counter()
        pipe_res = await retrieve_and_extract_evidence(
            query=case.question,
            project_id=proj.project_id,
            local_index=store,
            llm=llm,
            config=cfg,
            context_title=case.paper_title,
            kind="paper",
            memory_bridge=bridge,
            scope_id=scope_id if bridge is not None else None,
        )
        retrieval_ms = int((time.perf_counter() - ret_started) * 1000)

    # Identical grounded generator and deterministic citation verifier across all stages
    structured = await llm.structured_output(
        [
            ChatMessage(role="system", content=GROUNDED_QA_SYSTEM_PROMPT),
            ChatMessage(
                role="user",
                content=(
                    f"Paper: {case.paper_title}\nQuestion: {case.question}\n\n"
                    f"{pipe_res.format_for_synthesis()}"
                ),
            ),
        ],
        _GroundedAnswer,
        temperature=0.0,
    )
    answer_body = _CITE_ID_RE.sub(" ", structured.answer).strip()
    all_ids = [*structured.citation_ids, *_CITE_ID_RE.findall(structured.answer)]
    citations = await store.resolve_citations(all_ids)
    by_id = {c.source_id: c for c in citations}
    answer_text = _CITE_ID_RE.sub(
        lambda m: by_id[m.group(1)].formatted if m.group(1) in by_id else m.group(0),
        structured.answer,
    )

    rec_scores = evidence_recall_at_k(pipe_res.anchors, case.gold_evidences, ks=(1, 3, 5))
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
                for a in pipe_res.anchors[:top_k]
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
        "memory_backend": pipe_res.memory_backend,
        "recalled_sections": [a.section_path for a in pipe_res.anchors],
        "gold_sections": case.gold_sections,
        "answer_body": answer_body,
        "extracted_evidence_count": len(pipe_res.evidence_items),
    }
    if reused_from_stage is not None:
        details["reused_from_stage"] = reused_from_stage
    if pipe_res.round1_anchors and cfg.evidence_replan:
        r1_scores = evidence_recall_at_k(pipe_res.round1_anchors, case.gold_evidences, ks=(5,))
        metrics["replan_recovery"] = (
            1.0
            if pipe_res.replan_count > 0 and rec_scores["recall@5"] > r1_scores["recall@5"]
            else 0.0
        )
        details["round1_recall@5"] = r1_scores["recall@5"]
        if pipe_res.replan_reason:
            details["replan_reason"] = pipe_res.replan_reason

    elapsed = int((time.perf_counter() - started) * 1000) + extra_retrieval_ms
    return (
        CaseResult(
            case_id=case.case_id,
            arm=stage,
            completed=bool(answer_body.strip()),
            metrics=metrics,
            duration_ms=elapsed,
            tool_calls=pipe_res.tool_calls,
            successful_tool_calls=pipe_res.ok_calls,
            replan_count=pipe_res.replan_count,
            details=details,
        ),
        pipe_res,
        retrieval_ms,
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
    """Run strictly additive QASPER ablation keeping model, chunking, pipeline, and generator unified."""
    selected = list(stages or DEFAULT_ABLATION_STAGES)
    all_results: list[CaseResult] = []
    by_stage: dict[AblationStage, list[CaseResult]] = {s: [] for s in selected}

    with tempfile.TemporaryDirectory(prefix="ajisai_ablation_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for idx, case in enumerate(cases, start=1):
            replan_cache: tuple[EvidencePipelineResult, int] | None = None
            for stage in selected:
                if on_progress:
                    on_progress(f"[Ablation {idx}/{len(cases)}] stage={stage} paper={case.paper_id}")
                stage_settings = base_settings.model_copy(
                    update={"data_dir": tmp_root / f"{stage}_{idx}"}
                )
                try:
                    res, pipe_res, ret_ms = await _run_single_ablation_case(
                        stage=stage,
                        case=case,
                        llm=llm,
                        settings=stage_settings,
                        top_k=top_k,
                        powercontext_client=powercontext_client,
                        reused_retrieval=replan_cache if stage == "plus_extraction" else None,
                    )
                    if stage == "plus_replan":
                        replan_cache = (pipe_res, ret_ms)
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
            "controlled_variables": "same_model,same_section_anchors,same_core_pipeline,same_grounded_generator"
        },
    )
