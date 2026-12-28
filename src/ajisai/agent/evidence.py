"""Unified evidence retrieval, RRF fusion, reranking, replanning, and fact extraction pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from ajisai.memory.local_index import LocalIndexStore
from ajisai.memory.powercontext_bridge import PowerContextBridge
from ajisai.models.agent import EvidenceItem
from ajisai.models.domain import SourceAnchor
from ajisai.prompts.agent import (
    ANCHOR_RERANK_SYSTEM_PROMPT,
    EVIDENCE_CHECK_SYSTEM_PROMPT,
    EVIDENCE_EXTRACTION_SYSTEM_PROMPT,
    QUERY_EXPANSION_SYSTEM_PROMPT,
)
from ajisai.providers.base import ChatMessage, LLMProvider


class QueryProposal(BaseModel):
    queries: list[str] = Field(default_factory=list)


class EvidenceCheck(BaseModel):
    sufficient: bool = False
    missing_info: str = ""
    rewritten_queries: list[str] = Field(default_factory=list)


class AnchorRerank(BaseModel):
    ranked_source_ids: list[str] = Field(default_factory=list)


class EvidenceExtractionResult(BaseModel):
    items: list[EvidenceItem] = Field(default_factory=list)


@dataclass
class EvidencePipelineConfig:
    """Declarative switches controlling each stage of the shared evidence pipeline."""

    top_k: int = 5
    pool_k: int = 10
    expand_queries: bool = False
    rerank: bool = False
    evidence_replan: bool = False
    conditional_expand: bool = False
    extract_evidence: bool = False
    use_memory_bridge: bool = False
    original_query_weight: float = 1.35
    decision_temperature: float = 0.0
    max_preview_chars: int = 1400
    trace_retrieval: bool = False


@dataclass
class EvidencePipelineResult:
    """Output of one retrieval/extraction pipeline execution."""

    anchors: list[SourceAnchor] = field(default_factory=list)
    round1_anchors: list[SourceAnchor] = field(default_factory=list)
    evidence_items: list[EvidenceItem] = field(default_factory=list)
    prepared_context: str = ""
    memory_hits_text: str = ""
    memory_backend: str = "local_only"
    tool_calls: int = 0
    ok_calls: int = 0
    replan_count: int = 0
    replan_reason: str = ""
    stages: dict[str, list[SourceAnchor]] = field(default_factory=dict)
    queries: dict[str, list[str]] = field(default_factory=dict)

    def format_for_synthesis(self) -> str:
        """Render extracted structured facts (when present) ahead of verbatim source anchors."""
        sections: list[str] = []
        if self.prepared_context.strip() or self.memory_hits_text.strip():
            mem_parts = [
                part for part in (self.prepared_context.strip(), self.memory_hits_text.strip()) if part
            ]
            sections.append("Scoped Memory:\n" + "\n".join(mem_parts))
        if self.evidence_items:
            sections.append(format_evidence_items(self.evidence_items))
        anchor_block = "\n\n".join(
            f"[{a.source_id}] (§{a.section_path}, p.{a.page_start})\n{a.text}"
            for a in self.anchors
        )
        sections.append(f"Anchors:\n{anchor_block or '(none)'}")
        return "\n\n".join(sections)


def format_evidence_items(items: list[EvidenceItem]) -> str:
    """Format validated EvidenceItem records concisely for synthesis prompts."""
    lines = ["Extracted Evidence Facts:"]
    for item in items:
        extras: list[str] = []
        if item.qualifier.strip():
            extras.append(f"condition: {item.qualifier.strip()}")
        if item.quote.strip():
            extras.append(f'quote: "{item.quote.strip()[:180]}"')
        suffix = f" ({'; '.join(extras)})" if extras else ""
        lines.append(f"- [{item.source_id}] {item.extracted_fact.strip()}{suffix}")
    return "\n".join(lines)


async def _propose_queries(
    llm: LLMProvider,
    query: str,
    *,
    context_title: str = "",
    temperature: float = 0.0,
) -> list[str]:
    user_body = f"Paper: {context_title}\nQuestion: {query}" if context_title else f"Question: {query}"
    plan = await llm.structured_output(
        [
            ChatMessage(role="system", content=QUERY_EXPANSION_SYSTEM_PROMPT),
            ChatMessage(role="user", content=user_body),
        ],
        QueryProposal,
        temperature=temperature,
    )
    return [q.strip() for q in plan.queries if q.strip()][:2]


def _merge_unique_anchors(
    primary: list[SourceAnchor],
    secondary: list[SourceAnchor],
    limit: int,
) -> list[SourceAnchor]:
    """Combine primary anchors with unseen secondary anchors up to `limit`."""
    merged: list[SourceAnchor] = []
    seen: set[str] = set()
    for anchor in (*primary, *secondary):
        if anchor.source_id in seen:
            continue
        seen.add(anchor.source_id)
        merged.append(anchor)
        if len(merged) >= limit:
            break
    return merged


async def _rerank_candidates(
    llm: LLMProvider,
    query: str,
    candidates: list[SourceAnchor],
    *,
    context_title: str = "",
    temperature: float = 0.0,
    missing_info: str = "",
    max_preview_chars: int = 1400,
) -> list[SourceAnchor]:
    if len(candidates) <= 1:
        return list(candidates)
    preview = "\n\n".join(
        f"[{a.source_id}] (§{a.section_path}): {a.text[:max_preview_chars]}" for a in candidates
    )
    header = f"Paper: {context_title}\nQuestion: {query}" if context_title else f"Question: {query}"
    if missing_info:
        header += f"\nEvidence gap from the first pass: {missing_info}"
    reranked = await llm.structured_output(
        [
            ChatMessage(role="system", content=ANCHOR_RERANK_SYSTEM_PROMPT),
            ChatMessage(role="user", content=f"{header}\n\nCandidates:\n{preview}"),
        ],
        AnchorRerank,
        temperature=temperature,
    )
    by_id = {a.source_id: a for a in candidates}
    seen: set[str] = set()
    ordered: list[SourceAnchor] = []
    for sid in reranked.ranked_source_ids:
        if sid in by_id and sid not in seen:
            ordered.append(by_id[sid])
            seen.add(sid)
    for anchor in candidates:
        if anchor.source_id not in seen:
            ordered.append(anchor)
    return ordered


async def _check_evidence_sufficiency(
    llm: LLMProvider,
    query: str,
    anchors: list[SourceAnchor],
    *,
    context_title: str = "",
    temperature: float = 0.0,
    max_preview_chars: int = 1400,
) -> EvidenceCheck:
    preview = "\n\n".join(
        f"[{a.source_id}] (§{a.section_path}): {a.text[:max_preview_chars]}" for a in anchors
    )
    header = f"Paper: {context_title}\nQuestion: {query}" if context_title else f"Question: {query}"
    return await llm.structured_output(
        [
            ChatMessage(role="system", content=EVIDENCE_CHECK_SYSTEM_PROMPT),
            ChatMessage(role="user", content=f"{header}\n\nPassages:\n{preview or '(none)'}"),
        ],
        EvidenceCheck,
        temperature=temperature,
    )


async def extract_evidence_items(
    *,
    llm: LLMProvider,
    query: str,
    anchors: list[SourceAnchor],
    context_title: str = "",
    temperature: float = 0.0,
) -> list[EvidenceItem]:
    """Extract structured, source-bound facts from retrieved anchors before synthesis."""
    if not anchors:
        return []
    valid_ids = {a.source_id for a in anchors}
    anchor_block = "\n\n".join(
        f"[{a.source_id}] (§{a.section_path}, p.{a.page_start})\n{a.text}"
        for a in anchors
    )
    header = f"Paper: {context_title}\nQuestion: {query}" if context_title else f"Question: {query}"
    extracted = await llm.structured_output(
        [
            ChatMessage(role="system", content=EVIDENCE_EXTRACTION_SYSTEM_PROMPT),
            ChatMessage(role="user", content=f"{header}\n\nAnchors:\n{anchor_block}"),
        ],
        EvidenceExtractionResult,
        temperature=temperature,
    )
    return [
        item
        for item in extracted.items
        if item.source_id in valid_ids and item.extracted_fact.strip()
    ][:5]


async def retrieve_and_extract_evidence(
    *,
    query: str,
    project_id: str,
    local_index: LocalIndexStore,
    llm: LLMProvider,
    config: EvidencePipelineConfig,
    context_title: str = "",
    kind: Literal["paper", "draft"] | None = "paper",
    doc_ids: list[str] | None = None,
    memory_bridge: PowerContextBridge | None = None,
    scope_id: str | None = None,
) -> EvidencePipelineResult:
    """Execute the shared, configurable retrieval -> rerank -> replan -> extraction pipeline."""
    top_k = max(1, config.top_k)
    pool_k = max(config.pool_k, top_k * 2, 10)
    use_mem = config.use_memory_bridge and memory_bridge is not None and bool(scope_id)

    result = EvidencePipelineResult(tool_calls=1, ok_calls=1)

    async def _fetch_pool(extra_queries: list[str], extra_weights: list[float], limit: int) -> list[SourceAnchor]:
        if use_mem:
            assert memory_bridge is not None and scope_id is not None
            bundle = await memory_bridge.recall(
                project_id,
                scope_id,
                query,
                kind=kind,
                doc_ids=doc_ids,
                limit=limit,
                extra_queries=extra_queries or None,
            )
            result.memory_backend = bundle.backend
            result.prepared_context = bundle.prepared_context
            result.memory_hits_text = "\n".join(h.text for h in bundle.memory_hits[:4])
            return bundle.anchors
        if extra_queries:
            return await local_index.search_anchors_multi_rrf(
                project_id,
                [query, *extra_queries],
                kind=kind,
                doc_ids=doc_ids,
                limit=limit,
                per_query_limit=pool_k,
                query_weights=[config.original_query_weight, *extra_weights],
            )
        return await local_index.search_anchors_fts(
            project_id, query, kind=kind, doc_ids=doc_ids, limit=limit
        )

    initial_queries: list[str] = []
    if config.expand_queries and not config.conditional_expand:
        initial_queries = await _propose_queries(
            llm,
            query,
            context_title=context_title,
            temperature=config.decision_temperature,
        )
        result.tool_calls += len(initial_queries)
        result.ok_calls += len(initial_queries)

    fetch_limit = pool_k if (config.rerank or config.evidence_replan) else top_k
    pool = await _fetch_pool(initial_queries, [1.0] * len(initial_queries), fetch_limit)

    if config.trace_retrieval:
        result.queries["initial"] = [query, *initial_queries]
        result.stages["fts"] = await local_index.search_anchors_fts(
            project_id, query, kind=kind, doc_ids=doc_ids, limit=pool_k
        )
        result.stages["initial_pool"] = pool

    if config.conditional_expand:
        round1_top = pool[:top_k]
        result.round1_anchors = round1_top
        candidate_pool = pool[:pool_k]

        if config.evidence_replan:
            check = await _check_evidence_sufficiency(
                llm,
                query,
                round1_top,
                context_title=context_title,
                temperature=config.decision_temperature,
                max_preview_chars=config.max_preview_chars,
            )
            rewritten = [q.strip() for q in check.rewritten_queries if q.strip()][:2]
            if not check.sufficient and rewritten:
                result.replan_count = 1
                result.replan_reason = check.missing_info.strip()
                result.tool_calls += len(rewritten)
                result.ok_calls += len(rewritten)
                pool2 = await _fetch_pool(rewritten, [1.15] * len(rewritten), pool_k)
                if config.trace_retrieval:
                    result.queries["replan"] = [query, *rewritten]
                    result.stages["second_pool"] = pool2
                candidate_pool = _merge_unique_anchors(
                    pool2, round1_top, limit=pool_k + top_k
                )

        if config.rerank and len(candidate_pool) > 1:
            ranked = await _rerank_candidates(
                llm,
                query,
                candidate_pool,
                missing_info=result.replan_reason,
                context_title=context_title,
                temperature=config.decision_temperature,
                max_preview_chars=config.max_preview_chars,
            )
            final_anchors = ranked[:top_k]
        else:
            final_anchors = candidate_pool[:top_k]
    else:
        if config.rerank and len(pool) > 1:
            round1_ranked = await _rerank_candidates(
                llm,
                query,
                pool[:pool_k],
                context_title=context_title,
                temperature=config.decision_temperature,
                max_preview_chars=config.max_preview_chars,
            )
        else:
            round1_ranked = list(pool)

        round1_top = round1_ranked[:top_k]
        result.round1_anchors = round1_top
        final_anchors = round1_top

        if config.evidence_replan:
            check = await _check_evidence_sufficiency(
                llm,
                query,
                round1_top,
                context_title=context_title,
                temperature=config.decision_temperature,
                max_preview_chars=config.max_preview_chars,
            )
            seen_q = {q.lower() for q in initial_queries}
            rewritten = [
                q.strip()
                for q in check.rewritten_queries
                if q.strip() and q.strip().lower() not in seen_q
            ][:2]
            if not check.sufficient and rewritten:
                result.replan_count = 1
                result.replan_reason = check.missing_info.strip()
                result.tool_calls += len(rewritten)
                result.ok_calls += len(rewritten)
                pool2 = await _fetch_pool(rewritten, [1.15] * len(rewritten), pool_k)
                if config.trace_retrieval:
                    result.queries["replan"] = [query, *rewritten]
                    result.stages["second_pool"] = pool2
                merged_pool = _merge_unique_anchors(
                    pool2, round1_top, limit=pool_k + top_k
                )
                if config.rerank and len(merged_pool) > 1:
                    ranked2 = await _rerank_candidates(
                        llm,
                        query,
                        merged_pool,
                        missing_info=result.replan_reason,
                        context_title=context_title,
                        temperature=config.decision_temperature,
                        max_preview_chars=config.max_preview_chars,
                    )
                else:
                    ranked2 = merged_pool
                final_anchors = ranked2[:top_k]

    if config.trace_retrieval:
        result.stages["round1_top"] = round1_top
        if result.replan_count:
            result.stages["merged"] = candidate_pool if config.conditional_expand else merged_pool
        result.stages["final"] = final_anchors
    result.anchors = final_anchors
    if config.extract_evidence and final_anchors:
        result.evidence_items = await extract_evidence_items(
            llm=llm,
            query=query,
            anchors=final_anchors,
            context_title=context_title,
            temperature=config.decision_temperature,
        )

    return result
