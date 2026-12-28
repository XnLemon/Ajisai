"""Unified evidence retrieval, RRF fusion, reranking, replanning, and fact extraction pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Literal

from pydantic import BaseModel, Field

from ajisai.agent.policy import RetrievalPolicy
from ajisai.agent.state import EvidenceRecord, ResearchState
from ajisai.memory.local_index import LocalIndexStore
from ajisai.memory.powercontext_bridge import PowerContextBridge
from ajisai.models.agent import EvidenceItem
from ajisai.models.domain import SourceAnchor
from ajisai.prompts.agent import (
    ANCHOR_RERANK_SYSTEM_PROMPT,
    EVIDENCE_CHECK_SYSTEM_PROMPT,
    EVIDENCE_EXTRACTION_SYSTEM_PROMPT,
    QUERY_EXPANSION_SYSTEM_PROMPT,
    REPLAN_ACCEPTANCE_AUDIT_SYSTEM_PROMPT,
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


class ReplanAuditDecision(BaseModel):
    """Diff-only audit deciding whether a replan top-K proposal improves over round 1."""

    added_source_ids: list[str] = Field(default_factory=list)
    dropped_source_ids: list[str] = Field(default_factory=list)
    new_support: str = "none"
    lost_support: str = "none"
    accept: bool = False


class EvidenceExtractionResult(BaseModel):
    items: list[EvidenceItem] = Field(default_factory=list)


@dataclass
class EvidencePipelineConfig:
    """Declarative switches controlling each stage of the shared evidence pipeline."""

    top_k: int = 5
    pool_k: int = 10
    expand_queries: bool = False
    rerank: bool = False
    retrieval_prior_guard: bool = False
    evidence_replan: bool = False
    replan_acceptance_gate: bool = True
    conditional_expand: bool = False
    extract_evidence: bool = False
    use_memory_bridge: bool = False
    original_query_weight: float = 1.35
    decision_temperature: float = 0.0
    max_preview_chars: int = 1400
    trace_retrieval: bool = False

    @classmethod
    def from_policy(cls, policy: RetrievalPolicy, **overrides: Any) -> EvidencePipelineConfig:
        """Build a pipeline config from a RetrievalPolicy while preserving explicit ablation flags."""
        allowed = {f.name for f in fields(cls)}
        kwargs: dict[str, Any] = {
            "top_k": policy.top_k,
            "pool_k": policy.pool_k,
            "max_preview_chars": policy.max_preview_chars,
            "expand_queries": policy.expand_queries,
            "rerank": policy.rerank,
            "retrieval_prior_guard": policy.retrieval_prior_guard,
            "evidence_replan": policy.evidence_replan,
            "replan_acceptance_gate": policy.replan_acceptance_gate,
            "extract_evidence": policy.extract_evidence,
        }
        for key, value in overrides.items():
            if key in allowed:
                kwargs[key] = value
        return cls(**kwargs)


@dataclass
class EvidencePipelineResult:
    """Output of one retrieval/extraction pipeline execution."""

    anchors: list[SourceAnchor] = field(default_factory=list)
    round1_anchors: list[SourceAnchor] = field(default_factory=list)
    evidence_items: list[EvidenceItem] = field(default_factory=list)
    evidence_records: list[EvidenceRecord] = field(default_factory=list)
    prepared_context: str = ""
    memory_hits_text: str = ""
    memory_backend: str = "local_only"
    tool_calls: int = 0
    ok_calls: int = 0
    replan_count: int = 0
    replan_reason: str = ""
    replan_accepted: bool | None = None
    replan_new_support: str = ""
    replan_lost_support: str = ""
    stages: dict[str, list[SourceAnchor]] = field(default_factory=dict)
    queries: dict[str, list[str]] = field(default_factory=dict)

    def format_for_synthesis(self) -> str:
        """Render extracted structured facts (when present) ahead of verbatim source anchors."""
        sections: list[str] = []
        if self.prepared_context.strip() or self.memory_hits_text.strip():
            mem_parts = [
                part
                for part in (self.prepared_context.strip(), self.memory_hits_text.strip())
                if part
            ]
            sections.append("Scoped Memory:\n" + "\n".join(mem_parts))
        if self.evidence_items:
            sections.append(format_evidence_items(self.evidence_items))
        anchor_block = "\n\n".join(
            f"[{a.source_id}] (§{a.section_path}, p.{a.page_start})\n{a.text}" for a in self.anchors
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
    user_body = (
        f"Paper: {context_title}\nQuestion: {query}" if context_title else f"Question: {query}"
    )
    plan = await llm.structured_output(
        [
            ChatMessage(role="system", content=QUERY_EXPANSION_SYSTEM_PROMPT),
            ChatMessage(role="user", content=user_body),
        ],
        QueryProposal,
        temperature=temperature,
    )
    return [q.strip() for q in plan.queries if q.strip()][:2]


def apply_retrieval_prior_guard(
    ranked: list[SourceAnchor],
    orig_pool: list[SourceAnchor],
    *,
    top_k: int,
) -> list[SourceAnchor]:
    """Preserve the #1 upstream retrieval hit in slot `top_k` if LLM reranking dropped it."""
    if top_k < 3 or len(ranked) < top_k or not orig_pool:
        return list(ranked)
    top = list(ranked[:top_k])
    prior = orig_pool[0]
    if prior.source_id in {a.source_id for a in top}:
        return list(ranked)
    rest = [a for a in ranked[top_k:] if a.source_id != prior.source_id]
    return [*top[: top_k - 1], prior, top[top_k - 1], *rest]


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


def _normalize_audit_decision(
    decision: ReplanAuditDecision, added_ids: set[str]
) -> ReplanAuditDecision:
    """Never invent consent or accept unsupported citations from the auditor."""
    accept = (
        decision.accept
        and bool(decision.added_source_ids)
        and set(decision.added_source_ids) <= added_ids
        and not decision.dropped_source_ids
        and decision.lost_support.strip().lower().rstrip(".") in {"", "none"}
        and decision.new_support.strip().lower().rstrip(".") not in {"", "none"}
    )
    return decision.model_copy(update={"accept": accept})


async def audit_replan_acceptance(
    llm: LLMProvider,
    query: str,
    round1_top: list[SourceAnchor],
    proposed_top: list[SourceAnchor],
    *,
    context_title: str = "",
    temperature: float = 0.0,
    missing_info: str = "",
    max_preview_chars: int = 1400,
) -> ReplanAuditDecision:
    """Audit only the Added vs. Dropped passages of a proposed replan top-K set."""
    r1_ids = [a.source_id for a in round1_top]
    prop_ids = [a.source_id for a in proposed_top]
    r1_set = set(r1_ids)
    prop_set = set(prop_ids)
    if r1_set == prop_set:
        return ReplanAuditDecision(
            new_support="none (identical passage set)",
            lost_support="none",
            accept=False,
        )

    kept = [a for a in round1_top if a.source_id in prop_set]
    dropped = [a for a in round1_top if a.source_id not in prop_set]
    added = [a for a in proposed_top if a.source_id not in r1_set]

    def _fmt(items: list[SourceAnchor], limit: int) -> str:
        if not items:
            return "(none)"
        return "\n\n".join(f"[{a.source_id}] (§{a.section_path}): {a.text[:limit]}" for a in items)

    header = f"Paper: {context_title}\nQuestion: {query}" if context_title else f"Question: {query}"
    user_body = (
        f"{header}\n\n"
        f"Kept Passages (staying in top-K):\n{_fmt(kept, 500)}\n\n"
        f"Dropped Passages (leaving top-K):\n{_fmt(dropped, max_preview_chars)}\n\n"
        f"Added Passages (entering top-K):\n{_fmt(added, max_preview_chars)}"
    )
    decision = await llm.structured_output(
        [
            ChatMessage(role="system", content=REPLAN_ACCEPTANCE_AUDIT_SYSTEM_PROMPT),
            ChatMessage(role="user", content=user_body),
        ],
        ReplanAuditDecision,
        temperature=temperature,
    )
    return _normalize_audit_decision(decision, prop_set - r1_set)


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
        f"[{a.source_id}] (§{a.section_path}, p.{a.page_start})\n{a.text}" for a in anchors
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
    initial_pool: list[SourceAnchor] | None = None,
    planner_queries: list[str] | None = None,
    initial_ranking: list[str] | None = None,
) -> EvidencePipelineResult:
    """Execute the shared, configurable retrieval -> rerank -> replan -> extraction pipeline."""
    top_k = max(1, config.top_k)
    pool_k = max(config.pool_k, top_k * 2, 10)
    use_mem = config.use_memory_bridge and memory_bridge is not None and bool(scope_id)

    result = EvidencePipelineResult(tool_calls=1, ok_calls=1)

    async def _fetch_pool(
        extra_queries: list[str], extra_weights: list[float], limit: int
    ) -> list[SourceAnchor]:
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

    initial_queries = list(planner_queries or [])
    if initial_pool is None and config.expand_queries and not config.conditional_expand:
        initial_queries = await _propose_queries(
            llm,
            query,
            context_title=context_title,
            temperature=config.decision_temperature,
        )
        result.tool_calls += len(initial_queries)
        result.ok_calls += len(initial_queries)

    fetch_limit = pool_k if (config.rerank or config.evidence_replan) else top_k
    pool = (
        initial_pool[:fetch_limit]
        if initial_pool is not None
        else await _fetch_pool(initial_queries, [1.0] * len(initial_queries), fetch_limit)
    )

    state = ResearchState(objective=query)
    state.register_candidates([a.source_id for a in pool], round_idx=1)

    if config.trace_retrieval:
        result.queries["initial"] = [query, *initial_queries]
        result.stages["fts"] = await local_index.search_anchors_fts(
            project_id, query, kind=kind, doc_ids=doc_ids, limit=pool_k
        )
        result.stages["initial_pool"] = pool

    if config.conditional_expand:
        round1_top = pool[:top_k]
        result.round1_anchors = round1_top
        state.promote_accepted([a.source_id for a in round1_top], round_idx=1)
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
                state.register_candidates([a.source_id for a in pool2], round_idx=2)
                if config.trace_retrieval:
                    result.queries["replan"] = [query, *rewritten]
                    result.stages["second_pool"] = pool2
                candidate_pool = _merge_unique_anchors(pool2, round1_top, limit=pool_k + top_k)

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
            if initial_ranking is not None:
                # Paired replay fixes only the first ranking. Re-evaluate downstream decisions.
                by_id = {a.source_id: a for a in pool}
                round1_ranked = [by_id[sid] for sid in initial_ranking]
            else:
                round1_ranked = await _rerank_candidates(
                    llm,
                    query,
                    pool[:pool_k],
                    context_title=context_title,
                    temperature=config.decision_temperature,
                    max_preview_chars=config.max_preview_chars,
                )
            if config.retrieval_prior_guard:
                round1_ranked = apply_retrieval_prior_guard(round1_ranked, pool, top_k=top_k)
        else:
            round1_ranked = list(pool)

        round1_top = round1_ranked[:top_k]
        round1_ids = [a.source_id for a in round1_top]
        state.promote_accepted(round1_ids, round_idx=1)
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
                state.register_candidates([a.source_id for a in pool2], round_idx=2)
                if config.trace_retrieval:
                    result.queries["replan"] = [query, *rewritten]
                    result.stages["second_pool"] = pool2
                merged_pool = _merge_unique_anchors(pool2, round1_top, limit=pool_k + top_k)
                round1_set = set(round1_ids)
                has_unseen_beyond_top = any(a.source_id not in round1_set for a in pool2)
                if config.replan_acceptance_gate and not has_unseen_beyond_top:
                    # Short-circuit: round-2 returned zero passages outside round-1 top-K
                    result.replan_accepted = False
                    result.replan_new_support = "none (no unseen passages)"
                    result.replan_lost_support = "none"
                    state.stop_reason = "no_marginal_gain"
                    final_anchors = round1_top
                elif config.rerank and len(merged_pool) > 1:
                    ranked2 = await _rerank_candidates(
                        llm,
                        query,
                        merged_pool,
                        missing_info=result.replan_reason,
                        context_title=context_title,
                        temperature=config.decision_temperature,
                        max_preview_chars=config.max_preview_chars,
                    )
                    proposed = ranked2[:top_k]
                    if config.replan_acceptance_gate:
                        decision = await audit_replan_acceptance(
                            llm,
                            query,
                            round1_top,
                            proposed,
                            missing_info=result.replan_reason,
                            context_title=context_title,
                            temperature=config.decision_temperature,
                            max_preview_chars=config.max_preview_chars,
                        )
                        result.replan_accepted = decision.accept
                        result.replan_new_support = decision.new_support
                        result.replan_lost_support = decision.lost_support
                        chosen_ids = state.apply_replan_decision(
                            round1_ids,
                            [a.source_id for a in proposed],
                            accepted=decision.accept,
                            round_idx=2,
                        )
                        by_id = {a.source_id: a for a in (*merged_pool, *round1_top)}
                        final_anchors = [by_id[sid] for sid in chosen_ids if sid in by_id][:top_k]
                    else:
                        final_anchors = proposed
                        state.apply_replan_decision(
                            round1_ids,
                            [a.source_id for a in final_anchors],
                            accepted=True,
                            round_idx=2,
                        )
                else:
                    final_anchors = merged_pool[:top_k]

    if config.trace_retrieval:
        result.stages["round1_top"] = round1_top
        if result.replan_count:
            result.stages["merged"] = candidate_pool if config.conditional_expand else merged_pool
        result.stages["final"] = final_anchors
    result.anchors = final_anchors
    result.evidence_records = state.evidence
    if config.extract_evidence and final_anchors:
        result.evidence_items = await extract_evidence_items(
            llm=llm,
            query=query,
            anchors=final_anchors,
            context_title=context_title,
            temperature=config.decision_temperature,
        )

    return result
