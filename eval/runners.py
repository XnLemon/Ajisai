"""Fair 3-way system arm runners sharing identical LLM, parser, search, and storage primitives.

- `naive_rag`:      Single-pass flat retrieval & free-form answer generation (no planning, no replanning, no anchor verification).
- `fixed_pipeline`: Deterministic single-round search -> ingest -> recall -> summarize pipeline (no autonomous planning/replan).
- `ajisai_agent`:   Full Ajisai Core autonomous planning, controlled tools, PowerContext/section-aware index, replanning, and deterministic citation verification.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field

from ajisai.agent.evidence import (
    EvidencePipelineConfig,
    retrieve_and_extract_evidence,
)
from ajisai.agent.evidence import (
    QueryProposal as _QueryProposal,
)
from ajisai.agent.policy import route_retrieval_policy
from ajisai.config import Settings
from ajisai.ingestion.parser import build_source_anchors, parse_text
from ajisai.memory.local_index import LocalIndexStore
from ajisai.models.agent import ResearchTaskRequest
from ajisai.models.domain import PaperRecord, ResolvedCitation, SourceAnchor
from ajisai.providers.base import ChatMessage, LLMProvider
from ajisai.service import AjisaiService
from ajisai.tools.academic_clients import AcademicSearchAggregator
from ajisai.tools.registry import ToolContext, ToolRegistry

_CITE_ID_RE = re.compile(r"\[cite:([^\]]+)\]")
_CHUNK_CITE_RE = re.compile(
    r"\[(?:chunks?\s+\d+(?:\s*[,;–—-]\s*(?:chunks?\s+)?\d+)*|\d+)\]",
    re.IGNORECASE,
)
_BRACKET_CITE_RE = re.compile(r"\[([^\[\]]{3,80})\]")


class CachedAcademicSearchAggregator(AcademicSearchAggregator):
    """Disk-backed cache for clean (zero-warning) eval search and reference lookups."""

    def __init__(
        self,
        delegate: AcademicSearchAggregator,
        *,
        cache_path: str | Path = Path("eval/.cache/search_cache.json"),
    ) -> None:
        self._delegate = delegate
        self._cache_path = Path(cache_path)
        self._data: dict[str, list[dict]] = {}
        if self._cache_path.exists():
            try:
                loaded = json.loads(self._cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._data = loaded
            except Exception:
                self._data = {}

    @property
    def provider_warning_counts(self) -> dict[str, int]:  # type: ignore[override]
        return self._delegate.provider_warning_counts

    def reset_provider_stats(self) -> None:
        self._delegate.reset_provider_stats()

    def _save(self) -> None:
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache_path.write_text(
            json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @staticmethod
    def _key(op: str, value: str, max_results: int, providers: list[str] | None = None) -> str:
        prov = ",".join(sorted(providers)) if providers else "default"
        return f"{op}|{prov}|{max_results}|{value.strip().lower()}"

    async def search(
        self,
        query: str,
        *,
        max_results: int = 8,
        providers: list[str] | None = None,
    ) -> tuple[list[PaperRecord], list[str]]:
        key = self._key("search", query, max_results, providers)
        if key in self._data:
            return [PaperRecord.model_validate(item) for item in self._data[key]], []
        papers, warnings = await self._delegate.search(
            query, max_results=max_results, providers=providers
        )
        # Never cache degraded/rate-limited responses so reruns remain clean and reproducible.
        if not warnings and papers:
            self._data[key] = [p.model_dump(mode="json") for p in papers]
            self._save()
        return papers, warnings

    async def get_details(self, paper_id: str) -> PaperRecord | None:
        return await self._delegate.get_details(paper_id)

    async def get_references(
        self, paper: PaperRecord, *, max_results: int = 8
    ) -> tuple[list[PaperRecord], list[str]]:
        seed_key = paper.openalex_id or paper.doi or paper.paper_id
        key = self._key("refs", seed_key, max_results)
        if key in self._data:
            return [PaperRecord.model_validate(item) for item in self._data[key]], []
        refs, warnings = await self._delegate.get_references(paper, max_results=max_results)
        if not warnings and refs:
            self._data[key] = [p.model_dump(mode="json") for p in refs]
            self._save()
        return refs, warnings


class _ReplanQueries(BaseModel):
    sufficient: bool = False
    rewritten_queries: list[str] = Field(default_factory=list)


class _GroundedAnswer(BaseModel):
    answer: str
    citation_ids: list[str] = Field(default_factory=list)
    unanswerable: bool = False


GROUNDED_QA_SYSTEM_PROMPT = (
    "Answer the research question directly and concisely strictly from the provided evidence. "
    "Prefer short factual answers (e.g., exact system, dataset, or metric names). "
    "If the evidence states an explicit alternative or negation (e.g., manual annotators were hired "
    "instead of a platform), state that clearly instead of claiming the information is missing. "
    "Populate `citation_ids` with exact `source_id` strings and cite inline as `[cite:<source_id>]`."
)

GROUNDED_QA_ABSTAIN_SYSTEM_PROMPT = (
    GROUNDED_QA_SYSTEM_PROMPT
    + " If the provided evidence genuinely does not contain the answer, set `unanswerable=true` "
    "and state briefly that the paper does not report this information instead of fabricating details."
)

_ABSTENTION_PHRASES = (
    "unanswerable",
    "not specified",
    "does not specify",
    "does not mention",
    "not mentioned",
    "not stated",
    "cannot be determined",
    "no information",
    "not reported",
    "does not report",
)


def _is_abstention_text(text: str) -> bool:
    low = text.lower()
    return any(phrase in low for phrase in _ABSTENTION_PHRASES)


@dataclass
class PaperSearchOutcome:
    """Output of a CiteME-style paper discovery run under one arm."""

    ranked_papers: list[PaperRecord]
    tool_calls: int = 0
    successful_tool_calls: int = 0
    replan_count: int = 0
    round1_papers: list[PaperRecord] = field(default_factory=list)
    duration_ms: int = 0


@dataclass
class SynthesisOutcome:
    """Output of a QASPER / ScholarQA-CS synthesis run under one arm."""

    answer_text: str
    answer_body: str | None = None
    recalled_anchors: list[SourceAnchor] = field(default_factory=list)
    citations: list[ResolvedCitation] = field(default_factory=list)
    tool_calls: int = 0
    successful_tool_calls: int = 0
    replan_count: int = 0
    duration_ms: int = 0
    completed: bool = True
    error: str | None = None
    round1_anchors: list[SourceAnchor] = field(default_factory=list)
    replan_reason: str = ""
    extracted_evidence_count: int = 0
    retrieval_stages: dict[str, list[SourceAnchor]] = field(default_factory=dict)
    retrieval_queries: dict[str, list[str]] = field(default_factory=dict)
    predicted_unanswerable: bool = False


def _flat_chunk_text(text: str, *, chunk_chars: int = 1200) -> list[str]:
    """Naive fixed-window chunker (ignores section hierarchy, used by `naive_rag` baseline)."""
    clean = text.strip()
    if not clean:
        return []
    return [clean[i : i + chunk_chars].strip() for i in range(0, len(clean), chunk_chars) if clean[i : i + chunk_chars].strip()]


def _extract_excerpt_keywords(excerpt: str, *, max_terms: int = 8) -> str:
    """Simple lexical heuristic query for naive / fixed baselines without LLM query planning."""
    cleaned = re.sub(r"\[CITATION\]", " ", excerpt, flags=re.IGNORECASE)
    stop = {
        "the", "and", "for", "with", "that", "this", "from", "have", "were", "their",
        "they", "such", "which", "these", "also", "been", "into", "more", "than", "used",
        "using", "show", "shown", "work", "paper", "method", "approach", "model", "models",
    }
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9-]{3,}", cleaned) if w.lower() not in stop]
    uniq = list(dict.fromkeys(words))[:max_terms]
    return " ".join(uniq) if uniq else cleaned[:100].strip()


# ---------------------------------------------------------------------------
# 1. CiteME Runners (Excerpt with [CITATION] -> Ranked Candidate Papers)
# ---------------------------------------------------------------------------


async def run_citeme_naive_rag(
    *,
    excerpt: str,
    search: AcademicSearchAggregator,
    max_results: int = 5,
) -> PaperSearchOutcome:
    """Baseline 1: single raw-keyword arXiv-only search, no planning or deduplicated RRF."""
    started = time.perf_counter()
    query = _extract_excerpt_keywords(excerpt, max_terms=6)
    papers, warnings = await search.search(query, max_results=max_results, providers=["arxiv"])
    if warnings and not papers:
        raise RuntimeError("; ".join(warnings))
    ok = 1
    elapsed = int((time.perf_counter() - started) * 1000)
    return PaperSearchOutcome(
        ranked_papers=papers,
        round1_papers=papers,
        tool_calls=1,
        successful_tool_calls=ok,
        replan_count=0,
        duration_ms=elapsed,
    )


async def run_citeme_fixed_pipeline(
    *,
    excerpt: str,
    llm: LLMProvider,
    search: AcademicSearchAggregator,
    max_results: int = 5,
) -> PaperSearchOutcome:
    """Baseline 2: fixed 1-shot LLM query -> single federated search (no evaluation or replan)."""
    started = time.perf_counter()
    proposed = await llm.structured_output(
        [
            ChatMessage(
                role="system",
                content=(
                    "Generate 1 concise 4-8 keyword English academic search query to identify "
                    "the paper referenced by [CITATION] in the excerpt."
                ),
            ),
            ChatMessage(role="user", content=f"Excerpt:\n{excerpt}"),
        ],
        _QueryProposal,
    )
    query = proposed.queries[0] if proposed.queries else _extract_excerpt_keywords(excerpt)

    try:
        papers, _ = await search.search(query, max_results=max_results)
        ok = 1
    except Exception:
        papers, ok = [], 0
    elapsed = int((time.perf_counter() - started) * 1000)
    return PaperSearchOutcome(
        ranked_papers=papers,
        round1_papers=papers,
        tool_calls=1,
        successful_tool_calls=ok,
        replan_count=0,
        duration_ms=elapsed,
    )


async def run_citeme_ajisai_agent(
    *,
    excerpt: str,
    llm: LLMProvider,
    search: AcademicSearchAggregator,
    max_results: int = 5,
) -> PaperSearchOutcome:
    """Ajisai Agent: multi-query decomposition -> federated RRF -> self-evaluation -> replan + rerank."""
    started = time.perf_counter()
    tool_calls = 0
    ok_calls = 0
    replan_count = 0

    plan = await llm.structured_output(
        [
            ChatMessage(
                role="system",
                content=(
                    "You are an academic citation detective. Given an excerpt containing [CITATION], "
                    "propose 2 distinct concise 4-8 keyword English search queries (method/system name + task terms) "
                    "to retrieve the exact cited paper from arXiv and OpenAlex."
                ),
            ),
            ChatMessage(role="user", content=f"Excerpt:\n{excerpt}"),
        ],
        _QueryProposal,
    )
    queries = [q.strip() for q in plan.queries if q.strip()][:2] or [
        _extract_excerpt_keywords(excerpt)
    ]

    seen: dict[str, PaperRecord] = {}
    for q in queries:
        tool_calls += 1
        try:
            papers, _ = await search.search(q, max_results=max_results)
            ok_calls += 1
            for p in papers:
                seen.setdefault(p.paper_id, p)
        except Exception:
            pass
    round1_list = list(seen.values())

    # Self-evaluate top candidates against excerpt; replan with rewritten query if uncertain
    cand_preview = "\n".join(
        f"- {p.paper_id}: {p.title} ({p.year}) — {p.abstract[:180]}"
        for p in round1_list[:6]
    )
    eval_res = await llm.structured_output(
        [
            ChatMessage(
                role="system",
                content=(
                    "Check whether any candidate paper clearly matches the [CITATION] claim in the excerpt. "
                    "If not, set sufficient=false and provide 1-2 sharper 4-8 keyword rewritten queries."
                ),
            ),
            ChatMessage(
                role="user",
                content=f"Excerpt:\n{excerpt}\n\nCandidates:\n{cand_preview or '(none)'}",
            ),
        ],
        _ReplanQueries,
    )

    if not eval_res.sufficient and (eval_res.rewritten_queries or round1_list):
        replan_count = 1
        for rq in eval_res.rewritten_queries[:2]:
            tool_calls += 1
            try:
                more, _ = await search.search(rq.strip(), max_results=max_results)
                ok_calls += 1
                for p in more:
                    seen.setdefault(p.paper_id, p)
            except Exception:
                pass
        # Citation-backward tracing recovers foundational papers cited by follow-ups
        for seed in round1_list[:2]:
            tool_calls += 1
            try:
                refs, ref_warns = await search.get_references(seed, max_results=max_results)
                if not ref_warns or refs:
                    ok_calls += 1
                for p in refs:
                    seen.setdefault(p.paper_id, p)
            except Exception:
                pass

    all_candidates = list(seen.values())
    if len(all_candidates) > 1:
        # Final relevance reranking of candidates against excerpt
        class _RankOrder(BaseModel):
            ranked_paper_ids: list[str] = Field(default_factory=list)

        full_preview = "\n".join(
            f"- {p.paper_id}: {p.title} ({p.year}) — {p.abstract[:220]}"
            for p in all_candidates[:12]
        )
        ranked = await llm.structured_output(
            [
                ChatMessage(
                    role="system",
                    content=(
                        "Rank the candidate papers from most likely to least likely to be the exact "
                        "source cited at [CITATION] in the excerpt. Return exact `paper_id` strings."
                    ),
                ),
                ChatMessage(
                    role="user",
                    content=f"Excerpt:\n{excerpt}\n\nCandidates:\n{full_preview}",
                ),
            ],
            _RankOrder,
        )
        by_id = {p.paper_id: p for p in all_candidates}
        ordered = [by_id[pid] for pid in ranked.ranked_paper_ids if pid in by_id]
        remaining = [p for p in all_candidates if p.paper_id not in set(ranked.ranked_paper_ids)]
        all_candidates = [*ordered, *remaining]

    elapsed = int((time.perf_counter() - started) * 1000)
    return PaperSearchOutcome(
        ranked_papers=all_candidates[:max_results],
        round1_papers=round1_list[:max_results],
        tool_calls=tool_calls,
        successful_tool_calls=ok_calls,
        replan_count=replan_count,
        duration_ms=elapsed,
    )


# ---------------------------------------------------------------------------
# 2. QASPER Runners (Full-Text Paper QA + Evidence Grounding)
# ---------------------------------------------------------------------------


async def run_qasper_arm(
    *,
    arm: str,
    paper_id: str,
    paper_title: str,
    sections: list[tuple[str, list[str]]],
    question: str,
    llm: LLMProvider,
    settings: Settings,
    top_k: int = 5,
    pool_k: int | None = None,
    conditional_expand: bool = False,
    evidence_replan: bool = True,
    replan_acceptance_gate: bool = True,
    retrieval_prior_guard: bool = True,
    extract_evidence: bool | None = None,
    allow_unanswerable: bool = False,
) -> SynthesisOutcome:
    """Compare flat naive_rag vs fixed_pipeline vs ajisai_agent over one full-text CS paper."""
    started = time.perf_counter()
    store = LocalIndexStore(settings.db_path)
    await store.init()

    from ajisai.models.domain import Project

    proj = Project(
        project_id=f"qasper_{arm}_{paper_id[:8]}",
        title=paper_title,
        scope_id=f"eval:qasper:{arm}:{paper_id}",
    )
    await store.create_project(proj)

    # Naive RAG uses flat character-window chunking without section awareness;
    # Fixed Pipeline and Ajisai use Ajisai's section-aware parser & anchor index.
    if arm == "naive_rag":
        flat_raw = "\n\n".join(
            f"{sec}\n" + "\n\n".join(paras) for sec, paras in sections
        )
        anchors: list[SourceAnchor] = []
        for idx, piece in enumerate(_flat_chunk_text(flat_raw, chunk_chars=1200)):
            anchors.append(
                SourceAnchor(
                    source_id=f"naive:{paper_id}:c{idx:04d}",
                    project_id=proj.project_id,
                    scope_id=proj.scope_id,
                    kind="paper",
                    doc_id=paper_id,
                    doc_title=paper_title,
                    section_path="FlatChunk",
                    page_start=1,
                    page_end=1,
                    chunk_index=idx,
                    text=piece,
                    excerpt=piece[:200],
                    content_sha256=f"{idx:08x}",
                )
            )
    else:
        md_text = f"# {paper_title}\n\n" + "\n\n".join(
            f"## {sec}\n\n" + "\n\n".join(paras) for sec, paras in sections if paras
        )
        parsed = parse_text(md_text, title=paper_title, max_chunk_chars=1400)
        anchors = build_source_anchors(
            parsed,
            project_id=proj.project_id,
            scope_id=proj.scope_id,
            kind="paper",
            doc_id=paper_id,
            doc_title=paper_title,
        )

    await store.upsert_anchors(anchors)
    tool_calls = 1
    ok_calls = 1
    replan_count = 0
    replan_reason = ""
    round1_top: list[SourceAnchor] = []
    extracted_count = 0
    synthesis_context = ""

    if arm == "ajisai_agent":
        policy = route_retrieval_policy(
            question,
            multi_paper=False,
            top_k=top_k,
            retrieval_prior_guard=retrieval_prior_guard,
            explicit_extract=extract_evidence,
            pool_k_override=pool_k,
            evidence_replan=evidence_replan,
            replan_acceptance_gate=replan_acceptance_gate,
        )
        pipe_res = await retrieve_and_extract_evidence(
            query=question,
            project_id=proj.project_id,
            local_index=store,
            llm=llm,
            context_title=paper_title,
            kind="paper",
            config=EvidencePipelineConfig.from_policy(
                policy,
                conditional_expand=conditional_expand,
                trace_retrieval=True,
                decision_temperature=0.0,
            ),
        )
        recalled = pipe_res.anchors
        round1_top = pipe_res.round1_anchors
        tool_calls = pipe_res.tool_calls
        ok_calls = pipe_res.ok_calls
        replan_count = pipe_res.replan_count
        replan_reason = pipe_res.replan_reason
        extracted_count = len(pipe_res.evidence_items)
        synthesis_context = pipe_res.format_for_synthesis()
    else:
        recalled = await store.search_anchors_fts(
            proj.project_id, question, kind="paper", limit=top_k
        )
        if arm != "naive_rag":
            evidence_block = "\n\n".join(
                f"[{a.source_id}] (§{a.section_path}, p.{a.page_start})\n{a.text}"
                for a in recalled
            )
            synthesis_context = f"Anchors:\n{evidence_block}"

    predicted_unanswerable = False
    if arm == "naive_rag":
        flat_block = "\n\n".join(
            f"[Chunk {idx + 1}]\n{a.text}" for idx, a in enumerate(recalled)
        )
        naive_sys = "Answer the research question concisely based on the excerpts. Cite sources in brackets."
        if allow_unanswerable:
            naive_sys += " If the excerpts do not contain the answer, state clearly that it is not reported."
        resp = await llm.chat(
            [
                ChatMessage(role="system", content=naive_sys),
                ChatMessage(
                    role="user",
                    content=f"Question: {question}\n\nExcerpts:\n{flat_block}",
                ),
            ],
            temperature=0.0,
        )
        raw_cites = _BRACKET_CITE_RE.findall(resp.content)
        citations = await store.resolve_citations(raw_cites)
        answer_text = resp.content
        # Remove only reference markers, preserving bracketed scientific content.
        answer_body = _CHUNK_CITE_RE.sub(" ", answer_text).strip()
        if allow_unanswerable:
            predicted_unanswerable = _is_abstention_text(answer_body)
    else:
        sys_prompt = GROUNDED_QA_ABSTAIN_SYSTEM_PROMPT if allow_unanswerable else GROUNDED_QA_SYSTEM_PROMPT
        structured = await llm.structured_output(
            [
                ChatMessage(role="system", content=sys_prompt),
                ChatMessage(
                    role="user",
                    content=f"Paper: {paper_title}\nQuestion: {question}\n\n{synthesis_context}",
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
        if allow_unanswerable:
            predicted_unanswerable = bool(structured.unanswerable) or _is_abstention_text(answer_body)

    elapsed = int((time.perf_counter() - started) * 1000)
    return SynthesisOutcome(
        answer_text=answer_text,
        answer_body=answer_body,
        recalled_anchors=recalled,
        citations=citations,
        tool_calls=tool_calls,
        successful_tool_calls=ok_calls,
        replan_count=replan_count,
        duration_ms=elapsed,
        round1_anchors=round1_top,
        replan_reason=replan_reason,
        extracted_evidence_count=extracted_count,
        retrieval_stages=pipe_res.stages if arm == "ajisai_agent" else {},
        retrieval_queries=pipe_res.queries if arm == "ajisai_agent" else {},
        predicted_unanswerable=predicted_unanswerable,
    )


# ---------------------------------------------------------------------------
# 3. ScholarQA-CS End-to-End 3-Way Runners
# ---------------------------------------------------------------------------


async def run_scholarqa_arm(
    *,
    arm: str,
    question: str,
    service: AjisaiService,
    max_papers: int = 3,
) -> SynthesisOutcome:
    """Run one ScholarQA-CS research synthesis question under `naive_rag`, `fixed_pipeline`, or `ajisai_agent`."""
    started = time.perf_counter()
    project = await service.create_project(
        title=f"ScholarQA ({arm})",
        description=question[:120],
    )

    if arm == "ajisai_agent":
        req = ResearchTaskRequest(
            task=question,
            actions=["compare"],
            max_papers=max_papers,
            max_replan_rounds=1,
            locale="en-US",
            strict_llm=True,
        )
        run = await service.run_research(project.project_id, req)
        if run.status == "failed":
            raise RuntimeError(run.error or "Ajisai research run failed")
        cited_ids = [c.source_id for c in run.citations if c.verified]
        cited_map = (
            await service.local_index.get_anchors_by_ids(cited_ids) if cited_ids else {}
        )
        listed = await service.local_index.list_anchors(
            project.project_id, kind="paper", limit=40
        )
        merged_anchors: dict[str, SourceAnchor] = {}
        for sid in cited_ids:
            if sid in cited_map:
                merged_anchors[sid] = cited_map[sid]
        for a in listed:
            merged_anchors.setdefault(a.source_id, a)
        anchors = list(merged_anchors.values())[:40]
        answer_text = run.compare.markdown if run.compare else ""
        return SynthesisOutcome(
            answer_text=answer_text,
            recalled_anchors=anchors,
            citations=run.citations,
            tool_calls=run.metrics.total_tool_calls,
            successful_tool_calls=run.metrics.successful_tool_calls,
            replan_count=run.metrics.replan_count,
            duration_ms=run.metrics.duration_ms,
            completed=(run.status == "completed" and bool(answer_text.strip())),
            error=run.error,
        )

    if arm == "naive_rag":
        # Single raw search + abstract-only free-form generation (no PDF parse, no anchor verification)
        papers, warnings = await service.search_aggregator.search(
            question, max_results=max_papers, providers=["arxiv"]
        )
        if warnings and not papers:
            raise RuntimeError("; ".join(warnings))
        abstracts_block = "\n\n".join(
            f"[{p.paper_id}] {p.title} ({p.year})\n{p.abstract}" for p in papers
        )
        resp = await service.llm.chat(
            [
                ChatMessage(
                    role="system",
                    content=(
                        "Synthesize a literature review answer to the research question using the abstracts below. "
                        "Include inline citations in brackets."
                    ),
                ),
                ChatMessage(
                    role="user",
                    content=f"Question: {question}\n\nAbstracts:\n{abstracts_block or '(none)'}",
                ),
            ]
        )
        # Check whether any bracket citations map to real stored anchors (naive_rag has no anchor table)
        raw_cites = _BRACKET_CITE_RE.findall(resp.content)
        citations = await service.local_index.resolve_citations(raw_cites)
        elapsed = int((time.perf_counter() - started) * 1000)
        return SynthesisOutcome(
            answer_text=resp.content,
            recalled_anchors=[],
            citations=citations,
            tool_calls=1,
            successful_tool_calls=1 if papers else 0,
            replan_count=0,
            duration_ms=elapsed,
            completed=bool(resp.content.strip()),
        )

    # `fixed_pipeline`: fixed 1-round search -> ingest top K -> recall -> generate (no planner / eval / replan)
    registry = ToolRegistry()
    ctx = ToolContext(
        project_id=project.project_id,
        scope_id=project.scope_id,
        settings=service.settings,
        local_index=service.local_index,
        memory_bridge=service.memory_bridge,
        search_aggregator=service.search_aggregator,
        llm=service.llm,
    )
    tool_calls = 0
    ok_calls = 0

    tool_calls += 1
    search_res = await registry.invoke("search_papers", ctx, query=question, max_results=max_papers)
    if search_res.ok:
        ok_calls += 1
    papers_meta = search_res.data.get("papers", []) if search_res.ok else []

    for item in papers_meta[:max_papers]:
        tool_calls += 1
        ing = await registry.invoke("download_and_ingest_paper", ctx, paper_id=item["paper_id"])
        if ing.ok:
            ok_calls += 1

    tool_calls += 1
    rec = await registry.invoke("recall_memory", ctx, query=question, kind="paper", limit=10)
    if rec.ok:
        ok_calls += 1

    anchors = await service.local_index.search_anchors_fts(
        project.project_id, question, kind="paper", limit=10
    )
    evidence_block = "\n\n".join(
        f"[{a.source_id}] ({a.doc_title}, §{a.section_path}, p.{a.page_start})\n{a.text}"
        for a in anchors
    )
    structured = await service.llm.structured_output(
        [
            ChatMessage(
                role="system",
                content=(
                    "Write a structured literature synthesis answering the research question strictly from the "
                    "provided anchors. Cite exact `source_id` strings in `citation_ids` and `[cite:<source_id>]`."
                ),
            ),
            ChatMessage(
                role="user",
                content=f"Question: {question}\n\nAnchors:\n{evidence_block or '(none)'}",
            ),
        ],
        _GroundedAnswer,
    )
    all_ids = [*structured.citation_ids, *_CITE_ID_RE.findall(structured.answer)]
    citations = await service.local_index.resolve_citations(all_ids)
    by_id = {c.source_id: c for c in citations}
    answer_text = _CITE_ID_RE.sub(
        lambda m: by_id[m.group(1)].formatted if m.group(1) in by_id else m.group(0),
        structured.answer,
    )
    elapsed = int((time.perf_counter() - started) * 1000)
    return SynthesisOutcome(
        answer_text=answer_text,
        recalled_anchors=anchors,
        citations=citations,
        tool_calls=tool_calls,
        successful_tool_calls=ok_calls,
        replan_count=0,
        duration_ms=elapsed,
        completed=bool(answer_text.strip()),
    )
