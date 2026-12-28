"""Lightweight async state machine for autonomous planning, tool routing, evaluation, and replanning."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from ajisai.agent.decisions import (
    build_bilingual_recall_query,
    create_research_plan,
    evaluate_coverage,
    select_papers_to_ingest,
    summarize_tool_data,
)
from ajisai.agent.evidence import (
    EvidencePipelineConfig,
    extract_evidence_items,
    format_evidence_items,
    retrieve_and_extract_evidence,
)
from ajisai.agent.policy import (
    MemoryPolicy,
    route_memory_policy,
    route_retrieval_policy,
)
from ajisai.agent.state import ResearchState
from ajisai.config import Settings
from ajisai.locales import Locale
from ajisai.memory.local_index import LocalIndexStore
from ajisai.memory.powercontext_bridge import MemoryRecallBundle, PowerContextBridge
from ajisai.models.agent import (
    EvaluationResult,
    ReplanAction,
    ResearchPlan,
    ResearchRunResult,
    ResearchTaskRequest,
    RoundDecision,
    RunMetrics,
    TraceEvent,
    TraceEventType,
)
from ajisai.models.domain import DraftDocument, Project, ResolvedCitation, utc_now
from ajisai.providers.base import LLMProvider
from ajisai.tools.academic_clients import AcademicSearchAggregator
from ajisai.tools.registry import ToolContext, ToolRegistry, ToolResult
from ajisai.workflows.paper_workflows import (
    run_augment_workflow,
    run_compare_workflow,
    run_rewrite_workflow,
)

logger = logging.getLogger(__name__)

EventCallback = Callable[[TraceEvent], Awaitable[None]]

# Back-compat aliases used by eval benchmarks
_build_bilingual_recall_query = build_bilingual_recall_query
_summarize_tool_data = summarize_tool_data


@dataclass
class _RunContext:
    run_id: str
    project: Project
    request: ResearchTaskRequest
    draft: DraftDocument | None
    scope_id: str
    locale: Locale
    started: float
    run_result: ResearchRunResult
    metrics: RunMetrics
    tool_ctx: ToolContext
    emit: Callable[[TraceEventType, dict[str, Any]], Awaitable[None]]
    call_tool: Callable[..., Awaitable[ToolResult]]


class ResearchAgentOrchestrator:
    """Explicit Plan -> Execute -> Evaluate -> Replan -> Paper Workflows state machine."""

    def __init__(
        self,
        *,
        settings: Settings,
        llm: LLMProvider,
        local_index: LocalIndexStore,
        memory_bridge: PowerContextBridge,
        search_aggregator: AcademicSearchAggregator,
        tool_registry: ToolRegistry | None = None,
    ) -> None:
        self._settings = settings
        self._llm = llm
        self._local_index = local_index
        self._memory_bridge = memory_bridge
        self._search_aggregator = search_aggregator
        self._tools = tool_registry or ToolRegistry()

    async def run(
        self,
        project: Project,
        request: ResearchTaskRequest,
        *,
        run_id: str | None = None,
        on_event: EventCallback | None = None,
    ) -> ResearchRunResult:
        """Execute a complete autonomous research & paper-assistance run."""
        ctx = await self._init_run_context(project, request, run_id=run_id, on_event=on_event)

        try:
            await ctx.emit(
                "run_started",
                {
                    "task": request.task,
                    "actions": request.actions,
                    "draft_id": ctx.draft.draft_id if ctx.draft else None,
                    "scope_id": ctx.scope_id,
                },
            )

            # Step 1: Inspect user draft (via controlled tool) so planning is draft-aware
            draft_summary_data: dict[str, Any] = {}
            if ctx.draft is not None:
                inspect_res = await ctx.call_tool(
                    "inspect_user_draft",
                    draft_id=ctx.draft.draft_id,
                    section_query=request.target_section or "",
                )
                if inspect_res.ok:
                    draft_summary_data = inspect_res.data

            # Route before planning. A completed task, not an in-flight run, is prior context.
            previous = await self._local_index.previous_task(project.project_id)
            existing = await self._local_index.list_papers(project.project_id, ingested_only=True)
            memory_policy = route_memory_policy(
                request, has_prior_runs=bool(previous), paper_count=len(existing)
            )
            if previous and memory_policy.use_for_planning:
                draft_summary_data["previous_task"] = previous[:1000]

            t_llm = time.perf_counter()
            plan = await self._create_plan(
                request, ctx.draft, draft_summary_data, strict_llm=request.strict_llm
            )
            ctx.metrics.llm_ms += int((time.perf_counter() - t_llm) * 1000)
            ctx.run_result.plan = plan
            state = ResearchState.from_plan(plan)
            state.memory_policy = memory_policy
            ctx.run_result.research_state = state
            await self._local_index.save_run(ctx.run_result)
            await ctx.emit("plan_created", plan.model_dump(mode="json"))

            # Step 3: Update the route if discovery expands a single-paper scope.
            ctx.tool_ctx.local_recall_only = not memory_policy.use_for_retrieval
            plan, ingested_paper_ids = await self._execute_research_loop(ctx, plan, state)
            memory_policy = route_memory_policy(
                request,
                has_prior_runs=bool(previous),
                paper_count=len(ingested_paper_ids) or len(existing),
            )
            state.memory_policy = memory_policy
            state.retrieval_policy = route_retrieval_policy(
                request.task,
                multi_paper=memory_policy.scenario == "multi_paper_research",
                explicit_extract=request.extract_evidence,
                evidence_replan=ctx.metrics.replan_count
                < min(request.max_replan_rounds, self._settings.max_replan_rounds),
            )

            # Step 4: Recall unified paper evidence bundle from PowerContext + local index
            shared_bundle = await self._build_shared_evidence_bundle(
                ctx, plan, ingested_paper_ids, memory_policy=memory_policy
            )

            # Step 5: Execute requested paper-assistance workflows concurrently
            all_citations = await self._execute_workflows(
                ctx, plan, ingested_paper_ids, shared_bundle
            )

            # Step 6: Persist synthesized takeaways back into PowerContext Memory
            await self._persist_takeaways(ctx, memory_policy=memory_policy)

            return await self._finalize_run(ctx, all_citations, ingested_paper_ids)

        except asyncio.CancelledError:
            logger.info("Ajisai research run %s cancelled by user", ctx.run_id)
            return await self._finalize_terminal_error(
                ctx,
                status="cancelled",
                error="Cancelled by user",
                event_type="run_cancelled",
                payload={"reason": "cancelled_by_user"},
                empty_tool_accuracy=1.0,
            )

        except Exception as exc:
            logger.exception("Ajisai research run %s failed", ctx.run_id)
            return await self._finalize_terminal_error(
                ctx,
                status="failed",
                error=str(exc),
                event_type="run_failed",
                payload={"error": str(exc)},
                empty_tool_accuracy=0.0,
            )

    async def _init_run_context(
        self,
        project: Project,
        request: ResearchTaskRequest,
        *,
        run_id: str | None,
        on_event: EventCallback | None,
    ) -> _RunContext:
        started = time.perf_counter()
        rid = run_id or f"run_{uuid.uuid4().hex[:12]}"
        seq = 0
        effective_locale: Locale = request.locale or self._settings.locale

        if request.draft_id:
            draft = await self._local_index.get_draft(request.draft_id)
        else:
            drafts = await self._local_index.list_drafts(project.project_id)
            draft = drafts[0] if drafts else None

        run_result = ResearchRunResult(
            run_id=rid,
            project_id=project.project_id,
            draft_id=draft.draft_id if draft else request.draft_id,
            task=request.task,
            actions=list(request.actions),
            status="running",
        )
        await self._local_index.save_run(run_result)

        async def emit(event_type: TraceEventType, payload: dict[str, Any]) -> None:
            nonlocal seq
            seq += 1
            event = TraceEvent(
                event_id=f"evt_{uuid.uuid4().hex[:12]}",
                run_id=rid,
                project_id=project.project_id,
                seq=seq,
                event_type=event_type,
                payload=payload,
            )
            await self._local_index.append_trace_event(event)
            if on_event is not None:
                await on_event(event)

        metrics = RunMetrics()
        scope_id = await self._memory_bridge.ensure_project_scope(project)
        tool_ctx = ToolContext(
            project_id=project.project_id,
            scope_id=scope_id,
            settings=self._settings,
            local_index=self._local_index,
            memory_bridge=self._memory_bridge,
            search_aggregator=self._search_aggregator,
            llm=self._llm,
            draft_id=draft.draft_id if draft else None,
        )

        async def call_tool(
            name: str,
            *,
            track_timing: bool = True,
            **kwargs: Any,
        ) -> ToolResult:
            metrics.total_tool_calls += 1
            await emit("tool_called", {"tool": name, "arguments": kwargs})
            result = await self._tools.invoke(name, tool_ctx, **kwargs)
            if track_timing:
                if name in {"search_papers", "trace_paper_references", "get_paper_details"}:
                    metrics.search_io_ms += result.duration_ms
                elif name == "download_and_ingest_paper":
                    metrics.pdf_ingest_ms += result.duration_ms
                elif name == "recall_memory":
                    metrics.memory_ms += result.duration_ms
            if result.ok:
                metrics.successful_tool_calls += 1
                await emit(
                    "tool_succeeded",
                    {
                        "tool": name,
                        "duration_ms": result.duration_ms,
                        "summary": summarize_tool_data(name, result.data),
                    },
                )
            else:
                metrics.failed_tool_calls += 1
                await emit(
                    "tool_failed",
                    {
                        "tool": name,
                        "duration_ms": result.duration_ms,
                        "error": result.error,
                    },
                )
            return result

        return _RunContext(
            run_id=rid,
            project=project,
            request=request,
            draft=draft,
            scope_id=scope_id,
            locale=effective_locale,
            started=started,
            run_result=run_result,
            metrics=metrics,
            tool_ctx=tool_ctx,
            emit=emit,
            call_tool=call_tool,
        )

    async def _execute_research_loop(
        self,
        ctx: _RunContext,
        plan: ResearchPlan,
        state: ResearchState,
    ) -> tuple[ResearchPlan, list[str]]:
        metrics = ctx.metrics
        request = ctx.request
        discovered_paper_ids: list[str] = []
        ingested_paper_ids: list[str] = []
        ingested_paper_meta: list[dict[str, Any]] = []
        total_paper_anchors = 0
        active_queries = list(plan.search_queries)
        pending_action: ReplanAction = "expand_search"
        pending_seed_ids: list[str] = []
        missing_aspects: list[str] = list(plan.draft_gaps_hypothesized)
        max_replan = min(request.max_replan_rounds, self._settings.max_replan_rounds)

        for round_idx in range(max_replan + 1):
            papers_before = len(ingested_paper_ids)
            anchors_before = total_paper_anchors
            round_candidates: list[dict[str, Any]] = []

            # 3a. Backward-trace references when requested by evaluator
            if (
                pending_action in {"trace_references", "cross_verify"}
                and pending_seed_ids
                and metrics.total_tool_calls < self._settings.max_tool_calls_per_run
            ):
                trace_res = await ctx.call_tool(
                    "trace_paper_references",
                    paper_ids=pending_seed_ids[:2],
                    max_results=self._settings.max_papers_per_search,
                )
                if trace_res.ok:
                    for p in trace_res.data.get("papers", []):
                        pid = p["paper_id"]
                        if pid not in discovered_paper_ids:
                            discovered_paper_ids.append(pid)
                        round_candidates.append(p)

            # 3b. Execute paper search across planned/rewritten queries
            if not (pending_action == "trace_references" and not active_queries):
                for q in active_queries[:3]:
                    if metrics.total_tool_calls >= self._settings.max_tool_calls_per_run:
                        break
                    state.record_query(q)
                    search_res = await ctx.call_tool(
                        "search_papers",
                        query=q,
                        max_results=self._settings.max_papers_per_search,
                    )
                    if search_res.ok:
                        for p in search_res.data.get("papers", []):
                            pid = p["paper_id"]
                            if pid not in discovered_paper_ids:
                                discovered_paper_ids.append(pid)
                            round_candidates.append(p)

            metrics.papers_found = len(discovered_paper_ids)

            # 3c. Select & ingest most relevant un-ingested papers, reserving slots for replan
            remaining_budget = max(0, request.max_papers - len(ingested_paper_ids))
            if round_idx == 0 and max_replan > 0 and request.max_papers >= 3:
                reserved_for_replan = min(2, max(1, request.max_papers // 3))
                round_ingest_limit = max(1, remaining_budget - reserved_for_replan)
            else:
                round_ingest_limit = remaining_budget

            t_llm = time.perf_counter()
            candidates_to_ingest = await self._select_papers_to_ingest(
                objective=plan.objective,
                missing_aspects=missing_aspects,
                round_candidates=round_candidates,
                already_ingested=set(ingested_paper_ids),
                limit=round_ingest_limit,
                strict_llm=request.strict_llm,
            )
            metrics.llm_ms += int((time.perf_counter() - t_llm) * 1000)

            candidate_meta = {p["paper_id"]: p for p in round_candidates if p.get("paper_id")}
            remaining_calls = max(
                0, self._settings.max_tool_calls_per_run - metrics.total_tool_calls
            )
            ingest_batch = candidates_to_ingest[:remaining_calls]
            if ingest_batch:
                total_paper_anchors = await self._ingest_paper_batch(
                    ctx,
                    ingest_batch,
                    candidate_meta,
                    ingested_paper_ids,
                    ingested_paper_meta,
                    total_paper_anchors,
                )

            # 3d. Recall external paper anchors using English + task queries and evaluate coverage
            recall_query = build_bilingual_recall_query(
                request.task, request.target_section, plan.search_queries
            )
            if len(ingested_paper_ids) > 1:
                ctx.tool_ctx.local_recall_only = False
            recall_res = await ctx.call_tool(
                "recall_memory",
                query=recall_query,
                kind="paper",
                limit=12,
            )
            if recall_res.ok and recall_res.data.get("backend"):
                metrics.memory_backend = str(recall_res.data["backend"])

            recalled_list = recall_res.data.get("anchors", []) if recall_res.ok else []
            recalled_ids = [
                str(a["source_id"])
                for a in recalled_list
                if isinstance(a, dict) and a.get("source_id")
            ]
            new_ev_count, dup_ratio = state.register_candidates(
                recalled_ids, round_idx=round_idx + 1
            )
            state.record_papers(ingested_paper_ids)

            t_llm = time.perf_counter()
            evaluation = await self._evaluate_coverage(
                request=request,
                plan=plan,
                ingested_paper_ids=ingested_paper_ids,
                recalled_anchors=recalled_list,
                locale=ctx.locale,
                ingested_papers=ingested_paper_meta,
                strict_llm=request.strict_llm,
            )
            metrics.llm_ms += int((time.perf_counter() - t_llm) * 1000)

            papers_after = len(ingested_paper_ids)
            anchors_after = total_paper_anchors
            new_papers_delta = papers_after - papers_before
            new_anchors_delta = anchors_after - anchors_before
            if round_idx > 0:
                metrics.replan_new_papers += new_papers_delta
                metrics.replan_new_anchors += new_anchors_delta

            decision_status = evaluation.status or (
                "sufficient" if evaluation.sufficient else "insufficient_evidence"
            )
            decision_action = evaluation.recommended_action or (
                "stop" if evaluation.sufficient else "expand_search"
            )
            # Only attribute evidence the evaluator actually saw and linked.
            linked = {
                sid
                for aspect in state.aspects
                for sid in evaluation.aspect_sources.get(aspect.aspect_id, [])
            }
            accepted = [sid for sid in recalled_ids[:10] if sid in linked]
            state.promote_accepted(accepted, round_idx=round_idx + 1)
            state.record_evaluation_round(
                round_index=round_idx + 1,
                new_papers=new_papers_delta,
                new_evidence=new_ev_count,
                duplicate_ratio=dup_ratio,
                coverage_score=evaluation.coverage_score,
                status=decision_status,
                missing_aspects=list(evaluation.missing_aspects),
                conflicts_detected=list(evaluation.conflicts_detected),
                accepted_evidence_ids=accepted,
                aspect_sources=evaluation.aspect_sources,
            )
            metrics.round_decisions.append(
                RoundDecision(
                    round_index=round_idx + 1,
                    status=decision_status,
                    action=decision_action,
                    coverage_score=evaluation.coverage_score,
                    papers_before=papers_before,
                    papers_after=papers_after,
                    anchors_before=anchors_before,
                    anchors_after=anchors_after,
                    new_papers_delta=new_papers_delta,
                    new_anchors_delta=new_anchors_delta,
                    missing_aspects=list(evaluation.missing_aspects),
                    conflicts_detected=list(evaluation.conflicts_detected),
                    rewritten_queries=list(evaluation.rewritten_queries),
                    seed_paper_ids=list(evaluation.seed_paper_ids),
                    reasoning=evaluation.reasoning,
                )
            )
            await ctx.emit(
                "evaluation_completed",
                {
                    "round": round_idx + 1,
                    "new_papers_delta": new_papers_delta,
                    "new_anchors_delta": new_anchors_delta,
                    "duplicate_ratio": dup_ratio,
                    **evaluation.model_dump(mode="json"),
                },
            )

            if (
                evaluation.sufficient
                or decision_status == "sufficient"
                or decision_action == "stop"
                or round_idx >= max_replan
            ):
                if decision_status == "sufficient":
                    state.stop_reason = "sufficient"
                elif round_idx >= max_replan:
                    state.stop_reason = "budget_exhausted"
                break

            if state.should_stop_on_marginal_gain() is not None:
                break

            # 3e. Replan with rewritten queries and/or citation-backward seed papers
            known_ids = set(discovered_paper_ids) | set(ingested_paper_ids)
            rewritten = [q.strip() for q in evaluation.rewritten_queries if q.strip()]
            next_seeds = [pid for pid in evaluation.seed_paper_ids if pid in known_ids]
            if decision_action == "trace_references" and not next_seeds:
                next_seeds = ingested_paper_ids[:2] or discovered_paper_ids[:2]
            if not rewritten and not next_seeds:
                break

            metrics.replan_count += 1
            pending_action = decision_action
            pending_seed_ids = next_seeds
            active_queries = rewritten
            missing_aspects = list(evaluation.missing_aspects or evaluation.conflicts_detected)
            plan = plan.model_copy(
                update={
                    "revision": plan.revision + 1,
                    "search_queries": (
                        list(dict.fromkeys([*plan.search_queries, *rewritten]))
                        if rewritten
                        else plan.search_queries
                    ),
                }
            )
            ctx.run_result.plan = plan
            await ctx.emit(
                "replan_triggered",
                {
                    "round": round_idx + 1,
                    "revision": plan.revision,
                    "status": decision_status,
                    "action": decision_action,
                    "missing_aspects": evaluation.missing_aspects,
                    "conflicts_detected": evaluation.conflicts_detected,
                    "rewritten_queries": rewritten,
                    "seed_paper_ids": next_seeds,
                },
            )

        return plan, ingested_paper_ids

    async def _ingest_paper_batch(
        self,
        ctx: _RunContext,
        ingest_batch: list[str],
        candidate_meta: dict[str, dict[str, Any]],
        ingested_paper_ids: list[str],
        ingested_paper_meta: list[dict[str, Any]],
        total_paper_anchors: int,
    ) -> int:
        ingest_sem = asyncio.Semaphore(3)
        t_ingest = time.perf_counter()

        async def _ingest_one(
            pid: str, sem: asyncio.Semaphore = ingest_sem
        ) -> tuple[str, ToolResult]:
            async with sem:
                res = await ctx.call_tool(
                    "download_and_ingest_paper",
                    track_timing=False,
                    paper_id=pid,
                )
                return pid, res

        batch_results = await asyncio.gather(*(_ingest_one(pid) for pid in ingest_batch))
        ctx.metrics.pdf_ingest_ms += int((time.perf_counter() - t_ingest) * 1000)

        for pid, ingest_res in batch_results:
            if not ingest_res.ok:
                continue
            if pid not in ingested_paper_ids:
                ingested_paper_ids.append(pid)
                meta = candidate_meta.get(pid) or {}
                ingested_paper_meta.append(
                    {
                        "paper_id": pid,
                        "title": ingest_res.data.get("title") or meta.get("title", ""),
                        "year": meta.get("year"),
                    }
                )
            if not ingest_res.data.get("already_ingested"):
                total_paper_anchors += int(ingest_res.data.get("anchor_count", 0))
            ctx.metrics.papers_ingested = len(ingested_paper_ids)
            ctx.metrics.memory_backend = str(
                ingest_res.data.get("memory_backend", ctx.metrics.memory_backend)
            )
            await ctx.emit(
                "paper_ingested",
                {
                    "paper_id": pid,
                    "title": ingest_res.data.get("title"),
                    "mode": ingest_res.data.get("ingested_mode"),
                    "anchor_count": ingest_res.data.get("anchor_count", 0),
                    "memory_backend": ingest_res.data.get("memory_backend"),
                },
            )
        return total_paper_anchors

    async def _build_shared_evidence_bundle(
        self,
        ctx: _RunContext,
        plan: ResearchPlan,
        ingested_paper_ids: list[str],
        *,
        memory_policy: MemoryPolicy | None = None,
    ) -> MemoryRecallBundle:
        final_recall_query = build_bilingual_recall_query(
            ctx.request.task, ctx.request.target_section, plan.search_queries
        )
        state = ctx.run_result.research_state
        assert state and state.retrieval_policy
        policy = state.retrieval_policy
        queries = plan.search_queries[:3] if policy.expand_queries else []
        scope = ingested_paper_ids or None
        t_mem = time.perf_counter()
        if memory_policy is not None and not memory_policy.use_for_retrieval:
            local_anchors = await self._local_index.search_anchors_multi_rrf(
                ctx.project.project_id,
                [ctx.request.task, *queries],
                kind="paper",
                doc_ids=scope,
                limit=policy.pool_k,
                query_weights=[1.35, *([1.0] * len(queries))],
            )
            shared_bundle = MemoryRecallBundle(
                scope_id=ctx.scope_id,
                query=ctx.request.task,
                backend="local_fallback",
                anchors=local_anchors,
            )
        else:
            shared_bundle = await self._memory_bridge.recall(
                ctx.project.project_id,
                ctx.scope_id,
                ctx.request.task,
                kind="paper",
                doc_ids=scope,
                limit=policy.pool_k,
                extra_queries=queries,
            )
        if memory_policy is not None and not memory_policy.use_for_generation:
            shared_bundle = shared_bundle.model_copy(
                update={"prepared_context": "", "memory_hits": []}
            )
        ctx.metrics.memory_ms += int((time.perf_counter() - t_mem) * 1000)
        ctx.metrics.memory_backend = shared_bundle.backend

        # Reuse planner expansion and the first recall. Extract only once after adding
        # multi-paper coverage and draft anchors. A failed ranker keeps raw recall.
        ranked = shared_bundle.anchors
        if ranked:
            started = time.perf_counter()
            try:
                result = await retrieve_and_extract_evidence(
                    query=ctx.request.task,
                    project_id=ctx.project.project_id,
                    local_index=self._local_index,
                    llm=self._llm,
                    doc_ids=scope,
                    initial_pool=ranked,
                    planner_queries=queries,
                    config=EvidencePipelineConfig.from_policy(policy, extract_evidence=False),
                )
                ranked = result.anchors
                state.record_evidence_selection(
                    [a.source_id for a in ranked], result.evidence_records, result.replan_accepted
                )
                ctx.metrics.evidence_replan_count = result.replan_count
            except Exception as exc:
                if ctx.request.strict_llm:
                    raise
                state.evidence_fallback = True
                logger.warning("Using original recall after evidence ranking failed: %s", exc)
            ctx.metrics.llm_ms += int((time.perf_counter() - started) * 1000)

        t_mem = time.perf_counter()
        anchors_by_id = {a.source_id: a for a in ranked}
        if policy.profile == "multi_paper_synthesis":
            # Preserve linked memory passages for B6 unless explicitly rejected.
            linked_ids = shared_bundle.referenced_source_ids()
            rejected_ids = {r.source_id for r in state.evidence if r.status == "rejected"}
            for anchor in shared_bundle.anchors:
                if anchor.source_id in linked_ids and anchor.source_id not in rejected_ids:
                    anchors_by_id.setdefault(anchor.source_id, anchor)
            # Keep B6 coverage for papers missed by the shared top-K.
            for pid in ingested_paper_ids:
                if any(a.doc_id == pid for a in ranked):
                    continue
                per_paper = await self._local_index.search_anchors_fts(
                    ctx.project.project_id, final_recall_query, kind="paper", doc_ids=[pid], limit=3
                )
                for anchor in per_paper:
                    if anchor.source_id not in rejected_ids:
                        anchors_by_id.setdefault(anchor.source_id, anchor)
        if ctx.draft is not None:
            draft_anchors = await self._local_index.list_anchors(
                ctx.project.project_id, kind="draft", doc_id=ctx.draft.draft_id, limit=4
            )
            for anchor in draft_anchors:
                anchors_by_id.setdefault(anchor.source_id, anchor)
        shared_bundle = shared_bundle.model_copy(update={"anchors": list(anchors_by_id.values())})
        ctx.metrics.memory_ms += int((time.perf_counter() - t_mem) * 1000)

        if policy.extract_evidence and shared_bundle.anchors:
            t_llm = time.perf_counter()
            try:
                extracted_items = await extract_evidence_items(
                    llm=self._llm,
                    query=ctx.request.task,
                    anchors=shared_bundle.anchors[:12],
                )
                if extracted_items:
                    facts_block = format_evidence_items(extracted_items)
                    combined_ctx = (
                        f"{facts_block}\n\n{shared_bundle.prepared_context}"
                        if shared_bundle.prepared_context.strip()
                        else facts_block
                    )
                    shared_bundle = shared_bundle.model_copy(
                        update={"prepared_context": combined_ctx}
                    )
            except Exception as exc:
                if ctx.request.strict_llm:
                    raise
                logger.warning("Evidence extraction skipped due to error: %s", exc)
            ctx.metrics.llm_ms += int((time.perf_counter() - t_llm) * 1000)

        return shared_bundle

    async def _execute_workflows(
        self,
        ctx: _RunContext,
        plan: ResearchPlan,
        ingested_paper_ids: list[str],
        shared_bundle: MemoryRecallBundle,
    ) -> list[ResolvedCitation]:
        augment_citations: list[ResolvedCitation] = []
        compare_citations: list[ResolvedCitation] = []
        rewrite_citations: list[ResolvedCitation] = []
        workflow_coros: list[Awaitable[None]] = []

        async def _run_augment() -> None:
            nonlocal augment_citations
            augment_out = await run_augment_workflow(
                llm=self._llm,
                local_index=self._local_index,
                memory_bridge=self._memory_bridge,
                project_id=ctx.project.project_id,
                scope_id=ctx.scope_id,
                task=ctx.request.task,
                draft=ctx.draft,
                target_section=ctx.request.target_section,
                recall_bundle=shared_bundle,
                locale=ctx.locale,
            )
            ctx.run_result.augment = augment_out
            augment_citations = [c for sug in augment_out.suggestions for c in sug.citations]
            await ctx.emit(
                "workflow_completed",
                {"action": "augment", "suggestion_count": len(augment_out.suggestions)},
            )

        async def _run_compare() -> None:
            nonlocal compare_citations
            compare_out = await run_compare_workflow(
                llm=self._llm,
                local_index=self._local_index,
                memory_bridge=self._memory_bridge,
                project_id=ctx.project.project_id,
                scope_id=ctx.scope_id,
                task=ctx.request.task,
                search_queries=plan.search_queries[:3],
                excluded_ids=frozenset(
                    record.source_id
                    for record in ctx.run_result.research_state.evidence
                    if record.status == "rejected"
                ),
                draft=ctx.draft,
                paper_ids=ingested_paper_ids or None,
                recall_bundle=shared_bundle,
                locale=ctx.locale,
            )
            ctx.run_result.compare = compare_out
            compare_citations = [c for row in compare_out.rows for c in row.citations]
            await ctx.emit(
                "workflow_completed",
                {"action": "compare", "row_count": len(compare_out.rows)},
            )

        async def _run_rewrite() -> None:
            nonlocal rewrite_citations
            rewrite_out = await run_rewrite_workflow(
                llm=self._llm,
                local_index=self._local_index,
                memory_bridge=self._memory_bridge,
                project_id=ctx.project.project_id,
                scope_id=ctx.scope_id,
                task=ctx.request.task,
                draft=ctx.draft,
                target_section=ctx.request.target_section,
                recall_bundle=shared_bundle,
                locale=ctx.locale,
            )
            ctx.run_result.rewrite = rewrite_out
            rewrite_citations = [c for edit in rewrite_out.edits for c in edit.citations]
            await ctx.emit(
                "workflow_completed",
                {"action": "rewrite", "edit_count": len(rewrite_out.edits)},
            )

        if "augment" in ctx.request.actions:
            workflow_coros.append(_run_augment())
        if "compare" in ctx.request.actions:
            workflow_coros.append(_run_compare())
        if "rewrite" in ctx.request.actions:
            workflow_coros.append(_run_rewrite())

        if workflow_coros:
            t_synth = time.perf_counter()
            await asyncio.gather(*workflow_coros)
            ctx.metrics.llm_ms += int((time.perf_counter() - t_synth) * 1000)

        return [*augment_citations, *compare_citations, *rewrite_citations]

    async def _persist_takeaways(
        self,
        ctx: _RunContext,
        *,
        memory_policy: MemoryPolicy | None = None,
    ) -> None:
        if memory_policy is not None and not memory_policy.persist_findings:
            return
        takeaway_parts = []
        if ctx.run_result.augment and ctx.run_result.augment.summary:
            takeaway_parts.append(f"Augment: {ctx.run_result.augment.summary}")
        if ctx.run_result.compare and ctx.run_result.compare.summary:
            takeaway_parts.append(f"Compare: {ctx.run_result.compare.summary}")
        if ctx.run_result.rewrite and ctx.run_result.rewrite.summary:
            takeaway_parts.append(f"Rewrite: {ctx.run_result.rewrite.summary}")
        if takeaway_parts:
            t_mem = time.perf_counter()
            await self._memory_bridge.remember_finding(
                ctx.scope_id,
                text=f"[Task: {ctx.request.task}] " + " | ".join(takeaway_parts),
                kind="fact",
                reason=f"Ajisai run {ctx.run_id} research synthesis",
            )
            ctx.metrics.memory_ms += int((time.perf_counter() - t_mem) * 1000)

    async def _finalize_run(
        self,
        ctx: _RunContext,
        all_citations: list[ResolvedCitation],
        ingested_paper_ids: list[str],
    ) -> ResearchRunResult:
        dedup_citations: dict[str, ResolvedCitation] = {}
        for cit in all_citations:
            dedup_citations[cit.source_id] = cit

        metrics = ctx.metrics
        metrics.total_citations = len(all_citations)
        metrics.verified_citations = sum(1 for c in all_citations if c.verified)
        metrics.traceability_rate = (
            round(metrics.verified_citations / metrics.total_citations, 4)
            if metrics.total_citations > 0
            else 1.0
        )
        metrics.tool_accuracy = (
            round(metrics.successful_tool_calls / metrics.total_tool_calls, 4)
            if metrics.total_tool_calls > 0
            else 1.0
        )
        metrics.duration_ms = int((time.perf_counter() - ctx.started) * 1000)

        ctx.run_result.papers_used = ingested_paper_ids
        ctx.run_result.citations = list(dedup_citations.values())
        ctx.run_result.metrics = metrics
        ctx.run_result.status = "completed"
        ctx.run_result.completed_at = utc_now()
        await self._local_index.save_run(ctx.run_result)
        await ctx.emit("run_completed", {"metrics": metrics.model_dump(mode="json")})
        return ctx.run_result

    async def _finalize_terminal_error(
        self,
        ctx: _RunContext,
        *,
        status: str,
        error: str,
        event_type: TraceEventType,
        payload: dict[str, Any],
        empty_tool_accuracy: float,
    ) -> ResearchRunResult:
        metrics = ctx.metrics
        metrics.duration_ms = int((time.perf_counter() - ctx.started) * 1000)
        metrics.tool_accuracy = (
            round(metrics.successful_tool_calls / metrics.total_tool_calls, 4)
            if metrics.total_tool_calls > 0
            else empty_tool_accuracy
        )
        ctx.run_result.metrics = metrics
        ctx.run_result.status = status  # type: ignore[assignment]
        ctx.run_result.error = error
        ctx.run_result.completed_at = utc_now()
        await self._local_index.save_run(ctx.run_result)
        await ctx.emit(event_type, payload)
        return ctx.run_result

    async def _select_papers_to_ingest(
        self,
        *,
        objective: str,
        missing_aspects: list[str],
        round_candidates: list[dict[str, Any]],
        already_ingested: set[str],
        limit: int,
        strict_llm: bool = False,
    ) -> list[str]:
        return await select_papers_to_ingest(
            self._llm,
            objective=objective,
            missing_aspects=missing_aspects,
            round_candidates=round_candidates,
            already_ingested=already_ingested,
            limit=limit,
            strict_llm=strict_llm,
        )

    async def _create_plan(
        self,
        request: ResearchTaskRequest,
        draft: DraftDocument | None,
        draft_summary: dict[str, Any],
        *,
        strict_llm: bool = False,
    ) -> ResearchPlan:
        return await create_research_plan(
            self._llm,
            request,
            draft,
            draft_summary,
            strict_llm=strict_llm,
        )

    async def _evaluate_coverage(
        self,
        *,
        request: ResearchTaskRequest,
        plan: ResearchPlan,
        ingested_paper_ids: list[str],
        recalled_anchors: list[dict[str, Any]],
        locale: Locale,
        ingested_papers: list[dict[str, Any]] | None = None,
        strict_llm: bool = False,
    ) -> EvaluationResult:
        return await evaluate_coverage(
            self._llm,
            request=request,
            plan=plan,
            ingested_paper_ids=ingested_paper_ids,
            recalled_anchors=recalled_anchors,
            locale=locale,
            ingested_papers=ingested_papers,
            strict_llm=strict_llm,
        )
