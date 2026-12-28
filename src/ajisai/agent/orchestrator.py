"""Lightweight async state machine for autonomous planning, tool routing, evaluation, and replanning."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import BaseModel, Field

from ajisai.agent.evidence import extract_evidence_items, format_evidence_items
from ajisai.config import Settings
from ajisai.locales import Locale, translate
from ajisai.memory.local_index import LocalIndexStore
from ajisai.memory.powercontext_bridge import PowerContextBridge
from ajisai.models.agent import (
    EvaluationResult,
    ReplanAction,
    ResearchPlan,
    ResearchRunResult,
    ResearchTaskRequest,
    RoundDecision,
    RunMetrics,
    SubTask,
    TraceEvent,
    TraceEventType,
)
from ajisai.models.domain import DraftDocument, Project, ResolvedCitation, utc_now
from ajisai.prompts.agent import (
    EVALUATOR_SYSTEM_PROMPT,
    PAPER_SELECTOR_SYSTEM_PROMPT,
    PLANNER_SYSTEM_PROMPT,
    build_evaluator_prompt,
    build_paper_selector_prompt,
    build_planner_prompt,
)
from ajisai.providers.base import ChatMessage, LLMProvider
from ajisai.tools.academic_clients import AcademicSearchAggregator
from ajisai.tools.registry import ToolContext, ToolRegistry, ToolResult
from ajisai.workflows.paper_workflows import (
    run_augment_workflow,
    run_compare_workflow,
    run_rewrite_workflow,
)

logger = logging.getLogger(__name__)

EventCallback = Callable[[TraceEvent], Awaitable[None]]


class _PaperSelection(BaseModel):
    selected_paper_ids: list[str] = Field(default_factory=list)
    rationale: str = ""


def _build_bilingual_recall_query(
    task: str,
    target_section: str | None,
    queries: list[str],
) -> str:
    """Combine planner English queries with user task so cross-language recall hits English papers."""
    parts: list[str] = []
    for q in queries[:4]:
        cleaned = q.strip()
        if cleaned:
            parts.append(cleaned)
    if task.strip():
        parts.append(task.strip())
    if target_section and target_section.strip():
        parts.append(target_section.strip())
    return " ".join(parts)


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
        started = time.perf_counter()
        rid = run_id or f"run_{uuid.uuid4().hex[:12]}"
        seq = 0
        effective_locale: Locale = request.locale or self._settings.locale

        # Resolve active draft if specified or default to latest draft in project
        draft: DraftDocument | None = None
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
                        "summary": _summarize_tool_data(name, result.data),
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

        try:
            await emit(
                "run_started",
                {
                    "task": request.task,
                    "actions": request.actions,
                    "draft_id": draft.draft_id if draft else None,
                    "scope_id": scope_id,
                },
            )

            # Step 1: Inspect user draft (via controlled tool) so planning is draft-aware
            draft_summary_data: dict[str, Any] = {}
            if draft is not None:
                inspect_res = await call_tool(
                    "inspect_user_draft",
                    draft_id=draft.draft_id,
                    section_query=request.target_section or "",
                )
                if inspect_res.ok:
                    draft_summary_data = inspect_res.data

            # Step 2: Autonomous Plan generation
            t_llm = time.perf_counter()
            plan = await self._create_plan(
                request, draft, draft_summary_data, strict_llm=request.strict_llm
            )
            metrics.llm_ms += int((time.perf_counter() - t_llm) * 1000)
            run_result.plan = plan
            await self._local_index.save_run(run_result)
            await emit("plan_created", plan.model_dump(mode="json"))

            # Step 3: Iterative Search / Trace -> Ingest -> 4-State Evaluate -> Replan loop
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
                    trace_res = await call_tool(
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
                        search_res = await call_tool(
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
                    ingest_sem = asyncio.Semaphore(3)
                    t_ingest = time.perf_counter()

                    async def _ingest_one(
                        pid: str, sem: asyncio.Semaphore = ingest_sem
                    ) -> tuple[str, ToolResult]:
                        async with sem:
                            res = await call_tool(
                                "download_and_ingest_paper",
                                track_timing=False,
                                paper_id=pid,
                            )
                            return pid, res

                    batch_results = await asyncio.gather(
                        *(_ingest_one(pid) for pid in ingest_batch)
                    )
                    metrics.pdf_ingest_ms += int((time.perf_counter() - t_ingest) * 1000)

                    for pid, ingest_res in batch_results:
                        if ingest_res.ok:
                            if pid not in ingested_paper_ids:
                                ingested_paper_ids.append(pid)
                                meta = candidate_meta.get(pid) or {}
                                ingested_paper_meta.append(
                                    {
                                        "paper_id": pid,
                                        "title": ingest_res.data.get("title")
                                        or meta.get("title", ""),
                                        "year": meta.get("year"),
                                    }
                                )
                            if not ingest_res.data.get("already_ingested"):
                                total_paper_anchors += int(ingest_res.data.get("anchor_count", 0))
                            metrics.papers_ingested = len(ingested_paper_ids)
                            metrics.memory_backend = str(
                                ingest_res.data.get("memory_backend", metrics.memory_backend)
                            )
                            await emit(
                                "paper_ingested",
                                {
                                    "paper_id": pid,
                                    "title": ingest_res.data.get("title"),
                                    "mode": ingest_res.data.get("ingested_mode"),
                                    "anchor_count": ingest_res.data.get("anchor_count", 0),
                                    "memory_backend": ingest_res.data.get("memory_backend"),
                                },
                            )

                # 3d. Recall external paper anchors using English + task queries and evaluate coverage
                recall_query = _build_bilingual_recall_query(
                    request.task, request.target_section, plan.search_queries
                )
                recall_res = await call_tool(
                    "recall_memory",
                    query=recall_query,
                    kind="paper",
                    limit=12,
                )
                if recall_res.ok and recall_res.data.get("backend"):
                    metrics.memory_backend = str(recall_res.data["backend"])

                t_llm = time.perf_counter()
                evaluation = await self._evaluate_coverage(
                    request=request,
                    plan=plan,
                    ingested_paper_ids=ingested_paper_ids,
                    recalled_anchors=recall_res.data.get("anchors", []) if recall_res.ok else [],
                    locale=effective_locale,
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
                await emit(
                    "evaluation_completed",
                    {
                        "round": round_idx + 1,
                        "new_papers_delta": new_papers_delta,
                        "new_anchors_delta": new_anchors_delta,
                        **evaluation.model_dump(mode="json"),
                    },
                )

                if (
                    evaluation.sufficient
                    or decision_status == "sufficient"
                    or decision_action == "stop"
                    or round_idx >= max_replan
                ):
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
                run_result.plan = plan
                await emit(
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

            # Step 4: Recall unified paper evidence bundle from PowerContext + local index
            final_recall_query = _build_bilingual_recall_query(
                request.task, request.target_section, plan.search_queries
            )
            t_mem = time.perf_counter()
            shared_bundle = await self._memory_bridge.recall(
                project.project_id,
                scope_id,
                request.task,
                kind="paper",
                limit=16,
                extra_queries=plan.search_queries[:3],
            )
            # Ensure every ingested paper contributes grounded anchors even if lexical overlap varies
            anchors_by_id = {a.source_id: a for a in shared_bundle.anchors}
            for pid in ingested_paper_ids:
                per_paper = await self._local_index.search_anchors_fts(
                    project.project_id, final_recall_query, kind="paper", doc_ids=[pid], limit=3
                )
                for anchor in per_paper:
                    anchors_by_id.setdefault(anchor.source_id, anchor)
            if draft is not None:
                draft_anchors = await self._local_index.list_anchors(
                    project.project_id, kind="draft", doc_id=draft.draft_id, limit=4
                )
                for anchor in draft_anchors:
                    anchors_by_id.setdefault(anchor.source_id, anchor)
            shared_bundle = shared_bundle.model_copy(update={"anchors": list(anchors_by_id.values())})
            metrics.memory_ms += int((time.perf_counter() - t_mem) * 1000)
            metrics.memory_backend = shared_bundle.backend

            if request.extract_evidence and shared_bundle.anchors:
                t_llm = time.perf_counter()
                try:
                    extracted_items = await extract_evidence_items(
                        llm=self._llm,
                        query=request.task,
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
                    if request.strict_llm:
                        raise
                    logger.warning("Evidence extraction skipped due to error: %s", exc)
                metrics.llm_ms += int((time.perf_counter() - t_llm) * 1000)

            # Step 5: Execute requested paper-assistance workflows concurrently (augment / compare / rewrite)
            all_citations: list[ResolvedCitation] = []
            augment_citations: list[ResolvedCitation] = []
            compare_citations: list[ResolvedCitation] = []
            rewrite_citations: list[ResolvedCitation] = []
            workflow_coros: list[Any] = []

            async def _run_augment() -> None:
                nonlocal augment_citations
                augment_out = await run_augment_workflow(
                    llm=self._llm,
                    local_index=self._local_index,
                    memory_bridge=self._memory_bridge,
                    project_id=project.project_id,
                    scope_id=scope_id,
                    task=request.task,
                    draft=draft,
                    target_section=request.target_section,
                    recall_bundle=shared_bundle,
                    locale=effective_locale,
                )
                run_result.augment = augment_out
                augment_citations = [c for sug in augment_out.suggestions for c in sug.citations]
                await emit(
                    "workflow_completed",
                    {"action": "augment", "suggestion_count": len(augment_out.suggestions)},
                )

            async def _run_compare() -> None:
                nonlocal compare_citations
                compare_out = await run_compare_workflow(
                    llm=self._llm,
                    local_index=self._local_index,
                    memory_bridge=self._memory_bridge,
                    project_id=project.project_id,
                    scope_id=scope_id,
                    task=request.task,
                    search_queries=plan.search_queries[:3],
                    draft=draft,
                    paper_ids=ingested_paper_ids or None,
                    recall_bundle=shared_bundle,
                    locale=effective_locale,
                )
                run_result.compare = compare_out
                compare_citations = [c for row in compare_out.rows for c in row.citations]
                await emit(
                    "workflow_completed",
                    {"action": "compare", "row_count": len(compare_out.rows)},
                )

            async def _run_rewrite() -> None:
                nonlocal rewrite_citations
                rewrite_out = await run_rewrite_workflow(
                    llm=self._llm,
                    local_index=self._local_index,
                    memory_bridge=self._memory_bridge,
                    project_id=project.project_id,
                    scope_id=scope_id,
                    task=request.task,
                    draft=draft,
                    target_section=request.target_section,
                    recall_bundle=shared_bundle,
                    locale=effective_locale,
                )
                run_result.rewrite = rewrite_out
                rewrite_citations = [c for edit in rewrite_out.edits for c in edit.citations]
                await emit(
                    "workflow_completed",
                    {"action": "rewrite", "edit_count": len(rewrite_out.edits)},
                )

            if "augment" in request.actions:
                workflow_coros.append(_run_augment())
            if "compare" in request.actions:
                workflow_coros.append(_run_compare())
            if "rewrite" in request.actions:
                workflow_coros.append(_run_rewrite())

            if workflow_coros:
                t_synth = time.perf_counter()
                await asyncio.gather(*workflow_coros)
                metrics.llm_ms += int((time.perf_counter() - t_synth) * 1000)

            all_citations.extend(augment_citations)
            all_citations.extend(compare_citations)
            all_citations.extend(rewrite_citations)

            # Step 6: Persist synthesized takeaways back into PowerContext Memory
            takeaway_parts = []
            if run_result.augment and run_result.augment.summary:
                takeaway_parts.append(f"Augment: {run_result.augment.summary}")
            if run_result.compare and run_result.compare.summary:
                takeaway_parts.append(f"Compare: {run_result.compare.summary}")
            if run_result.rewrite and run_result.rewrite.summary:
                takeaway_parts.append(f"Rewrite: {run_result.rewrite.summary}")
            if takeaway_parts:
                t_mem = time.perf_counter()
                await self._memory_bridge.remember_finding(
                    scope_id,
                    text=f"[Task: {request.task}] " + " | ".join(takeaway_parts),
                    kind="fact",
                    reason=f"Ajisai run {rid} research synthesis",
                )
                metrics.memory_ms += int((time.perf_counter() - t_mem) * 1000)

            # Finalize deduplicated citations & quantitative metrics
            dedup_citations: dict[str, ResolvedCitation] = {}
            for cit in all_citations:
                dedup_citations[cit.source_id] = cit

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
            metrics.duration_ms = int((time.perf_counter() - started) * 1000)

            run_result.papers_used = ingested_paper_ids
            run_result.citations = list(dedup_citations.values())
            run_result.metrics = metrics
            run_result.status = "completed"
            run_result.completed_at = utc_now()
            await self._local_index.save_run(run_result)
            await emit("run_completed", {"metrics": metrics.model_dump(mode="json")})
            return run_result

        except asyncio.CancelledError:
            logger.info("Ajisai research run %s cancelled by user", rid)
            metrics.duration_ms = int((time.perf_counter() - started) * 1000)
            metrics.tool_accuracy = (
                round(metrics.successful_tool_calls / metrics.total_tool_calls, 4)
                if metrics.total_tool_calls > 0
                else 1.0
            )
            run_result.metrics = metrics
            run_result.status = "cancelled"
            run_result.error = "Cancelled by user"
            run_result.completed_at = utc_now()
            await self._local_index.save_run(run_result)
            await emit("run_cancelled", {"reason": "cancelled_by_user"})
            return run_result

        except Exception as exc:
            logger.exception("Ajisai research run %s failed", rid)
            metrics.duration_ms = int((time.perf_counter() - started) * 1000)
            metrics.tool_accuracy = (
                round(metrics.successful_tool_calls / metrics.total_tool_calls, 4)
                if metrics.total_tool_calls > 0
                else 0.0
            )
            run_result.metrics = metrics
            run_result.status = "failed"
            run_result.error = str(exc)
            run_result.completed_at = utc_now()
            await self._local_index.save_run(run_result)
            await emit("run_failed", {"error": str(exc)})
            return run_result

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
        if limit <= 0:
            return []
        unique_candidates: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in round_candidates:
            pid = item.get("paper_id")
            if not pid or pid in already_ingested or pid in seen:
                continue
            seen.add(pid)
            unique_candidates.append(item)

        if len(unique_candidates) <= limit:
            return [c["paper_id"] for c in unique_candidates]

        valid_ids = {c["paper_id"] for c in unique_candidates}
        try:
            selection = await self._llm.structured_output(
                [
                    ChatMessage(role="system", content=PAPER_SELECTOR_SYSTEM_PROMPT),
                    ChatMessage(
                        role="user",
                        content=build_paper_selector_prompt(
                            objective=objective,
                            missing_aspects=missing_aspects,
                            candidates=unique_candidates,
                            limit=limit,
                        ),
                    ),
                ],
                _PaperSelection,
            )
            picked = [pid for pid in selection.selected_paper_ids if pid in valid_ids]
            picked = list(dict.fromkeys(picked))[:limit]
            if picked:
                return picked
        except Exception as exc:
            if strict_llm:
                raise
            logger.warning("Paper selection fallback to RRF order: %s", exc)

        return [c["paper_id"] for c in unique_candidates[:limit]]

    async def _create_plan(
        self,
        request: ResearchTaskRequest,
        draft: DraftDocument | None,
        draft_summary: dict[str, Any],
        *,
        strict_llm: bool = False,
    ) -> ResearchPlan:
        messages = [
            ChatMessage(role="system", content=PLANNER_SYSTEM_PROMPT),
            ChatMessage(
                role="user",
                content=build_planner_prompt(request, draft, draft_summary),
            ),
        ]
        try:
            plan = await self._llm.structured_output(messages, ResearchPlan)
            if not plan.search_queries:
                plan.search_queries = [request.task]
            return plan
        except Exception as exc:
            if strict_llm:
                raise
            logger.warning("Planner structured output failed; using deterministic fallback plan: %s", exc)
            return ResearchPlan(
                objective=request.task,
                subtasks=[
                    SubTask(
                        subtask_id="st_1",
                        goal=request.task,
                        queries=[request.task],
                        target_dimension="literature_review",
                    )
                ],
                search_queries=[request.task],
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
        if not ingested_paper_ids and not recalled_anchors:
            return EvaluationResult(
                sufficient=False,
                status="insufficient_evidence",
                recommended_action="expand_search",
                coverage_score=0.0,
                missing_aspects=[translate("evaluation.no_papers", locale=locale)],
                rewritten_queries=[f"{request.task} survey", f"{request.task} benchmark"],
                reasoning=translate("evaluation.empty", locale=locale),
            )

        messages = [
            ChatMessage(role="system", content=EVALUATOR_SYSTEM_PROMPT),
            ChatMessage(
                role="user",
                content=build_evaluator_prompt(
                    objective=plan.objective,
                    count=len(ingested_paper_ids),
                    max_papers=request.max_papers,
                    anchors=recalled_anchors,
                    ingested_papers=ingested_papers,
                ),
            ),
        ]
        try:
            return await self._llm.structured_output(messages, EvaluationResult)
        except Exception as exc:
            if strict_llm:
                raise
            logger.warning("Evaluator structured output failed; using heuristic coverage check: %s", exc)
            enough = len(ingested_paper_ids) >= min(2, request.max_papers)
            return EvaluationResult(
                sufficient=enough,
                status="sufficient" if enough else "coverage_gap",
                recommended_action="stop" if enough else "expand_search",
                coverage_score=min(1.0, len(ingested_paper_ids) / max(1, request.max_papers)),
                missing_aspects=[] if enough else [translate("evaluation.more", locale=locale)],
                rewritten_queries=[] if enough else [f"{request.task} method evaluation"],
                reasoning=translate("evaluation.heuristic", locale=locale),
            )


def _summarize_tool_data(tool_name: str, data: dict[str, Any]) -> dict[str, Any]:
    """Keep SSE trace payloads compact while preserving key diagnostic metrics."""
    if tool_name == "search_papers":
        return {"query": data.get("query"), "count": data.get("count", 0)}
    if tool_name == "trace_paper_references":
        return {
            "seed_paper_ids": data.get("seed_paper_ids", []),
            "count": data.get("count", 0),
        }
    if tool_name == "download_and_ingest_paper":
        return {
            "paper_id": data.get("paper_id"),
            "mode": data.get("ingested_mode"),
            "anchor_count": data.get("anchor_count", 0),
        }
    if tool_name == "recall_memory":
        return {
            "backend": data.get("backend"),
            "memory_hit_count": data.get("memory_hit_count", 0),
            "anchor_count": data.get("anchor_count", 0),
        }
    return {k: v for k, v in data.items() if k in {"found", "draft_id", "compared_count"}}
