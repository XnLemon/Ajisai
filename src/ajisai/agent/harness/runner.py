"""RFC 0001 native function-calling Agent Harness runner."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from ajisai.agent.harness.budget import RunBudget
from ajisai.agent.harness.delivery import DeliveryValidator
from ajisai.agent.harness.dispatcher import ToolDispatcher
from ajisai.agent.harness.session import AgentSession
from ajisai.agent.policy import MemoryPolicy, route_memory_policy
from ajisai.agent.state import ResearchAspect, ResearchState
from ajisai.config import Settings
from ajisai.locales import Locale
from ajisai.memory.local_index import LocalIndexStore
from ajisai.memory.powercontext_bridge import PowerContextBridge
from ajisai.models.agent import (
    ResearchPlan,
    ResearchRunResult,
    ResearchTaskRequest,
    RunMetrics,
    SubTask,
    TraceEvent,
    TraceEventType,
)
from ajisai.models.domain import DraftDocument, PaperRecord, Project, ResolvedCitation, utc_now
from ajisai.prompts.harness import build_harness_initial_prompt, build_harness_system_prompt
from ajisai.providers.base import ChatMessage, LLMProvider
from ajisai.providers.metering import MeteredLLMProvider
from ajisai.tools.academic_clients import AcademicSearchAggregator
from ajisai.tools.registry import HarnessTurnArtifacts, ToolContext, ToolRegistry

logger = logging.getLogger(__name__)

EventCallback = Callable[[TraceEvent], Awaitable[None]]


class AgentHarnessRunner:
    """Native tool-calling research harness: model chooses path, harness enforces boundaries."""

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
        self._tools = tool_registry or ToolRegistry(ToolRegistry.default_tools())
        self._dispatcher = ToolDispatcher(self._tools)
        self._delivery = DeliveryValidator(max_retries=1)
        self._active_sessions: dict[str, AgentSession] = {}

    def configure(
        self,
        *,
        llm: LLMProvider | None = None,
        settings: Settings | None = None,
    ) -> None:
        """Hot-swap runtime provider or settings (e.g. after `PUT /v1/settings/models`)."""
        if llm is not None:
            self._llm = llm
        if settings is not None:
            self._settings = settings

    def get_active_session(self, run_id: str) -> AgentSession | None:
        return self._active_sessions.get(run_id)

    def steer_run(
        self,
        run_id: str,
        instruction: str,
        *,
        paper_ids: list[str] | None = None,
        allow_discovery: bool | None = None,
    ) -> bool:
        session = self._active_sessions.get(run_id)
        if session is None:
            return False
        session.enqueue_steering(
            instruction,
            paper_ids=paper_ids,
            allow_discovery=allow_discovery,
        )
        return True

    async def validate_request(
        self,
        project_id: str,
        request: ResearchTaskRequest,
    ) -> tuple[set[str] | None, bool, list[PaperRecord], DraftDocument | None]:
        """Validate `paper_ids`, `allow_discovery`, and `draft_id` strictly before starting a run."""
        draft: DraftDocument | None = None
        if request.draft_id:
            draft = await self._local_index.get_draft(request.draft_id, project_id=project_id)
            if draft is None:
                raise ValueError(
                    f"Draft `{request.draft_id}` was not found in project `{project_id}`."
                )
        else:
            drafts = await self._local_index.list_drafts(project_id)
            draft = drafts[0] if drafts else None

        if request.paper_ids is None:
            allow_discovery = True if request.allow_discovery is None else request.allow_discovery
            papers = await self._local_index.list_papers(project_id)
            return None, allow_discovery, papers, draft

        cleaned = list(dict.fromkeys(pid.strip() for pid in request.paper_ids if pid.strip()))
        if not cleaned:
            raise ValueError("`paper_ids` must be non-empty when explicitly provided.")
        if len(cleaned) > request.max_papers:
            raise ValueError(
                f"Selected `paper_ids` count ({len(cleaned)}) exceeds `max_papers` ({request.max_papers})."
            )

        selected: list[PaperRecord] = []
        missing: list[str] = []
        for pid in cleaned:
            paper = await self._local_index.get_paper(project_id, pid)
            if paper is None:
                missing.append(pid)
            else:
                selected.append(paper)
        if missing:
            raise ValueError(
                f"Unauthorized or unknown paper_ids in project `{project_id}`: {', '.join(missing)}"
            )

        allow_discovery = False if request.allow_discovery is None else request.allow_discovery
        return set(cleaned), allow_discovery, selected, draft

    def _allowed_tool_names(
        self,
        *,
        request: ResearchTaskRequest,
        session: AgentSession,
        has_draft: bool,
        find_mode: str,
    ) -> set[str]:
        names: set[str] = {"recall_memory", "search_passages", "read_passage", "update_plan"}
        if has_draft:
            names.add("inspect_user_draft")
        if session.allow_discovery:
            names.update(
                {
                    "search_papers",
                    "trace_paper_references",
                    "get_paper_details",
                    "download_and_ingest_paper",
                }
            )
        elif session.allowed_paper_ids:
            names.update({"get_paper_details", "download_and_ingest_paper"})
        if find_mode != "disabled":
            names.add("find_evidence")
        if request.extract_evidence is not False:
            names.add("extract_evidence_facts")
        for action in request.actions:
            names.add(f"submit_{action}")
        return {n for n in names if self._tools.get(n) is not None}

    async def _prepare_turn(
        self,
        *,
        project: Project,
        request: ResearchTaskRequest,
        run_id: str,
        locale: Locale,
        allowed_paper_ids: set[str] | None,
        allow_discovery: bool,
        scoped_papers: list[PaperRecord],
        draft: DraftDocument | None,
        metered_llm: MeteredLLMProvider,
        budget: RunBudget,
        metrics: RunMetrics,
    ) -> tuple[AgentSession, ToolContext, MemoryPolicy]:
        scope_id = await self._memory_bridge.ensure_project_scope(project)
        prior_runs = [
            r for r in await self._local_index.list_runs(project.project_id) if r.run_id != run_id
        ]
        ingested_scoped = [p for p in scoped_papers if p.ingested]
        memory_policy = route_memory_policy(
            request,
            has_prior_runs=bool(prior_runs),
            paper_count=len(ingested_scoped),
        )

        memory_context = ""
        if memory_policy.use_for_planning:
            bundle = await self._memory_bridge.recall(
                project.project_id,
                scope_id,
                request.task,
                kind="paper",
                doc_ids=sorted(allowed_paper_ids) if allowed_paper_ids is not None else None,
                limit=4,
            )
            metrics.memory_backend = bundle.backend
            if memory_policy.use_for_generation and bundle.prepared_context.strip():
                memory_context = bundle.prepared_context.strip()
        else:
            metrics.memory_backend = "local_fallback"

        outlines: dict[str, list[str]] = {}
        for paper in ingested_scoped[:12]:
            outlines[paper.paper_id] = await self._local_index.list_paper_outline(
                project.project_id, paper.paper_id, max_sections=16
            )

        initial_preview = []
        if request.initial_evidence_preview and ingested_scoped:
            doc_ids = sorted(allowed_paper_ids) if allowed_paper_ids is not None else None
            initial_preview = await self._local_index.search_anchors_fts(
                project.project_id,
                request.task,
                kind="paper",
                doc_ids=doc_ids,
                limit=4,
                fallback=False,
            )

        state = ResearchState(
            objective=request.task,
            memory_policy=memory_policy,
            allowed_paper_ids=sorted(allowed_paper_ids) if allowed_paper_ids is not None else None,
        )
        state.record_papers([p.paper_id for p in ingested_scoped])

        initial_aliases: dict[str, str] = {}
        for anchor in initial_preview:
            initial_aliases[anchor.source_id] = (
                f"S{len(initial_aliases) + 1}"
                if anchor.source_id not in initial_aliases
                else initial_aliases[anchor.source_id]
            )

        system_prompt = build_harness_system_prompt(
            request.actions,
            require_extraction=(request.extract_evidence is True),
        )
        initial_user = build_harness_initial_prompt(
            request=request,
            draft=draft,
            papers=scoped_papers,
            outlines=outlines,
            allowed_paper_ids=sorted(allowed_paper_ids) if allowed_paper_ids is not None else None,
            allow_discovery=allow_discovery,
            memory_context=memory_context,
            initial_preview=initial_preview,
            source_aliases=initial_aliases,
            budget_summary=budget.summary_dict(),
        )
        session = AgentSession(
            system_prompt=system_prompt,
            initial_user_prompt=initial_user,
            state=state,
            allowed_paper_ids=allowed_paper_ids,
            allow_discovery=allow_discovery,
        )
        if initial_preview:
            session.record_visible_anchors(initial_preview, source_tool="initial_preview")

        tool_ctx = ToolContext(
            project_id=project.project_id,
            scope_id=scope_id,
            settings=self._settings,
            local_index=self._local_index,
            memory_bridge=self._memory_bridge,
            search_aggregator=self._search_aggregator,
            llm=metered_llm,
            draft_id=draft.draft_id if draft else None,
            local_recall_only=not memory_policy.use_for_retrieval,
            allowed_paper_ids=set(allowed_paper_ids) if allowed_paper_ids is not None else None,
            allow_discovery=allow_discovery,
            find_evidence_mode=request.find_evidence_mode or "rank",
            verify_rounds_remaining=budget.remaining_verify_rounds(),
            visible_source_ids=set(session.visible_source_ids),
            artifacts=HarnessTurnArtifacts(locale=locale),
        )
        for anchor in initial_preview:
            tool_ctx.register_source_alias(anchor.source_id)
        return session, tool_ctx, memory_policy

    async def _execute_loop(
        self,
        *,
        request: ResearchTaskRequest,
        session: AgentSession,
        tool_ctx: ToolContext,
        draft: DraftDocument | None,
        metered_llm: MeteredLLMProvider,
        budget: RunBudget,
        metrics: RunMetrics,
        emit: Callable[[TraceEventType, dict[str, Any]], Awaitable[None]],
    ) -> tuple[str, str, str | None, list[ResolvedCitation], str | None]:
        find_mode = request.find_evidence_mode or "rank"
        delivered_answer: str | None = None
        committed_citations: list[ResolvedCitation] = []
        stop_reason = ""
        final_status = "completed"
        error_msg: str | None = None
        delivery_tool_attempts = 0

        while budget.can_sample():
            applied = session.apply_pending_inputs(
                tool_ctx.staged_deliverables,
                tool_ctx=tool_ctx,
                draft_id=draft.draft_id if draft else None,
            )
            if applied:
                await emit(
                    "steering_applied",
                    {
                        "count": len(applied),
                        "scope_version": session.scope_version,
                        "allowed_paper_ids": session.state.allowed_paper_ids,
                        "allow_discovery": session.allow_discovery,
                    },
                )

            step_index = budget.model_steps_used + 1
            scope_version_at_sample = session.scope_version
            allowed_names = self._allowed_tool_names(
                request=request,
                session=session,
                has_draft=draft is not None,
                find_mode=find_mode,
            )
            # On the final allowed model step, force structured deliverable submission if still missing
            missing_actions = [
                a for a in dict.fromkeys(request.actions) if a not in tool_ctx.staged_deliverables
            ]
            if missing_actions and budget.model_steps_used == budget.max_model_steps - 1:
                submit_names = {f"submit_{a}" for a in missing_actions}
                scoped_submit = allowed_names & submit_names
                if scoped_submit:
                    allowed_names = scoped_submit
                    tools_list = ", ".join(f"`{n}`" for n in sorted(scoped_submit))
                    session.record_feedback(
                        f"[Final step] Submit required deliverable(s) now using {tools_list} "
                        "based only on retrieved evidence (citing short handles like `[cite:S1]`)."
                    )
            step_tools = self._tools.definitions_for(sorted(allowed_names))
            compactions_before = session.state.compaction_count
            bounded_messages = session.build_bounded_messages()
            if session.state.compaction_count > compactions_before:
                await emit("context_compacted", {"compaction_count": session.state.compaction_count})

            await emit(
                "step_started",
                {
                    "step": step_index,
                    "tool_count": len(step_tools),
                    "scope_version": scope_version_at_sample,
                },
            )

            budget.consume_model_step()
            with metered_llm.scoped(call_group="main", parent_call_id=f"step_{step_index}"):
                reply = await metered_llm.chat(
                    bounded_messages,
                    tools=step_tools or None,
                    temperature=0.0,
                )
            budget.record_tokens(metered_llm.summary().total_tokens)
            session.record_assistant(reply)

            # Re-apply steering BEFORE dispatching calls so revoked tools never execute (P1-6)
            post_sample_steering = session.apply_pending_inputs(
                tool_ctx.staged_deliverables,
                tool_ctx=tool_ctx,
                draft_id=draft.draft_id if draft else None,
            )
            if post_sample_steering:
                allowed_names = self._allowed_tool_names(
                    request=request,
                    session=session,
                    has_draft=draft is not None,
                    find_mode=find_mode,
                )
                await emit(
                    "steering_applied",
                    {
                        "count": len(post_sample_steering),
                        "scope_version": session.scope_version,
                        "allowed_paper_ids": session.state.allowed_paper_ids,
                        "allow_discovery": session.allow_discovery,
                    },
                )

            if reply.tool_calls:
                dispatch = await self._dispatcher.dispatch(
                    tool_calls=reply.tool_calls,
                    allowed_tool_names=allowed_names,
                    session=session,
                    tool_ctx=tool_ctx,
                    budget=budget,
                    emit=emit,
                )
                metrics.total_tool_calls += dispatch.tool_calls_executed
                metrics.successful_tool_calls += dispatch.tool_calls_succeeded
                metrics.failed_tool_calls += dispatch.tool_calls_failed
                metrics.sub_tool_calls += dispatch.sub_tool_calls
                if dispatch.protocol_error:
                    return "failed", "protocol_error", None, [], dispatch.protocol_error
                session.record_tool_results(dispatch.tool_messages)
                await emit(
                    "step_completed",
                    {
                        "step": step_index,
                        "tool_calls": len(reply.tool_calls),
                        "has_new_material": dispatch.has_new_material,
                    },
                )
                if dispatch.attempted_delivery and not dispatch.has_new_material:
                    delivery_tool_attempts += 1
                    # Allow up to 2 delivery-tool validation retries without tripping research stagnation
                    if delivery_tool_attempts <= 2:
                        continue
                if budget.record_step_progress(has_new_material=dispatch.has_new_material):
                    stop_reason = budget.stop_reason()
                    break
                continue

            outcome = await self._delivery.try_deliver(
                session=session,
                request=request,
                reply=reply,
                tool_ctx=tool_ctx,
                scope_version_at_sample=scope_version_at_sample,
            )
            await emit(
                "step_completed",
                {"step": step_index, "tool_calls": 0, "committed": outcome.committed},
            )
            if outcome.committed:
                return "completed", "delivered", outcome.answer, outcome.citations or [], None

            await emit("delivery_rejected", {"step": step_index, "reason": outcome.feedback})
            if outcome.failed_permanently:
                return "failed", "delivery_validation_failed", None, [], outcome.feedback
            session.record_feedback(f"[Delivery check failed] {outcome.feedback}")

        if not stop_reason:
            stop_reason = budget.stop_reason() or "budget_exhausted"

        hard_budget_ok = (
            budget.model_steps_used < budget.max_model_steps
            and (budget.max_tokens is None or budget.tokens_used < budget.max_tokens)
            and (budget.deadline_seconds is None or budget.elapsed_seconds() < budget.deadline_seconds)
        )

        # On stagnation in free-QA mode, allow one tool-free boundary wrap-up ONLY within hard budgets
        if (
            stop_reason == "stagnation_stop"
            and not request.actions
            and not delivered_answer
            and hard_budget_ok
        ):
            wrap_msgs = [
                *session.build_bounded_messages(),
                ChatMessage(
                    role="user",
                    content=(
                        "No additional tool calls are available. Summarize only what is directly supported "
                        "by the passages already retrieved (citing exact short handles like `[cite:S1]`), "
                        "and explicitly state if the requested information is not reported in the authorized paper(s)."
                    ),
                ),
            ]
            scope_ver_wrap = session.scope_version
            budget.consume_model_step()
            with metered_llm.scoped(call_group="wrap_up"):
                wrap_reply = await metered_llm.chat(wrap_msgs, tools=None, temperature=0.0)
            budget.record_tokens(metered_llm.summary().total_tokens)
            session.record_assistant(wrap_reply)
            outcome = await self._delivery.try_deliver(
                session=session,
                request=request,
                reply=wrap_reply,
                tool_ctx=tool_ctx,
                scope_version_at_sample=scope_ver_wrap,
            )
            if outcome.committed:
                delivered_answer = outcome.answer
                committed_citations = outcome.citations or []
            else:
                final_status = "failed"
                error_msg = outcome.feedback
        elif request.actions:
            missing = [
                a for a in dict.fromkeys(request.actions) if a not in tool_ctx.staged_deliverables
            ]
            if (
                missing
                and stop_reason == "stagnation_stop"
                and hard_budget_ok
                and budget.remaining_tool_calls() >= len(missing)
            ):
                submit_names = {f"submit_{a}" for a in missing}
                wrap_tools = self._tools.definitions_for(sorted(submit_names))
                if wrap_tools:
                    tools_desc = ", ".join(f"`{t.name}`" for t in wrap_tools)
                    wrap_msgs = [
                        *session.build_bounded_messages(),
                        ChatMessage(
                            role="user",
                            content=(
                                f"Research budget reached stagnation. Call {tools_desc} now to stage "
                                "the required deliverable(s) strictly from already-retrieved evidence "
                                "(use exact short handles like `[cite:S1]` and state missing dimensions explicitly)."
                            ),
                        ),
                    ]
                    budget.consume_model_step()
                    with metered_llm.scoped(call_group="wrap_up"):
                        wrap_reply = await metered_llm.chat(
                            wrap_msgs, tools=wrap_tools, temperature=0.0
                        )
                    budget.record_tokens(metered_llm.summary().total_tokens)
                    session.record_assistant(wrap_reply)
                    if wrap_reply.tool_calls:
                        wrap_dispatch = await self._dispatcher.dispatch(
                            tool_calls=wrap_reply.tool_calls,
                            allowed_tool_names=submit_names,
                            session=session,
                            tool_ctx=tool_ctx,
                            budget=budget,
                            emit=emit,
                        )
                        metrics.total_tool_calls += wrap_dispatch.tool_calls_executed
                        metrics.successful_tool_calls += wrap_dispatch.tool_calls_succeeded
                        metrics.failed_tool_calls += wrap_dispatch.tool_calls_failed
                        metrics.sub_tool_calls += wrap_dispatch.sub_tool_calls
                        session.record_tool_results(wrap_dispatch.tool_messages)
                    missing = [
                        a
                        for a in dict.fromkeys(request.actions)
                        if a not in tool_ctx.staged_deliverables
                    ]
            if missing:
                final_status = "failed"
                error_msg = f"Stopped ({stop_reason}) before staging required deliverable(s): {', '.join(missing)}."
            else:
                committed_citations = self._delivery.collect_staged_citations(
                    tool_ctx.staged_deliverables, request.actions
                )
        else:
            final_status = "failed"
            error_msg = f"Stopped ({stop_reason}) before producing a validated answer."

        return final_status, stop_reason, delivered_answer, committed_citations, error_msg

    def _populate_metering(
        self,
        metrics: RunMetrics,
        metered_llm: MeteredLLMProvider,
        started: float,
        budget: RunBudget,
    ) -> None:
        usage = metered_llm.summary()
        metrics.model_requests = usage.model_requests
        metrics.logical_llm_calls = usage.logical_llm_calls
        metrics.prompt_tokens = usage.prompt_tokens
        metrics.completion_tokens = usage.completion_tokens
        metrics.total_tokens = usage.total_tokens
        metrics.unknown_usage_calls = usage.unknown_usage_calls
        metrics.llm_ms = usage.llm_ms
        metrics.verify_rounds_used = budget.verify_rounds_used
        metrics.duration_ms = int((time.perf_counter() - started) * 1000)

    async def run(
        self,
        project: Project,
        request: ResearchTaskRequest,
        *,
        run_id: str | None = None,
        on_event: EventCallback | None = None,
    ) -> ResearchRunResult:
        """Execute one complete RFC 0001 native tool-calling research turn."""
        started = time.perf_counter()
        rid = run_id or f"run_{uuid.uuid4().hex[:12]}"
        seq = 0
        locale: Locale = request.locale or self._settings.locale

        allowed_paper_ids, allow_discovery, scoped_papers, draft = await self.validate_request(
            project.project_id, request
        )

        run_result = ResearchRunResult(
            run_id=rid,
            project_id=project.project_id,
            draft_id=draft.draft_id if draft else request.draft_id,
            task=request.task,
            actions=list(request.actions),
            status="running",
            engine_used="harness",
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
        metered_llm = (
            self._llm
            if isinstance(self._llm, MeteredLLMProvider)
            else MeteredLLMProvider(self._llm)
        )
        find_mode = request.find_evidence_mode or "rank"
        max_verify = min(request.max_replan_rounds, self._settings.max_verify_rounds)
        budget = RunBudget(
            max_model_steps=request.max_model_steps or self._settings.max_model_steps,
            max_tool_calls=self._settings.max_tool_calls_per_run,
            max_papers=request.max_papers,
            max_verify_rounds=max_verify if find_mode == "verify" else 0,
        )

        try:
            session, tool_ctx, memory_policy = await self._prepare_turn(
                project=project,
                request=request,
                run_id=rid,
                locale=locale,
                allowed_paper_ids=allowed_paper_ids,
                allow_discovery=allow_discovery,
                scoped_papers=scoped_papers,
                draft=draft,
                metered_llm=metered_llm,
                budget=budget,
                metrics=metrics,
            )
            self._active_sessions[rid] = session
            run_result.research_state = session.state

            await emit(
                "run_started",
                {
                    "engine": "harness",
                    "task": request.task,
                    "actions": request.actions,
                    "draft_id": draft.draft_id if draft else None,
                    "allowed_paper_ids": session.state.allowed_paper_ids,
                    "allow_discovery": allow_discovery,
                    "find_evidence_mode": find_mode,
                },
            )

            final_status, stop_reason, delivered_answer, committed_citations, err = (
                await self._execute_loop(
                    request=request,
                    session=session,
                    tool_ctx=tool_ctx,
                    draft=draft,
                    metered_llm=metered_llm,
                    budget=budget,
                    metrics=metrics,
                    emit=emit,
                )
            )

            if tool_ctx.artifacts.plan_updates:
                subtasks = [
                    SubTask(
                        subtask_id=u["subtask_id"],
                        goal=u["goal"],
                        status=u["status"],
                    )
                    for u in tool_ctx.artifacts.plan_updates
                ]
                run_result.plan = ResearchPlan(objective=request.task, subtasks=subtasks)
                session.state.aspects = [
                    ResearchAspect(
                        aspect_id=u["subtask_id"],
                        question=u["goal"],
                        status="supported" if u["status"] == "done" else "pending",
                    )
                    for u in tool_ctx.artifacts.plan_updates
                ]

            run_result.answer = delivered_answer
            run_result.augment = tool_ctx.staged_deliverables.get("augment")
            run_result.compare = tool_ctx.staged_deliverables.get("compare")
            run_result.rewrite = tool_ctx.staged_deliverables.get("rewrite")
            run_result.error = err

            dedup_citations: dict[str, ResolvedCitation] = {
                c.source_id: c for c in committed_citations
            }
            metrics.total_citations = len(committed_citations)
            metrics.verified_citations = sum(1 for c in committed_citations if c.verified)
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
            metrics.papers_ingested = len(session.state.visited_papers)
            self._populate_metering(metrics, metered_llm, started, budget)

            session.state.stop_reason = stop_reason
            run_result.papers_used = list(session.state.visited_papers)
            run_result.citations = list(dedup_citations.values())
            run_result.metrics = metrics
            run_result.stop_reason = stop_reason
            run_result.status = final_status  # type: ignore[assignment]
            run_result.completed_at = utc_now()

            if final_status == "completed" and memory_policy.persist_findings:
                await self._persist_findings(tool_ctx.scope_id, rid, request.task, run_result, metrics)

            await self._local_index.save_run(run_result)
            await emit(
                "run_completed" if final_status == "completed" else "run_failed",
                {"stop_reason": stop_reason, "metrics": metrics.model_dump(mode="json")},
            )
            return run_result

        except asyncio.CancelledError:
            logger.info("Ajisai harness run %s cancelled", rid)
            self._populate_metering(metrics, metered_llm, started, budget)
            run_result.status = "cancelled"
            run_result.stop_reason = "cancelled"
            run_result.error = "Cancelled by user"
            run_result.metrics = metrics
            run_result.completed_at = utc_now()
            await asyncio.shield(self._local_index.save_run(run_result))
            await asyncio.shield(emit("run_cancelled", {"reason": "cancelled_by_user"}))
            return run_result

        except Exception as exc:
            logger.exception("Ajisai harness run %s failed", rid)
            self._populate_metering(metrics, metered_llm, started, budget)
            run_result.status = "failed"
            run_result.stop_reason = "exception"
            run_result.error = str(exc)
            run_result.metrics = metrics
            run_result.completed_at = utc_now()
            await self._local_index.save_run(run_result)
            await emit("run_failed", {"error": str(exc)})
            return run_result

        finally:
            self._active_sessions.pop(rid, None)

    async def _persist_findings(
        self,
        scope_id: str,
        run_id: str,
        task: str,
        run_result: ResearchRunResult,
        metrics: RunMetrics,
    ) -> None:
        parts: list[str] = []
        if run_result.answer:
            parts.append(f"Answer: {run_result.answer[:400]}")
        if run_result.augment and run_result.augment.summary:
            parts.append(f"Augment: {run_result.augment.summary}")
        if run_result.compare and run_result.compare.summary:
            parts.append(f"Compare: {run_result.compare.summary}")
        if run_result.rewrite and run_result.rewrite.summary:
            parts.append(f"Rewrite: {run_result.rewrite.summary}")
        if not parts:
            return
        t_mem = time.perf_counter()
        await self._memory_bridge.remember_finding(
            scope_id,
            text=f"[Task: {task}] " + " | ".join(parts),
            kind="fact",
            reason=f"Ajisai harness run {run_id}",
        )
        metrics.memory_ms += int((time.perf_counter() - t_mem) * 1000)
