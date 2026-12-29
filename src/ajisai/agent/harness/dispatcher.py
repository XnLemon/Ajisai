"""Validated, parallel-safe tool dispatcher enforcing call-ID pairing, capabilities, and budgets."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from ajisai.agent.harness.budget import RunBudget
from ajisai.agent.harness.session import AgentSession, canonical_args_key
from ajisai.models.agent import TraceEventType
from ajisai.providers.base import ChatMessage, ToolCall
from ajisai.tools.registry import ToolContext, ToolRegistry, ToolResult
from ajisai.tools.summaries import summarize_tool_data

EmitFn = Callable[[TraceEventType, dict[str, Any]], Awaitable[None]]


_DELIVERY_TOOL_NAMES = frozenset({"submit_augment", "submit_compare", "submit_rewrite"})
_HANDLE_PROJECTION_TOOLS = frozenset(
    {
        "search_passages",
        "read_passage",
        "find_evidence",
        "recall_memory",
        "extract_evidence_facts",
    }
)


def _project_source_handles(value: Any, ctx: ToolContext) -> Any:
    """Return a copy of tool result data with canonical `source_id` values mapped to short handles."""
    if isinstance(value, dict):
        projected: dict[str, Any] = {}
        for key, item in value.items():
            if key in {"source_id", "requested_source_id"} and isinstance(item, str) and item.strip():
                projected[key] = ctx.register_source_alias(item)
            else:
                projected[key] = _project_source_handles(item, ctx)
        return projected
    if isinstance(value, list):
        return [_project_source_handles(elem, ctx) for elem in value]
    return value


@dataclass
class DispatchResult:
    """Outcome of dispatching one assistant turn's `tool_calls` batch."""

    tool_messages: list[ChatMessage] = field(default_factory=list)
    tool_calls_executed: int = 0
    tool_calls_succeeded: int = 0
    tool_calls_failed: int = 0
    sub_tool_calls: int = 0
    has_new_material: bool = False
    attempted_delivery: bool = False
    protocol_error: str | None = None
    ingested_paper_ids: list[str] = field(default_factory=list)


_JSON_TYPE_CHECKS: dict[str, Callable[[Any], bool]] = {
    "string": lambda v: isinstance(v, str),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
    "boolean": lambda v: isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
}


def _validate_args(schema: dict[str, Any], arguments: dict[str, Any]) -> str | None:
    required = schema.get("required") or []
    missing = [key for key in required if key not in arguments or arguments[key] is None]
    if missing:
        return f"Missing required parameter(s): {', '.join(missing)}"
    props = schema.get("properties") or {}
    for key, val in arguments.items():
        if val is None or key not in props:
            continue
        expected = props[key].get("type")
        checker = _JSON_TYPE_CHECKS.get(expected) if isinstance(expected, str) else None
        if checker is not None and not checker(val):
            return f"Parameter `{key}` must be of type `{expected}`, got `{type(val).__name__}`."
    return None


def _error_msg(tc: ToolCall, error: str) -> ChatMessage:
    return ChatMessage(
        role="tool",
        tool_call_id=tc.id,
        name=tc.name,
        content=json.dumps({"ok": False, "error": error}, ensure_ascii=False),
    )


def _ok_msg(tc: ToolCall, content: str) -> ChatMessage:
    return ChatMessage(
        role="tool",
        tool_call_id=tc.id,
        name=tc.name,
        content=content,
    )


class ToolDispatcher:
    """Executes native model tool calls with strict pairing, concurrency control, and caching."""

    def __init__(self, registry: ToolRegistry, *, max_parallel: int = 4) -> None:
        self._registry = registry
        self._max_parallel = max(1, max_parallel)

    async def dispatch(
        self,
        *,
        tool_calls: list[ToolCall],
        allowed_tool_names: set[str],
        session: AgentSession,
        tool_ctx: ToolContext,
        budget: RunBudget,
        emit: EmitFn,
    ) -> DispatchResult:
        res = DispatchResult()
        if not tool_calls:
            return res

        # 1. Protocol integrity: reject missing or duplicate call IDs before executing anything
        seen_ids: set[str] = set()
        for tc in tool_calls:
            if not tc.id or not tc.id.strip():
                res.protocol_error = "Protocol error: tool_call returned without an id."
                return res
            if tc.id in seen_ids:
                res.protocol_error = f"Protocol error: duplicate tool_call_id `{tc.id}`."
                return res
            seen_ids.add(tc.id)

        # 2. Sync live scope boundaries onto ToolContext before execution
        tool_ctx.allowed_paper_ids = (
            set(session.allowed_paper_ids) if session.allowed_paper_ids is not None else None
        )
        tool_ctx.allow_discovery = session.allow_discovery
        tool_ctx.scope_version = session.scope_version
        tool_ctx.verify_rounds_remaining = budget.remaining_verify_rounds()

        ordered_messages: list[ChatMessage | None] = [None] * len(tool_calls)
        pending_read: list[tuple[int, ToolCall, str, dict[str, Any]]] = []
        pending_write: list[tuple[int, ToolCall, str, dict[str, Any]]] = []
        prev_staged_keys = dict(tool_ctx.staged_deliverables)
        prev_find_runs = len(tool_ctx.artifacts.find_evidence_runs)

        async def _reject_call(idx: int, tc: ToolCall, error: str) -> None:
            res.tool_calls_executed += 1
            res.tool_calls_failed += 1
            ordered_messages[idx] = _error_msg(tc, error)
            await emit(
                "tool_failed",
                {"tool": tc.name, "call_id": tc.id, "duration_ms": 0, "error": error},
            )

        # Pre-check cache & validation BEFORE reserving budget slots (cached hits are free)
        runnable_items: list[tuple[int, ToolCall, str, bool, dict[str, Any]]] = []
        for idx, tc in enumerate(tool_calls):
            if tc.parse_error:
                await _reject_call(idx, tc, tc.parse_error)
                continue
            if tc.name not in allowed_tool_names:
                await _reject_call(
                    idx, tc, f"Tool `{tc.name}` is not allowed in the current scope or run mode."
                )
                continue
            tool = self._registry.get(tc.name)
            if tool is None:
                await _reject_call(idx, tc, f"Unknown tool `{tc.name}`.")
                continue
            arg_err = _validate_args(tool.parameters, tc.arguments)
            if arg_err:
                await _reject_call(idx, tc, arg_err)
                continue

            cache_key = canonical_args_key(
                tc.name, tc.arguments, session.allowed_paper_ids, session.scope_version
            )
            if tool.read_only and cache_key in session.observation_cache:
                ordered_messages[idx] = _ok_msg(tc, session.observation_cache[cache_key])
                continue

            runnable_items.append((idx, tc, cache_key, tool.read_only, dict(tc.arguments)))

        granted_slots = budget.reserve_tool_batch(len(runnable_items))
        verify_available = budget.remaining_verify_rounds()

        for slot_idx, (idx, tc, cache_key, is_read, exec_args) in enumerate(runnable_items):
            if slot_idx >= granted_slots:
                await _reject_call(
                    idx,
                    tc,
                    "Tool call budget exhausted for this run. Summarize or deliver with existing evidence.",
                )
                continue
            # Atomically reserve verify slots BEFORE concurrent dispatch (prevents P0-7 race)
            if tc.name == "find_evidence" and exec_args.get("mode") == "verify":
                if tool_ctx.find_evidence_mode == "verify" and verify_available > 0:
                    exec_args["_verify_granted"] = True
                    verify_available -= 1
                else:
                    exec_args["_verify_granted"] = False
            if is_read:
                pending_read.append((idx, tc, cache_key, exec_args))
            else:
                pending_write.append((idx, tc, cache_key, exec_args))

        sem = asyncio.Semaphore(self._max_parallel)

        async def _execute_one(
            idx: int, tc: ToolCall, cache_key: str, exec_args: dict[str, Any], *, is_read: bool
        ) -> None:
            # Enforce max_papers on ingestion of new papers when discovery is enabled
            if tc.name == "download_and_ingest_paper":
                pid = str(exec_args.get("paper_id") or "").strip()
                existing = await tool_ctx.local_index.get_paper(tool_ctx.project_id, pid)
                already_ingested = bool(existing and existing.ingested)
                if not already_ingested and len(session.state.visited_papers) >= budget.max_papers:
                    await _reject_call(
                        idx,
                        tc,
                        f"Paper ingestion budget exhausted (`max_papers={budget.max_papers}`).",
                    )
                    return

            res.tool_calls_executed += 1
            if tc.name in _DELIVERY_TOOL_NAMES:
                res.attempted_delivery = True
            await emit("tool_called", {"tool": tc.name, "call_id": tc.id, "arguments": tc.arguments})
            tool_result: ToolResult = await self._registry.invoke(tc.name, tool_ctx, **exec_args)
            if tool_result.ok:
                res.tool_calls_succeeded += 1
                llm_data = (
                    _project_source_handles(tool_result.data, tool_ctx)
                    if tc.name in _HANDLE_PROJECTION_TOOLS
                    else tool_result.data
                )
                payload = json.dumps({"ok": True, **llm_data}, ensure_ascii=False)
                if is_read:
                    session.observation_cache[cache_key] = payload
                ordered_messages[idx] = _ok_msg(tc, payload)
                await emit(
                    "tool_succeeded",
                    {
                        "tool": tc.name,
                        "call_id": tc.id,
                        "duration_ms": tool_result.duration_ms,
                        "summary": summarize_tool_data(tc.name, tool_result.data),
                    },
                )
                self._record_tool_effects(tc, tool_result, session, tool_ctx, res)
                if tc.name == "download_and_ingest_paper":
                    pid = str(tool_result.data.get("paper_id") or "")
                    if pid:
                        await emit(
                            "paper_ingested",
                            {
                                "paper_id": pid,
                                "title": tool_result.data.get("title"),
                                "mode": tool_result.data.get("ingested_mode"),
                                "anchor_count": tool_result.data.get("anchor_count", 0),
                            },
                        )
                elif tc.name == "update_plan":
                    await emit("plan_updated", {"subtasks": tool_result.data.get("subtasks", [])})
            else:
                res.tool_calls_failed += 1
                ordered_messages[idx] = _error_msg(tc, tool_result.error or "Tool execution failed.")
                await emit(
                    "tool_failed",
                    {
                        "tool": tc.name,
                        "call_id": tc.id,
                        "duration_ms": tool_result.duration_ms,
                        "error": tool_result.error,
                    },
                )

        if pending_read:

            async def _run_read(item: tuple[int, ToolCall, str, dict[str, Any]]) -> None:
                async with sem:
                    await _execute_one(*item, is_read=True)

            await asyncio.gather(*(_run_read(item) for item in pending_read))

        for item in pending_write:
            await _execute_one(*item, is_read=False)

        # Sync verify consumption strictly for runs that executed a replan retrieval
        for run_rec in tool_ctx.artifacts.find_evidence_runs[prev_find_runs:]:
            res.sub_tool_calls += int(run_rec.get("sub_tool_calls", 0))
            if run_rec.get("mode_executed") == "verify" and run_rec.get("replan_count", 0) > 0:
                budget.consume_verify_round()
        tool_ctx.verify_rounds_remaining = budget.remaining_verify_rounds()

        new_vis, new_full = session.sync_from_context(
            tool_ctx.visible_source_ids, tool_ctx.full_read_source_ids
        )
        if new_vis > 0 or new_full > 0 or tool_ctx.staged_deliverables != prev_staged_keys:
            res.has_new_material = True

        res.tool_messages = [m for m in ordered_messages if m is not None]
        return res

    @staticmethod
    def _record_tool_effects(
        tc: ToolCall,
        tool_result: ToolResult,
        session: AgentSession,
        tool_ctx: ToolContext,
        res: DispatchResult,
    ) -> None:
        data = tool_result.data
        if tc.name == "download_and_ingest_paper":
            pid = str(data.get("paper_id") or "")
            if pid:
                res.ingested_paper_ids.append(pid)
                session.state.record_papers([pid])
                session.authorize_discovered_paper(pid)
                tool_ctx.allowed_paper_ids = (
                    set(session.allowed_paper_ids)
                    if session.allowed_paper_ids is not None
                    else None
                )
            if not data.get("already_ingested"):
                res.has_new_material = True
        elif tc.name in {"search_papers", "trace_paper_references"}:
            papers = data.get("papers") or []
            if papers:
                res.has_new_material = True
                for item in papers:
                    pid = str(item.get("paper_id") or "")
                    if pid:
                        session.authorize_discovered_paper(pid)
                tool_ctx.allowed_paper_ids = (
                    set(session.allowed_paper_ids)
                    if session.allowed_paper_ids is not None
                    else None
                )
        elif tc.name == "get_paper_details":
            pid = str((data.get("paper") or {}).get("paper_id") or "")
            if pid and pid not in session.inspected_paper_details:
                session.inspected_paper_details.add(pid)
                res.has_new_material = True
        elif tc.name == "inspect_user_draft" and data.get("found"):
            res.has_new_material = True
        elif tc.name == "extract_evidence_facts" and data.get("count", 0) > 0:
            res.has_new_material = True
        elif tc.name == "update_plan" and data.get("updated"):
            res.has_new_material = True
        elif tc.name in {"search_passages", "recall_memory", "find_evidence"}:
            for p in data.get("passages") or data.get("anchors") or []:
                sid = str(p.get("source_id") or "")
                doc_id = str(p.get("doc_id") or "")
                kind = str(p.get("kind") or "paper")
                if sid:
                    session.source_doc_map[sid] = (kind, doc_id)
        elif tc.name == "read_passage":
            for p in data.get("passages") or []:
                sid = str(p.get("source_id") or "")
                doc_id = str(p.get("doc_id") or "")
                if sid:
                    session.source_doc_map[sid] = ("paper", doc_id)
