"""Validated, parallel-safe tool dispatcher enforcing call-ID pairing, capabilities, and budgets."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from ajisai.agent.decisions import summarize_tool_data
from ajisai.agent.harness.budget import RunBudget
from ajisai.agent.harness.session import AgentSession, canonical_args_key
from ajisai.models.agent import TraceEventType
from ajisai.providers.base import ChatMessage, ToolCall
from ajisai.tools.registry import ToolContext, ToolRegistry, ToolResult

EmitFn = Callable[[TraceEventType, dict[str, Any]], Awaitable[None]]


@dataclass
class DispatchResult:
    """Outcome of dispatching one assistant turn's `tool_calls` batch."""

    tool_messages: list[ChatMessage] = field(default_factory=list)
    tool_calls_executed: int = 0
    tool_calls_succeeded: int = 0
    tool_calls_failed: int = 0
    sub_tool_calls: int = 0
    has_new_material: bool = False
    protocol_error: str | None = None
    ingested_paper_ids: list[str] = field(default_factory=list)


def _validate_required_args(schema: dict[str, Any], arguments: dict[str, Any]) -> str | None:
    required = schema.get("required") or []
    missing = [key for key in required if key not in arguments or arguments[key] is None]
    if missing:
        return f"Missing required parameter(s): {', '.join(missing)}"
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

        # Reserve budget upfront for the full batch (RFC §4.3)
        granted_slots = budget.reserve_tool_batch(len(tool_calls))

        ordered_messages: list[ChatMessage | None] = [None] * len(tool_calls)
        read_tasks: list[tuple[int, ToolCall, str]] = []
        write_tasks: list[tuple[int, ToolCall, str]] = []
        prev_visible_count = len(session.visible_source_ids)
        prev_staged_keys = dict(tool_ctx.staged_deliverables)
        prev_find_runs = len(tool_ctx.runtime_artifacts.get("find_evidence_runs", []))

        for idx, tc in enumerate(tool_calls):
            if idx >= granted_slots:
                res.tool_calls_failed += 1
                ordered_messages[idx] = _error_msg(
                    tc, "Tool call budget exhausted for this run. Summarize or deliver with existing evidence."
                )
                continue
            if tc.parse_error:
                res.tool_calls_failed += 1
                ordered_messages[idx] = _error_msg(tc, tc.parse_error)
                continue
            if tc.name not in allowed_tool_names:
                res.tool_calls_failed += 1
                ordered_messages[idx] = _error_msg(
                    tc, f"Tool `{tc.name}` is not allowed in the current scope or run mode."
                )
                continue
            tool = self._registry.get(tc.name)
            if tool is None:
                res.tool_calls_failed += 1
                ordered_messages[idx] = _error_msg(tc, f"Unknown tool `{tc.name}`.")
                continue
            arg_err = _validate_required_args(tool.parameters, tc.arguments)
            if arg_err:
                res.tool_calls_failed += 1
                ordered_messages[idx] = _error_msg(tc, arg_err)
                continue

            cache_key = canonical_args_key(
                tc.name, tc.arguments, session.allowed_paper_ids, session.scope_version
            )
            if tool.read_only and cache_key in session.observation_cache:
                ordered_messages[idx] = _ok_msg(tc, session.observation_cache[cache_key])
                continue

            if tool.read_only:
                read_tasks.append((idx, tc, cache_key))
            else:
                write_tasks.append((idx, tc, cache_key))

        sem = asyncio.Semaphore(self._max_parallel)

        async def _execute_one(idx: int, tc: ToolCall, cache_key: str, *, is_read: bool) -> None:
            res.tool_calls_executed += 1
            await emit("tool_called", {"tool": tc.name, "call_id": tc.id, "arguments": tc.arguments})
            tool_result: ToolResult = await self._registry.invoke(tc.name, tool_ctx, **tc.arguments)
            if tool_result.ok:
                res.tool_calls_succeeded += 1
                payload = json.dumps({"ok": True, **tool_result.data}, ensure_ascii=False)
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
                if tc.name == "download_and_ingest_paper":
                    pid = str(tool_result.data.get("paper_id") or "")
                    if pid:
                        res.ingested_paper_ids.append(pid)
                        session.state.record_papers([pid])
                        await emit(
                            "paper_ingested",
                            {
                                "paper_id": pid,
                                "title": tool_result.data.get("title"),
                                "mode": tool_result.data.get("ingested_mode"),
                                "anchor_count": tool_result.data.get("anchor_count", 0),
                            },
                        )
                    if not tool_result.data.get("already_ingested"):
                        res.has_new_material = True
                elif tc.name == "update_plan":
                    await emit("plan_updated", {"subtasks": tool_result.data.get("subtasks", [])})
                elif tc.name in {"search_papers", "trace_paper_references"} and tool_result.data.get("count", 0) > 0:
                    res.has_new_material = True
                elif tc.name == "inspect_user_draft" and tool_result.data.get("found"):
                    res.has_new_material = True
                elif tc.name == "extract_evidence_facts" and tool_result.data.get("count", 0) > 0:
                    res.has_new_material = True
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

        if read_tasks:
            async def _run_read(item: tuple[int, ToolCall, str]) -> None:
                async with sem:
                    await _execute_one(*item, is_read=True)

            await asyncio.gather(*(_run_read(item) for item in read_tasks))

        for item in write_tasks:
            await _execute_one(*item, is_read=False)

        # Sync verify round consumption and sub-tool metrics from find_evidence runs
        find_runs = tool_ctx.runtime_artifacts.get("find_evidence_runs", [])
        for run_rec in find_runs[prev_find_runs:]:
            res.sub_tool_calls += int(run_rec.get("sub_tool_calls", 0))
            if run_rec.get("mode_executed") == "verify":
                budget.consume_verify_round()

        if session.sync_visible_from_context(tool_ctx.visible_source_ids) > 0:
            res.has_new_material = True
        if len(session.visible_source_ids) > prev_visible_count:
            res.has_new_material = True
        if tool_ctx.staged_deliverables != prev_staged_keys:
            res.has_new_material = True

        res.tool_messages = [m for m in ordered_messages if m is not None]
        return res
