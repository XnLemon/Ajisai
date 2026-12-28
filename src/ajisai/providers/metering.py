"""Unified metering wrapper tracking every LLM request, token count, and call lineage."""

from __future__ import annotations

import contextlib
import contextvars
import time
import uuid
from collections.abc import Iterator
from typing import TypeVar

from pydantic import BaseModel, Field

from ajisai.providers.base import ChatMessage, ChatResponse, LLMProvider, ToolDefinition

T = TypeVar("T", bound=BaseModel)

_CURRENT_CALL_GROUP: contextvars.ContextVar[str] = contextvars.ContextVar(
    "ajisai_llm_call_group", default="main"
)
_CURRENT_PARENT_CALL_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "ajisai_llm_parent_call_id", default=None
)


class LLMCallRecord(BaseModel):
    """Per-request accounting record captured through MeteredLLMProvider."""

    call_id: str
    parent_call_id: str | None = None
    call_group: str = "main"
    operation: str = "chat"
    model: str = ""
    raw_requests: int = 1
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    usage_known: bool = False
    finish_reason: str | None = None
    duration_ms: int = 0


class LLMUsageSummary(BaseModel):
    """Aggregated metering totals for a single research run."""

    model_requests: int = 0
    logical_llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    unknown_usage_calls: int = 0
    llm_ms: int = 0
    by_group: dict[str, int] = Field(default_factory=dict)


class MeteredLLMProvider:
    """Thin LLMProvider proxy that meters main-loop and internal tool sub-calls uniformly."""

    def __init__(self, delegate: LLMProvider) -> None:
        self._delegate = delegate
        self.records: list[LLMCallRecord] = []
        self._logical_calls: int = 0
        self._total_duration_ms: int = 0

    @property
    def delegate(self) -> LLMProvider:
        return self._delegate

    @property
    def model_name(self) -> str:
        return self._delegate.model_name

    @contextlib.contextmanager
    def scoped(
        self,
        *,
        call_group: str,
        parent_call_id: str | None = None,
    ) -> Iterator[None]:
        """Tag nested provider calls (e.g. inside `find_evidence`) with group and parent ID."""
        tok_group = _CURRENT_CALL_GROUP.set(call_group)
        tok_parent = _CURRENT_PARENT_CALL_ID.set(parent_call_id)
        try:
            yield
        finally:
            _CURRENT_CALL_GROUP.reset(tok_group)
            _CURRENT_PARENT_CALL_ID.reset(tok_parent)

    def _record_chat_response(
        self,
        resp: ChatResponse,
        *,
        elapsed_ms: int,
        operation: str,
        call_group: str,
        parent_call_id: str | None,
    ) -> LLMCallRecord:
        usage = resp.usage or {}
        usage_known = any(k in usage for k in ("prompt_tokens", "completion_tokens", "total_tokens"))
        prompt_tok = int(usage.get("prompt_tokens", 0) or 0)
        comp_tok = int(usage.get("completion_tokens", 0) or 0)
        total_tok = int(usage.get("total_tokens", prompt_tok + comp_tok) or 0)
        rec = LLMCallRecord(
            call_id=f"llm_{uuid.uuid4().hex[:10]}",
            parent_call_id=parent_call_id,
            call_group=call_group,
            operation=operation,
            model=resp.model or self.model_name,
            raw_requests=1,
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
            total_tokens=total_tok,
            usage_known=usage_known,
            finish_reason=resp.finish_reason,
            duration_ms=elapsed_ms,
        )
        self.records.append(rec)
        return rec

    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        tools: list[ToolDefinition] | None = None,
        temperature: float | None = None,
        json_mode: bool = False,
    ) -> ChatResponse:
        group = _CURRENT_CALL_GROUP.get()
        parent = _CURRENT_PARENT_CALL_ID.get()
        self._logical_calls += 1
        started = time.perf_counter()
        resp: ChatResponse | None = None
        try:
            resp = await self._delegate.chat(
                messages,
                tools=tools,
                temperature=temperature,
                json_mode=json_mode,
            )
            return resp
        finally:
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            self._total_duration_ms += elapsed_ms
            if resp is not None:
                self._record_chat_response(
                    resp,
                    elapsed_ms=elapsed_ms,
                    operation="chat",
                    call_group=group,
                    parent_call_id=parent,
                )
            else:
                self.records.append(
                    LLMCallRecord(
                        call_id=f"llm_{uuid.uuid4().hex[:10]}",
                        parent_call_id=parent,
                        call_group=group,
                        operation="chat:error",
                        model=self.model_name,
                        raw_requests=1,
                        usage_known=False,
                        duration_ms=elapsed_ms,
                    )
                )

    async def structured_output(
        self,
        messages: list[ChatMessage],
        schema: type[T],
        *,
        temperature: float | None = None,
    ) -> T:
        group = _CURRENT_CALL_GROUP.get()
        parent = _CURRENT_PARENT_CALL_ID.get()
        self._logical_calls += 1
        started = time.perf_counter()
        before_len = len(self.records)
        if isinstance(self._delegate, MeteredLLMProvider):
            inner_before = len(self._delegate.records)
            try:
                return await self._delegate.structured_output(
                    messages, schema, temperature=temperature
                )
            finally:
                elapsed_ms = int((time.perf_counter() - started) * 1000)
                self._total_duration_ms += elapsed_ms
                new_inner = self._delegate.records[inner_before:]
                if new_inner:
                    self.records.extend(new_inner)
                else:
                    self.records.append(
                        LLMCallRecord(
                            call_id=f"llm_{uuid.uuid4().hex[:10]}",
                            parent_call_id=parent,
                            call_group=group,
                            operation=f"structured_output:{schema.__name__}",
                            model=self.model_name,
                            raw_requests=1,
                            usage_known=False,
                            duration_ms=elapsed_ms,
                        )
                    )
        from ajisai.providers.openai_provider import OpenAILLMProvider

        if isinstance(self._delegate, OpenAILLMProvider):
            # Route inner retries through per-attempt metered timing.
            async def _metered_chat(
                msgs: list[ChatMessage],
                *,
                temperature: float | None = None,
                json_mode: bool = False,
            ) -> ChatResponse:
                t_attempt = time.perf_counter()
                resp: ChatResponse | None = None
                try:
                    resp = await self._delegate.chat(
                        msgs,
                        temperature=temperature,
                        json_mode=json_mode,
                    )
                    return resp
                finally:
                    attempt_ms = int((time.perf_counter() - t_attempt) * 1000)
                    self._total_duration_ms += attempt_ms
                    if resp is not None:
                        self._record_chat_response(
                            resp,
                            elapsed_ms=attempt_ms,
                            operation=f"structured_output:{schema.__name__}",
                            call_group=group,
                            parent_call_id=parent,
                        )
                    else:
                        self.records.append(
                            LLMCallRecord(
                                call_id=f"llm_{uuid.uuid4().hex[:10]}",
                                parent_call_id=parent,
                                call_group=group,
                                operation=f"structured_output:{schema.__name__}:error",
                                model=self.model_name,
                                raw_requests=1,
                                usage_known=False,
                                duration_ms=attempt_ms,
                            )
                        )

            return await self._delegate.structured_output(
                messages, schema, temperature=temperature, _chat_fn=_metered_chat
            )
        try:
            result = await self._delegate.structured_output(
                messages, schema, temperature=temperature
            )
        finally:
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            self._total_duration_ms += elapsed_ms
            if len(self.records) == before_len:
                self.records.append(
                    LLMCallRecord(
                        call_id=f"llm_{uuid.uuid4().hex[:10]}",
                        parent_call_id=parent,
                        call_group=group,
                        operation=f"structured_output:{schema.__name__}",
                        model=self.model_name,
                        raw_requests=1,
                        usage_known=False,
                        duration_ms=elapsed_ms,
                    )
                )
        return result

    def summary(self) -> LLMUsageSummary:
        by_group: dict[str, int] = {}
        prompt_tok = 0
        comp_tok = 0
        total_tok = 0
        unknown = 0
        raw_reqs = 0
        for rec in self.records:
            raw_reqs += rec.raw_requests
            by_group[rec.call_group] = by_group.get(rec.call_group, 0) + rec.raw_requests
            if rec.usage_known:
                prompt_tok += rec.prompt_tokens
                comp_tok += rec.completion_tokens
                total_tok += rec.total_tokens
            else:
                unknown += 1
        return LLMUsageSummary(
            model_requests=raw_reqs,
            logical_llm_calls=self._logical_calls,
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
            total_tokens=total_tok,
            unknown_usage_calls=unknown,
            llm_ms=self._total_duration_ms,
            by_group=by_group,
        )
