"""OpenAI-compatible LLM and Embedding providers."""

from __future__ import annotations

import json
import re
from typing import Any, TypeVar
from urllib.parse import urlsplit

from openai import AsyncOpenAI, DefaultAsyncHttpxClient
from pydantic import BaseModel, ValidationError

from ajisai.prompts.provider import build_retry_prompt, build_schema_prompt
from ajisai.providers.base import ChatMessage, ChatResponse, ToolCall, ToolDefinition

T = TypeVar("T", bound=BaseModel)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def _create_client(api_key: str, base_url: str, timeout: float) -> AsyncOpenAI:
    # macOS can route even loopback traffic through a system HTTP proxy.
    local = urlsplit(base_url).hostname in {"localhost", "127.0.0.1", "::1"}
    return AsyncOpenAI(
        api_key=api_key or "not-set",
        base_url=base_url,
        timeout=timeout,
        http_client=DefaultAsyncHttpxClient(trust_env=False) if local else None,
    )


def _extract_json_blob(text: str) -> str:
    """Extract raw JSON object/array from an LLM response, handling code fences."""
    stripped = text.strip()
    match = _CODE_FENCE_RE.search(stripped)
    if match:
        return match.group(1).strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end > start:
        return stripped[start : end + 1]
    return stripped


class OpenAILLMProvider:
    """Async LLM provider backed by any OpenAI-compatible HTTP API."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        default_temperature: float = 0.2,
        timeout: float = 90.0,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self._model = model
        self._default_temperature = default_temperature
        self._client = client or _create_client(api_key, base_url, timeout)

    @property
    def model_name(self) -> str:
        return self._model

    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        tools: list[ToolDefinition] | None = None,
        temperature: float | None = None,
        json_mode: bool = False,
    ) -> ChatResponse:
        openai_messages = [msg.to_openai_dict() for msg in messages]

        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": openai_messages,
            "temperature": self._default_temperature if temperature is None else temperature,
        }
        if tools:
            kwargs["tools"] = [t.to_openai_tool() for t in tools]
            kwargs["tool_choice"] = "auto"
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        resp = await self._client.chat.completions.create(**kwargs)
        if not resp.choices:
            raise RuntimeError("LLM response contained no choices.")
        first_choice = resp.choices[0]
        choice = first_choice.message
        finish_reason = getattr(first_choice, "finish_reason", None)
        parsed_calls: list[ToolCall] = []
        for raw_call in choice.tool_calls or []:
            raw_args = raw_call.function.arguments
            raw_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args or {}, ensure_ascii=False)
            parse_error: str | None = None
            args_dict: dict[str, Any] = {}
            if not raw_str.strip():
                args_dict = {}
            else:
                try:
                    loaded = json.loads(raw_str)
                except json.JSONDecodeError as exc:
                    parse_error = f"Invalid JSON arguments: {exc.msg}"
                else:
                    if isinstance(loaded, dict):
                        args_dict = loaded
                    else:
                        parse_error = f"Tool arguments must be a JSON object, got {type(loaded).__name__}."
            parsed_calls.append(
                ToolCall(
                    id=raw_call.id or "",
                    name=raw_call.function.name,
                    arguments=args_dict,
                    raw_arguments=raw_str,
                    parse_error=parse_error,
                )
            )

        usage: dict[str, int] = {}
        if resp.usage:
            usage = {
                "prompt_tokens": int(resp.usage.prompt_tokens or 0),
                "completion_tokens": int(resp.usage.completion_tokens or 0),
                "total_tokens": int(resp.usage.total_tokens or 0),
            }

        return ChatResponse(
            content=choice.content or "",
            tool_calls=parsed_calls,
            model=resp.model or self._model,
            usage=usage,
            finish_reason=finish_reason,
        )

    async def structured_output(
        self,
        messages: list[ChatMessage],
        schema: type[T],
        *,
        temperature: float | None = None,
        _chat_fn: Any | None = None,
    ) -> T:
        chat_call = _chat_fn or self.chat
        schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        instruction = ChatMessage(
            role="system",
            content=build_schema_prompt(schema_json),
        )
        attempt_messages = [instruction, *messages]
        last_error: Exception | None = None

        for attempt in range(2):
            resp = await chat_call(
                attempt_messages,
                temperature=temperature,
                json_mode=(attempt == 0),
            )
            blob = _extract_json_blob(resp.content)
            try:
                return schema.model_validate_json(blob)
            except (ValidationError, ValueError) as exc:
                last_error = exc
                attempt_messages = [
                    *attempt_messages,
                    ChatMessage(role="assistant", content=resp.content),
                    ChatMessage(
                        role="user",
                        content=build_retry_prompt(str(exc)),
                    ),
                ]

        raise ValueError(
            f"Failed to parse structured output for {schema.__name__}: {last_error}"
        ) from last_error


class OpenAIEmbeddingProvider:
    """Async embedding provider backed by an OpenAI-compatible embeddings endpoint."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        timeout: float = 60.0,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self._model = model
        self._client = client or _create_client(api_key, base_url, timeout)

    @property
    def model_name(self) -> str:
        return self._model

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = await self._client.embeddings.create(model=self._model, input=texts)
        ordered = sorted(resp.data, key=lambda item: item.index)
        return [list(item.embedding) for item in ordered]
