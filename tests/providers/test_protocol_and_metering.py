"""Tests for hardened OpenAI protocol serialization/parsing and unified LLM metering."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from ajisai.providers.base import ChatMessage, ChatResponse, ToolCall
from ajisai.providers.metering import MeteredLLMProvider
from ajisai.providers.openai_provider import OpenAILLMProvider


def test_chat_message_serializes_tool_arguments_as_json_string() -> None:
    msg = ChatMessage(
        role="assistant",
        content="",
        tool_calls=[
            ToolCall(id="c1", name="search_passages", arguments={"query": "BLEU", "limit": 4})
        ],
    )
    payload = msg.to_openai_dict()
    raw_args = payload["tool_calls"][0]["function"]["arguments"]
    assert isinstance(raw_args, str)
    assert json.loads(raw_args) == {"query": "BLEU", "limit": 4}

    msg_raw = ChatMessage(
        role="assistant",
        content="",
        tool_calls=[ToolCall(id="c2", name="bad", arguments={}, raw_arguments="{broken")],
    )
    assert msg_raw.to_openai_dict()["tool_calls"][0]["function"]["arguments"] == "{broken"


async def test_openai_provider_captures_finish_reason_and_surfaces_parse_error() -> None:
    class _FakeCompletions:
        async def create(self, **kwargs):
            return SimpleNamespace(
                model="gpt-6-luna",
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                choices=[
                    SimpleNamespace(
                        finish_reason="tool_calls",
                        message=SimpleNamespace(
                            content=None,
                            tool_calls=[
                                SimpleNamespace(
                                    id="call_bad",
                                    function=SimpleNamespace(name="search_passages", arguments="{oops"),
                                )
                            ],
                        ),
                    )
                ],
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    provider = OpenAILLMProvider(
        api_key="test", base_url="http://127.0.0.1:8317/v1", model="gpt-6-luna", client=fake_client
    )
    resp = await provider.chat([ChatMessage(role="user", content="hi")])
    assert resp.finish_reason == "tool_calls"
    assert resp.usage["total_tokens"] == 15
    assert resp.tool_calls[0].parse_error is not None
    assert "Invalid JSON" in resp.tool_calls[0].parse_error
    assert resp.tool_calls[0].raw_arguments == "{oops"


async def test_openai_provider_rejects_empty_choices() -> None:
    class _EmptyCompletions:
        async def create(self, **kwargs):
            return SimpleNamespace(model="gpt-6-luna", usage=None, choices=[])

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_EmptyCompletions()))
    provider = OpenAILLMProvider(
        api_key="test", base_url="http://127.0.0.1:8317/v1", model="gpt-6-luna", client=fake_client
    )
    with pytest.raises(RuntimeError, match="no choices"):
        await provider.chat([ChatMessage(role="user", content="hi")])


async def test_metered_llm_tracks_groups_and_unknown_usage() -> None:
    class _StubLLM:
        model_name = "stub-llm"
        calls = 0

        async def chat(self, messages, *, tools=None, temperature=None, json_mode=False):
            self.calls += 1
            if self.calls == 1:
                return ChatResponse(
                    content="a",
                    model=self.model_name,
                    usage={"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
                    finish_reason="stop",
                )
            return ChatResponse(content="b", model=self.model_name, usage={}, finish_reason="stop")

        async def structured_output(self, messages, schema, *, temperature=None):
            return schema.model_validate({})

    metered = MeteredLLMProvider(_StubLLM())
    with metered.scoped(call_group="main"):
        await metered.chat([ChatMessage(role="user", content="1")])
    with metered.scoped(call_group="find_evidence:rank"):
        await metered.chat([ChatMessage(role="user", content="2")])

    summary = metered.summary()
    assert summary.model_requests == 2
    assert summary.logical_llm_calls == 2
    assert summary.total_tokens == 20
    assert summary.unknown_usage_calls == 1
    assert summary.by_group == {"main": 1, "find_evidence:rank": 1}


async def test_metered_llm_captures_openai_structured_output_tokens() -> None:
    from pydantic import BaseModel

    class _Mini(BaseModel):
        value: str

    class _FakeCompletions:
        async def create(self, **kwargs):
            return SimpleNamespace(
                model="gpt-6-luna",
                usage=SimpleNamespace(prompt_tokens=30, completion_tokens=12, total_tokens=42),
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content='{"value": "ok"}', tool_calls=[]),
                    )
                ],
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    base = OpenAILLMProvider(
        api_key="test", base_url="http://127.0.0.1:8317/v1", model="gpt-6-luna", client=fake_client
    )
    metered = MeteredLLMProvider(base)
    parsed = await metered.structured_output([ChatMessage(role="user", content="go")], _Mini)
    assert parsed.value == "ok"
    summary = metered.summary()
    assert summary.model_requests == 1
    assert summary.total_tokens == 42
    assert summary.unknown_usage_calls == 0
