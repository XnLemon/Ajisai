"""RFC 0001 Increment 1: live OpenAI native function-calling protocol verification.

Checks 5 protocol contracts against the configured LLM endpoint (`gpt-6-luna`):
1. Zero tool calls (direct reply, `finish_reason`, `usage`).
2. Single tool call + exact `tool_call_id` round-trip.
3. Multi-step chained tool calls across consecutive turns.
4. Parallel batch tool calls in a single assistant turn.
5. Tool error feedback recovery (`role=tool` error message -> corrected call / answer).

Run with:
    uv run python -m eval.benchmarks.protocol_check
"""

from __future__ import annotations

import asyncio
import json

from ajisai.config import get_settings
from ajisai.providers.base import ChatMessage, ToolDefinition
from ajisai.providers.factory import create_llm_provider
from ajisai.providers.metering import MeteredLLMProvider

_LOOKUP_TOOL = ToolDefinition(
    name="lookup_fact",
    description="Look up a short factual value by key from a local mock table.",
    parameters={
        "type": "object",
        "properties": {
            "key": {"type": "string", "description": "Key to look up (e.g. 'dataset', 'f1_score')."}
        },
        "required": ["key"],
    },
)

_ADD_TOOL = ToolDefinition(
    name="compute_sum",
    description="Compute the sum of two numbers.",
    parameters={
        "type": "object",
        "properties": {
            "a": {"type": "number"},
            "b": {"type": "number"},
        },
        "required": ["a", "b"],
    },
)


async def run_protocol_checks() -> dict[str, dict]:
    settings = get_settings()
    base_llm = create_llm_provider(settings)
    llm = MeteredLLMProvider(base_llm)
    results: dict[str, dict] = {}

    # 1. Zero tool calls
    r1 = await llm.chat(
        [
            ChatMessage(role="system", content="Answer directly without calling any tool if unnecessary."),
            ChatMessage(role="user", content="Reply with the single word OK."),
        ],
        tools=[_LOOKUP_TOOL],
        temperature=0.0,
    )
    results["zero_tool_call"] = {
        "ok": not r1.tool_calls and bool(r1.content.strip()),
        "finish_reason": r1.finish_reason,
        "usage": r1.usage,
        "content": r1.content.strip()[:60],
        "model": r1.model,
    }

    # 2. Single tool call + exact tool_call_id round-trip
    msgs2 = [
        ChatMessage(role="system", content="Use lookup_fact to answer questions about the mock table."),
        ChatMessage(role="user", content="What is the value for key 'dataset'?"),
    ]
    r2a = await llm.chat(msgs2, tools=[_LOOKUP_TOOL], temperature=0.0)
    ok2 = bool(r2a.tool_calls) and all(tc.id and not tc.parse_error for tc in r2a.tool_calls)
    r2b_text = ""
    r2b_finish = None
    if ok2:
        tc = r2a.tool_calls[0]
        msgs2.append(ChatMessage(role="assistant", content=r2a.content, tool_calls=r2a.tool_calls))
        msgs2.append(
            ChatMessage(
                role="tool",
                tool_call_id=tc.id,
                name=tc.name,
                content=json.dumps({"key": tc.arguments.get("key"), "value": "QASPER-v0.3"}),
            )
        )
        r2b = await llm.chat(msgs2, tools=[_LOOKUP_TOOL], temperature=0.0)
        r2b_text = r2b.content.strip()[:80]
        r2b_finish = r2b.finish_reason
        ok2 = "qasper" in r2b.content.lower()
    results["single_tool_roundtrip"] = {
        "ok": ok2,
        "tool_calls": [tc.model_dump() for tc in r2a.tool_calls],
        "final_finish_reason": r2b_finish,
        "final_content": r2b_text,
    }

    # 3. Multi-step chained calls
    msgs3 = [
        ChatMessage(
            role="system",
            content="First call lookup_fact for 'base_score' and 'gain', then call compute_sum to add them, then state the sum.",
        ),
        ChatMessage(role="user", content="Compute base_score + gain."),
    ]
    chained_steps = 0
    final3 = ""
    for _ in range(5):
        resp = await llm.chat(msgs3, tools=[_LOOKUP_TOOL, _ADD_TOOL], temperature=0.0)
        msgs3.append(ChatMessage(role="assistant", content=resp.content, tool_calls=resp.tool_calls))
        if not resp.tool_calls:
            final3 = resp.content.strip()
            break
        chained_steps += 1
        for tc in resp.tool_calls:
            if tc.name == "lookup_fact":
                val = 80 if tc.arguments.get("key") == "base_score" else 5
                out = json.dumps({"value": val})
            elif tc.name == "compute_sum":
                out = json.dumps({"sum": float(tc.arguments.get("a", 0)) + float(tc.arguments.get("b", 0))})
            else:
                out = json.dumps({"error": f"Unknown tool: {tc.name}"})
            msgs3.append(ChatMessage(role="tool", tool_call_id=tc.id, name=tc.name, content=out))
    results["multi_step_chained"] = {
        "ok": chained_steps >= 2 and "85" in final3,
        "tool_steps": chained_steps,
        "final_content": final3[:80],
    }

    # 4. Parallel batch tool calls
    msgs4 = [
        ChatMessage(
            role="system",
            content="When asked for multiple independent keys, call lookup_fact for all of them in a single turn in parallel.",
        ),
        ChatMessage(role="user", content="Look up 'alpha' and 'beta' right now."),
    ]
    r4 = await llm.chat(msgs4, tools=[_LOOKUP_TOOL], temperature=0.0)
    ids4 = [tc.id for tc in r4.tool_calls]
    results["parallel_batch_calls"] = {
        "ok": len(r4.tool_calls) >= 2 and len(ids4) == len(set(ids4)) and all(not tc.parse_error for tc in r4.tool_calls),
        "call_count": len(r4.tool_calls),
        "unique_ids": len(set(ids4)),
        "keys": [tc.arguments.get("key") for tc in r4.tool_calls],
    }

    # 5. Error feedback recovery
    msgs5 = [
        ChatMessage(role="system", content="Use lookup_fact. If a key fails, try the suggested key from the error."),
        ChatMessage(role="user", content="Look up key 'old_metric'."),
    ]
    r5a = await llm.chat(msgs5, tools=[_LOOKUP_TOOL], temperature=0.0)
    ok5 = False
    final5 = ""
    if r5a.tool_calls:
        msgs5.append(ChatMessage(role="assistant", content=r5a.content, tool_calls=r5a.tool_calls))
        for tc in r5a.tool_calls:
            msgs5.append(
                ChatMessage(
                    role="tool",
                    tool_call_id=tc.id,
                    name=tc.name,
                    content=json.dumps({"error": "Key 'old_metric' not found. Use 'f1_score' instead."}),
                )
            )
        r5b = await llm.chat(msgs5, tools=[_LOOKUP_TOOL], temperature=0.0)
        if r5b.tool_calls and r5b.tool_calls[0].arguments.get("key") == "f1_score":
            msgs5.append(ChatMessage(role="assistant", content=r5b.content, tool_calls=r5b.tool_calls))
            for tc in r5b.tool_calls:
                msgs5.append(
                    ChatMessage(
                        role="tool",
                        tool_call_id=tc.id,
                        name=tc.name,
                        content=json.dumps({"key": "f1_score", "value": "84.77%"}),
                    )
                )
            r5c = await llm.chat(msgs5, tools=[_LOOKUP_TOOL], temperature=0.0)
            final5 = r5c.content.strip()
            ok5 = "84.77" in final5
    results["error_recovery"] = {"ok": ok5, "final_content": final5[:80]}

    summary = llm.summary().model_dump()
    print(json.dumps({"model": llm.model_name, "checks": results, "metering": summary}, ensure_ascii=False, indent=2))
    failed = [name for name, item in results.items() if not item["ok"]]
    if failed:
        raise SystemExit(f"Protocol checks failed: {failed}")
    return results


def main() -> None:
    asyncio.run(run_protocol_checks())


if __name__ == "__main__":
    main()
