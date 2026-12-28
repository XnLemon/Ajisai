"""RFC 0001 runtime invariant tests for the native function-calling Agent Harness."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from ajisai.agent.harness import AgentHarnessRunner, AgentSession
from ajisai.agent.state import ResearchState
from ajisai.config import Settings
from ajisai.ingestion.parser import build_source_anchors, parse_markdown
from ajisai.memory.local_index import LocalIndexStore
from ajisai.memory.powercontext_bridge import PowerContextBridge
from ajisai.models.agent import ResearchTaskRequest
from ajisai.models.domain import PaperRecord, Project
from ajisai.providers.base import ChatMessage, ChatResponse, ToolCall
from ajisai.tools.academic_clients import AcademicSearchAggregator
from tests.fakes import FakePowerContextClient


class _ScriptedChatLLM:
    model_name = "scripted-harness-llm"

    def __init__(self, responses: list[ChatResponse]) -> None:
        self._responses = list(responses)
        self.received_messages: list[list[ChatMessage]] = []
        self.received_tools: list[list[str]] = []

    async def chat(self, messages, *, tools=None, temperature=None, json_mode=False) -> ChatResponse:
        self.received_messages.append(list(messages))
        self.received_tools.append([t.name for t in (tools or [])])
        if not self._responses:
            return ChatResponse(content="Done.", model=self.model_name, finish_reason="stop")
        return self._responses.pop(0)

    async def structured_output(self, messages, schema, *, temperature=None):
        raise AssertionError(f"Harness main loop must NOT call structured_output ({schema})")


async def _seed_project(tmp_path: Path):
    settings = Settings(data_dir=tmp_path / ".ajisai", powercontext_fail_open=True)
    store = LocalIndexStore(settings.db_path)
    await store.init()
    proj = Project(project_id="proj_h", title="Harness Project", scope_id="sc_h")
    await store.create_project(proj)

    p1 = PaperRecord(paper_id="paper:mt", title="MT Study", year=2024, ingested=True)
    await store.upsert_paper(proj.project_id, p1)
    anchors = build_source_anchors(
        parse_markdown("# MT Study\n\n## Experiments\nWe evaluate English-to-German translation on WMT14."),
        project_id=proj.project_id,
        scope_id=proj.scope_id,
        kind="paper",
        doc_id=p1.paper_id,
        doc_title=p1.title,
    )
    await store.upsert_anchors(anchors)
    bridge = PowerContextBridge(settings, store, client=FakePowerContextClient())
    search = AcademicSearchAggregator(settings)
    return settings, store, proj, p1, anchors, bridge, search


async def test_harness_direct_delivery_zero_hidden_calls_and_strict_scope_errors(tmp_path: Path) -> None:
    settings, store, proj, p1, anchors, bridge, search = await _seed_project(tmp_path)
    sid = anchors[0].source_id
    llm = _ScriptedChatLLM(
        [
            ChatResponse(
                content=f"The paper evaluates English-to-German translation [cite:{sid}].",
                model="scripted-harness-llm",
                usage={"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                finish_reason="stop",
            )
        ]
    )
    runner = AgentHarnessRunner(
        settings=settings, llm=llm, local_index=store, memory_bridge=bridge, search_aggregator=search
    )

    # Empty paper_ids list MUST fail loudly, never widen to project-wide
    with pytest.raises(ValueError, match="non-empty"):
        await runner.run(proj, ResearchTaskRequest(task="Test", paper_ids=[], actions=[]))

    # Unknown paper_id MUST fail loudly
    with pytest.raises(ValueError, match="Unauthorized"):
        await runner.run(proj, ResearchTaskRequest(task="Test", paper_ids=["paper:evil"], actions=[]))

    # Direct answer with initial preview completes in 1 model request with 0 tool calls
    res = await runner.run(
        proj,
        ResearchTaskRequest(
            task="Which translation direction is evaluated?",
            paper_ids=[p1.paper_id],
            actions=[],
            initial_evidence_preview=True,
            find_evidence_mode="rank",
        ),
    )
    assert res.status == "completed"
    assert res.engine_used == "harness"
    assert res.stop_reason == "delivered"
    assert res.metrics.model_requests == 1
    assert res.metrics.total_tool_calls == 0
    assert res.metrics.total_tokens == 120
    assert res.metrics.traceability_rate == 1.0
    assert "English-to-German" in (res.answer or "")
    # External discovery tools hidden when allow_discovery defaults to False
    assert "search_papers" not in llm.received_tools[0]


async def test_harness_parallel_read_error_recovery_and_duplicate_id_rejection(tmp_path: Path) -> None:
    settings, store, proj, p1, anchors, bridge, search = await _seed_project(tmp_path)
    sid = anchors[0].source_id

    llm = _ScriptedChatLLM(
        [
            ChatResponse(
                tool_calls=[
                    ToolCall(id="t1", name="search_passages", arguments={"query": "English-to-German"}),
                    ToolCall(id="t2", name="read_passage", arguments={"source_id": "nonexistent:id"}),
                ],
                model="scripted-harness-llm",
                usage={"prompt_tokens": 50, "completion_tokens": 15, "total_tokens": 65},
                finish_reason="tool_calls",
            ),
            ChatResponse(
                content=f"Evaluated English-to-German on WMT14 [cite:{sid}].",
                model="scripted-harness-llm",
                usage={"prompt_tokens": 80, "completion_tokens": 12, "total_tokens": 92},
                finish_reason="stop",
            ),
        ]
    )
    runner = AgentHarnessRunner(
        settings=settings, llm=llm, local_index=store, memory_bridge=bridge, search_aggregator=search
    )
    res = await runner.run(
        proj,
        ResearchTaskRequest(task="Find translation direction", paper_ids=[p1.paper_id], actions=[]),
    )
    assert res.status == "completed"
    assert res.metrics.total_tool_calls == 2
    assert res.metrics.successful_tool_calls == 1
    assert res.metrics.failed_tool_calls == 1
    # Verify exact tool_call_id pairing order sent back on step 2
    step2_tools = [m for m in llm.received_messages[1] if m.role == "tool"]
    assert [m.tool_call_id for m in step2_tools] == ["t1", "t2"]

    # Duplicate tool_call_id MUST fail as protocol error without executing tools
    dup_llm = _ScriptedChatLLM(
        [
            ChatResponse(
                tool_calls=[
                    ToolCall(id="dup", name="search_passages", arguments={"query": "a"}),
                    ToolCall(id="dup", name="search_passages", arguments={"query": "b"}),
                ],
                model="scripted-harness-llm",
                finish_reason="tool_calls",
            )
        ]
    )
    dup_runner = AgentHarnessRunner(
        settings=settings, llm=dup_llm, local_index=store, memory_bridge=bridge, search_aggregator=search
    )
    dup_res = await dup_runner.run(
        proj,
        ResearchTaskRequest(task="Dup test", paper_ids=[p1.paper_id], actions=[]),
    )
    assert dup_res.status == "failed"
    assert dup_res.stop_reason == "protocol_error"
    assert dup_res.metrics.total_tool_calls == 0


async def test_harness_delivery_truncation_retry_and_steering(tmp_path: Path) -> None:
    settings, store, proj, p1, anchors, bridge, search = await _seed_project(tmp_path)
    sid = anchors[0].source_id

    llm = _ScriptedChatLLM(
        [
            # First response truncated -> delivery validator must reject and request retry
            ChatResponse(content="Truncated...", model="m", finish_reason="length"),
            # Second response complete and grounded -> commits cleanly
            ChatResponse(content=f"Complete En-De answer [cite:{sid}].", model="m", finish_reason="stop"),
        ]
    )
    runner = AgentHarnessRunner(
        settings=settings, llm=llm, local_index=store, memory_bridge=bridge, search_aggregator=search
    )
    res = await runner.run(
        proj,
        ResearchTaskRequest(
            task="Direction?",
            paper_ids=[p1.paper_id],
            actions=[],
            initial_evidence_preview=True,
        ),
    )
    assert res.status == "completed"
    assert res.stop_reason == "delivered"
    assert res.metrics.model_requests == 2

    # Mid-turn steering narrows scope and rejects stale delivery atomically
    class _SteeringLLM(_ScriptedChatLLM):
        async def chat(self, messages, *, tools=None, temperature=None, json_mode=False) -> ChatResponse:
            if len(self.received_messages) == 0:
                # Queue steering WHILE the first model response is in flight
                await asyncio.sleep(0)
                runner2.steer_run("run_steer_test", "Use only paper:mt", paper_ids=["paper:mt"])
            return await super().chat(messages, tools=tools, temperature=temperature, json_mode=json_mode)

    s_llm = _SteeringLLM(
        [
            ChatResponse(content="Stale draft before steering.", model="m", finish_reason="stop"),
            ChatResponse(content=f"Updated answer [cite:{sid}].", model="m", finish_reason="stop"),
        ]
    )
    runner2 = AgentHarnessRunner(
        settings=settings, llm=s_llm, local_index=store, memory_bridge=bridge, search_aggregator=search
    )
    s_res = await runner2.run(
        proj,
        ResearchTaskRequest(task="Direction?", actions=[], initial_evidence_preview=True),
        run_id="run_steer_test",
    )
    assert s_res.status == "completed"
    assert s_res.metrics.model_requests == 2
    assert s_res.research_state is not None
    assert s_res.research_state.scope_version == 2
    assert s_res.research_state.allowed_paper_ids == ["paper:mt"]


def test_session_compaction_keeps_tool_pairs_atomic() -> None:
    session = AgentSession(
        system_prompt="SYS",
        initial_user_prompt="TASK",
        state=ResearchState(objective="Test compaction"),
    )
    for i in range(6):
        session.record_assistant(
            ChatResponse(
                content=f"step {i} " + ("x" * 120),
                tool_calls=[ToolCall(id=f"c{i}", name="search_passages", arguments={"query": f"q{i}"})],
            )
        )
        session.record_tool_results(
            [ChatMessage(role="tool", tool_call_id=f"c{i}", name="search_passages", content="y" * 250)]
        )
    bounded = session.build_bounded_messages(max_chars=1200)
    assert session.state.compaction_count == 1
    # Every assistant(tool_calls) retained must have its exact paired role=tool message right after it
    for idx, msg in enumerate(bounded):
        if msg.role == "assistant" and msg.tool_calls:
            for offset, tc in enumerate(msg.tool_calls, start=1):
                assert idx + offset < len(bounded)
                paired = bounded[idx + offset]
                assert paired.role == "tool" and paired.tool_call_id == tc.id
