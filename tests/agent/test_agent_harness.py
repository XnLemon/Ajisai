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
            task="English-to-German translation direction?",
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
        ResearchTaskRequest(
            task="English-to-German translation direction?",
            actions=[],
            initial_evidence_preview=True,
        ),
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


async def test_p0_security_unseen_citation_empty_visible_and_cross_project_draft(
    tmp_path: Path,
) -> None:
    from ajisai.models.domain import DraftDocument
    from ajisai.tools.registry import ToolContext, ToolRegistry

    settings, store, proj, p1, anchors, bridge, search = await _seed_project(tmp_path)
    sid = anchors[0].source_id

    # P0-1: empty visible_source_ids MUST still reject unseen citation!
    llm_unseen = _ScriptedChatLLM(
        [
            ChatResponse(
                content=f"Sneaky unseen citation [cite:{sid}].",
                model="m",
                finish_reason="stop",
            ),
            ChatResponse(
                content=f"Still unseen [cite:{sid}].",
                model="m",
                finish_reason="stop",
            ),
        ]
    )
    runner = AgentHarnessRunner(
        settings=settings, llm=llm_unseen, local_index=store, memory_bridge=bridge, search_aggregator=search
    )
    res = await runner.run(
        proj,
        ResearchTaskRequest(
            task="Cite without reading",
            paper_ids=[p1.paper_id],
            actions=[],
            initial_evidence_preview=False,
        ),
    )
    assert res.status == "failed"
    assert res.stop_reason == "delivery_validation_failed"
    assert "unseen citation" in (res.error or "")

    # P0-3: cross-project draft_id MUST be rejected in both runner and InspectUserDraftTool
    other_proj = Project(project_id="proj_other", title="Other", scope_id="sc_other")
    await store.create_project(other_proj)
    secret_draft = DraftDocument(
        draft_id="draft_secret",
        project_id=other_proj.project_id,
        title="Secret Draft",
        raw_text="Confidential content.",
        sections=parse_markdown("# Secret Draft\nConfidential content.").sections,
    )
    await store.save_draft(secret_draft)
    with pytest.raises(ValueError, match="not found in project"):
        await runner.run(
            proj,
            ResearchTaskRequest(task="Read secret", draft_id="draft_secret", actions=[]),
        )
    ctx = ToolContext(
        project_id=proj.project_id,
        scope_id=proj.scope_id,
        settings=settings,
        local_index=store,
        memory_bridge=bridge,
        search_aggregator=search,
    )
    inspect_res = await ToolRegistry().invoke("inspect_user_draft", ctx, draft_id="draft_secret")
    assert inspect_res.ok and inspect_res.data["found"] is False


async def test_p0_steering_prunes_staged_deliverable_using_citation_kind(tmp_path: Path) -> None:
    from ajisai.models.agent import AugmentOutput, AugmentSuggestion
    from ajisai.models.domain import ResolvedCitation

    settings, store, proj, p1, anchors, bridge, search = await _seed_project(tmp_path)
    p2 = PaperRecord(paper_id="paper:two", title="Second Study", year=2024, ingested=True)
    await store.upsert_paper(proj.project_id, p2)
    session = AgentSession(
        system_prompt="SYS",
        initial_user_prompt="TASK",
        state=ResearchState(objective="Steer prune"),
        allowed_paper_ids={p1.paper_id, p2.paper_id},
    )
    staged: dict = {
        "augment": AugmentOutput(
            summary="Summary",
            suggestions=[
                AugmentSuggestion(
                    target_section="Intro",
                    gap_description="Gap",
                    suggested_addition="Add",
                    citation_ids=[anchors[0].source_id],
                    citations=[
                        ResolvedCitation(
                            source_id=anchors[0].source_id,
                            kind="paper",
                            doc_id=p1.paper_id,
                            doc_title=p1.title,
                            section_path="Experiments",
                            page_start=1,
                            page_end=1,
                            excerpt="exc",
                            verified=True,
                            formatted="[MT Study, §Experiments, p.1]",
                        )
                    ],
                )
            ],
        )
    }
    session.record_visible_anchors(anchors, source_tool="search_passages")
    session.enqueue_steering("Only use paper:two", paper_ids=[p2.paper_id])
    session.apply_pending_inputs(staged)
    assert "augment" not in staged
    assert anchors[0].source_id not in session.visible_source_ids
    assert session.scope_version == 2


async def test_p0_spoofed_is_user_draft_rejected_in_compare(tmp_path: Path) -> None:
    from ajisai.tools.registry import ToolContext, ToolRegistry

    settings, store, proj, p1, anchors, bridge, search = await _seed_project(tmp_path)
    ctx = ToolContext(
        project_id=proj.project_id,
        scope_id=proj.scope_id,
        settings=settings,
        local_index=store,
        memory_bridge=bridge,
        search_aggregator=search,
        allowed_paper_ids={p1.paper_id},
        visible_source_ids={anchors[0].source_id},
    )
    res = await ToolRegistry().invoke(
        "submit_compare",
        ctx,
        summary="Compare",
        rows=[
            {
                "doc_id": "paper:unauthorized",
                "title": "Spoof",
                "is_user_draft": True,
                "research_problem": "p",
                "method": "m",
                "metrics_and_results": "r",
                "innovations": "i",
                "limitations": "l",
                "citation_ids": [anchors[0].source_id],
            }
        ],
    )
    assert not res.ok
    assert "does not match active project draft" in (res.error or "")


async def test_p1_consecutive_read_passage_on_previewed_hits_is_progress(tmp_path: Path) -> None:
    settings, store, proj, p1, anchors, bridge, search = await _seed_project(tmp_path)
    extra = build_source_anchors(
        parse_markdown("# MT Study\n\n## Method\nMethod details.\n\n## Results\nBLEU 29.4."),
        project_id=proj.project_id,
        scope_id=proj.scope_id,
        kind="paper",
        doc_id=p1.paper_id,
        doc_title=p1.title,
    )
    await store.upsert_anchors(extra)
    # Give unique IDs
    sids = [a.source_id for a in await store.list_anchors(proj.project_id, kind="paper", limit=5)]
    assert len(sids) >= 2
    llm = _ScriptedChatLLM(
        [
            ChatResponse(
                tool_calls=[ToolCall(id="r1", name="read_passage", arguments={"source_id": sids[0]})],
                model="m",
                finish_reason="tool_calls",
            ),
            ChatResponse(
                tool_calls=[ToolCall(id="r2", name="read_passage", arguments={"source_id": sids[1]})],
                model="m",
                finish_reason="tool_calls",
            ),
            ChatResponse(
                content=f"Read both full passages [cite:{sids[0]}].",
                model="m",
                finish_reason="stop",
            ),
        ]
    )
    runner = AgentHarnessRunner(
        settings=settings, llm=llm, local_index=store, memory_bridge=bridge, search_aggregator=search
    )
    res = await runner.run(
        proj,
        ResearchTaskRequest(
            task="Read two sections",
            paper_ids=[p1.paper_id],
            actions=[],
            initial_evidence_preview=True,
        ),
    )
    assert res.status == "completed"
    assert res.stop_reason == "delivered"


async def test_short_source_handles_roundtrip_and_steering_revocation(tmp_path: Path) -> None:
    import json

    settings, store, proj, p1, anchors, bridge, search = await _seed_project(tmp_path)
    p2 = PaperRecord(paper_id="paper:two", title="Second Paper", year=2024, ingested=True)
    await store.upsert_paper(proj.project_id, p2)
    a2 = build_source_anchors(
        parse_markdown("# Second Paper\n\n## Results\nSecond study reports 81.2 accuracy."),
        project_id=proj.project_id,
        scope_id=proj.scope_id,
        kind="paper",
        doc_id=p2.paper_id,
        doc_title=p2.title,
    )
    await store.upsert_anchors(a2)

    # 1. Verify short handles work end-to-end across initial_preview, search_passages, read_passage,
    #    submit_compare, and trailing-backslash hygiene.
    seen_initial_user: list[str] = []
    seen_tool_payloads: list[str] = []

    class _HandleLLM:
        model_name = "handle-llm"

        def __init__(self) -> None:
            self.turn = 0

        async def chat(self, messages, *, tools=None, temperature=None, json_mode=False):
            self.turn += 1
            if self.turn == 1:
                seen_initial_user.append(messages[1].content)
                return ChatResponse(
                    tool_calls=[
                        ToolCall(id="s1", name="search_passages", arguments={"query": "WMT14"}),
                        ToolCall(id="s2", name="search_passages", arguments={"query": "81.2"}),
                    ],
                    model=self.model_name,
                    finish_reason="tool_calls",
                )
            if self.turn == 2:
                tool_msgs = [m.content for m in messages if m.role == "tool"]
                seen_tool_payloads.extend(tool_msgs)
                return ChatResponse(
                    tool_calls=[
                        ToolCall(id="r1", name="read_passage", arguments={"source_id": "S1"}),
                    ],
                    model=self.model_name,
                    finish_reason="tool_calls",
                )
            if self.turn == 3:
                first_handle = None
                second_handle = None
                for raw in seen_tool_payloads:
                    parsed = json.loads(raw)
                    for item in parsed.get("passages") or []:
                        if item.get("doc_id") == p1.paper_id and first_handle is None:
                            first_handle = item["source_id"]
                        elif item.get("doc_id") == p2.paper_id and second_handle is None:
                            second_handle = item["source_id"]
                assert first_handle is not None and first_handle.startswith("S")
                assert second_handle is not None and second_handle.startswith("S")
                return ChatResponse(
                    tool_calls=[
                        ToolCall(
                            id="c1",
                            name="submit_compare",
                            arguments={
                                "summary": f"Compares both papers [cite:{first_handle}\\] and [cite:{second_handle}].",
                                "rows": [
                                    {
                                        "doc_id": p1.paper_id,
                                        "title": p1.title,
                                        "research_problem": "MT",
                                        "method": f"Transformer [cite:{first_handle}]",
                                        "metrics_and_results": "29.4 BLEU",
                                        "innovations": "Scale",
                                        "limitations": "n/a",
                                        "citation_ids": [first_handle],
                                    },
                                    {
                                        "doc_id": p2.paper_id,
                                        "title": p2.title,
                                        "research_problem": "QA",
                                        "method": "Baseline",
                                        "metrics_and_results": f"81.2 accuracy [cite:{second_handle}]",
                                        "innovations": "Simple",
                                        "limitations": "n/a",
                                        "citation_ids": [second_handle],
                                    },
                                ],
                            },
                        )
                    ],
                    model=self.model_name,
                    finish_reason="tool_calls",
                )
            return ChatResponse(content="Comparison ready.", model=self.model_name, finish_reason="stop")

        async def structured_output(self, messages, schema, *, temperature=None):
            raise AssertionError("Unexpected structured_output")

    runner = AgentHarnessRunner(
        settings=settings,
        llm=_HandleLLM(),
        local_index=store,
        memory_bridge=bridge,
        search_aggregator=search,
    )
    res = await runner.run(
        proj,
        ResearchTaskRequest(
            task="Compare WMT14 and 81.2 results",
            paper_ids=[p1.paper_id, p2.paper_id],
            allow_discovery=False,
            actions=["compare"],
            initial_evidence_preview=True,
        ),
    )
    assert res.status == "completed", res.error
    assert "[S1]" in seen_initial_user[0]
    for raw in seen_tool_payloads:
        for item in json.loads(raw).get("passages") or []:
            assert item["source_id"].startswith("S"), f"Expected short handle, got {item['source_id']}"
    cited_ids = {c.source_id for c in res.citations}
    assert anchors[0].source_id in cited_ids or any(c.doc_id == p1.paper_id for c in res.citations)
    assert any(c.doc_id == p2.paper_id for c in res.citations)
    assert all(c.source_id.startswith("ajisai:paper:") for c in res.citations)

    # 2. Verify mid-turn steering revoking p2 STILL rejects [cite:S1] pointing at p2
    from ajisai.tools.delivery_tools import validate_and_resolve_citations
    from ajisai.tools.registry import ToolContext

    ctx = ToolContext(
        project_id=proj.project_id,
        scope_id=proj.scope_id,
        settings=settings,
        local_index=store,
        memory_bridge=bridge,
        search_aggregator=search,
        allowed_paper_ids={p2.paper_id},
        visible_source_ids={a2[0].source_id},
    )
    handle = ctx.register_source_alias(a2[0].source_id)
    assert handle == "S1"
    # Revoke p2 via steering simulation
    session = AgentSession(
        system_prompt="sys",
        initial_user_prompt="usr",
        state=ResearchState(objective="t"),
        allowed_paper_ids={p2.paper_id},
    )
    session.record_visible_anchors(a2)
    session.enqueue_steering("Drop paper two", paper_ids=[p1.paper_id])
    session.apply_pending_inputs({}, tool_ctx=ctx)
    assert ctx.visible_source_ids == set()
    try:
        await validate_and_resolve_citations(ctx, [handle], f"Claim [cite:{handle}]")
    except ValueError as exc:
        assert "out-of-scope" in str(exc) or "unseen" in str(exc)
    else:
        raise AssertionError("Expected revoked short handle citation to be rejected")


async def test_structured_deliverable_stagnation_triggers_delivery_wrapup_within_budget(
    tmp_path: Path,
) -> None:
    settings, store, proj, p1, anchors, bridge, search = await _seed_project(tmp_path)
    wrap_tool_sets: list[list[str]] = []

    class _StagnantCompareLLM:
        model_name = "stag-llm"

        def __init__(self, *, stage_on_wrap: bool = True) -> None:
            self.calls = 0
            self.stage_on_wrap = stage_on_wrap

        async def chat(self, messages, *, tools=None, temperature=None, json_mode=False):
            self.calls += 1
            tool_names = [t.name for t in (tools or [])]
            wrap_tool_sets.append(tool_names)
            if self.calls <= 2:
                # Two identical no-progress calls trigger stagnation_stop
                return ChatResponse(
                    tool_calls=[
                        ToolCall(
                            id=f"dup_{self.calls}",
                            name="search_passages",
                            arguments={"query": "zzzz_no_match"},
                        )
                    ],
                    model=self.model_name,
                    finish_reason="tool_calls",
                )
            if self.stage_on_wrap:
                assert tool_names == ["submit_compare"], f"Unexpected wrap tools: {tool_names}"
                return ChatResponse(
                    tool_calls=[
                        ToolCall(
                            id="wrap_cmp",
                            name="submit_compare",
                            arguments={
                                "summary": "Bounded summary [cite:S1].",
                                "rows": [
                                    {
                                        "doc_id": p1.paper_id,
                                        "title": p1.title,
                                        "research_problem": "MT",
                                        "method": "Transformer",
                                        "metrics_and_results": "29.4 BLEU",
                                        "innovations": "None noted",
                                        "limitations": "Not stated",
                                        "citation_ids": ["S1"],
                                    }
                                ],
                            },
                        )
                    ],
                    model=self.model_name,
                    finish_reason="tool_calls",
                )
            return ChatResponse(content="no deliverable", model=self.model_name, finish_reason="stop")

        async def structured_output(self, messages, schema, *, temperature=None):
            raise AssertionError("Unexpected structured_output")

    # Case A: hard budget allows 1 delivery-only wrap-up turn -> completes cleanly
    runner = AgentHarnessRunner(
        settings=settings,
        llm=_StagnantCompareLLM(stage_on_wrap=True),
        local_index=store,
        memory_bridge=bridge,
        search_aggregator=search,
    )
    res = await runner.run(
        proj,
        ResearchTaskRequest(
            task="Compare MT paper BLEU",
            paper_ids=[p1.paper_id],
            allow_discovery=False,
            actions=["compare"],
            initial_evidence_preview=True,
            max_model_steps=6,
        ),
    )
    assert res.status == "completed", res.error
    assert res.compare is not None
    assert len(res.citations) == 1
    assert res.citations[0].source_id.startswith("ajisai:paper:")
    assert wrap_tool_sets[-1] == ["submit_compare"]

    # Case B: hard max_model_steps == 2 leaves zero budget for wrap-up -> fails cleanly (P0-5)
    runner_tight = AgentHarnessRunner(
        settings=settings,
        llm=_StagnantCompareLLM(stage_on_wrap=True),
        local_index=store,
        memory_bridge=bridge,
        search_aggregator=search,
    )
    res_tight = await runner_tight.run(
        proj,
        ResearchTaskRequest(
            task="Compare MT paper BLEU",
            paper_ids=[p1.paper_id],
            allow_discovery=False,
            actions=["compare"],
            initial_evidence_preview=True,
            max_model_steps=2,
        ),
    )
    assert res_tight.status == "failed"
    assert "compare" in (res_tight.error or "")


