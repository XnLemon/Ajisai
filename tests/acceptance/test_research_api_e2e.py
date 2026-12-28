"""End-to-end tests for autonomous replanning, augment/compare/rewrite workflows, and FastAPI."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TypeVar

import httpx
from pydantic import BaseModel

from ajisai.api.app import create_app
from ajisai.config import Settings
from ajisai.memory.local_index import LocalIndexStore
from ajisai.memory.powercontext_bridge import PowerContextBridge
from ajisai.models.agent import (
    EvaluationResult,
    ResearchPlan,
    SubTask,
)
from ajisai.models.domain import PaperRecord
from ajisai.providers.base import ChatMessage, ChatResponse, ToolDefinition
from ajisai.service import AjisaiService
from ajisai.tools.academic_clients import AcademicSearchAggregator
from ajisai.workflows.paper_workflows import (
    _AugmentLLMResult,
    _CompareLLMResult,
    _RewriteLLMResult,
)
from tests.fakes import FakePowerContextClient

T = TypeVar("T", bound=BaseModel)

_SOURCE_ID_RE = re.compile(r"ajisai:(?:paper|draft):[a-zA-Z0-9_]+:p\d+:c\d{4}:[a-f0-9]{8}")


class ScriptedLLMProvider:
    """Deterministic LLM double that exercises planning, replanning, and all 3 paper workflows."""

    model_name = "scripted-test-llm"

    def __init__(self) -> None:
        self.eval_calls = 0

    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        tools: list[ToolDefinition] | None = None,
        temperature: float | None = None,
        json_mode: bool = False,
    ) -> ChatResponse:
        return ChatResponse(content="ok", model=self.model_name)

    async def structured_output(
        self,
        messages: list[ChatMessage],
        schema: type[T],
        *,
        temperature: float | None = None,
    ) -> T:
        joined = "\n".join(m.content for m in messages)
        found_sids = list(dict.fromkeys(_SOURCE_ID_RE.findall(joined)))
        paper_sids = [s for s in found_sids if ":paper:" in s]
        draft_sids = [s for s in found_sids if ":draft:" in s]
        primary_paper_sid = paper_sids[0] if paper_sids else (found_sids[0] if found_sids else "")
        primary_draft_sid = draft_sids[0] if draft_sids else ""

        if schema is ResearchPlan:
            return schema.model_validate(
                {
                    "objective": "Augment, compare, and rewrite Related Work on agent memory",
                    "draft_gaps_hypothesized": ["Missing scoped memory baselines"],
                    "subtasks": [
                        SubTask(
                            subtask_id="st_1",
                            goal="Retrieve literature on agent memory and citation grounding",
                            queries=["agent memory literature review"],
                            target_dimension="related_work",
                        ).model_dump()
                    ],
                    "search_queries": ["agent memory literature review"],
                    "stop_criteria": "At least 2 grounded papers ingested.",
                }
            )

        if schema is EvaluationResult:
            self.eval_calls += 1
            if self.eval_calls == 1:
                # Force a replan round to test adaptive query rewriting!
                return schema.model_validate(
                    {
                        "sufficient": False,
                        "coverage_score": 0.45,
                        "missing_aspects": ["Need citation traceability benchmark paper"],
                        "rewritten_queries": ["citation grounding faithfulness benchmark"],
                        "reasoning": "Only 1 paper found so far; triggering replan.",
                    }
                )
            return schema.model_validate(
                {
                    "sufficient": True,
                    "coverage_score": 0.92,
                    "missing_aspects": [],
                    "rewritten_queries": [],
                    "reasoning": "Both memory and citation grounding literature are covered.",
                }
            )

        if schema is _AugmentLLMResult:
            return schema.model_validate(
                {
                    "summary": "建议在相关工作中补充作用域记忆与引用核验文献。",
                    "suggestions": [
                        {
                            "target_section": "2. Related Work",
                            "gap_description": "缺少关于作用域记忆降低 Token 消耗的文献对比。",
                            "suggested_addition": (
                                f"近期研究表明，分层作用域记忆能够显著降低长程推理 Token 开销 [cite:{primary_paper_sid}]。"
                            ),
                            "recommended_papers": ["Scoped Memory Agents"],
                            "citation_ids": [primary_paper_sid],
                        }
                    ],
                }
            )

        if schema is _CompareLLMResult:
            rows = [
                {
                    "doc_id": "user_draft",
                    "title": "My Thesis Draft",
                    "is_user_draft": True,
                    "research_problem": "科研文献调研与辅助写作溯源",
                    "method": "PowerContext 分层记忆 + 自主规划状态机",
                    "metrics_and_results": "待补充对照实验结果",
                    "innovations": "将本地锚点索引与 PowerContext Scope 结合",
                    "limitations": "当前缺少多跳引文图谱扩展",
                    "citation_ids": [primary_draft_sid] if primary_draft_sid else [],
                },
                {
                    "doc_id": "arxiv:2502.00001",
                    "title": "Scoped Memory Agents",
                    "is_user_draft": False,
                    "research_problem": "多会话智能体上下文膨胀问题",
                    "method": "Atomic + Topic 分层记忆",
                    "metrics_and_results": "节省 62% Token",
                    "innovations": "按 Scope 隔离记忆并附带来源证据",
                    "limitations": "未针对双栏学术 PDF 页码定位优化",
                    "citation_ids": [primary_paper_sid],
                },
            ]
            return schema.model_validate(
                {
                    "summary": "已完成本人论文草稿与关键文献的五维对比。",
                    "rows": rows,
                    "key_differences_vs_draft": [
                        "本文在 PowerContext 基础上新增了精确到页码章节的本地锚点核验。"
                    ],
                }
            )

        if schema is _RewriteLLMResult:
            return schema.model_validate(
                {
                    "summary": "已对 Related Work 段落给出带溯源依据的改写建议。",
                    "edits": [
                        {
                            "target_section": "2. Related Work",
                            "original_excerpt": "Traditional RAG often hallucinates citations.",
                            "rewritten_text": (
                                "Traditional flat-chunk RAG struggles with cross-session continuity and "
                                f"verifiable attribution; in contrast, scoped memory runtimes [cite:{primary_paper_sid}] "
                                "preserve source provenance while bounding prompt size."
                            ),
                            "rationale": "引入已有文献证据并提升学术表达严谨度。",
                            "citation_ids": [primary_paper_sid],
                        }
                    ],
                }
            )

        raise AssertionError(f"Unexpected schema in ScriptedLLMProvider: {schema}")


class FakeAcademicAggregator(AcademicSearchAggregator):
    """Offline academic search double returning distinct papers for round 1 vs replan round 2."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.queries_seen: list[str] = []

    async def search(
        self,
        query: str,
        *,
        max_results: int = 8,
        providers: list[str] | None = None,
    ) -> tuple[list[PaperRecord], list[str]]:
        self.queries_seen.append(query)
        if "citation" in query.lower():
            return [
                PaperRecord(
                    paper_id="arxiv:2503.00002",
                    title="Grounded Citation Verification Benchmark",
                    authors=["Carol Wang"],
                    year=2025,
                    venue="EMNLP 2025",
                    abstract="Evaluates page-level citation verification and faithfulness for academic LLMs.",
                    arxiv_id="2503.00002",
                    citation_count=42,
                    source_provider="arxiv",
                )
            ], []
        return [
            PaperRecord(
                paper_id="arxiv:2502.00001",
                title="Scoped Memory Agents",
                authors=["Dave Chen"],
                year=2025,
                venue="ICLR 2025",
                abstract="Scoped atomic and topic memory saves 62% tokens while retaining source provenance.",
                arxiv_id="2502.00001",
                citation_count=120,
                source_provider="openalex",
            )
        ], []


async def test_e2e_autonomous_replan_and_paper_workflows_via_fastapi(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / ".ajisai")
    store = LocalIndexStore(settings.db_path)
    await store.init()

    fake_pc = FakePowerContextClient()
    bridge = PowerContextBridge(settings, store, client=fake_pc)  # type: ignore[arg-type]
    fake_llm = ScriptedLLMProvider()
    fake_search = FakeAcademicAggregator(settings)

    service = AjisaiService(
        settings=settings,
        llm=fake_llm,
        local_index=store,
        memory_bridge=bridge,
        search_aggregator=fake_search,
    )
    app = create_app(service=service)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        # 1. Health check
        health = await client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        # 2. Create project -> ensures canonical PowerContext Scope
        proj_resp = await client.post(
            "/v1/projects",
            json={"title": "My Graduation Thesis", "description": "Auto research agent"},
        )
        assert proj_resp.status_code == 200
        project_id = proj_resp.json()["project_id"]
        assert proj_resp.json()["scope_id"] == "pc_scope_canonical_001"

        # 3. Upload user's own draft
        draft_resp = await client.post(
            f"/v1/projects/{project_id}/drafts",
            json={
                "title": "My Thesis Draft",
                "content": (
                    "# My Thesis Draft\n\n"
                    "## 2. Related Work\n"
                    "Traditional RAG often hallucinates citations.\n"
                ),
            },
        )
        assert draft_resp.status_code == 200
        draft_id = draft_resp.json()["draft"]["draft_id"]
        assert draft_resp.json()["sync"]["backend"] == "powercontext"

        # 4. Run full autonomous loop (sync=true) covering plan -> search -> ingest -> replan -> augment/compare/rewrite
        run_resp = await client.post(
            f"/v1/projects/{project_id}/runs?sync=true",
            json={
                "task": "补充并改写 Related Work，对比作用域记忆与引用溯源方案",
                "actions": ["augment", "compare", "rewrite"],
                "draft_id": draft_id,
                "target_section": "Related Work",
                "max_papers": 4,
                "max_replan_rounds": 2,
            },
        )
        assert run_resp.status_code == 200
        run_data = run_resp.json()
        assert run_data["status"] == "completed"
        assert run_data["metrics"]["replan_count"] == 1
        assert run_data["metrics"]["papers_ingested"] == 2
        assert run_data["metrics"]["traceability_rate"] == 1.0
        assert run_data["metrics"]["tool_accuracy"] == 1.0
        assert run_data["metrics"]["memory_backend"] == "powercontext"

        # Verify all 3 core paper workflows produced resolved, grounded citations
        assert "Scoped Memory Agents" in run_data["augment"]["markdown"]
        assert len(run_data["compare"]["rows"]) == 2
        assert "[Scoped Memory Agents," in run_data["rewrite"]["edits"][0]["rewritten_text"]

        # Verify ingested paper cards and run synthesis were persisted to PowerContext memory
        assert any("arxiv:2502.00001" in r.text for r in fake_pc.remembered)
        assert any("arxiv:2503.00002" in r.text for r in fake_pc.remembered)
        assert any("Related Work" in r.text for r in fake_pc.remembered)

        # 5. Anchor lookup endpoint works for future Tauri click-to-highlight
        first_cit = run_data["citations"][0]["source_id"]
        anchor_resp = await client.get(f"/v1/projects/{project_id}/anchors/{first_cit}")
        assert anchor_resp.status_code == 200
        assert anchor_resp.json()["source_id"] == first_cit

        # 6. Trace events were persisted in strict sequence order
        events = await store.list_trace_events(run_data["run_id"])
        event_types = [e.event_type for e in events]
        assert event_types[0] == "run_started"
        assert "plan_created" in event_types
        assert "replan_triggered" in event_types
        assert "workflow_completed" in event_types
        assert event_types[-1] == "run_completed"

        # 7. Per-request locale override switches report labels without changing server config
        en_run = await client.post(
            f"/v1/projects/{project_id}/runs?sync=true",
            json={
                "task": "Review related work on scoped memory",
                "actions": ["augment"],
                "draft_id": draft_id,
                "max_papers": 2,
                "max_replan_rounds": 0,
                "locale": "en-US",
            },
        )
        assert en_run.status_code == 200
        assert "# Suggested additions" in en_run.json()["augment"]["markdown"]

        # 8. Desktop local file import and persisted trace history endpoints
        missing_resp = await client.post(
            f"/v1/projects/{project_id}/drafts/import-file",
            json={"file_path": str(tmp_path / "does_not_exist.md")},
        )
        assert missing_resp.status_code == 400

        local_md = tmp_path / "desktop_draft.md"
        local_md.write_text("# Desktop Paper\n\n## Introduction\nHello Ajisai.\n", encoding="utf-8")
        import_resp = await client.post(
            f"/v1/projects/{project_id}/drafts/import-file",
            json={"file_path": str(local_md), "title": "Desktop Paper"},
        )
        assert import_resp.status_code == 200
        assert import_resp.json()["draft"]["title"] == "Desktop Paper"
        assert len(import_resp.json()["draft"]["sections"]) >= 1

        trace_resp = await client.get(f"/v1/runs/{run_data['run_id']}/trace")
        assert trace_resp.status_code == 200
        trace_types = [e["event_type"] for e in trace_resp.json()["events"]]
        assert trace_types[0] == "run_started"
        assert trace_types[-1] == "run_completed"

        # 9. Inline PDF preview endpoints for drafts and workspace papers
        md_pdf_resp = await client.get(f"/v1/projects/{project_id}/draft-file/{draft_id}")
        assert md_pdf_resp.status_code == 404

        pdf_bytes = b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n"
        sample_pdf = tmp_path / "sample.pdf"
        sample_pdf.write_bytes(pdf_bytes)

        await store.upsert_paper(
            project_id,
            PaperRecord(
                paper_id="local:pdf_test_1",
                title="Sample Local Paper",
                source_provider="local",
                local_pdf_path=str(sample_pdf),
                ingested=True,
            ),
        )
        paper_file_resp = await client.get(
            f"/v1/projects/{project_id}/paper-file/local:pdf_test_1"
        )
        assert paper_file_resp.status_code == 200
        assert paper_file_resp.headers["content-type"].startswith("application/pdf")
        assert paper_file_resp.content.startswith(b"%PDF-1.4")

        missing_paper_file = await client.get(
            f"/v1/projects/{project_id}/paper-file/local:missing"
        )
        assert missing_paper_file.status_code == 404

        from ajisai.models.domain import DraftDocument

        pdf_draft = DraftDocument(
            draft_id="draft_pdf_1",
            project_id=project_id,
            title="PDF Draft",
            source_path=str(sample_pdf),
            format="pdf",
            raw_text="Sample PDF text",
        )
        await store.save_draft(pdf_draft)
        draft_file_resp = await client.get(
            f"/v1/projects/{project_id}/draft-file/draft_pdf_1"
        )
        assert draft_file_resp.status_code == 200
        assert draft_file_resp.headers["content-type"].startswith("application/pdf")

        # 10. Local reference paper file import endpoint
        missing_paper_import = await client.post(
            f"/v1/projects/{project_id}/papers/import-file",
            json={"file_path": str(tmp_path / "missing_ref.md")},
        )
        assert missing_paper_import.status_code == 400

        ref_md = tmp_path / "ref_paper.md"
        ref_md.write_text("# Ref Paper\n\n## Method\nGrounded evidence extraction.\n", encoding="utf-8")
        ref_import_resp = await client.post(
            f"/v1/projects/{project_id}/papers/import-file",
            json={"file_path": str(ref_md), "title": "Ref Paper"},
        )
        assert ref_import_resp.status_code == 200
        assert ref_import_resp.json()["paper"]["title"] == "Ref Paper"
        assert ref_import_resp.json()["paper"]["ingested"] is True


async def test_model_settings_fetch_and_gateway_discovery(tmp_path: Path) -> None:
    import respx

    settings = Settings(
        data_dir=tmp_path / "ajisai_cfg",
        openai_api_key="sk-initial-1234",
        openai_base_url="https://api.example.com/v1",
        llm_model="gpt-4o-mini",
    )
    svc = AjisaiService(settings=settings)
    await svc.init()
    app = create_app(service=svc)

    with respx.mock(assert_all_mocked=False) as router:
        router.get("https://api.example.com/v1/models").mock(
            return_value=httpx.Response(
                200,
                json={"data": [{"id": "gpt-4o"}, {"id": "claude-3-7-sonnet"}]},
            )
        )
        router.get("http://127.0.0.1:3425/v1/models").mock(
            return_value=httpx.Response(
                200,
                json={"data": [{"id": "magpie/claude-sonnet-4"}, {"id": "magpie/gpt-5"}]},
            )
        )
        router.get("http://127.0.0.1:11434/v1/models").mock(
            side_effect=httpx.ConnectError("Connection refused")
        )

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. Fetch remote models
            fetch_resp = await client.post(
                "/v1/settings/models/fetch",
                json={"base_url": "https://api.example.com/v1"},
            )
            assert fetch_resp.status_code == 200
            assert fetch_resp.json()["ok"] is True
            assert fetch_resp.json()["models"] == ["claude-3-7-sonnet", "gpt-4o"]

            # 2. Hot-update active model config and verify masked API key + persistence
            put_resp = await client.put(
                "/v1/settings/models",
                json={
                    "llm_provider": "openai",
                    "base_url": "https://api.example.com/v1",
                    "api_key": "sk-newsecret-9876",
                    "llm_model": "claude-3-7-sonnet",
                },
            )
            assert put_resp.status_code == 200
            body = put_resp.json()
            assert body["llm_model"] == "claude-3-7-sonnet"
            assert body["has_api_key"] is True
            assert "newsecret" not in body["api_key_preview"]
            assert svc.llm.model_name == "claude-3-7-sonnet"
            assert (tmp_path / "ajisai_cfg" / "runtime_models.json").is_file()

            # 3. Local gateway discovery detects Magpie and reports Ollama unreachable cleanly
            gw_resp = await client.get("/v1/settings/gateways/discover")
            assert gw_resp.status_code == 200
            by_id = {g["id"]: g for g in gw_resp.json()["gateways"]}
            assert by_id["magpie"]["reachable"] is True
            assert by_id["magpie"]["model_count"] == 2
            assert by_id["ollama"]["reachable"] is False


async def test_parallel_workflows_and_run_cancellation(tmp_path: Path) -> None:
    import asyncio
    import time

    from ajisai.agent.orchestrator import ResearchAgentOrchestrator
    from ajisai.models.agent import ResearchTaskRequest

    class SlowParallelLLM(ScriptedLLMProvider):
        async def structured_output(self, messages, schema, *, temperature=None):  # type: ignore[override]
            if schema in (_AugmentLLMResult, _CompareLLMResult, _RewriteLLMResult):
                await asyncio.sleep(0.15)
            return await super().structured_output(messages, schema, temperature=temperature)

    settings = Settings(data_dir=tmp_path / "ajisai_par", max_replan_rounds=0)
    store = LocalIndexStore(settings.db_path)
    await store.init()
    fake_pc = FakePowerContextClient()
    bridge = PowerContextBridge(settings, store, client=fake_pc)  # type: ignore[arg-type]
    llm = SlowParallelLLM()
    fake_search = FakeAcademicAggregator(settings)
    svc = AjisaiService(
        settings=settings,
        llm=llm,  # type: ignore[arg-type]
        local_index=store,
        memory_bridge=bridge,
        search_aggregator=fake_search,
    )
    proj = await svc.create_project("Parallel Test")
    draft, _ = await svc.ingest_draft(proj.project_id, title="Draft", content="# D\n\n## Intro\nHi.\n")

    # 1. Verify all 3 workflows run concurrently (< 0.42s instead of >= 0.45s sequential)
    orch = ResearchAgentOrchestrator(
        settings=settings,
        llm=llm,  # type: ignore[arg-type]
        local_index=store,
        memory_bridge=bridge,
        search_aggregator=fake_search,
        tool_registry=svc.tool_registry,
    )
    t0 = time.perf_counter()
    res = await orch.run(
        proj,
        ResearchTaskRequest(
            task="Check intro",
            actions=["augment", "compare", "rewrite"],
            draft_id=draft.draft_id,
            max_papers=1,
            max_replan_rounds=0,
        ),
    )
    elapsed = time.perf_counter() - t0
    assert res.status == "completed"
    assert res.augment is not None and res.compare is not None and res.rewrite is not None
    assert elapsed < 0.42, f"Expected parallel workflows < 0.42s, got {elapsed:.3f}s"

    # 2. Verify POST /v1/runs/{run_id}/cancel cancels an active run & is idempotent on completed runs
    class HangingLLM(ScriptedLLMProvider):
        async def structured_output(self, messages, schema, *, temperature=None):  # type: ignore[override]
            await asyncio.sleep(30)
            return await super().structured_output(messages, schema, temperature=temperature)

    cancel_svc = AjisaiService(
        settings=settings,
        llm=HangingLLM(),  # type: ignore[arg-type]
        local_index=store,
        memory_bridge=bridge,
        search_aggregator=fake_search,
    )
    app = create_app(service=cancel_svc)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        # Idempotent on already completed run
        idem_resp = await client.post(f"/v1/runs/{res.run_id}/cancel")
        assert idem_resp.status_code == 200
        assert idem_resp.json()["status"] == "completed"

        # Cancel an active background run
        start_resp = await client.post(
            f"/v1/projects/{proj.project_id}/runs",
            json={"task": "Slow hanging task", "actions": ["rewrite"], "max_replan_rounds": 0},
        )
        assert start_resp.status_code == 200
        run_id = start_resp.json()["run_id"]
        await asyncio.sleep(0.05)

        cancel_resp = await client.post(f"/v1/runs/{run_id}/cancel")
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["status"] == "cancelled"

        events = await store.list_trace_events(run_id)
        assert any(e.event_type == "run_cancelled" for e in events)
