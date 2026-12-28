"""End-to-end FastAPI REST + SSE acceptance test for the RFC 0001 native Agent Harness."""

from __future__ import annotations

from pathlib import Path

import httpx

from ajisai.api.app import create_app
from ajisai.config import Settings
from ajisai.ingestion.parser import build_source_anchors, parse_markdown
from ajisai.memory.local_index import LocalIndexStore
from ajisai.memory.powercontext_bridge import PowerContextBridge
from ajisai.models.domain import PaperRecord
from ajisai.providers.base import ChatResponse, ToolCall
from ajisai.service import AjisaiService
from tests.fakes import FakePowerContextClient


async def test_api_harness_run_scope_validation_and_sse_events(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / ".ajisai", powercontext_fail_open=True)
    store = LocalIndexStore(settings.db_path)
    await store.init()

    class _E2EHarnessLLM:
        model_name = "e2e-harness-llm"
        step = 0

        async def chat(self, messages, *, tools=None, temperature=None, json_mode=False):
            self.step += 1
            if self.step == 1:
                return ChatResponse(
                    tool_calls=[
                        ToolCall(id="call_1", name="search_passages", arguments={"query": "undergraduate"})
                    ],
                    model=self.model_name,
                    usage={"prompt_tokens": 90, "completion_tokens": 20, "total_tokens": 110},
                    finish_reason="tool_calls",
                )
            # Pull exact source_id returned by search_passages
            tool_text = next(m.content for m in reversed(messages) if m.role == "tool")
            import json

            sid = json.loads(tool_text)["passages"][0]["source_id"]
            return ChatResponse(
                content=f"Annotation was performed by undergraduate students [cite:{sid}].",
                model=self.model_name,
                usage={"prompt_tokens": 140, "completion_tokens": 25, "total_tokens": 165},
                finish_reason="stop",
            )

        async def structured_output(self, messages, schema, *, temperature=None):
            raise AssertionError("Harness should not call structured_output here")

    svc = AjisaiService(
        settings=settings,
        llm=_E2EHarnessLLM(),
        local_index=store,
        memory_bridge=PowerContextBridge(settings, store, client=FakePowerContextClient()),
    )
    app = create_app(service=svc, settings=settings)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        p_resp = await client.post("/v1/projects", json={"title": "Harness E2E"})
        assert p_resp.status_code == 200
        project_id = p_resp.json()["project_id"]

        paper = PaperRecord(paper_id="paper:annot", title="Annot Study", year=2024, ingested=True)
        await store.upsert_paper(project_id, paper)
        anchors = build_source_anchors(
            parse_markdown("# Annot Study\n\n## Data\nWe hired undergraduate annotators."),
            project_id=project_id,
            scope_id=p_resp.json()["scope_id"],
            kind="paper",
            doc_id=paper.paper_id,
            doc_title=paper.title,
        )
        await store.upsert_anchors(anchors)

        # Empty paper_ids rejected with HTTP 400 (not 404 or silently broadened)
        bad_resp = await client.post(
            f"/v1/projects/{project_id}/runs?sync=true",
            json={"task": "Who annotated?", "engine": "harness", "paper_ids": [], "actions": []},
        )
        assert bad_resp.status_code == 400

        # Valid harness run completes with verified citation and metered tokens
        run_resp = await client.post(
            f"/v1/projects/{project_id}/runs?sync=true",
            json={
                "task": "Who annotated the data?",
                "engine": "harness",
                "paper_ids": ["paper:annot"],
                "actions": [],
            },
        )
        assert run_resp.status_code == 200
        data = run_resp.json()
        assert data["engine_used"] == "harness"
        assert data["status"] == "completed"
        assert data["metrics"]["total_tokens"] == 275
        assert data["metrics"]["traceability_rate"] == 1.0
        assert "undergraduate" in data["answer"]

        trace_resp = await client.get(f"/v1/runs/{data['run_id']}/trace")
        event_types = [e["event_type"] for e in trace_resp.json()["events"]]
        assert event_types[0] == "run_started"
        assert "step_started" in event_types
        assert "tool_called" in event_types
        assert "tool_succeeded" in event_types
        assert event_types[-1] == "run_completed"
