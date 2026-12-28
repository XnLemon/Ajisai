"""Contracts for model input, bilingual presentation, and CLI trace rendering."""

from string import Formatter
from typing import get_args
from unittest.mock import AsyncMock

import pytest
from typer.testing import CliRunner

from ajisai import cli
from ajisai.config import Settings
from ajisai.locales import Locale, _catalog, tool_label, translate
from ajisai.locales.progress import format_progress
from ajisai.memory.powercontext_bridge import MemoryRecallBundle
from ajisai.models.agent import ResearchRunResult, ResearchTaskRequest, TraceEvent, TraceEventType
from ajisai.models.domain import DraftDocument, DraftSection
from ajisai.prompts.agent import (
    EVALUATOR_SYSTEM_PROMPT,
    build_evaluator_prompt,
    build_paper_selector_prompt,
    build_planner_prompt,
)
from ajisai.prompts.common import GROUNDING_RULES
from ajisai.prompts.provider import build_retry_prompt, build_schema_prompt
from ajisai.prompts.tools import build_extract_paper_prompt
from ajisai.tools.registry import ToolRegistry
from ajisai.workflows.paper_workflows import _workflow_messages, run_rewrite_workflow


def test_catalogs_match_and_cover_builtin_tools():
    def placeholders(value):
        return {(field, spec, conv) for _, field, spec, conv in Formatter().parse(value) if field}

    zh, en = _catalog("zh-CN"), _catalog("en-US")
    assert zh.keys() == en.keys()
    for key in zh:
        assert zh[key] and en[key]
        assert placeholders(zh[key]) == placeholders(en[key]), key
    for tool in ToolRegistry.default_tools():
        assert tool.description and f"tool.{tool.name}" in zh
    assert tool_label("custom_tool") == "custom_tool"


def test_prompts_preserve_literal_text():
    task = "check {{ 3 * 7 }} {task} <paper> & [cite:abc]"
    for action in ("augment", "compare", "rewrite"):
        system, user = _workflow_messages(action, task, None, "evidence")
        assert GROUNDING_RULES in system.content
        assert task in user.content and task not in system.content
        assert "No user draft" in user.content and "evidence" in user.content
    assert task in build_schema_prompt(task)
    assert task in build_retry_prompt(task)
    assert task in build_extract_paper_prompt(task, [])
    selector = build_paper_selector_prompt(
        objective=task,
        missing_aspects=["gap {1}"],
        candidates=[{"paper_id": "arxiv:1", "title": task, "abstract_preview": task}],
        limit=2,
    )
    assert task in selector and "arxiv:1" in selector


def test_planner_preview_and_workflow_focus():
    draft = DraftDocument(
        draft_id="d",
        project_id="p",
        title="Study",
        raw_text="x" * 1500 + "omitted",
        sections=[
            DraftSection(section_id="1", title="Methods", text="method details"),
            DraftSection(section_id="2", title="Results", text="result details"),
        ],
    )
    request = ResearchTaskRequest(task="review {draft}", target_section="results")
    plan = build_planner_prompt(request, draft, {})
    assert "review {draft}" in plan and "Methods, Results" in plan
    assert "omitted" not in plan and "x" * 1500 in plan
    _, user = _workflow_messages("rewrite", request.task, draft, "evidence", "results")
    assert "result details" in user.content and "method details" not in user.content
    _, user = _workflow_messages("compare", request.task, draft, "evidence")
    assert "Target Section Focus" not in user.content and "method details" in user.content


def test_evaluator_limits_anchor_count_and_excerpt():
    anchors = [
        {
            "source_id": f"ref{i}",
            "doc_title": "study",
            "section_path": "Results",
            "page_start": 3,
            "excerpt": "x" * 180 + "omitted",
        }
        for i in range(11)
    ]
    prompt = build_evaluator_prompt(objective="study", count=2, max_papers=4, anchors=anchors)
    assert "[ref9]" in prompt and "[ref10]" not in prompt
    assert "x" * 180 in prompt and "omitted" not in prompt
    assert "4-8 keyword" in EVALUATOR_SYSTEM_PROMPT


def test_evidence_retains_source_ids_locations_and_limit():
    bundle = MemoryRecallBundle(
        query="q",
        scope_id="s",
        prepared_context="remember this",
        memory_hits=[dict(artifact_id="m", kind="fact", text="related", source_ids=["ref1"])],
        anchors=[
            dict(
                source_id=sid,
                project_id="p",
                scope_id="s",
                kind="paper",
                doc_id="doc",
                doc_title="title",
                page_start=3,
                page_end=4,
                text="{{ literal }}",
                excerpt="excerpt",
                content_sha256="digest",
            )
            for sid in ("ref1", "ref2")
        ],
    )
    result = bundle.format_for_prompt(max_anchors=1)
    assert "remember this" in result and "(refs: ref1)" in result
    assert "source_id: `ref1`" in result and "ref2" not in result
    assert "pp.3-4" in result and "{{ literal }}" in result


def event(kind, **payload):
    return TraceEvent(
        event_id="e", run_id="r", project_id="p", seq=1, event_type=kind, payload=payload
    )


@pytest.mark.parametrize("locale", get_args(Locale))
def test_progress_is_a_read_only_view(locale):
    for kind in get_args(TraceEventType):
        assert format_progress(event(kind), locale)
    replan = event(
        "replan_triggered", missing_aspects=["data", "metrics"], rewritten_queries=["q1", "q2"]
    )
    original = replan.model_dump()
    result = format_progress(replan, locale)
    assert "data" in result and "metrics" in result and "2" in result
    assert replan.model_dump() == original
    assert "14" in format_progress(
        event("tool_succeeded", tool="search_papers", summary={"count": 14}), locale
    )
    assert "12" in format_progress(
        event("workflow_completed", action="rewrite", edit_count=12), locale
    )


@pytest.mark.asyncio
async def test_no_draft_report_uses_configured_labels(monkeypatch):
    monkeypatch.setenv("AJISAI_LOCALE", "en-US")
    locale = Settings(_env_file=None).locale
    assert locale == "en-US"
    out = await run_rewrite_workflow(
        llm=AsyncMock(),
        local_index=AsyncMock(),
        memory_bridge=AsyncMock(),
        project_id="p",
        scope_id="s",
        task="revise",
        locale=locale,
    )
    assert translate("report.rewrite", locale=locale) in out.markdown
    assert out.summary == translate("report.no_draft", locale=locale)


def test_cli_shows_trace_payload_only_in_verbose_mode(monkeypatch, tmp_path):
    async def run(project_id, req, on_event):
        await on_event(event("run_started", task=req.task, scope_id="private_scope"))
        await on_event(
            event("tool_called", tool="search_papers", arguments={"query": "[bold]literal[/bold]"})
        )
        return ResearchRunResult(
            run_id="r", project_id=project_id, task=req.task, status="completed"
        )

    svc = AsyncMock()
    svc.run_research.side_effect = run
    monkeypatch.setattr(cli, "_make_service", AsyncMock(return_value=svc))
    path = tmp_path / "report.md"
    args = ["run", "p", "--task", "test", "-o", str(path)]
    runner = CliRunner()
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 0, result.exception
    assert "private_scope" not in result.output and "[bold]literal[/bold]" in result.output
    assert cli.text("report.title") in path.read_text(encoding="utf-8")
    verbose = runner.invoke(cli.app, [*args, "--verbose"])
    assert verbose.exit_code == 0 and "private_scope" in verbose.output
