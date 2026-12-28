"""CLI entrypoint for Ajisai Core (`ajisai`)."""

from __future__ import annotations

import asyncio
from functools import partial
from pathlib import Path

import typer
import uvicorn
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from ajisai.api.app import create_app
from ajisai.config import get_settings
from ajisai.locales import translate
from ajisai.locales.progress import format_progress
from ajisai.models.agent import ResearchTaskRequest, TraceEvent, WorkflowAction
from ajisai.service import AjisaiService

locale = get_settings().locale
text = partial(translate, locale=locale)

app = typer.Typer(help=text("help.main"))
project_app = typer.Typer(help=text("help.project"))
draft_app = typer.Typer(help=text("help.draft"))
paper_app = typer.Typer(help=text("help.paper"))

app.add_typer(project_app, name="project")
app.add_typer(draft_app, name="draft")
app.add_typer(paper_app, name="paper")

console = Console()


async def _make_service() -> AjisaiService:
    svc = AjisaiService(settings=get_settings())
    await svc.init()
    return svc


@app.command(help=text("help.doctor"))
def doctor() -> None:
    """Inspect Ajisai configuration, local index, and PowerContext server connectivity."""

    async def _run() -> None:
        svc = await _make_service()
        status = await svc.health()
        table = Table(title=text("cli.diagnostics"))
        table.add_column(text("cli.component"), style="cyan")
        table.add_column(text("cli.value"))
        table.add_row("LLM", f"{status['llm_provider']} / {status['llm_model']}")
        table.add_row("Embedding", f"{status['embedding_provider']} / {status['embedding_model']}")
        table.add_row(text("cli.index"), status["db_path"])
        pc = status["powercontext"]
        pc_label = (
            f"[green]{text('cli.online')}[/green] ({pc['base_url']})"
            if pc.get("reachable")
            else f"[yellow]{text('cli.offline')}[/yellow] ({pc['base_url']}) — {pc.get('error', '')}"
        )
        table.add_row("PowerContext Server", pc_label)
        console.print(table)

    asyncio.run(_run())


@app.command(help=text("help.serve"))
def serve(
    host: str | None = typer.Option(default=None, help=text("help.host")),
    port: int | None = typer.Option(default=None, help=text("help.port")),
) -> None:
    """Start the Ajisai Core FastAPI server (REST + SSE)."""
    settings = get_settings()
    uvicorn.run(
        create_app(settings=settings),
        host=host or settings.server_host,
        port=port or settings.server_port,
    )


@project_app.command("create", help=text("help.create"))
def project_create(
    title: str = typer.Argument(..., help=text("help.title")),
    description: str = typer.Option("", "--desc", "-d", help=text("help.desc")),
) -> None:
    """Create a research project and ensure its PowerContext Scope."""

    async def _run() -> None:
        svc = await _make_service()
        proj = await svc.create_project(title, description)
        console.print(
            text("cli.created", project=proj.project_id, title=proj.title, scope=proj.scope_id),
            markup=False,
        )

    asyncio.run(_run())


@project_app.command("list", help=text("help.list"))
def project_list() -> None:
    """List local research projects."""

    async def _run() -> None:
        svc = await _make_service()
        projects = await svc.list_projects()
        table = Table(title=text("cli.projects"))
        table.add_column(text("cli.id"), style="cyan")
        table.add_column(text("cli.title"))
        table.add_column(text("cli.scope"))
        for p in projects:
            table.add_row(p.project_id, p.title, p.scope_id)
        console.print(table)

    asyncio.run(_run())


@draft_app.command("add", help=text("help.add_draft"))
def draft_add(
    project_id: str = typer.Argument(..., help=text("help.project_id")),
    file_path: Path = typer.Argument(..., exists=True, help=text("help.draft_path")),
    title: str | None = typer.Option(None, "--title", "-t", help=text("help.override")),
) -> None:
    """Import your own paper draft into the project and sync to PowerContext."""

    async def _run() -> None:
        svc = await _make_service()
        draft, sync = await svc.ingest_draft(project_id, title=title, file_path=file_path)
        console.print(
            text(
                "cli.draft",
                id=draft.draft_id,
                title=draft.title,
                sections=len(draft.sections),
                anchors=sync.total_anchors,
                synced=sync.synced_to_powercontext,
                backend=sync.backend,
            ),
            markup=False,
        )

    asyncio.run(_run())


@paper_app.command("add", help=text("help.add_paper"))
def paper_add(
    project_id: str = typer.Argument(..., help=text("help.project_id")),
    file_path: Path = typer.Argument(..., exists=True, help=text("help.paper_path")),
    title: str | None = typer.Option(None, "--title", "-t", help=text("help.override")),
) -> None:
    """Import a local reference paper PDF/Markdown into the project and sync to PowerContext."""

    async def _run() -> None:
        svc = await _make_service()
        paper, sync = await svc.ingest_local_paper(project_id, file_path=file_path, title=title)
        console.print(
            text(
                "cli.paper",
                id=paper.paper_id,
                title=paper.title,
                anchors=sync.total_anchors,
                synced=sync.synced_to_powercontext,
            ),
            markup=False,
        )

    asyncio.run(_run())


@app.command("run", help=text("help.run"))
def run_task(
    project_id: str = typer.Argument(..., help=text("help.project_id")),
    task: str = typer.Option(..., "--task", "-q", help=text("help.task")),
    actions: str = typer.Option(
        "augment,compare,rewrite",
        "--actions",
        "-a",
        help=text("help.actions"),
    ),
    draft_id: str | None = typer.Option(None, "--draft", help=text("help.draft_id")),
    section: str | None = typer.Option(None, "--section", help=text("help.section")),
    max_papers: int = typer.Option(5, "--max-papers", min=1, max=20, help=text("help.max_papers")),
    max_replan: int = typer.Option(2, "--max-replan", min=0, max=6, help=text("help.max_replan")),
    verbose: bool = typer.Option(False, "--verbose", "-v", help=text("help.verbose")),
    output: Path | None = typer.Option(None, "--output", "-o", help=text("help.output")),
) -> None:
    """Run the autonomous planning, paper search, and paper-assistance workflow."""
    parsed_actions: list[WorkflowAction] = [
        a.strip()  # type: ignore[misc]
        for a in actions.split(",")
        if a.strip() in {"augment", "compare", "rewrite"}
    ]
    if not parsed_actions:
        raise typer.BadParameter(text("cli.invalid_actions"))

    async def _on_event(evt: TraceEvent) -> None:
        console.print(
            f"#{evt.seq:02d} {format_progress(evt, locale)}", markup=False, highlight=False
        )
        if verbose:
            console.print(evt.model_dump_json(), markup=False, highlight=False, style="dim")

    async def _run() -> None:
        svc = await _make_service()
        req = ResearchTaskRequest(
            task=task,
            actions=parsed_actions,
            draft_id=draft_id,
            target_section=section,
            max_papers=max_papers,
            max_replan_rounds=max_replan,
        )
        result = await svc.run_research(project_id, req, on_event=_on_event)
        if result.status != "completed":
            if result.error:
                console.print(result.error, style="red", markup=False)
            raise typer.Exit(code=1)

        sections_md = [
            f"# {text('report.title')} (`{result.run_id}`)\n\n**{text('report.task')}** {result.task}"
        ]
        if result.augment:
            sections_md.append(result.augment.markdown)
        if result.compare:
            sections_md.append(result.compare.markdown)
        if result.rewrite:
            sections_md.append(result.rewrite.markdown)

        full_md = "\n\n---\n\n".join(sections_md)
        console.print(Markdown(full_md))
        console.print(text("cli.metrics", **result.metrics.model_dump()), markup=False)
        if output is not None:
            output.write_text(full_md, encoding="utf-8")
            console.print(text("cli.saved", path=output), markup=False, style="green")

    asyncio.run(_run())
