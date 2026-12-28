"""Unified CLI entrypoint for Ajisai's 3-way evaluation suites and chart rendering."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import typer
from rich.console import Console
from rich.table import Table

from ajisai.config import get_settings
from ajisai.providers.factory import create_llm_provider
from ajisai.tools.academic_clients import AcademicSearchAggregator
from eval.benchmarks.ablation_eval import DEFAULT_ABLATION_STAGES, run_qasper_ablation
from eval.benchmarks.citeme_eval import run_citeme_benchmark
from eval.benchmarks.peerqa_eval import run_peerqa_benchmark
from eval.benchmarks.qasper_eval import run_qasper_benchmark
from eval.benchmarks.scholarqa_eval import run_scholarqa_benchmark
from eval.datasets.citeme import load_citeme_cases
from eval.datasets.peerqa import load_peerqa_cases
from eval.datasets.qasper import load_qasper_cases
from eval.datasets.scholarqa import load_scholarqa_cases
from eval.plotting import render_suite_charts
from eval.runners import CachedAcademicSearchAggregator
from eval.schemas import AblationStage, EvalArm, ScholarQASubset, SuiteReport

app = typer.Typer(
    help="Ajisai 3-way thesis benchmark harness (CiteME / QASPER / PeerQA / ScholarQA-CS+Multi / Ablation)."
)
console = Console()

VALID_ARMS: tuple[EvalArm, ...] = ("naive_rag", "fixed_pipeline", "ajisai_agent")
VALID_ABLATION_STAGES: tuple[AblationStage, ...] = DEFAULT_ABLATION_STAGES


def _parse_stages(raw: str) -> list[AblationStage]:
    stages: list[AblationStage] = []
    for part in raw.split(","):
        cleaned = part.strip()
        if cleaned in VALID_ABLATION_STAGES:
            stages.append(cleaned)  # type: ignore[arg-type]
    if not stages:
        raise typer.BadParameter(
            f"Select at least one stage among: {', '.join(VALID_ABLATION_STAGES)}"
        )
    return stages


def _parse_arms(raw: str) -> list[EvalArm]:
    arms: list[EvalArm] = []
    for part in raw.split(","):
        cleaned = part.strip()
        if cleaned in VALID_ARMS:
            arms.append(cleaned)  # type: ignore[arg-type]
    if not arms:
        raise typer.BadParameter(f"Select at least one arm among: {', '.join(VALID_ARMS)}")
    return arms


def _print_summary(report: SuiteReport) -> None:
    metric_cols = sorted(
        {k for s in report.summaries.values() for k in s.metrics}
    )
    table = Table(title=f"Ajisai Eval Summary — {report.suite} (n={report.case_count})")
    table.add_column("Arm", style="cyan")
    table.add_column("Complete")
    table.add_column("Tool Acc")
    for col in metric_cols:
        table.add_column(col)
    table.add_column("Avg ms")

    for arm in report.arms:
        s = report.summaries[arm]
        row = [
            arm,
            f"{s.completion_rate:.1%}",
            f"{s.tool_accuracy:.1%}",
            *[f"{s.metrics.get(c, 0.0):.3f}" for c in metric_cols],
            f"{s.avg_duration_ms:.0f}",
        ]
        table.add_row(*row)
    console.print(table)


def _save_report(report: SuiteReport, output: Path | None) -> Path:
    if output is None:
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        output = Path("eval/results") / f"{report.suite}_{stamp}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    console.print(f"[green]Saved report:[/green] {output}")
    return output


def _publish(
    report: SuiteReport,
    output: Path | None,
    plot_dir: Path | None,
    *,
    strict_providers: bool = False,
) -> None:
    # A failed API call is not a measured zero. Keep diagnostics away from prior results.
    errors = [case for case in report.cases if case.error is not None]
    if errors:
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
        directory = output.parent if output else Path("eval/results")
        _save_report(report, directory / f"{report.suite}_{stamp}.failed.json")
        console.print(
            f"{len(errors)} case errors. Skipping summary and charts. "
            f"First error: {errors[0].case_id} ({errors[0].arm})", style="red"
        )
        raise typer.Exit(code=1)
    prov_warns = report.metadata.get("provider_warnings") or {}
    if prov_warns:
        summary = ", ".join(f"{name}={count}" for name, count in sorted(prov_warns.items()))
        if strict_providers:
            stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
            directory = output.parent if output else Path("eval/results")
            _save_report(report, directory / f"{report.suite}_{stamp}.failed.json")
            console.print(
                f"Provider degradation detected ({summary}) with --strict-providers. "
                "Skipping summary and charts.",
                style="red",
            )
            raise typer.Exit(code=1)
        console.print(f"[yellow]Warning — academic provider degradation: {summary}[/yellow]")
    _print_summary(report)
    _save_report(report, output)
    if plot_dir is not None:
        paths = render_suite_charts(report, out_dir=plot_dir)
        console.print(f"[green]Rendered charts:[/green] {', '.join(str(p) for p in paths)}")


@app.command()
def citeme(
    limit: int = typer.Option(30, "--limit", "-n", min=1, max=200),
    arms: str = typer.Option("naive_rag,fixed_pipeline,ajisai_agent", "--arms"),
    dataset: Path | None = typer.Option(None, "--dataset", help="Local CiteME DATASET.csv or JSONL."),
    sample: bool = typer.Option(False, "--sample", help="Run built-in curated CS smoke sample."),
    cache: bool = typer.Option(True, "--cache/--no-cache", help="Cache clean search/ref lookups in eval/.cache/."),
    strict_providers: bool = typer.Option(False, "--strict-providers", help="Fail instead of publishing when any provider warns."),
    output: Path | None = typer.Option(None, "--output", "-o"),
    plot_dir: Path | None = typer.Option(None, "--plot-dir", help="Optional directory to render SVG/PNG charts."),
) -> None:
    """Run CiteME 3-way citation-discovery benchmark (Recall@1/@3/@5, MRR, replan recovery)."""
    selected_arms = _parse_arms(arms)
    cases, source = load_citeme_cases(dataset_path=dataset, use_sample=sample, limit=limit)
    settings = get_settings()
    llm = create_llm_provider(settings)
    base_search = AcademicSearchAggregator(settings)
    search = CachedAcademicSearchAggregator(base_search) if cache else base_search

    report = asyncio.run(
        run_citeme_benchmark(
            cases=cases,
            dataset_source=source,
            arms=selected_arms,
            llm=llm,
            search=search,
            on_progress=lambda msg: console.print(f"[dim]{msg}[/dim]"),
        )
    )
    _publish(report, output, plot_dir, strict_providers=strict_providers)


@app.command()
def qasper(
    conditional_expand: bool = typer.Option(
        False, "--conditional-expand", help="Check FTS evidence before expanding the query."
    ),
    no_replan: bool = typer.Option(False, "--no-replan", help="Skip evidence checks and replanning."),
    retrieval_prior_guard: bool = typer.Option(True, "--tail-guard/--no-tail-guard"),
    extract_evidence: bool | None = typer.Option(
        None,
        "--extract-evidence/--no-extraction",
        help="Override adaptive retrieval policy for pre-synthesis fact extraction.",
    ),
    limit: int = typer.Option(20, "--limit", "-n", min=1, max=200),
    arms: str = typer.Option("naive_rag,fixed_pipeline,ajisai_agent", "--arms"),
    dataset: Path | None = typer.Option(None, "--dataset", help="Local qasper-dev-v0.3.json file."),
    sample: bool = typer.Option(False, "--sample", help="Run built-in CS full-text smoke sample."),
    output: Path | None = typer.Option(None, "--output", "-o"),
    plot_dir: Path | None = typer.Option(None, "--plot-dir"),
) -> None:
    """Run QASPER full-text CS evidence Recall@K, section attribution, and answer F1 benchmark."""
    selected_arms = _parse_arms(arms)
    cases, source = load_qasper_cases(dataset_path=dataset, use_sample=sample, limit=limit)
    settings = get_settings()
    llm = create_llm_provider(settings)

    report = asyncio.run(
        run_qasper_benchmark(
            cases=cases,
            conditional_expand=conditional_expand,
            evidence_replan=not no_replan,
            retrieval_prior_guard=retrieval_prior_guard,
            extract_evidence=extract_evidence,
            dataset_source=source,
            arms=selected_arms,
            llm=llm,
            base_settings=settings,
            on_progress=lambda msg: console.print(f"[dim]{msg}[/dim]"),
        )
    )
    _publish(report, output, plot_dir)


@app.command()
def peerqa(
    conditional_expand: bool = typer.Option(
        False, "--conditional-expand", help="Check FTS evidence before expanding the query."
    ),
    no_replan: bool = typer.Option(False, "--no-replan", help="Skip evidence checks and replanning."),
    retrieval_prior_guard: bool = typer.Option(True, "--tail-guard/--no-tail-guard"),
    extract_evidence: bool | None = typer.Option(
        None,
        "--extract-evidence/--no-extraction",
        help="Override adaptive retrieval policy for pre-synthesis fact extraction.",
    ),
    answerable_only: bool = typer.Option(False, "--answerable-only", help="Exclude unanswerable questions."),
    limit: int = typer.Option(20, "--limit", "-n", min=1, max=200),
    arms: str = typer.Option("naive_rag,fixed_pipeline,ajisai_agent", "--arms"),
    dataset: Path | None = typer.Option(None, "--dataset", help="Local PeerQA qa.jsonl file or directory."),
    papers: Path | None = typer.Option(None, "--papers", help="Optional PeerQA papers.jsonl path."),
    sample: bool = typer.Option(False, "--sample", help="Run built-in ML/Geoscience smoke sample."),
    output: Path | None = typer.Option(None, "--output", "-o"),
    plot_dir: Path | None = typer.Option(None, "--plot-dir"),
) -> None:
    """Run PeerQA (NAACL 2025) peer-review QA and unanswerable abstention benchmark."""
    selected_arms = _parse_arms(arms)
    cases, source = load_peerqa_cases(
        dataset_path=dataset,
        papers_path=papers,
        use_sample=sample,
        limit=limit,
        include_unanswerable=not answerable_only,
    )
    settings = get_settings()
    llm = create_llm_provider(settings)

    report = asyncio.run(
        run_peerqa_benchmark(
            cases=cases,
            dataset_source=source,
            arms=selected_arms,
            llm=llm,
            base_settings=settings,
            conditional_expand=conditional_expand,
            evidence_replan=not no_replan,
            retrieval_prior_guard=retrieval_prior_guard,
            extract_evidence=extract_evidence,
            on_progress=lambda msg: console.print(f"[dim]{msg}[/dim]"),
        )
    )
    _publish(report, output, plot_dir)


@app.command()
def scholarqa(
    subset: ScholarQASubset = typer.Option("cs", "--subset", help="Dataset subset: cs, multi, or both."),
    limit: int = typer.Option(15, "--limit", "-n", min=1, max=100),
    arms: str = typer.Option("naive_rag,fixed_pipeline,ajisai_agent", "--arms"),
    max_papers: int = typer.Option(3, "--max-papers", min=1, max=10),
    judge_model: str | None = typer.Option(
        None, "--judge-model", help="Optional separate model name for ALCE/rubric/reference judging."
    ),
    dataset: Path | None = typer.Option(None, "--dataset", help="Local ScholarQA JSON/JSONL file."),
    sample: bool = typer.Option(False, "--sample", help="Run built-in CS/Multi research smoke sample."),
    cache: bool = typer.Option(True, "--cache/--no-cache", help="Cache clean search/ref lookups in eval/.cache/."),
    strict_providers: bool = typer.Option(False, "--strict-providers", help="Fail instead of publishing when any provider warns."),
    output: Path | None = typer.Option(None, "--output", "-o"),
    plot_dir: Path | None = typer.Option(None, "--plot-dir"),
) -> None:
    """Run ScholarQA-CS/Multi end-to-end 3-way synthesis + ALCE/rubric/reference benchmark."""
    selected_arms = _parse_arms(arms)
    cases, source = load_scholarqa_cases(
        subset=subset, dataset_path=dataset, use_sample=sample, limit=limit
    )
    settings = get_settings()
    llm = create_llm_provider(settings)
    judge_llm = (
        create_llm_provider(settings.model_copy(update={"openai_model": judge_model}))
        if judge_model
        else None
    )
    base_search = AcademicSearchAggregator(settings)
    search = CachedAcademicSearchAggregator(base_search) if cache else base_search

    report = asyncio.run(
        run_scholarqa_benchmark(
            cases=cases,
            dataset_source=source,
            arms=selected_arms,
            llm=llm,
            search=search,
            base_settings=settings,
            max_papers=max_papers,
            judge_llm=judge_llm,
            on_progress=lambda msg: console.print(f"[dim]{msg}[/dim]"),
        )
    )
    _publish(report, output, plot_dir, strict_providers=strict_providers)


@app.command()
def ablation(
    limit: int = typer.Option(12, "--limit", "-n", min=1, max=200),
    stages: str = typer.Option(
        ",".join(VALID_ABLATION_STAGES),
        "--stages",
        help="Comma-separated ablation stages.",
    ),
    dataset: Path | None = typer.Option(None, "--dataset", help="Local qasper-dev-v0.3.json file."),
    sample: bool = typer.Option(False, "--sample", help="Run built-in CS full-text smoke sample."),
    output: Path | None = typer.Option(None, "--output", "-o"),
    plot_dir: Path | None = typer.Option(None, "--plot-dir"),
) -> None:
    """Run 5-stage controlled QASPER ablation (Single Query -> RRF -> Rerank -> Replan -> Memory)."""
    selected_stages = _parse_stages(stages)
    cases, source = load_qasper_cases(dataset_path=dataset, use_sample=sample, limit=limit)
    settings = get_settings()
    llm = create_llm_provider(settings)

    report = asyncio.run(
        run_qasper_ablation(
            cases=cases,
            dataset_source=source,
            stages=selected_stages,
            llm=llm,
            base_settings=settings,
            on_progress=lambda msg: console.print(f"[dim]{msg}[/dim]"),
        )
    )
    _publish(report, output, plot_dir)


@app.command()
def plot(
    results: Path = typer.Argument(..., exists=True, help="Path to a SuiteReport JSON file."),
    out_dir: Path = typer.Option(Path("eval/figures"), "--out", "-o"),
    theme: Literal["light", "print"] = typer.Option("light", "--theme", help="light (README) or print (thesis)."),
    dpi: int = typer.Option(300, "--dpi"),
) -> None:
    """Render Hydrangea Ink SVG + 300-DPI PNG charts from a saved SuiteReport JSON."""
    report = SuiteReport.model_validate_json(results.read_text(encoding="utf-8"))
    paths = render_suite_charts(report, out_dir=out_dir, theme=theme, export_png=True, dpi=dpi)
    for p in paths:
        console.print(f"[green]Wrote[/green] {p}")


if __name__ == "__main__":
    app()
