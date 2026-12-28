"""Render Hydrangea Ink SVG and 300-DPI PNG benchmark charts directly from SuiteReport JSON."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

from eval.schemas import ArmName, SuiteReport

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / ".agents/skills/ajisai-figures/scripts"

ARM_LABELS: dict[str, str] = {
    "naive_rag": "Naive RAG",
    "fixed_pipeline": "Fixed Pipeline",
    "ajisai_agent": "Ajisai Agent (Ours)",
}

ARM_COLORS: dict[str, str] = {
    "naive_rag": "base_1",
    "fixed_pipeline": "base_2",
    "ajisai_agent": "accent",
}

STAGE_LABELS: dict[str, str] = {
    "single_query": "Single Query",
    "multi_query_rrf": "+Multi-Query RRF",
    "plus_rerank": "+Rerank",
    "plus_replan": "+Replan",
    "plus_extraction": "+Extraction",
    "conditional_replan": "Cond. Replan",
    "plus_memory": "+Memory",
}

STAGE_COLORS: dict[str, str] = {
    "single_query": "base_1",
    "multi_query_rrf": "base_2",
    "plus_rerank": "#4F5D8C",
    "plus_replan": "accent",
    "plus_extraction": "sage",
    "conditional_replan": "ochre",
    "plus_memory": "#0F766E",
}


def _import_chart_classes():
    scripts_str = str(_SCRIPTS_DIR)
    if scripts_str not in sys.path:
        sys.path.insert(0, scripts_str)
    from chart import GroupedBarChart, LineCurveChart

    return GroupedBarChart, LineCurveChart


def render_suite_charts(
    report: SuiteReport,
    *,
    out_dir: str | Path,
    theme: Literal["light", "print"] = "light",
    export_png: bool = True,
    dpi: int = 300,
) -> list[Path]:
    """Generate consistent Hydrangea Ink SVG (and optional 300-DPI PNG) figures for a SuiteReport."""
    if any(case.error is not None for case in report.cases):
        raise ValueError("Cannot plot a report with case errors. Inspect the saved JSON and rerun.")
    GroupedBarChart, LineCurveChart = _import_chart_classes()
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    arms: list[ArmName] = [a for a in report.arms if a in report.summaries]
    if not arms:
        return written

    footnote = (
        f"Dataset: {report.dataset_source} (n={report.case_count}) · "
        f"Model: {report.model_name} · {report.created_at:%Y-%m-%d} UTC"
    )

    if report.suite == "citeme":
        # 1) Recall@K curve
        curve = LineCurveChart(
            title="CiteME 论文补引检索曲线（Recall@K）",
            subtitle="从论文上下文 [CITATION] 定位真实原始参考文献",
            x_labels=["Recall@1", "Recall@3", "Recall@5"],
            series=[
                (
                    ARM_LABELS[a],
                    [
                        report.summaries[a].metrics.get("recall@1", 0.0),
                        report.summaries[a].metrics.get("recall@3", 0.0),
                        report.summaries[a].metrics.get("recall@5", 0.0),
                    ],
                    ARM_COLORS[a],
                )
                for a in arms
            ],
            y_min=0.0,
            y_max=1.0,
            value_fmt="{:.0%}",
            footnote=footnote,
            theme=theme,
        )
        svg_p, png_p = curve.save(
            out_root / "citeme-recall-curve.svg",
            png_path=(out_root / "citeme-recall-curve.png") if export_png else None,
            dpi=dpi,
        )
        written.extend([p for p in (svg_p, png_p) if p is not None])

        # 2) Grouped summary bars
        bars = GroupedBarChart(
            title="CiteME 三组对照核心指标",
            subtitle="Naive RAG vs Fixed Pipeline vs Ajisai Agent",
            categories=["Recall@1", "Recall@5", "MRR", "工具成功率"],
            series=[
                (
                    ARM_LABELS[a],
                    [
                        report.summaries[a].metrics.get("recall@1", 0.0),
                        report.summaries[a].metrics.get("recall@5", 0.0),
                        report.summaries[a].metrics.get("mrr", 0.0),
                        report.summaries[a].tool_accuracy,
                    ],
                    ARM_COLORS[a],
                )
                for a in arms
            ],
            y_max=1.0,
            value_fmt="{:.0%}",
            footnote=footnote,
            theme=theme,
        )
        svg_p, png_p = bars.save(
            out_root / "citeme-summary.svg",
            png_path=(out_root / "citeme-summary.png") if export_png else None,
            dpi=dpi,
        )
        written.extend([p for p in (svg_p, png_p) if p is not None])

    elif report.suite == "qasper":
        curve = LineCurveChart(
            title="QASPER 全文证据召回曲线（Evidence Recall@K）",
            subtitle="扁平切块 RAG vs 章节感知锚点检索与扩展查询",
            x_labels=["Recall@1", "Recall@3", "Recall@5"],
            series=[
                (
                    ARM_LABELS[a],
                    [
                        report.summaries[a].metrics.get("recall@1", 0.0),
                        report.summaries[a].metrics.get("recall@3", 0.0),
                        report.summaries[a].metrics.get("recall@5", 0.0),
                    ],
                    ARM_COLORS[a],
                )
                for a in arms
            ],
            y_min=0.0,
            y_max=1.0,
            value_fmt="{:.0%}",
            footnote=footnote,
            theme=theme,
        )
        svg_p, png_p = curve.save(
            out_root / "qasper-recall-curve.svg",
            png_path=(out_root / "qasper-recall-curve.png") if export_png else None,
            dpi=dpi,
        )
        written.extend([p for p in (svg_p, png_p) if p is not None])

        bars = GroupedBarChart(
            title="QASPER CS 论文精读与定位对比",
            subtitle="扁平组不提供章节和锚点，相关零值仅表示功能缺失。",
            categories=[
                "Recall@5", "章节命中率",
                "正文 F1" if "answer_f1" in report.metadata else "含引用 F1",
                "锚点可定位率",
            ],
            series=[
                (
                    ARM_LABELS[a],
                    [
                        report.summaries[a].metrics.get("recall@5", 0.0),
                        report.summaries[a].metrics.get("section_attribution", 0.0),
                        report.summaries[a].metrics.get("answer_f1", 0.0),
                        report.summaries[a].metrics.get("traceability", 0.0),
                    ],
                    ARM_COLORS[a],
                )
                for a in arms
            ],
            y_max=1.0,
            value_fmt="{:.0%}",
            footnote=footnote,
            theme=theme,
        )
        svg_p, png_p = bars.save(
            out_root / "qasper-summary.svg",
            png_path=(out_root / "qasper-summary.png") if export_png else None,
            dpi=dpi,
        )
        written.extend([p for p in (svg_p, png_p) if p is not None])

    elif report.suite == "ablation":
        x_labels = [STAGE_LABELS.get(a, a) for a in arms]
        curve = LineCurveChart(
            title="Ajisai 五阶控制变量消融曲线（QASPER）",
            subtitle="同模型 · 同章节锚点 · 同生成核 · 严格累加式对照",
            x_labels=x_labels,
            series=[
                (
                    "Recall@1",
                    [report.summaries[a].metrics.get("recall@1", 0.0) for a in arms],
                    "base_1",
                ),
                (
                    "Recall@5",
                    [report.summaries[a].metrics.get("recall@5", 0.0) for a in arms],
                    "accent",
                ),
                (
                    "Answer F1",
                    [report.summaries[a].metrics.get("answer_f1", 0.0) for a in arms],
                    "sage",
                ),
            ],
            y_min=0.0,
            y_max=1.0,
            value_fmt="{:.0%}",
            footnote=footnote,
            w=960,
            theme=theme,
        )
        svg_p, png_p = curve.save(
            out_root / "ablation-progression.svg",
            png_path=(out_root / "ablation-progression.png") if export_png else None,
            dpi=dpi,
        )
        written.extend([p for p in (svg_p, png_p) if p is not None])

        bars = GroupedBarChart(
            title="Ajisai 严格累加消融核心指标对比",
            subtitle=" → ".join(STAGE_LABELS.get(a, a) for a in arms),
            categories=["Recall@1", "Recall@5", "Answer F1"],
            series=[
                (
                    STAGE_LABELS.get(a, a),
                    [
                        report.summaries[a].metrics.get("recall@1", 0.0),
                        report.summaries[a].metrics.get("recall@5", 0.0),
                        report.summaries[a].metrics.get("answer_f1", 0.0),
                    ],
                    STAGE_COLORS.get(a, "accent"),
                )
                for a in arms
            ],
            y_max=1.0,
            value_fmt="{:.0%}",
            footnote=footnote,
            w=1040,
            theme=theme,
        )
        svg_p, png_p = bars.save(
            out_root / "ablation-summary.svg",
            png_path=(out_root / "ablation-summary.png") if export_png else None,
            dpi=dpi,
        )
        written.extend([p for p in (svg_p, png_p) if p is not None])

    elif report.suite == "peerqa":
        curve = LineCurveChart(
            title="PeerQA (2025) 审稿问答证据召回曲线（Recall@K）",
            subtitle="真实审稿提问与作者标注 · 仅在可回答样本上计算召回",
            x_labels=["Recall@1", "Recall@3", "Recall@5"],
            series=[
                (
                    ARM_LABELS[a],
                    [
                        report.summaries[a].metrics.get("recall@1", 0.0),
                        report.summaries[a].metrics.get("recall@3", 0.0),
                        report.summaries[a].metrics.get("recall@5", 0.0),
                    ],
                    ARM_COLORS[a],
                )
                for a in arms
            ],
            y_min=0.0,
            y_max=1.0,
            value_fmt="{:.0%}",
            footnote=footnote,
            theme=theme,
        )
        svg_p, png_p = curve.save(
            out_root / "peerqa-recall-curve.svg",
            png_path=(out_root / "peerqa-recall-curve.png") if export_png else None,
            dpi=dpi,
        )
        written.extend([p for p in (svg_p, png_p) if p is not None])

        bars = GroupedBarChart(
            title="PeerQA (2025) 检索、回答与拒答能力对比",
            subtitle="扁平组无结构化锚点，锚点可定位率零值表示功能缺失。",
            categories=["Recall@5", "正文 F1", "拒答 F1", "锚点可定位率"],
            series=[
                (
                    ARM_LABELS[a],
                    [
                        report.summaries[a].metrics.get("recall@5", 0.0),
                        report.summaries[a].metrics.get("answer_f1", 0.0),
                        report.summaries[a].metrics.get("unanswerable_f1", 0.0),
                        report.summaries[a].metrics.get("traceability", 0.0),
                    ],
                    ARM_COLORS[a],
                )
                for a in arms
            ],
            y_max=1.0,
            value_fmt="{:.0%}",
            footnote=footnote,
            theme=theme,
        )
        svg_p, png_p = bars.save(
            out_root / "peerqa-summary.svg",
            png_path=(out_root / "peerqa-summary.png") if export_png else None,
            dpi=dpi,
        )
        written.extend([p for p in (svg_p, png_p) if p is not None])

    else:  # scholarqa
        src_low = report.dataset_source.lower()
        if "cs+multi" in src_low:
            title = "ScholarQA-CS + Multi 科研综合与引用归因对比"
        elif "multi" in src_low:
            title = "ScholarQA-Multi 跨学科科研综合与引用归因对比"
        else:
            title = "ScholarQA-CS 端到端科研综合与 ALCE 引用归因对比"

        has_rubric = any("rubric_coverage" in report.summaries[a].metrics for a in arms)
        has_ref = any("reference_alignment" in report.summaries[a].metrics for a in arms)
        metric_specs: list[tuple[str, str]] = [
            ("任务完成率", "__completion__"),
            ("锚点核验率", "anchor_verification"),
            ("ALCE Precision", "alce_precision"),
            ("ALCE Recall", "alce_recall"),
        ]
        if has_rubric:
            metric_specs.append(("Rubric 覆盖率", "rubric_coverage"))
        if has_ref:
            metric_specs.append(("参考对齐", "reference_alignment"))

        judge_name = report.metadata.get("judge_model") or report.model_name
        bars = GroupedBarChart(
            title=title,
            subtitle=f"评委模型: {judge_name} · 扁平组无原文锚点，归因指标仅供诊断",
            categories=[label for label, _ in metric_specs],
            series=[
                (
                    ARM_LABELS[a],
                    [
                        report.summaries[a].completion_rate
                        if key == "__completion__"
                        else report.summaries[a].metrics.get(key, 0.0)
                        for _, key in metric_specs
                    ],
                    ARM_COLORS[a],
                )
                for a in arms
            ],
            y_max=1.0,
            value_fmt="{:.0%}",
            footnote=footnote,
            w=1040 if len(metric_specs) >= 5 else 920,
            theme=theme,
        )
        svg_p, png_p = bars.save(
            out_root / "scholarqa-alce-summary.svg",
            png_path=(out_root / "scholarqa-alce-summary.png") if export_png else None,
            dpi=dpi,
        )
        written.extend([p for p in (svg_p, png_p) if p is not None])

    return written
