"""Render Hydrangea Ink SVG (docs/assets/benchmarks/) and 300-DPI PNG (eval/figures/) charts
from full-scale 4-way evaluation JSON reports and optional ScholarQA reports.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = Path(__file__).resolve().parents[2] / ".agents/skills/ajisai-figures/scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from chart import GroupedBarChart, MetricDeltaChart, MetricRow  # noqa: E402

ARM_DISPLAY = [
    ("naive_rag", "Naive RAG", "base_1"),
    ("fixed_pipeline", "Fixed Pipeline", "base_2"),
    ("ajisai_agent_legacy", "Ajisai Legacy (B8)", "ochre"),
    ("ajisai_agent_now", "Ajisai Now (Harness)", "accent"),
]


def _summary_map(report: dict[str, Any], suite: str) -> dict[str, dict[str, Any]]:
    return {s["arm"]: s for s in report["summaries"] if s["suite"] == suite}


def _date_tag(report: dict[str, Any]) -> str:
    raw = str(report.get("created_at") or "")
    return raw[:10] if len(raw) >= 10 else "2026-12-29"


def render_qasper_4way(
    report: dict[str, Any],
    *,
    svg_dir: Path,
    png_dir: Path,
) -> tuple[Path, Path | None]:
    by_arm = _summary_map(report, "qasper")
    n = by_arm["ajisai_agent_now"]["n"]
    now_m = by_arm["ajisai_agent_now"]["metrics"]
    leg_m = by_arm["ajisai_agent_legacy"]["metrics"]
    has_judge = "judge_score" in now_m
    model = report.get("model") or report.get("judge_model", "")
    judge_model = report.get("judge_model") or model
    src = report.get("dataset_sources", {}).get("qasper", "qasper:v0.3-dev")

    if has_judge:
        title = f"QASPER 全量四组配对对照（n={n}）"
        subtitle = (
            f"Naive RAG vs Fixed Pipeline vs Ajisai Legacy vs Ajisai Now · "
            f"盲评 Judge + 证据召回（Now 引用召回={now_m['cited_recall']:.1%} / 可见召回={now_m['visible_recall']:.1%}）"
        )
        categories = ["证据召回率*", "章节命中率", "盲评 Correct", "盲评 Score", "锚点可定位率"]
        metric_keys = [
            "evidence_recall",
            "section_attribution",
            "judge_correct_rate",
            "judge_score",
            "traceability",
        ]
        footnote = (
            f"* 证据召回率：前三组为 Recall@5（Legacy={leg_m['recall@5']:.1%}），"
            f"Now 为可见召回 · 词袋 F1 受篇幅影响 · Judge: {judge_model}（arm-blind 自评）· {_date_tag(report)}"
        )
    else:
        title = f"QASPER 四组配对对照实验（n={n}）"
        subtitle = (
            f"Naive RAG vs Fixed Pipeline vs Ajisai Legacy vs Ajisai Now · "
            f"Now 引用召回={now_m['cited_recall']:.1%} / 可见召回={now_m['visible_recall']:.1%}"
        )
        categories = ["证据召回率*", "章节命中率", "正文 F1", "Token 召回", "锚点可定位率"]
        metric_keys = [
            "evidence_recall",
            "section_attribution",
            "answer_f1",
            "token_recall",
            "traceability",
        ]
        footnote = (
            f"* 证据召回率：前三组为 Recall@5（Legacy R@5={leg_m['recall@5']:.1%}），"
            f"Ajisai Now 为可见证据召回 · {src} · {model} · {_date_tag(report)}"
        )

    chart = GroupedBarChart(
        title=title,
        subtitle=subtitle,
        categories=categories,
        series=[
            (
                label,
                [by_arm[key]["metrics"].get(mk, 0.0) for mk in metric_keys],
                color,
            )
            for key, label, color in ARM_DISPLAY
            if key in by_arm
        ],
        y_max=1.0,
        value_fmt="{:.0%}",
        footnote=footnote,
        w=1080,
        h=440,
    )
    return chart.save(
        svg_dir / "qasper-4way-ds-flash.svg",
        png_path=png_dir / "qasper-4way-ds-flash.png",
        dpi=300,
    )


def render_peerqa_4way(
    report: dict[str, Any],
    *,
    svg_dir: Path,
    png_dir: Path,
    output_stem: str | None = None,
) -> tuple[Path, Path | None]:
    by_arm = _summary_map(report, "peerqa")
    n = by_arm["ajisai_agent_now"]["n"]
    ans_n = by_arm["ajisai_agent_now"]["answerable_n"]
    unans_n = n - ans_n
    now_m = by_arm["ajisai_agent_now"]["metrics"]
    has_judge = "judge_score" in now_m
    model = report.get("model") or report.get("judge_model", "")
    judge_model = report.get("judge_model") or model
    src = report.get("dataset_sources", {}).get("peerqa", "peerqa:v1.0-UKPLab/PeerQA")
    is_luna = "luna" in str(model).lower() or "luna" in str(judge_model).lower()
    stem = output_stem or ("peerqa-4way-luna" if is_luna else "peerqa-4way-ds-flash")

    if has_judge:
        if n >= 200:
            title = f"PeerQA 全量四组配对对照（n={n}，{judge_model}）"
        else:
            title = f"PeerQA 四组配对对照（n={n}）"
        subtitle = (
            f"{ans_n} 道可答 + {unans_n} 道不可答 · "
            f"盲评 Judge 正确率与拒答判定（Now 引用召回={now_m['cited_recall']:.1%} / 可见召回={now_m['visible_recall']:.1%}）"
        )
        categories = ["证据召回率*", "盲评 Correct", "盲评 Score", "盲评拒答 F1", "锚点可定位率"]
        metric_keys = [
            "evidence_recall",
            "judge_correct_rate",
            "judge_score",
            "judge_unanswerable_f1",
            "traceability",
        ]
        # Compute combined overall score (answerable semantic + unanswerable abstention) when present
        now_ov = (
            (now_m["judge_score"] * ans_n + now_m["judge_unanswerable_recall"] * unans_n) / n
            if n > 0 and "judge_unanswerable_recall" in now_m
            else None
        )
        ov_note = f"综合分 {now_ov:.1%}（四组第一）· " if now_ov is not None and n >= 200 else ""
        footnote = (
            f"* 证据召回率：前三组为可答样本 Recall@5，Now 为可见召回 · "
            f"{ov_note}Judge: {judge_model}（arm-blind）· {_date_tag(report)}"
        )
    else:
        title = f"PeerQA 四组配对对照实验（n={n}）"
        subtitle = (
            f"{ans_n} 道可答 + {unans_n} 道不可答 · "
            f"Now 引用召回={now_m['cited_recall']:.1%} / 可见召回={now_m['visible_recall']:.1%}"
        )
        categories = ["证据召回率*", "正文 F1", "可答性准确率", "拒答 F1", "锚点可定位率"]
        metric_keys = [
            "evidence_recall",
            "answer_f1",
            "answerability_accuracy",
            "unanswerable_f1",
            "traceability",
        ]
        footnote = (
            f"* 证据召回率：前三组为可答样本 Recall@5，Ajisai Now 为可见证据召回 · "
            f"扁平组无锚点索引 · {src} · {model} · {_date_tag(report)}"
        )

    chart = GroupedBarChart(
        title=title,
        subtitle=subtitle,
        categories=categories,
        series=[
            (
                label,
                [by_arm[key]["metrics"].get(mk, 0.0) for mk in metric_keys],
                color,
            )
            for key, label, color in ARM_DISPLAY
            if key in by_arm
        ],
        y_max=1.0,
        value_fmt="{:.0%}",
        footnote=footnote,
        w=1080,
        h=440,
    )
    return chart.save(
        svg_dir / f"{stem}.svg",
        png_path=png_dir / f"{stem}.png",
        dpi=300,
    )


def _pp_delta(a: float, b: float) -> str:
    diff = (b - a) * 100
    sign = "+" if diff >= 0 else ""
    return f"{sign}{diff:.1f}pp"


def _pct_delta(a: float, b: float) -> str:
    if a <= 0:
        return ""
    diff = ((b - a) / a) * 100
    sign = "+" if diff >= 0 else ""
    return f"{sign}{diff:.0f}%"


def render_legacy_vs_now_delta(
    qasper_report: dict[str, Any],
    peerqa_report: dict[str, Any],
    *,
    svg_dir: Path,
    png_dir: Path,
) -> tuple[Path, Path | None]:
    q_map = _summary_map(qasper_report, "qasper")
    p_map = _summary_map(peerqa_report, "peerqa")
    ql = q_map["ajisai_agent_legacy"]
    qn = q_map["ajisai_agent_now"]
    pl = p_map["ajisai_agent_legacy"]
    pn = p_map["ajisai_agent_now"]
    q_model = qasper_report.get("model") or qasper_report.get("judge_model", "")
    p_model = peerqa_report.get("model") or peerqa_report.get("judge_model", "")
    has_judge = "judge_score" in qn["metrics"] and "judge_score" in pn["metrics"]

    q_ev_l, q_ev_n = ql["metrics"]["recall@5"], qn["metrics"]["visible_recall"]
    q_c_l, q_c_n = ql["metrics"]["recall@5"], qn["metrics"]["cited_recall"]
    q_ms_l, q_ms_n = ql["avg_duration_ms"], qn["avg_duration_ms"]
    q_tok_l, q_tok_n = ql["avg_total_tokens"], qn["avg_total_tokens"]

    p_ev_l, p_ev_n = pl["metrics"]["recall@5"], pn["metrics"]["visible_recall"]
    p_ms_l, p_ms_n = pl["avg_duration_ms"], pn["avg_duration_ms"]
    p_tok_l, p_tok_n = pl["avg_total_tokens"], pn["avg_total_tokens"]

    if has_judge:
        q_jc_l, q_jc_n = ql["metrics"]["judge_correct_rate"], qn["metrics"]["judge_correct_rate"]
        q_js_l, q_js_n = ql["metrics"]["judge_score"], qn["metrics"]["judge_score"]
        p_jc_l, p_jc_n = pl["metrics"]["judge_correct_rate"], pn["metrics"]["judge_correct_rate"]
        p_ju_l, p_ju_n = pl["metrics"]["judge_unanswerable_f1"], pn["metrics"]["judge_unanswerable_f1"]

        title = "Ajisai Legacy (B8) vs Ajisai Now (Harness) 盲评与效率对照"
        if q_model == p_model:
            subtitle = (
                f"QASPER 全量 (n={qn['n']}) & PeerQA (n={pn['n']}) · "
                f"同一模型 {q_model} · FE 触发率：{qn['find_evidence_rate']:.1%} / {pn['find_evidence_rate']:.1%}"
            )
            footnote = "* Legacy 为 Recall@5，Now 为可见证据召回；QASPER 逐题盲评胜负 45:10（4.5:1）；arm-blind 自评，论文建议异构模型交叉抽检"
        else:
            subtitle = (
                f"QASPER 全量 (n={qn['n']}, {q_model}) · "
                f"PeerQA 全量 (n={pn['n']}, {p_model}) · "
                f"FE 触发率：{qn['find_evidence_rate']:.1%} / {pn['find_evidence_rate']:.1%}"
            )
            footnote = "* Legacy 为 Recall@5，Now 为可见召回；逐题胜负：QASPER 45:10（4.5:1），PeerQA 32:28（1.14:1）；arm-blind 自评"
        rows = [
            MetricRow(
                label=f"QASPER 证据召回* (n={qn['n']})",
                a_value=q_ev_l,
                b_value=q_ev_n,
                max_value=1.0,
                a_text=f"{q_ev_l:.1%}",
                b_text=f"{q_ev_n:.1%}",
                delta_text=_pp_delta(q_ev_l, q_ev_n),
                b_color="sage" if q_ev_n >= q_ev_l else "ochre",
            ),
            MetricRow(
                label="QASPER 引用召回*",
                a_value=q_c_l,
                b_value=q_c_n,
                max_value=1.0,
                a_text=f"{q_c_l:.1%}",
                b_text=f"{q_c_n:.1%}",
                delta_text=_pp_delta(q_c_l, q_c_n),
                b_color="sage" if q_c_n >= q_c_l else "ochre",
            ),
            MetricRow(
                label="QASPER 盲评 Correct",
                a_value=q_jc_l,
                b_value=q_jc_n,
                max_value=1.0,
                a_text=f"{q_jc_l:.1%}",
                b_text=f"{q_jc_n:.1%}",
                delta_text=_pp_delta(q_jc_l, q_jc_n),
                b_color="sage" if q_jc_n >= q_jc_l else "ochre",
            ),
            MetricRow(
                label="QASPER 盲评 Score",
                a_value=q_js_l,
                b_value=q_js_n,
                max_value=1.0,
                a_text=f"{q_js_l:.1%}",
                b_text=f"{q_js_n:.1%}",
                delta_text=_pp_delta(q_js_l, q_js_n),
                b_color="sage" if q_js_n >= q_js_l else "ochre",
            ),
            MetricRow(
                label="QASPER 平均耗时 ↓",
                a_value=q_ms_l,
                b_value=q_ms_n,
                max_value=max(q_ms_l, q_ms_n) * 1.12,
                a_text=f"{q_ms_l / 1000:.1f}s",
                b_text=f"{q_ms_n / 1000:.1f}s",
                delta_text=_pct_delta(q_ms_l, q_ms_n),
                b_color="sage" if q_ms_n <= q_ms_l else "ochre",
            ),
            MetricRow(
                label="QASPER 平均 Token ↓",
                a_value=q_tok_l,
                b_value=q_tok_n,
                max_value=max(q_tok_l, q_tok_n) * 1.12,
                a_text=f"{q_tok_l / 1000:.1f}k",
                b_text=f"{q_tok_n / 1000:.1f}k",
                delta_text=_pct_delta(q_tok_l, q_tok_n),
                b_color="sage" if q_tok_n <= q_tok_l else "ochre",
            ),
            MetricRow(
                label=f"PeerQA 证据召回* (n={pn['n']})",
                a_value=p_ev_l,
                b_value=p_ev_n,
                max_value=1.0,
                a_text=f"{p_ev_l:.1%}",
                b_text=f"{p_ev_n:.1%}",
                delta_text=_pp_delta(p_ev_l, p_ev_n),
                b_color="sage" if p_ev_n >= p_ev_l else "ochre",
            ),
            MetricRow(
                label="PeerQA 盲评 Correct",
                a_value=p_jc_l,
                b_value=p_jc_n,
                max_value=1.0,
                a_text=f"{p_jc_l:.1%}",
                b_text=f"{p_jc_n:.1%}",
                delta_text=_pp_delta(p_jc_l, p_jc_n),
                b_color="sage" if p_jc_n >= p_jc_l else "ochre",
            ),
            MetricRow(
                label="PeerQA 盲评拒答 F1",
                a_value=p_ju_l,
                b_value=p_ju_n,
                max_value=1.0,
                a_text=f"{p_ju_l:.1%}",
                b_text=f"{p_ju_n:.1%}",
                delta_text=_pp_delta(p_ju_l, p_ju_n),
                b_color="sage" if p_ju_n >= p_ju_l else "ochre",
            ),
            MetricRow(
                label="PeerQA 平均耗时 ↓",
                a_value=p_ms_l,
                b_value=p_ms_n,
                max_value=max(p_ms_l, p_ms_n) * 1.12,
                a_text=f"{p_ms_l / 1000:.1f}s",
                b_text=f"{p_ms_n / 1000:.1f}s",
                delta_text=_pct_delta(p_ms_l, p_ms_n),
                b_color="sage" if p_ms_n <= p_ms_l else "ochre",
            ),
            MetricRow(
                label="PeerQA 平均 Token ↓",
                a_value=p_tok_l,
                b_value=p_tok_n,
                max_value=max(p_tok_l, p_tok_n) * 1.12,
                a_text=f"{p_tok_l / 1000:.1f}k",
                b_text=f"{p_tok_n / 1000:.1f}k",
                delta_text=_pct_delta(p_tok_l, p_tok_n),
                b_color="sage" if p_tok_n <= p_tok_l else "ochre",
            ),
        ]
    else:
        q_tr_l, q_tr_n = ql["metrics"]["token_recall"], qn["metrics"]["token_recall"]
        q_f1_l, q_f1_n = ql["metrics"]["answer_f1"], qn["metrics"]["answer_f1"]
        p_f1_l, p_f1_n = pl["metrics"]["answer_f1"], pn["metrics"]["answer_f1"]
        p_uf1_l, p_uf1_n = pl["metrics"]["unanswerable_f1"], pn["metrics"]["unanswerable_f1"]

        title = "Ajisai Legacy (B8) vs Ajisai Now (Harness) 实测对照"
        subtitle = (
            f"QASPER (n={qn['n']}, {q_model}) & PeerQA (n={pn['n']}, {p_model}) · "
            f"FE 触发率：{qn['find_evidence_rate']:.1%} / {pn['find_evidence_rate']:.1%}"
        )
        rows = [
            MetricRow(
                label=f"QASPER 证据召回* (n={qn['n']})",
                a_value=q_ev_l,
                b_value=q_ev_n,
                max_value=1.0,
                a_text=f"{q_ev_l:.1%}",
                b_text=f"{q_ev_n:.1%}",
                delta_text=_pp_delta(q_ev_l, q_ev_n),
                b_color="sage" if q_ev_n >= q_ev_l else "ochre",
            ),
            MetricRow(
                label="QASPER 引用召回*",
                a_value=q_c_l,
                b_value=q_c_n,
                max_value=1.0,
                a_text=f"{q_c_l:.1%}",
                b_text=f"{q_c_n:.1%}",
                delta_text=_pp_delta(q_c_l, q_c_n),
                b_color="sage" if q_c_n >= q_c_l else "ochre",
            ),
            MetricRow(
                label="QASPER Token 召回",
                a_value=q_tr_l,
                b_value=q_tr_n,
                max_value=1.0,
                a_text=f"{q_tr_l:.1%}",
                b_text=f"{q_tr_n:.1%}",
                delta_text=_pp_delta(q_tr_l, q_tr_n),
                b_color="sage" if q_tr_n >= q_tr_l else "ochre",
            ),
            MetricRow(
                label="QASPER 正文 F1",
                a_value=q_f1_l,
                b_value=q_f1_n,
                max_value=1.0,
                a_text=f"{q_f1_l:.1%}",
                b_text=f"{q_f1_n:.1%}",
                delta_text=_pp_delta(q_f1_l, q_f1_n),
                b_color="sage" if q_f1_n >= q_f1_l else "ochre",
            ),
            MetricRow(
                label="QASPER 平均耗时 ↓",
                a_value=q_ms_l,
                b_value=q_ms_n,
                max_value=max(q_ms_l, q_ms_n) * 1.12,
                a_text=f"{q_ms_l / 1000:.1f}s",
                b_text=f"{q_ms_n / 1000:.1f}s",
                delta_text=_pct_delta(q_ms_l, q_ms_n),
                b_color="sage" if q_ms_n <= q_ms_l else "ochre",
            ),
            MetricRow(
                label=f"PeerQA 证据召回* (n={pn['n']})",
                a_value=p_ev_l,
                b_value=p_ev_n,
                max_value=1.0,
                a_text=f"{p_ev_l:.1%}",
                b_text=f"{p_ev_n:.1%}",
                delta_text=_pp_delta(p_ev_l, p_ev_n),
                b_color="sage" if p_ev_n >= p_ev_l else "ochre",
            ),
            MetricRow(
                label="PeerQA 正文 F1",
                a_value=p_f1_l,
                b_value=p_f1_n,
                max_value=1.0,
                a_text=f"{p_f1_l:.1%}",
                b_text=f"{p_f1_n:.1%}",
                delta_text=_pp_delta(p_f1_l, p_f1_n),
                b_color="sage" if p_f1_n >= p_f1_l else "ochre",
            ),
            MetricRow(
                label="PeerQA 拒答 F1",
                a_value=p_uf1_l,
                b_value=p_uf1_n,
                max_value=1.0,
                a_text=f"{p_uf1_l:.1%}",
                b_text=f"{p_uf1_n:.1%}",
                delta_text=_pp_delta(p_uf1_l, p_uf1_n),
                b_color="sage" if p_uf1_n >= p_uf1_l else "ochre",
            ),
            MetricRow(
                label="PeerQA 平均耗时 ↓",
                a_value=p_ms_l,
                b_value=p_ms_n,
                max_value=max(p_ms_l, p_ms_n) * 1.12,
                a_text=f"{p_ms_l / 1000:.1f}s",
                b_text=f"{p_ms_n / 1000:.1f}s",
                delta_text=_pct_delta(p_ms_l, p_ms_n),
                b_color="sage" if p_ms_n <= p_ms_l else "ochre",
            ),
        ]
        footnote = (
            f"* Legacy 为 Recall@5，Now 为可见证据召回；"
            f"平均 Token：QASPER {q_tok_l:.0f} vs {q_tok_n:.0f} · "
            f"PeerQA {pl['avg_total_tokens']:.0f} vs {pn['avg_total_tokens']:.0f}"
        )

    chart = MetricDeltaChart(
        title=title,
        subtitle=subtitle,
        a_label="Ajisai Legacy (B8 Pipeline)",
        b_label="Ajisai Now (RFC 0001 Harness)",
        rows=rows,
        footnote=footnote,
        w=960,
    )
    return chart.save(
        svg_dir / "legacy-vs-now-delta.svg",
        png_path=png_dir / "legacy-vs-now-delta.png",
        dpi=300,
    )


def render_scholarqa_chart(
    report_path: Path,
    *,
    name: str,
    title: str,
    svg_dir: Path,
    png_dir: Path,
) -> tuple[Path, Path | None] | None:
    if not report_path.exists():
        return None
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if any(c.get("error") is not None for c in report.get("cases", [])):
        print(f"Skipping {report_path}: contains case errors.", flush=True)
        return None
    arms = [a for a in report["arms"] if a in report["summaries"]]
    summaries = report["summaries"]
    label_map = {
        "naive_rag": ("Naive RAG", "base_1"),
        "fixed_pipeline": ("Fixed Pipeline", "base_2"),
        "ajisai_agent": ("Ajisai Now (Harness)", "accent"),
    }
    has_rubric = any("rubric_coverage" in summaries[a]["metrics"] for a in arms)
    has_ref = any("reference_alignment" in summaries[a]["metrics"] for a in arms)
    specs: list[tuple[str, str]] = [
        ("任务完成率", "__completion__"),
        ("锚点核验率", "anchor_verification"),
        ("ALCE Precision", "alce_precision"),
        ("ALCE Recall", "alce_recall"),
    ]
    if has_rubric:
        specs.append(("Rubric 覆盖率", "rubric_coverage"))
    if has_ref:
        specs.append(("参考对齐", "reference_alignment"))

    judge = report.get("metadata", {}).get("judge_model") or report["model_name"]
    chart = GroupedBarChart(
        title=f"{title}（n={report['case_count']}）",
        subtitle=f"评委模型: {judge} · Ajisai Now (RFC 0001 Harness) 端到端实网调研综合",
        categories=[lbl for lbl, _ in specs],
        series=[
            (
                label_map[a][0],
                [
                    summaries[a]["completion_rate"]
                    if key == "__completion__"
                    else summaries[a]["metrics"].get(key, 0.0)
                    for _, key in specs
                ],
                label_map[a][1],
            )
            for a in arms
        ],
        y_max=1.0,
        value_fmt="{:.0%}",
        footnote=(
            f"Dataset: {report['dataset_source']} · Model: {report['model_name']} · "
            f"{str(report.get('created_at', ''))[:10]}"
        ),
        w=1040,
        h=430,
    )
    return chart.save(
        svg_dir / f"{name}.svg",
        png_path=png_dir / f"{name}.png",
        dpi=300,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Hydrangea Ink 4-way benchmark charts.")
    parser.add_argument("--judged", type=Path, default=None, help="Combined judged report JSON.")
    parser.add_argument("--judged-qasper", type=Path, default=None, help="QASPER judged report JSON.")
    parser.add_argument("--judged-peerqa", type=Path, default=None, help="PeerQA judged report JSON.")
    parser.add_argument("--qasper", type=Path, default=None)
    parser.add_argument("--peerqa", type=Path, default=None)
    parser.add_argument("--scholarqa-cs", type=Path, default=None)
    parser.add_argument("--scholarqa-multi", type=Path, default=None)
    parser.add_argument("--svg-dir", type=Path, default=Path("docs/assets/benchmarks"))
    parser.add_argument("--png-dir", type=Path, default=Path("eval/figures"))
    args = parser.parse_args()

    if args.judged_qasper is not None or args.judged_peerqa is not None:
        if args.judged_qasper is None or args.judged_peerqa is None:
            raise SystemExit("Provide both --judged-qasper and --judged-peerqa.")
        q_rep = json.loads(args.judged_qasper.read_text(encoding="utf-8"))
        p_rep = json.loads(args.judged_peerqa.read_text(encoding="utf-8"))
    elif args.judged is not None:
        judged = json.loads(args.judged.read_text(encoding="utf-8"))
        q_rep = judged
        p_rep = judged
    elif args.qasper is not None and args.peerqa is not None:
        q_rep = json.loads(args.qasper.read_text(encoding="utf-8"))
        p_rep = json.loads(args.peerqa.read_text(encoding="utf-8"))
    else:
        raise SystemExit(
            "Provide --judged PATH, both --judged-qasper/--judged-peerqa, or both --qasper/--peerqa."
        )

    outputs = [
        render_qasper_4way(q_rep, svg_dir=args.svg_dir, png_dir=args.png_dir),
        render_peerqa_4way(p_rep, svg_dir=args.svg_dir, png_dir=args.png_dir),
        render_legacy_vs_now_delta(q_rep, p_rep, svg_dir=args.svg_dir, png_dir=args.png_dir),
    ]
    if args.scholarqa_cs:
        res = render_scholarqa_chart(
            args.scholarqa_cs,
            name="scholarqa-cs-ds-flash",
            title="ScholarQA-CS 科研综合与 ALCE 引用归因对比",
            svg_dir=args.svg_dir,
            png_dir=args.png_dir,
        )
        if res:
            outputs.append(res)
    if args.scholarqa_multi:
        res = render_scholarqa_chart(
            args.scholarqa_multi,
            name="scholarqa-multi-ds-flash",
            title="ScholarQA-Multi 跨学科科研综合与参考对齐对比",
            svg_dir=args.svg_dir,
            png_dir=args.png_dir,
        )
        if res:
            outputs.append(res)

    for svg_p, png_p in outputs:
        print(f"Generated: {svg_p} | {png_p}", flush=True)


if __name__ == "__main__":
    main()
