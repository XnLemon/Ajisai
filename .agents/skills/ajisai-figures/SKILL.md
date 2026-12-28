---
name: ajisai-figures
description: >-
  Use when designing, creating, or updating any visual figure in the Ajisai repository —
  including README / docs diagrams, system architecture, agent state machines,
  PowerContext memory topology, and thesis/evaluation benchmark charts (A/B runs,
  Naive RAG vs Fixed Pipeline vs Ajisai Agent comparisons, Recall@K curves, or
  latency/token trade-off plots). Enforces Ajisai's unified "Hydrangea Ink" visual
  language across standalone SVG and 300-DPI PNG outputs.
---

# Ajisai Figures — Unified "Hydrangea Ink" Visual Kit

All diagrams and benchmark charts in Ajisai share one visual system (**Hydrangea Ink / 紫阳花墨韵**) and are generated as **pure native SVG** (zero `<foreignObject>`, zero CSS `var()` quirks, zero external plotting libraries) with one-call **300-DPI PNG** rasterization via PyMuPDF for thesis Word/LaTeX documents and defense slides.

Read [references/tokens.md](./references/tokens.md) for the exact palette, typography scale, and spacing tokens.

---

## 1. Choose the Right Output Format

| Content | Use | Script | Destination |
| :--- | :--- | :--- | :--- |
| System architecture, agent loop, PowerContext boundary, data flow, module map | **Architecture Diagram** (`.svg` + optional `.png`) | `scripts/diagram.py` (`Diagram`) | `docs/assets/<name>.svg` |
| 3-way thesis benchmark (Naive RAG / Fixed Pipeline / Ajisai), A/B delta, Recall@K curves, cost/accuracy trade-off | **Benchmark Chart** (`.svg` + optional `.png`) | `scripts/chart.py` (`GroupedBarChart`, `LineCurveChart`, `MetricDeltaChart`, `TradeoffScatterChart`) | `docs/assets/<name>.svg` or `eval/figures/<name>.svg` |
| Exact multi-column numeric lookup with >5 metrics | **Markdown Table** first; chart only when the visual gap or trend is the point | — | Inline Markdown |
| Live Tauri Desktop / Android UI screenshot | Real screenshot (never redrawn as diagram) | — | `docs/assets/ui/<name>.png` |

---

## 2. Visual Grammar ("Hydrangea Ink")

Color carries **semantic meaning, never decoration**:

| Role | Token | Hex | Usage |
| :--- | :--- | :--- | :--- |
| Canvas (repo / web) | `canvas` | `#FAF9F6` | Warm alabaster paper; switch to `theme="print"` (`#FFFFFF`) for thesis printouts |
| Primary ink | `ink` | `#1C2029` | Actor box borders, titles, primary arrows, axes |
| Muted ink | `muted` | `#5A6475` | Subtitles, tick labels, metadata captions |
| Recessed panel | `panel` / `panel_border` | `#F1F3F7` / `#CBD2DF` | Process boundaries (`PowerContext Server`, `SQLite Index`, `Tauri Client`) |
| **Focal Accent (Hydrangea)** | `accent` / `accent_tint` | `#4B5FD6` / `#EEF1FC` | The **ONE** focal mechanism, primary path, or **Ajisai Agent (Ours)** series |
| **Provenance / Healthy (Sage)** | `sage` / `sage_tint` | `#2F857A` / `#EAF5F3` | Verified citations, PowerContext memory store, positive gains |
| **Replan / Alert (Ochre)** | `ochre` / `ochre_tint` | `#C26D3A` / `#FBF1EA` | Replan loop, query rewrite, fallback path, gap warnings |
| Baseline series (charts) | `base_1` / `base_2` | `#9AA4B5` / `#5F6E85` | Muted baselines (`Naive RAG`, `Fixed Pipeline`) so Hydrangea Indigo pops instantly |

### Hard Aesthetic Guardrails
1. **Flat editorial clarity**: No gradients, no drop shadows, no neon rainbows, no decorative emojis or clipart.
2. **One focal message per figure**: Keep at most **one** primary accent path (`accent`) and at most **one** solid dark terminal box (`solid`).
3. **Dashed means non-blocking / optional / async**: Use `dashed` for fail-open fallbacks, replan loops, or future stages (`app/`).
4. **No title clutter inside diagrams**: Put a subtle eyebrow/kicker only when the figure stands alone (e.g. README hero or slide); for thesis figures with external captions, set `header=None`.
5. **Grayscale-legible**: Baselines vs Ajisai differ in both hue **and** luminance/pattern so printed thesis pages remain unambiguous.

---

## 3. Layout & Typography Rules

- **Canvas grid**: Default width `960` units (`w=960`); choose height tightly so there is no dead band at the bottom. Snap coordinates to multiples of `4` or `8`.
- **Gutters & clearance**: Keep `28–48u` horizontal gutters and `48–72u` vertical gutters. `Diagram.arrow()` automatically pulls endpoints back `6u` so arrowheads never collide with box outlines.
- **Orthogonal routing**: Wires use horizontal/vertical segments with `10u` rounded corners (`r=10`). Route return loops (such as `Evaluate → Replan → Plan`) around the outer perimeter, never across text or boxes.
- **Bilingual text budgeting**: Every text argument accepts either a plain `str` or an `(en, zh)` tuple (`lang="zh"` or `"en"`).
  - Estimate Chinese width at `~15u` per bold title char (`14px`) and `~12.5u` per subtitle char (`12px`); Latin at `~8.5u` and `~7u`.
  - Keep inner padding at `16u` per side (`usable = w - 32`). Keep box lines concise (`1` title + `1–2` short lines).
  - Keep technical identifiers untranslated in both languages (`PowerContext`, `Scope`, `SourceAnchor`, `FastAPI`, `SSE`, `SQLite`, `RRF`, `Recall@K`).

---

## 4. Generating Figures

Both helpers live in `.agents/skills/ajisai-figures/scripts/` and use **Python stdlib only** for SVG output (plus Ajisai's installed `pymupdf` when `png_path` is passed):

### A. Architecture / Pipeline / State-Machine Diagram (`scripts/diagram.py`)

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(".agents/skills/ajisai-figures/scripts").resolve()))
from diagram import Diagram

d = Diagram(960, 340, lang="zh", title=("Ajisai Core", "Ajisai 核心数据流"))
d.box("planner", 40, 80, 200, 76, ("Planner", "自主规划器"), [("Decompose task", "任务拆解与检索式")], style="accent")
d.box("tools", 320, 80, 220, 76, ("Tool Registry", "受控工具路由"), ["arXiv · OpenAlex · PDF"])
d.arrow("planner", "r", "tools", "l", style="accent", label=("queries", "检索式"))
d.save("docs/assets/example.svg", png_path="/tmp/example.png", dpi=240)
```

### B. Benchmark Chart (`scripts/chart.py`)

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(".agents/skills/ajisai-figures/scripts").resolve()))
from chart import GroupedBarChart

chart = GroupedBarChart(
    title="三组对照实验核心指标",
    subtitle="Naive RAG vs Fixed Pipeline vs Ajisai Agent (n=30)",
    categories=["任务完成率", "工具准确率", "Recall@5", "引用可追溯率"],
    series=[
        ("Naive RAG", [0.58, 0.0, 0.61, 0.54], "base_1"),
        ("Fixed Pipeline", [0.74, 0.86, 0.72, 0.79], "base_2"),
        ("Ajisai Agent (Ours)", [0.92, 0.97, 0.88, 0.98], "accent"),
    ],
    y_max=1.0,
    value_fmt="{:.0%}",
)
chart.save("eval/figures/main-benchmark.svg", png_path="eval/figures/main-benchmark.png", dpi=300)
```

---

## 5. Mandatory Visual Verification Checklist

Never ship a generated figure without rasterizing to PNG and inspecting it visually:

1. **Zero clipping or overflow**: Every Chinese and English label fits comfortably inside its box/bar with breathing room.
2. **Clean arrowheads & wires**: Arrow tips stop cleanly before target borders; no wire crosses text or another box.
3. **Clear visual hierarchy**: The reader's eye immediately identifies the Hydrangea Indigo (`#4B5FD6`) focal path or **Ajisai (Ours)** bar.
4. **Honest data**: Benchmark charts reflect actual measured data (never fabricated numbers); note sample size / backend / date in the subtitle or footnote.
5. **Repo cleanliness**: Commit final `.svg` files under `docs/assets/` (or `eval/figures/`); keep temporary preview PNGs in `/tmp` or scratch unless explicitly needed for Word/PPT exports.
