"""Deterministic standalone SVG benchmark chart builders sharing Ajisai's 'Hydrangea Ink' tokens.

Built with Python stdlib only for crisp GitHub Markdown SVG and 300-DPI thesis PNG export.
"""

from __future__ import annotations

import html
from dataclasses import dataclass, field
from pathlib import Path

from tokens import FONT_MONO, FONT_SANS, ThemeName, export_svg, get_palette


def _fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:.1f}".rstrip("0").rstrip(".")


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _draw_legend_row(
    parts: list[str],
    entries: list[tuple[str, str]],
    *,
    x_start: float,
    y: float,
    ink_color: str,
    line_style: bool = False,
) -> None:
    """Place legend items cleanly on a dedicated left-aligned row below title/subtitle."""
    lx = x_start
    for label, col in entries:
        if line_style:
            parts.append(
                f'<line x1="{_fmt(lx)}" y1="{_fmt(y - 4)}" x2="{_fmt(lx + 16)}" '
                f'y2="{_fmt(y - 4)}" stroke="{col}" stroke-width="2.5" stroke-linecap="round"/>'
            )
            parts.append(
                f'<circle cx="{_fmt(lx + 8)}" cy="{_fmt(y - 4)}" r="3.2" fill="{col}"/>'
            )
            text_offset = 22.0
        else:
            parts.append(
                f'<rect x="{_fmt(lx)}" y="{_fmt(y - 10)}" width="12" height="12" '
                f'rx="3" fill="{col}"/>'
            )
            text_offset = 17.0
        parts.append(
            f'<text x="{_fmt(lx + text_offset)}" y="{_fmt(y)}" font-family="{FONT_SANS}" '
            f'font-size="11.8" font-weight="600" fill="{ink_color}">{_esc(label)}</text>'
        )
        est_w = sum(12.2 if ord(ch) > 127 else 6.8 for ch in label) + text_offset + 22.0
        lx += est_w


@dataclass
class GroupedBarChart:
    """Grouped vertical bar chart for 3-way thesis experiments & A/B metric comparisons."""

    title: str
    categories: list[str]
    series: list[tuple[str, list[float], str]]  # (label, values, token_name_or_hex)
    subtitle: str = ""
    footnote: str = ""
    y_max: float | None = None
    y_ticks: int = 4
    value_fmt: str = "{:.2f}"
    y_label: str = ""
    w: int = 920
    h: int = 420
    theme: ThemeName = "light"

    def render(self) -> str:
        p = get_palette(self.theme)
        all_vals = [v for _, vals, _ in self.series for v in vals]
        ymax = self.y_max if self.y_max is not None else max(all_vals or [1.0]) * 1.15
        if ymax <= 0:
            ymax = 1.0

        pad_l = 74.0
        pad_r = 32.0
        pad_t = 122.0 if self.subtitle else 102.0
        pad_b = 74.0 if self.footnote else 54.0
        plot_w = self.w - pad_l - pad_r
        plot_h = self.h - pad_t - pad_b

        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" '
            f'width="{self.w}" height="{self.h}" role="img" aria-label="{_esc(self.title)}">',
            f"<title>{_esc(self.title)}</title>",
            f'<rect x="0.5" y="0.5" width="{self.w - 1}" height="{self.h - 1}" '
            f'rx="12" fill="{p.canvas}" stroke="{p.grid}" stroke-width="1"/>',
            f'<text x="32" y="38" font-family="{FONT_SANS}" font-size="18" '
            f'font-weight="700" fill="{p.ink}">{_esc(self.title)}</text>',
        ]
        if self.subtitle:
            parts.append(
                f'<text x="32" y="59" font-family="{FONT_SANS}" font-size="12.5" '
                f'fill="{p.muted}">{_esc(self.subtitle)}</text>'
            )

        _draw_legend_row(
            parts,
            [(lbl, p.resolve(tok)) for lbl, _, tok in self.series],
            x_start=32.0,
            y=86.0 if self.subtitle else 68.0,
            ink_color=p.ink_soft,
        )

        # Horizontal gridlines + Y tick labels
        for i in range(self.y_ticks + 1):
            frac = i / self.y_ticks
            val = ymax * frac
            gy = pad_t + plot_h * (1.0 - frac)
            stroke = p.ink if i == 0 else p.grid
            sw = "1.2" if i == 0 else "1"
            parts.append(
                f'<line x1="{_fmt(pad_l)}" y1="{_fmt(gy)}" x2="{_fmt(self.w - pad_r)}" '
                f'y2="{_fmt(gy)}" stroke="{stroke}" stroke-width="{sw}"/>'
            )
            parts.append(
                f'<text x="{_fmt(pad_l - 10)}" y="{_fmt(gy + 4)}" text-anchor="end" '
                f'font-family="{FONT_MONO}" font-size="11" fill="{p.muted}">'
                f"{_esc(self.value_fmt.format(val))}</text>"
            )

        if self.y_label:
            cy = pad_t + plot_h / 2
            parts.append(
                f'<text x="20" y="{_fmt(cy)}" text-anchor="middle" '
                f'transform="rotate(-90 20 {_fmt(cy)})" '
                f'font-family="{FONT_SANS}" font-size="11.5" font-weight="600" '
                f'fill="{p.muted}">{_esc(self.y_label)}</text>'
            )

        # Bars
        n_cats = max(1, len(self.categories))
        n_series = max(1, len(self.series))
        slot_w = plot_w / n_cats
        group_w = min(slot_w * 0.68, n_series * 48.0 + (n_series - 1) * 8.0)
        bar_gap = 7.0
        bar_w = max(14.0, (group_w - bar_gap * (n_series - 1)) / n_series)

        for ci, cat in enumerate(self.categories):
            cx = pad_l + slot_w * (ci + 0.5)
            g_left = cx - (bar_w * n_series + bar_gap * (n_series - 1)) / 2
            for si, (_, vals, color_tok) in enumerate(self.series):
                val = vals[ci] if ci < len(vals) else 0.0
                col = p.resolve(color_tok)
                bh = max(0.0, min(plot_h, (val / ymax) * plot_h))
                bx = g_left + si * (bar_w + bar_gap)
                by = pad_t + plot_h - bh
                parts.append(
                    f'<rect x="{_fmt(bx)}" y="{_fmt(by)}" width="{_fmt(bar_w)}" '
                    f'height="{_fmt(bh)}" rx="4" fill="{col}"/>'
                )
                lbl_col = col if color_tok in {"accent", "sage", "ochre"} else p.ink_soft
                parts.append(
                    f'<text x="{_fmt(bx + bar_w / 2)}" y="{_fmt(by - 7)}" text-anchor="middle" '
                    f'font-family="{FONT_MONO}" font-size="11" font-weight="600" '
                    f'fill="{lbl_col}">{_esc(self.value_fmt.format(val))}</text>'
                )

            parts.append(
                f'<text x="{_fmt(cx)}" y="{_fmt(pad_t + plot_h + 24)}" text-anchor="middle" '
                f'font-family="{FONT_SANS}" font-size="12.5" font-weight="600" '
                f'fill="{p.ink}">{_esc(cat)}</text>'
            )

        if self.footnote:
            parts.append(
                f'<text x="32" y="{self.h - 14}" font-family="{FONT_SANS}" font-size="11" '
                f'fill="{p.muted}">{_esc(self.footnote)}</text>'
            )

        parts.append("</svg>")
        return "\n".join(parts) + "\n"

    def save(
        self, svg_path: str | Path, *, png_path: str | Path | None = None, dpi: int = 300
    ) -> tuple[Path, Path | None]:
        return export_svg(self.render(), svg_path, png_path=png_path, dpi=dpi)


@dataclass
class LineCurveChart:
    """Multi-series line chart for Recall@K curves or iterative replan convergence."""

    title: str
    x_labels: list[str]
    series: list[tuple[str, list[float], str]]  # (label, values, token_name_or_hex)
    subtitle: str = ""
    footnote: str = ""
    y_min: float = 0.0
    y_max: float = 1.0
    y_ticks: int = 4
    value_fmt: str = "{:.2f}"
    x_label: str = ""
    y_label: str = ""
    w: int = 880
    h: int = 400
    theme: ThemeName = "light"

    def render(self) -> str:
        p = get_palette(self.theme)
        pad_l, pad_r = 74.0, 44.0
        pad_t = 122.0 if self.subtitle else 102.0
        pad_b = 76.0 if self.footnote else 56.0
        plot_w = self.w - pad_l - pad_r
        plot_h = self.h - pad_t - pad_b
        span = max(1e-6, self.y_max - self.y_min)

        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" '
            f'width="{self.w}" height="{self.h}" role="img" aria-label="{_esc(self.title)}">',
            f"<title>{_esc(self.title)}</title>",
            f'<rect x="0.5" y="0.5" width="{self.w - 1}" height="{self.h - 1}" '
            f'rx="12" fill="{p.canvas}" stroke="{p.grid}" stroke-width="1"/>',
            f'<text x="32" y="38" font-family="{FONT_SANS}" font-size="18" '
            f'font-weight="700" fill="{p.ink}">{_esc(self.title)}</text>',
        ]
        if self.subtitle:
            parts.append(
                f'<text x="32" y="59" font-family="{FONT_SANS}" font-size="12.5" '
                f'fill="{p.muted}">{_esc(self.subtitle)}</text>'
            )

        _draw_legend_row(
            parts,
            [(lbl, p.resolve(tok)) for lbl, _, tok in self.series],
            x_start=32.0,
            y=86.0 if self.subtitle else 68.0,
            ink_color=p.ink_soft,
            line_style=True,
        )

        # Gridlines
        for i in range(self.y_ticks + 1):
            frac = i / self.y_ticks
            val = self.y_min + span * frac
            gy = pad_t + plot_h * (1.0 - frac)
            stroke = p.ink if i == 0 else p.grid
            parts.append(
                f'<line x1="{_fmt(pad_l)}" y1="{_fmt(gy)}" x2="{_fmt(self.w - pad_r)}" '
                f'y2="{_fmt(gy)}" stroke="{stroke}" stroke-width="{"1.2" if i == 0 else "1"}"/>'
            )
            parts.append(
                f'<text x="{_fmt(pad_l - 10)}" y="{_fmt(gy + 4)}" text-anchor="end" '
                f'font-family="{FONT_MONO}" font-size="11" fill="{p.muted}">'
                f"{_esc(self.value_fmt.format(val))}</text>"
            )

        n_x = max(1, len(self.x_labels))
        x_margin = min(36.0, plot_w * 0.08) if n_x > 1 else 0.0
        inner_w = max(1.0, plot_w - 2 * x_margin)
        xs = [
            pad_l + x_margin + (inner_w * i / max(1, n_x - 1)) if n_x > 1 else pad_l + plot_w / 2
            for i in range(n_x)
        ]
        for x_pos, x_lbl in zip(xs, self.x_labels, strict=False):
            parts.append(
                f'<text x="{_fmt(x_pos)}" y="{_fmt(pad_t + plot_h + 24)}" text-anchor="middle" '
                f'font-family="{FONT_MONO}" font-size="11.5" font-weight="600" '
                f'fill="{p.ink}">{_esc(x_lbl)}</text>'
            )

        series_pts: list[tuple[list[tuple[float, float]], list[float], str, str]] = []
        for _label, vals, color_tok in self.series:
            col = p.resolve(color_tok)
            sw = "2.6" if color_tok in {"accent", "sage"} else "2.0"
            dash = ' stroke-dasharray="6 4"' if color_tok == "base_1" else ""
            pts = [
                (xs[i], pad_t + plot_h * (1.0 - (v - self.y_min) / span))
                for i, v in enumerate(vals[:n_x])
            ]
            series_pts.append((pts, vals, color_tok, col))
            if len(pts) >= 2:
                d_str = " ".join(
                    f"{'M' if idx == 0 else 'L'} {_fmt(px)} {_fmt(py)}"
                    for idx, (px, py) in enumerate(pts)
                )
                parts.append(
                    f'<path d="{d_str}" fill="none" stroke="{col}" stroke-width="{sw}" '
                    f'stroke-linecap="round" stroke-linejoin="round"{dash}/>'
                )

        # Draw all markers above lines
        for pts, _vals, _color_tok, col in series_pts:
            for px, py in pts:
                parts.append(
                    f'<circle cx="{_fmt(px)}" cy="{_fmt(py)}" r="4.2" '
                    f'fill="{p.surface}" stroke="{col}" stroke-width="2.2"/>'
                )

        # Draw collision-free point labels above markers:
        # - Intermediate columns: label highlighted accent series cleanly above/below dot.
        # - Final column: right-side direct labels (strictly preserving top-to-bottom value order).
        min_ly = pad_t - 2.0
        max_ly = pad_t + plot_h - 6.0
        for col_idx in range(n_x):
            all_dot_ys = [pts[col_idx][1] for pts, _, _, _ in series_pts if col_idx < len(pts)]
            is_last = col_idx == n_x - 1
            if is_last:
                # Sort strictly top-to-bottom (smallest y first; highlight wins ties)
                right_items: list[tuple[float, int, float, str, str]] = []
                for pts, vals, color_tok, col in series_pts:
                    if col_idx >= len(pts):
                        continue
                    px, py = pts[col_idx]
                    prio = 0 if color_tok == "accent" else 1
                    right_items.append((py, prio, px, self.value_fmt.format(vals[col_idx]), col))
                right_items.sort(key=lambda item: (item[0], item[1]))

                min_gap = 14.5
                ys = [item[0] + 4.0 for item in right_items]
                # Forward pass: push overlapping labels downward
                for i in range(1, len(ys)):
                    if ys[i] - ys[i - 1] < min_gap:
                        ys[i] = ys[i - 1] + min_gap
                # Backward pass: keep within plot bottom bound
                if ys and ys[-1] > max_ly:
                    ys[-1] = max_ly
                    for i in range(len(ys) - 2, -1, -1):
                        if ys[i + 1] - ys[i] < min_gap:
                            ys[i] = ys[i + 1] - min_gap

                for (_py, _prio, px, lbl_text, col), ly in zip(right_items, ys, strict=False):
                    ly = max(min_ly, min(max_ly, ly))
                    parts.append(
                        f'<text x="{_fmt(px + 10.0)}" y="{_fmt(ly)}" text-anchor="start" '
                        f'font-family="{FONT_MONO}" font-size="10.8" font-weight="600" '
                        f'fill="{col}">{_esc(lbl_text)}</text>'
                    )
                continue

            for pts, vals, color_tok, col in series_pts:
                if col_idx >= len(pts) or color_tok != "accent":
                    continue
                px, py = pts[col_idx]
                lbl_text = self.value_fmt.format(vals[col_idx])
                ly = py - 11.0
                if ly < min_ly or any(abs((ly - 4.0) - dy) < 12.0 for dy in all_dot_ys if abs(dy - py) > 1.0):
                    alt = py + 18.0
                    if alt <= max_ly:
                        ly = alt
                parts.append(
                    f'<text x="{_fmt(px)}" y="{_fmt(ly)}" text-anchor="middle" '
                    f'font-family="{FONT_MONO}" font-size="10.8" font-weight="600" '
                    f'fill="{col}">{_esc(lbl_text)}</text>'
                )

        if self.footnote:
            parts.append(
                f'<text x="32" y="{self.h - 14}" font-family="{FONT_SANS}" font-size="11" '
                f'fill="{p.muted}">{_esc(self.footnote)}</text>'
            )

        parts.append("</svg>")
        return "\n".join(parts) + "\n"

    def save(
        self, svg_path: str | Path, *, png_path: str | Path | None = None, dpi: int = 300
    ) -> tuple[Path, Path | None]:
        return export_svg(self.render(), svg_path, png_path=png_path, dpi=dpi)


@dataclass
class MetricRow:
    """One row of an A/B scorecard comparison."""

    label: str
    a_value: float
    b_value: float
    max_value: float
    a_text: str
    b_text: str
    delta_text: str = ""
    b_color: str = "accent"


@dataclass
class MetricDeltaChart:
    """Horizontal A/B comparison scorecard for mixed-scale real experiment metrics."""

    title: str
    a_label: str
    b_label: str
    rows: list[MetricRow] = field(default_factory=list)
    subtitle: str = ""
    footnote: str = ""
    w: int = 920
    theme: ThemeName = "light"

    def render(self) -> str:
        p = get_palette(self.theme)
        row_h = 62.0
        header_h = 114.0 if self.subtitle else 94.0
        footer_h = 44.0 if self.footnote else 22.0
        h = int(header_h + len(self.rows) * row_h + footer_h)

        label_x = 32.0
        bar_x = 224.0
        bar_w = 330.0
        val_x = bar_x + bar_w + 18.0
        delta_x = self.w - 32.0

        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {h}" '
            f'width="{self.w}" height="{h}" role="img" aria-label="{_esc(self.title)}">',
            f"<title>{_esc(self.title)}</title>",
            f'<rect x="0.5" y="0.5" width="{self.w - 1}" height="{h - 1}" '
            f'rx="12" fill="{p.canvas}" stroke="{p.grid}" stroke-width="1"/>',
            f'<text x="32" y="38" font-family="{FONT_SANS}" font-size="18" '
            f'font-weight="700" fill="{p.ink}">{_esc(self.title)}</text>',
        ]
        if self.subtitle:
            parts.append(
                f'<text x="32" y="59" font-family="{FONT_SANS}" font-size="12.5" '
                f'fill="{p.muted}">{_esc(self.subtitle)}</text>'
            )

        _draw_legend_row(
            parts,
            [(self.a_label, p.base_1), (self.b_label, p.accent)],
            x_start=32.0,
            y=88.0 if self.subtitle else 68.0,
            ink_color=p.ink_soft,
        )

        for idx, row in enumerate(self.rows):
            ry = header_h + idx * row_h
            if idx > 0:
                parts.append(
                    f'<line x1="32" y1="{_fmt(ry)}" x2="{self.w - 32}" y2="{_fmt(ry)}" '
                    f'stroke="{p.grid}" stroke-width="1"/>'
                )
            parts.append(
                f'<text x="{_fmt(label_x)}" y="{_fmt(ry + 35)}" font-family="{FONT_SANS}" '
                f'font-size="13" font-weight="600" fill="{p.ink}">{_esc(row.label)}</text>'
            )

            # Track background
            a_w = max(3.0, min(bar_w, (row.a_value / max(row.max_value, 1e-6)) * bar_w))
            b_w = max(3.0, min(bar_w, (row.b_value / max(row.max_value, 1e-6)) * bar_w))
            b_col = p.resolve(row.b_color)

            parts.append(
                f'<rect x="{_fmt(bar_x)}" y="{_fmt(ry + 14)}" width="{_fmt(bar_w)}" '
                f'height="13" rx="4" fill="{p.panel}"/>'
            )
            parts.append(
                f'<rect x="{_fmt(bar_x)}" y="{_fmt(ry + 14)}" width="{_fmt(a_w)}" '
                f'height="13" rx="4" fill="{p.base_1}"/>'
            )
            parts.append(
                f'<text x="{_fmt(val_x)}" y="{_fmt(ry + 24.5)}" font-family="{FONT_MONO}" '
                f'font-size="11.2" fill="{p.muted}">{_esc(row.a_text)}</text>'
            )

            parts.append(
                f'<rect x="{_fmt(bar_x)}" y="{_fmt(ry + 33)}" width="{_fmt(bar_w)}" '
                f'height="15" rx="4" fill="{p.panel}"/>'
            )
            parts.append(
                f'<rect x="{_fmt(bar_x)}" y="{_fmt(ry + 33)}" width="{_fmt(b_w)}" '
                f'height="15" rx="4" fill="{b_col}"/>'
            )
            parts.append(
                f'<text x="{_fmt(val_x)}" y="{_fmt(ry + 44.5)}" font-family="{FONT_MONO}" '
                f'font-size="11.5" font-weight="700" fill="{b_col}">{_esc(row.b_text)}</text>'
            )

            if row.delta_text:
                pill_fill = p.sage_tint if row.b_color != "ochre" else p.ochre_tint
                pill_fg = p.sage if row.b_color != "ochre" else p.ochre
                pw = max(68.0, sum(11.5 if ord(ch) > 127 else 7.2 for ch in row.delta_text) + 20)
                px = delta_x - pw
                parts.append(
                    f'<rect x="{_fmt(px)}" y="{_fmt(ry + 19)}" width="{_fmt(pw)}" '
                    f'height="24" rx="12" fill="{pill_fill}" stroke="{pill_fg}" stroke-width="1"/>'
                )
                parts.append(
                    f'<text x="{_fmt(px + pw / 2)}" y="{_fmt(ry + 35)}" text-anchor="middle" '
                    f'font-family="{FONT_MONO}" font-size="11" font-weight="600" '
                    f'fill="{pill_fg}">{_esc(row.delta_text)}</text>'
                )

        if self.footnote:
            parts.append(
                f'<text x="32" y="{h - 14}" font-family="{FONT_SANS}" font-size="11" '
                f'fill="{p.muted}">{_esc(self.footnote)}</text>'
            )

        parts.append("</svg>")
        return "\n".join(parts) + "\n"

    def save(
        self, svg_path: str | Path, *, png_path: str | Path | None = None, dpi: int = 300
    ) -> tuple[Path, Path | None]:
        return export_svg(self.render(), svg_path, png_path=png_path, dpi=dpi)
