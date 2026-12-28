"""Deterministic standalone SVG architecture, pipeline, and state-machine diagram generator.

Uses Python standard library only for SVG rendering and shares Ajisai's 'Hydrangea Ink' tokens.
"""

from __future__ import annotations

import html
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from tokens import FONT_MONO, FONT_SANS, ThemeName, export_svg, get_palette, resolve_text

TextValue = str | tuple[str, str]
Side = Literal["t", "b", "l", "r"]


def _fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:.1f}".rstrip("0").rstrip(".")


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _rounded_polyline_path(points: list[tuple[float, float]], radius: float = 10.0) -> str:
    if len(points) < 2:
        return ""
    if len(points) == 2:
        (x0, y0), (x1, y1) = points
        return f"M {_fmt(x0)} {_fmt(y0)} L {_fmt(x1)} {_fmt(y1)}"

    cmds = [f"M {_fmt(points[0][0])} {_fmt(points[0][1])}"]
    for i in range(1, len(points) - 1):
        px, py = points[i - 1]
        cx, cy = points[i]
        nx, ny = points[i + 1]
        v1x, v1y = px - cx, py - cy
        v2x, v2y = nx - cx, ny - cy
        len1 = math.hypot(v1x, v1y)
        len2 = math.hypot(v2x, v2y)
        if len1 < 1e-3 or len2 < 1e-3:
            cmds.append(f"L {_fmt(cx)} {_fmt(cy)}")
            continue
        r = min(radius, len1 * 0.45, len2 * 0.45)
        sx, sy = cx + v1x / len1 * r, cy + v1y / len1 * r
        ex, ey = cx + v2x / len2 * r, cy + v2y / len2 * r
        cmds.append(f"L {_fmt(sx)} {_fmt(sy)} Q {_fmt(cx)} {_fmt(cy)} {_fmt(ex)} {_fmt(ey)}")
    cmds.append(f"L {_fmt(points[-1][0])} {_fmt(points[-1][1])}")
    return " ".join(cmds)


def _arrowhead_polygon(
    p_prev: tuple[float, float],
    p_tip: tuple[float, float],
    *,
    length: float = 8.5,
    half_width: float = 4.0,
    fill: str,
) -> str:
    dx = p_tip[0] - p_prev[0]
    dy = p_tip[1] - p_prev[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-3:
        return ""
    ux, uy = dx / dist, dy / dist
    bx, by = p_tip[0] - ux * length, p_tip[1] - uy * length
    px, py = -uy * half_width, ux * half_width
    pts = (
        f"{_fmt(p_tip[0])},{_fmt(p_tip[1])} "
        f"{_fmt(bx + px)},{_fmt(by + py)} "
        f"{_fmt(bx - px)},{_fmt(by - py)}"
    )
    return f'<polygon points="{pts}" fill="{fill}"/>'


@dataclass
class _Node:
    x: float
    y: float
    w: float
    h: float


@dataclass
class Diagram:
    """Canvas of `w x h` logical units rendered as crisp standalone SVG."""

    w: int = 960
    h: int = 440
    lang: Literal["zh", "en"] = "zh"
    theme: ThemeName = "light"
    title: TextValue | None = None
    subtitle: TextValue | None = None
    eyebrow: TextValue | None = None
    footnote: TextValue | None = None
    alt: TextValue | None = None
    border: bool = True

    _nodes: dict[str, _Node] = field(default_factory=dict, init=False, repr=False)
    _panels: list[str] = field(default_factory=list, init=False, repr=False)
    _wires: list[str] = field(default_factory=list, init=False, repr=False)
    _foreground: list[str] = field(default_factory=list, init=False, repr=False)

    def _p(self):
        return get_palette(self.theme)

    def _t(self, value: TextValue | None) -> str:
        return resolve_text(value, self.lang)

    def _style_colors(self, style: str) -> tuple[str, str, str, str, float, bool]:
        """Return (fill, stroke, title_color, body_color, stroke_w, dashed)."""
        p = self._p()
        tokens = set(style.split())
        dashed = "dashed" in tokens
        if "solid" in tokens:
            return p.solid_bg, p.solid_bg, p.solid_fg, p.panel_border, 1.5, dashed
        if "accent" in tokens:
            return p.accent_tint, p.accent, p.ink, p.ink_soft, 1.8, dashed
        if "sage" in tokens:
            return p.sage_tint, p.sage, p.ink, p.ink_soft, 1.6, dashed
        if "ochre" in tokens:
            return p.ochre_tint, p.ochre, p.ink, p.ink_soft, 1.6, dashed
        if "muted" in tokens or "quiet" in tokens:
            return p.panel, p.panel_border, p.ink_soft, p.muted, 1.2, dashed
        return p.surface, p.ink, p.ink, p.muted, 1.5, dashed

    def _wire_style(self, style: str) -> tuple[str, float, bool]:
        p = self._p()
        tokens = set(style.split())
        dashed = "dashed" in tokens
        if "accent" in tokens:
            return p.accent, 1.8, dashed
        if "sage" in tokens:
            return p.sage, 1.6, dashed
        if "ochre" in tokens:
            return p.ochre, 1.6, dashed
        if "muted" in tokens:
            return p.muted, 1.25, dashed
        return p.ink, 1.5, dashed

    # --- Structural Containers ---

    def panel(
        self,
        key: str,
        x: float,
        y: float,
        w: float,
        h: float,
        title: TextValue | None = None,
        tag: TextValue | None = None,
        *,
        style: str = "",
    ) -> Diagram:
        """Draw a recessed process/store/scope boundary behind wires and foreground boxes."""
        self._nodes[key] = _Node(x, y, w, h)
        p = self._p()
        tokens = set(style.split())
        dashed = "dashed" in tokens
        fill = p.panel
        stroke = p.panel_border
        title_col = p.ink
        if "accent" in tokens:
            fill, stroke, title_col = p.accent_tint, p.accent, p.accent
        elif "sage" in tokens:
            fill, stroke, title_col = p.sage_tint, p.sage, p.sage
        elif "ochre" in tokens:
            fill, stroke, title_col = p.ochre_tint, p.ochre, p.ochre
        elif "surface" in tokens:
            fill = p.surface

        dash_attr = ' stroke-dasharray="6 4"' if dashed else ""
        parts = [
            f'<rect x="{_fmt(x)}" y="{_fmt(y)}" width="{_fmt(w)}" height="{_fmt(h)}" '
            f'rx="10" fill="{fill}" stroke="{stroke}" stroke-width="1.2"{dash_attr}/>'
        ]
        if title is not None:
            t_str = _esc(self._t(title))
            parts.append(
                f'<text x="{_fmt(x + 16)}" y="{_fmt(y + 24)}" '
                f'font-family="{FONT_SANS}" font-size="12.5" font-weight="700" '
                f'fill="{title_col}">{t_str}</text>'
            )
        if tag is not None:
            tag_str = _esc(self._t(tag))
            parts.append(
                f'<text x="{_fmt(x + w - 16)}" y="{_fmt(y + 23)}" text-anchor="end" '
                f'font-family="{FONT_MONO}" font-size="10.5" font-weight="500" '
                f'fill="{p.muted}">{tag_str}</text>'
            )
        self._panels.append("\n".join(parts))
        return self

    # --- Foreground Nodes ---

    def box(
        self,
        key: str,
        x: float,
        y: float,
        w: float,
        h: float,
        title: TextValue,
        lines: list[TextValue] | None = None,
        *,
        style: str = "",
        align: Literal["center", "left"] = "center",
        mono_lines: bool = False,
    ) -> Diagram:
        """Draw an actor, module, or workflow stage box."""
        self._nodes[key] = _Node(x, y, w, h)
        fill, stroke, title_col, body_col, sw, dashed = self._style_colors(style)
        dash_attr = ' stroke-dasharray="5 4"' if dashed else ""
        rx = "18" if "pill" in style.split() else "8"

        parts = [
            f'<rect x="{_fmt(x)}" y="{_fmt(y)}" width="{_fmt(w)}" height="{_fmt(h)}" '
            f'rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{_fmt(sw)}"{dash_attr}/>'
        ]

        resolved_lines = [self._t(ln) for ln in (lines or []) if self._t(ln)]
        title_str = _esc(self._t(title))
        anchor = "middle" if align == "center" else "start"
        tx = x + w / 2 if align == "center" else x + 16

        total_h = 18 + (len(resolved_lines) * 16 + (4 if resolved_lines else 0))
        start_y = y + (h - total_h) / 2 + 13

        parts.append(
            f'<text x="{_fmt(tx)}" y="{_fmt(start_y)}" text-anchor="{anchor}" '
            f'font-family="{FONT_SANS}" font-size="13.5" font-weight="700" '
            f'fill="{title_col}">{title_str}</text>'
        )

        body_font = FONT_MONO if mono_lines else FONT_SANS
        body_size = "10.8" if mono_lines else "11.5"
        for idx, line in enumerate(resolved_lines):
            ly = start_y + 18 + idx * 16
            parts.append(
                f'<text x="{_fmt(tx)}" y="{_fmt(ly)}" text-anchor="{anchor}" '
                f'font-family="{body_font}" font-size="{body_size}" font-weight="400" '
                f'fill="{body_col}">{_esc(line)}</text>'
            )

        self._foreground.append("\n".join(parts))
        return self

    def rows(
        self,
        key: str,
        x: float,
        y: float,
        w: float,
        h: float,
        items: list[tuple[TextValue, TextValue]],
        *,
        style: str = "",
        split: float = 0.44,
    ) -> Diagram:
        """Draw a compact key-value / tool-list table box inside a panel."""
        self._nodes[key] = _Node(x, y, w, h)
        p = self._p()
        fill, stroke, _, _, _, dashed = self._style_colors(style or "surface")
        if not style:
            fill, stroke = p.surface, p.panel_border
        dash_attr = ' stroke-dasharray="5 4"' if dashed else ""
        parts = [
            f'<rect x="{_fmt(x)}" y="{_fmt(y)}" width="{_fmt(w)}" height="{_fmt(h)}" '
            f'rx="7" fill="{fill}" stroke="{stroke}" stroke-width="1.1"{dash_attr}/>'
        ]
        n = max(1, len(items))
        row_h = h / n
        for idx, (left, right) in enumerate(items):
            ry = y + idx * row_h
            if idx > 0:
                parts.append(
                    f'<line x1="{_fmt(x + 10)}" y1="{_fmt(ry)}" '
                    f'x2="{_fmt(x + w - 10)}" y2="{_fmt(ry)}" '
                    f'stroke="{p.grid}" stroke-width="1"/>'
                )
            cy = ry + row_h / 2 + 4
            parts.append(
                f'<text x="{_fmt(x + 12)}" y="{_fmt(cy)}" '
                f'font-family="{FONT_MONO}" font-size="10.4" font-weight="600" '
                f'fill="{p.ink}">{_esc(self._t(left))}</text>'
            )
            parts.append(
                f'<text x="{_fmt(x + w * split)}" y="{_fmt(cy)}" '
                f'font-family="{FONT_SANS}" font-size="11" font-weight="400" '
                f'fill="{p.muted}">{_esc(self._t(right))}</text>'
            )
        self._foreground.append("\n".join(parts))
        return self

    def chip(
        self,
        key: str,
        x: float,
        y: float,
        w: float,
        h: float,
        text: TextValue,
        *,
        style: str = "accent",
    ) -> Diagram:
        """Draw a compact pill badge (status, protocol, or metric tag)."""
        self._nodes[key] = _Node(x, y, w, h)
        fill, stroke, title_col, _, _, dashed = self._style_colors(style)
        if "accent" in style:
            title_col = self._p().accent
        elif "sage" in style:
            title_col = self._p().sage
        elif "ochre" in style:
            title_col = self._p().ochre
        dash_attr = ' stroke-dasharray="4 3"' if dashed else ""
        t = _esc(self._t(text))
        self._foreground.append(
            f'<rect x="{_fmt(x)}" y="{_fmt(y)}" width="{_fmt(w)}" height="{_fmt(h)}" '
            f'rx="{_fmt(h / 2)}" fill="{fill}" stroke="{stroke}" stroke-width="1.2"{dash_attr}/>\n'
            f'<text x="{_fmt(x + w / 2)}" y="{_fmt(y + h / 2 + 4)}" text-anchor="middle" '
            f'font-family="{FONT_SANS}" font-size="11" font-weight="600" '
            f'fill="{title_col}">{t}</text>'
        )
        return self

    def label(
        self,
        x: float,
        y: float,
        text: TextValue,
        *,
        style: str = "muted",
        align: Literal["start", "middle", "end"] = "middle",
        mono: bool = False,
        size: float = 11.2,
    ) -> Diagram:
        """Place a clean annotation label at (x, y)."""
        p = self._p()
        color = {
            "accent": p.accent,
            "sage": p.sage,
            "ochre": p.ochre,
            "ink": p.ink,
            "muted": p.muted,
        }.get(style, p.muted)
        weight = "600" if style in {"accent", "sage", "ochre", "ink"} else "500"
        font = FONT_MONO if mono else FONT_SANS
        self._foreground.append(
            f'<text x="{_fmt(x)}" y="{_fmt(y)}" text-anchor="{align}" '
            f'font-family="{font}" font-size="{_fmt(size)}" font-weight="{weight}" '
            f'fill="{color}">{_esc(self._t(text))}</text>'
        )
        return self

    # --- Wires & Arrows ---

    def point(self, key: str, side: Side, frac: float = 0.5, gap: float = 0.0) -> tuple[float, float]:
        n = self._nodes[key]
        if side == "t":
            return (n.x + n.w * frac, n.y - gap)
        if side == "b":
            return (n.x + n.w * frac, n.y + n.h + gap)
        if side == "l":
            return (n.x - gap, n.y + n.h * frac)
        return (n.x + n.w + gap, n.y + n.h * frac)

    def wire(
        self,
        points: list[tuple[float, float]],
        *,
        style: str = "",
        head: bool = True,
        both: bool = False,
        radius: float = 10.0,
        label: TextValue | None = None,
        label_pos: tuple[float, float] | None = None,
    ) -> Diagram:
        """Draw a rounded orthogonal polyline with deterministic polygon arrowheads."""
        color, sw, dashed = self._wire_style(style)
        dash_attr = ' stroke-dasharray="5 4"' if dashed else ""
        d_attr = _rounded_polyline_path(points, radius=radius)
        parts = [
            f'<path d="{d_attr}" fill="none" stroke="{color}" '
            f'stroke-width="{_fmt(sw)}" stroke-linecap="round" stroke-linejoin="round"{dash_attr}/>'
        ]
        if head and len(points) >= 2:
            parts.append(_arrowhead_polygon(points[-2], points[-1], fill=color))
        if both and len(points) >= 2:
            parts.append(_arrowhead_polygon(points[1], points[0], fill=color))
        self._wires.append("\n".join(parts))

        if label is not None:
            if label_pos is None:
                mid = len(points) // 2
                lx = (points[mid - 1][0] + points[mid][0]) / 2
                ly = (points[mid - 1][1] + points[mid][1]) / 2 - 8
            else:
                lx, ly = label_pos
            lbl_style = (
                "accent"
                if "accent" in style
                else ("sage" if "sage" in style else ("ochre" if "ochre" in style else "muted"))
            )
            self.label(lx, ly, label, style=lbl_style, size=11.0)
        return self

    def arrow(
        self,
        src: str,
        src_side: Side,
        dst: str,
        dst_side: Side,
        *,
        src_frac: float = 0.5,
        dst_frac: float = 0.5,
        style: str = "",
        via: list[tuple[float, float]] | None = None,
        both: bool = False,
        label: TextValue | None = None,
        label_pos: tuple[float, float] | None = None,
    ) -> Diagram:
        """Connect two named nodes cleanly with 6u arrowhead clearance."""
        start_gap = 6.0 if both else 0.0
        p0 = self.point(src, src_side, src_frac, gap=start_gap)
        p1 = self.point(dst, dst_side, dst_frac, gap=6.0)
        if via:
            pts = [p0, *via, p1]
        elif abs(p0[0] - p1[0]) < 1.0 or abs(p0[1] - p1[1]) < 1.0:
            pts = [p0, p1]
        elif src_side in {"l", "r"} and dst_side in {"l", "r"}:
            mx = (p0[0] + p1[0]) / 2
            pts = [p0, (mx, p0[1]), (mx, p1[1]), p1]
        elif src_side in {"t", "b"} and dst_side in {"t", "b"}:
            my = (p0[1] + p1[1]) / 2
            pts = [p0, (p0[0], my), (p1[0], my), p1]
        elif src_side in {"l", "r"}:
            pts = [p0, (p1[0], p0[1]), p1]
        else:
            pts = [p0, (p0[0], p1[1]), p1]
        return self.wire(pts, style=style, head=True, both=both, label=label, label_pos=label_pos)

    # --- Render & Export ---

    def render(self) -> str:
        p = self._p()
        header_parts: list[str] = []
        if self.eyebrow:
            header_parts.append(
                f'<text x="28" y="30" font-family="{FONT_MONO}" font-size="10.5" '
                f'font-weight="600" letter-spacing="0.08em" fill="{p.accent}">'
                f"{_esc(self._t(self.eyebrow).upper())}</text>"
            )
        if self.title:
            ty = 52 if self.eyebrow else 36
            header_parts.append(
                f'<text x="28" y="{ty}" font-family="{FONT_SANS}" font-size="18" '
                f'font-weight="700" fill="{p.ink}">{_esc(self._t(self.title))}</text>'
            )
        if self.subtitle:
            sy = 72 if self.eyebrow else 56
            header_parts.append(
                f'<text x="28" y="{sy}" font-family="{FONT_SANS}" font-size="12.5" '
                f'font-weight="400" fill="{p.muted}">{_esc(self._t(self.subtitle))}</text>'
            )
        if self.footnote:
            header_parts.append(
                f'<text x="28" y="{self.h - 14}" font-family="{FONT_SANS}" font-size="11" '
                f'font-weight="400" fill="{p.muted}">{_esc(self._t(self.footnote))}</text>'
            )

        border_attr = f' stroke="{p.grid}" stroke-width="1"' if self.border else ""
        alt_text = _esc(self._t(self.alt or self.title or "Ajisai diagram"))
        blocks = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" '
            f'width="{self.w}" height="{self.h}" role="img" aria-label="{alt_text}">',
            f"<title>{alt_text}</title>",
            f'<rect x="0.5" y="0.5" width="{self.w - 1}" height="{self.h - 1}" '
            f'rx="12" fill="{p.canvas}"{border_attr}/>',
            *header_parts,
            *self._panels,
            *self._wires,
            *self._foreground,
            "</svg>",
        ]
        return "\n".join(blocks) + "\n"

    def save(
        self,
        svg_path: str | Path,
        *,
        png_path: str | Path | None = None,
        dpi: int = 240,
    ) -> tuple[Path, Path | None]:
        return export_svg(self.render(), svg_path, png_path=png_path, dpi=dpi)
