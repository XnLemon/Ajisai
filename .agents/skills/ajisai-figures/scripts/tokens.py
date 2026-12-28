"""Single source of truth for Ajisai's 'Hydrangea Ink' design tokens and SVG/PNG export."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ThemeName = Literal["light", "print"]

FONT_SANS = (
    "'Helvetica Neue', Arial, Inter, 'PingFang SC', 'Hiragino Sans GB', "
    "'Noto Sans CJK SC', 'Microsoft YaHei', sans-serif"
)
FONT_MONO = "'SF Mono', Menlo, Consolas, 'JetBrains Mono', monospace"


@dataclass(frozen=True)
class Palette:
    canvas: str
    surface: str
    panel: str
    panel_border: str
    grid: str
    ink: str
    ink_soft: str
    muted: str
    accent: str
    accent_tint: str
    sage: str
    sage_tint: str
    ochre: str
    ochre_tint: str
    base_1: str
    base_2: str
    solid_bg: str
    solid_fg: str

    def resolve(self, name: str) -> str:
        """Resolve a semantic token name or pass through a raw hex color."""
        return getattr(self, name, name)


THEMES: dict[ThemeName, Palette] = {
    "light": Palette(
        canvas="#FAF9F6",
        surface="#FFFFFF",
        panel="#F1F3F7",
        panel_border="#CBD2DF",
        grid="#E4E8F0",
        ink="#1C2029",
        ink_soft="#394150",
        muted="#5A6475",
        accent="#4B5FD6",
        accent_tint="#EEF1FC",
        sage="#2F857A",
        sage_tint="#EAF5F3",
        ochre="#C26D3A",
        ochre_tint="#FBF1EA",
        base_1="#9AA4B5",
        base_2="#5F6E85",
        solid_bg="#1C2029",
        solid_fg="#FAF9F6",
    ),
    "print": Palette(
        canvas="#FFFFFF",
        surface="#FFFFFF",
        panel="#F5F6F8",
        panel_border="#C4CBD8",
        grid="#E5E7EB",
        ink="#14171F",
        ink_soft="#2E3542",
        muted="#555E6E",
        accent="#3D4FC2",
        accent_tint="#F0F2FC",
        sage="#247066",
        sage_tint="#ECF6F4",
        ochre="#B35F2E",
        ochre_tint="#FCF3EC",
        base_1="#A0AAB8",
        base_2="#647287",
        solid_bg="#14171F",
        solid_fg="#FFFFFF",
    ),
}


def get_palette(theme: ThemeName = "light") -> Palette:
    if theme not in THEMES:
        raise ValueError(f"Unknown theme {theme!r}; expected one of {tuple(THEMES)}")
    return THEMES[theme]


def resolve_text(value: str | tuple[str, str] | None, lang: str = "zh") -> str:
    """Select localized string from plain str or `(en, zh)` tuple."""
    if value is None:
        return ""
    if isinstance(value, tuple):
        return value[0] if lang == "en" else value[1]
    return value


def export_svg(
    svg_text: str,
    svg_path: str | Path,
    *,
    png_path: str | Path | None = None,
    dpi: int = 240,
) -> tuple[Path, Path | None]:
    """Write standalone SVG and optionally rasterize crisp PNG via PyMuPDF."""
    out_svg = Path(svg_path)
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text(svg_text, encoding="utf-8")

    out_png: Path | None = None
    if png_path is not None:
        try:
            import pymupdf
        except ImportError as exc:
            raise RuntimeError(
                "PNG rasterization requires PyMuPDF (`uv run python ...`)."
            ) from exc
        out_png = Path(png_path)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        doc = pymupdf.open(stream=svg_text.encode("utf-8"), filetype="svg")
        try:
            pix = doc[0].get_pixmap(dpi=dpi)
            pix.save(str(out_png))
        finally:
            doc.close()

    return out_svg, out_png
