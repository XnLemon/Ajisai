# Hydrangea Ink — Ajisai Design Tokens

Ajisai（紫阳花）uses a restrained editorial-academic palette tuned for GitHub Markdown, high-DPI Word/LaTeX thesis printouts, and defense slides.

## 1. Color Tokens

| Token | Repo (`light`) | Thesis Print (`print`) | Role |
| :--- | :--- | :--- | :--- |
| `canvas` | `#FAF9F6` | `#FFFFFF` | Outer canvas background |
| `surface` | `#FFFFFF` | `#FFFFFF` | Actor box / card interior |
| `panel` | `#F1F3F7` | `#F5F6F8` | Process / store / scope container fill |
| `panel_border` | `#CBD2DF` | `#C4CBD8` | Container outline |
| `grid` | `#E4E8F0` | `#E5E7EB` | Chart horizontal gridlines & dividers |
| `ink` | `#1C2029` | `#14171F` | Primary text, primary outlines, axes |
| `ink_soft` | `#394150` | `#2E3542` | Secondary titles, row text |
| `muted` | `#5A6475` | `#555E6E` | Subtitles, tick labels, footnotes |
| `accent` | `#4B5FD6` | `#3D4FC2` | **Primary Hydrangea Indigo** — focal path / Ajisai (Ours) |
| `accent_tint` | `#EEF1FC` | `#F0F2FC` | Subtle Hydrangea fill for active nodes |
| `sage` | `#2F857A` | `#247066` | **Botanical Sage** — PowerContext memory / verified citations / positive delta |
| `sage_tint` | `#EAF5F3` | `#ECF6F4` | Soft sage fill for memory / verification containers |
| `ochre` | `#C26D3A` | `#B35F2E` | **Warm Ochre** — replan loop / query rewrite / warning / fallback |
| `ochre_tint` | `#FBF1EA` | `#FCF3EC` | Soft ochre fill for replan / gap badges |
| `base_1` | `#9AA4B5` | `#A0AAB8` | Benchmark baseline 1 (e.g. Naive RAG / Arm A) |
| `base_2` | `#5F6E85` | `#647287` | Benchmark baseline 2 (e.g. Fixed Pipeline) |
| `solid_bg` | `#1C2029` | `#14171F` | Terminal solid box background (at most 1 per diagram) |
| `solid_fg` | `#FAF9F6` | `#FFFFFF` | Text inside terminal solid box |

## 2. Typography

- **Sans Stack**: `'Inter', 'PingFang SC', 'Hiragino Sans GB', 'Noto Sans CJK SC', 'Microsoft YaHei', sans-serif`
- **Mono Stack**: `'JetBrains Mono', 'SF Mono', 'Menlo', 'Consolas', monospace`
- **Scale**:
  - Figure title: `18px`, weight `700`
  - Figure subtitle / footnote: `12.5px`, weight `400`, `muted`
  - Panel header: `13px`, weight `700` (with `11px` muted kind tag)
  - Box title: `13.5px`, weight `700`
  - Box body lines: `11.5px`, weight `400`, line-height `16px`
  - Wire label / chip: `11px`, weight `600`
  - Chart data label: `11.5px`, weight `600`

## 3. Geometry & Strokes

- Corner radius: `10` (panels), `8` (boxes), `6` (cards / bars), `999` (chips/pills), `10` (wire corners)
- Stroke widths: `1.5` (primary box / wire), `1.8` (accent focal box / focal wire), `1.1` (panel border / cards / hairline dividers), `1.0` (chart grid)
- Dashed pattern: `5 4`
- Arrowhead clearance: `6u` pullback from target edge; triangle `8u` long × `6u` wide.
