"""Line-level PDF text geometry extraction and single-column chunk bbox localization."""

from __future__ import annotations

import re

import pymupdf

from ajisai.ingestion.text_parser import HTML_COMMENT_RE, HTML_TAG_RE

PageLine = tuple[float, float, float, float, str]


def _clean_compact(text: str) -> str:
    clean = HTML_COMMENT_RE.sub(" ", text)
    clean = HTML_TAG_RE.sub("", clean)
    clean = re.sub(r"-\s*\n\s*", "", clean)
    clean = re.sub(r"[#*_`>]+", " ", clean).lower()
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", clean)


def _char_ngrams(compact: str, n: int = 6) -> set[str]:
    if len(compact) < n:
        return {compact} if compact else set()
    return {compact[i : i + n] for i in range(len(compact) - n + 1)}


def _horiz_overlap(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> bool:
    overlap = min(a[2], b[2]) - max(a[0], b[0])
    min_w = min(a[2] - a[0], b[2] - b[0])
    return min_w > 0 and overlap > 0.35 * min_w


def _vert_gap(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    return max(0.0, max(a[1], b[1]) - min(a[3], b[3]))


def extract_page_lines(page: pymupdf.Page) -> tuple[tuple[float, float], list[PageLine]]:
    """Extract line-level `(x0, y0, x1, y1, text)` tuples from a PyMuPDF page."""
    page_dict = page.get_text("dict")
    line_records: list[PageLine] = []
    for block in page_dict.get("blocks", []):
        if int(block.get("type", -1)) != 0:
            continue
        for line in block.get("lines", []):
            bbox = line.get("bbox")
            if not bbox or len(bbox) < 4:
                continue
            line_text = "".join(
                str(span.get("text", "")) for span in line.get("spans", [])
            ).strip()
            if line_text:
                line_records.append(
                    (
                        float(bbox[0]),
                        float(bbox[1]),
                        float(bbox[2]),
                        float(bbox[3]),
                        line_text,
                    )
                )
    return (float(page.rect.width), float(page.rect.height)), line_records


def locate_chunk_bbox(
    chunk_text: str,
    page_size: tuple[float, float],
    lines: list[PageLine],
) -> list[float] | None:
    """Locate the tightest single-column bounding box matching `chunk_text` on a page."""
    page_w, page_h = page_size
    if page_w <= 0 or page_h <= 0 or not lines:
        return None
    chunk_compact = _clean_compact(chunk_text)
    if not chunk_compact:
        return None

    # Very short chunks: match the single closest line
    if len(chunk_compact) < 14:
        best_line: tuple[float, float, float, float] | None = None
        best_ratio = 0.0
        for x0, y0, x1, y1, raw_text in lines:
            if x1 <= x0 or y1 <= y0:
                continue
            lc = _clean_compact(re.sub(r"-\s*$", "", raw_text))
            if not lc:
                continue
            if chunk_compact in lc or lc in chunk_compact:
                ratio = min(len(chunk_compact), len(lc)) / max(len(chunk_compact), len(lc))
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_line = (x0, y0, x1, y1)
        if best_line is None:
            return None
        mx0, my0 = max(0.0, best_line[0]), max(0.0, best_line[1])
        mx1, my1 = min(page_w, best_line[2]), min(page_h, best_line[3])
        if mx1 <= mx0 or my1 <= my0:
            return None
        if ((mx1 - mx0) * (my1 - my0)) / (page_w * page_h) > 0.85:
            return None
        return [round(mx0, 2), round(my0, 2), round(mx1, 2), round(my1, 2)]

    chunk_grams = _char_ngrams(chunk_compact, 6)
    strong: list[tuple[float, float, float, float, int, int]] = []
    short_candidates: list[tuple[float, float, float, float]] = []

    for x0, y0, x1, y1, raw_text in lines:
        if x1 <= x0 or y1 <= y0:
            continue
        lc = _clean_compact(re.sub(r"-\s*$", "", raw_text))
        if not lc:
            continue
        if len(lc) >= 14 and lc in chunk_compact:
            strong.append((x0, y0, x1, y1, chunk_compact.find(lc), len(lc)))
            continue
        if len(lc) >= 18:
            mid = len(lc) // 2
            probes = (lc[:16], lc[max(0, mid - 8) : max(0, mid - 8) + 16], lc[-16:])
            matched_pos = -1
            for probe in probes:
                if len(probe) == 16:
                    idx = chunk_compact.find(probe)
                    if idx != -1:
                        matched_pos = idx
                        break
            if matched_pos != -1:
                lg = _char_ngrams(lc, 6)
                if lg and (len(lg & chunk_grams) / len(lg)) >= 0.65:
                    strong.append((x0, y0, x1, y1, matched_pos, int(len(lc) * 0.85)))
                    continue
        if 3 <= len(lc) < 14 and lc in chunk_compact:
            short_candidates.append((x0, y0, x1, y1))

    if not strong:
        return None

    avg_line_h = sum(item[3] - item[1] for item in strong) / len(strong)
    max_gap = max(36.0, 3.0 * avg_line_h)

    # Cluster strong line matches by horizontal overlap + vertical proximity
    visited = [False] * len(strong)
    clusters: list[list[tuple[float, float, float, float, int, int]]] = []
    for i in range(len(strong)):
        if visited[i]:
            continue
        visited[i] = True
        queue = [i]
        comp: list[tuple[float, float, float, float, int, int]] = []
        while queue:
            cur = queue.pop()
            comp.append(strong[cur])
            cur_box = strong[cur][:4]
            for j in range(len(strong)):
                if visited[j]:
                    continue
                other_box = strong[j][:4]
                if _horiz_overlap(cur_box, other_box) and _vert_gap(cur_box, other_box) <= max_gap:
                    visited[j] = True
                    queue.append(j)
        clusters.append(comp)

    best_cluster = max(
        clusters,
        key=lambda comp: (sum(item[5] for item in comp), -min(item[4] for item in comp)),
    )
    selected_boxes: list[tuple[float, float, float, float]] = [item[:4] for item in best_cluster]

    short_gap = max(22.0, 2.2 * avg_line_h)
    for sc_box in short_candidates:
        if any(
            _horiz_overlap(sc_box, sel) and _vert_gap(sc_box, sel) <= short_gap
            for sel in selected_boxes
        ):
            selected_boxes.append(sc_box)

    mx0 = max(0.0, min(b[0] for b in selected_boxes))
    my0 = max(0.0, min(b[1] for b in selected_boxes))
    mx1 = min(page_w, max(b[2] for b in selected_boxes))
    my1 = min(page_h, max(b[3] for b in selected_boxes))
    if mx1 <= mx0 or my1 <= my0:
        return None

    area_ratio = ((mx1 - mx0) * (my1 - my0)) / (page_w * page_h)
    if area_ratio > 0.85:
        return None
    return [round(mx0, 2), round(my0, 2), round(mx1, 2), round(my1, 2)]
