"""Pure FTS5 query building, academic section weighting, and weighted RRF fusion."""

from __future__ import annotations

import re

from ajisai.models.domain import SourceAnchor

FTS_ASCII_RE = re.compile(r"[A-Za-z0-9_]{2,}")
FTS_CJK_RE = re.compile(r"[\u4e00-\u9fff]{2,}")
FTS_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "into",
        "over",
        "under",
        "using",
        "based",
        "via",
        "are",
        "was",
        "were",
        "have",
        "has",
        "its",
        "our",
        "their",
        "not",
        "can",
        "will",
        "more",
        "than",
        "such",
        "also",
    }
)

_LOW_VALUE_SECTION_RE = re.compile(
    r"\b(?:references?|bibliography|acknowledg(?:e)?ments?|appendix|ethics|broader impact|"
    r"checklist|supplementary|reproducibility)\b|参考文献|致谢|附录",
    re.IGNORECASE,
)
_CORE_SECTION_RE = re.compile(
    r"\b(?:abstract|introduction|related work|background|method(?:ology)?|approach|"
    r"architecture|framework|system|design|experiments?|evaluation|results?|ablation|"
    r"analysis|discussion|conclusions?|data(?:sets?)?|corpus|models?|networks?|setup|"
    r"implementation|tasks?|benchmarks?|metrics?|findings?)\b|"
    r"摘要|引言|相关工作|方法|实验|结果|讨论|结论|数据集|语料|模型|基准",
    re.IGNORECASE,
)


def section_rank_adjustment(section_path: str) -> float:
    """Adjust SQLite BM25 score (more negative = better) to prefer core academic sections."""
    low = section_path.strip().lower()
    if _LOW_VALUE_SECTION_RE.search(low):
        return 10.0
    if low == "front matter":
        return 1.5
    if _CORE_SECTION_RE.search(low):
        return -2.0
    return 0.0


def section_rrf_factor(section_path: str) -> float:
    """Multiplicative section quality factor applied to fused RRF scores."""
    adj = section_rank_adjustment(section_path)
    if adj >= 5.0:
        return 0.25
    if adj > 0.0:
        return 0.8
    if adj < 0.0:
        return 1.1
    return 1.0


def to_fts_query(raw: str) -> str:
    """Build a balanced bilingual FTS5 query so Chinese tasks still match English paper anchors."""
    seen: set[str] = set()
    ascii_terms: list[str] = []
    for tok in FTS_ASCII_RE.findall(raw):
        low = tok.lower()
        if low in FTS_STOPWORDS or low in seen:
            continue
        seen.add(low)
        ascii_terms.append(f'"{tok}"')
        if len(ascii_terms) >= 18:
            break

    cjk_terms: list[str] = []
    for tok in FTS_CJK_RE.findall(raw):
        if tok in seen:
            continue
        seen.add(tok)
        cjk_terms.append(f'"{tok}"')
        if len(cjk_terms) >= 8:
            break

    combined = [*ascii_terms, *cjk_terms]
    return " OR ".join(combined)


def fuse_rrf_anchors(
    weighted_hits: list[tuple[list[SourceAnchor], float]],
    *,
    rrf_k: float = 40.0,
    limit: int = 12,
) -> list[SourceAnchor]:
    """Fuse ranked anchor lists across multiple queries with weighted Reciprocal Rank Fusion."""
    rrf_scores: dict[str, float] = {}
    anchors_by_id: dict[str, SourceAnchor] = {}

    for hits, weight in weighted_hits:
        seen_in_query: set[str] = set()
        for rank_idx, anchor in enumerate(hits, start=1):
            sid = anchor.source_id
            if sid in seen_in_query:
                continue
            seen_in_query.add(sid)
            anchors_by_id[sid] = anchor
            rrf_scores[sid] = rrf_scores.get(sid, 0.0) + weight / (rrf_k + rank_idx)

    ordered = sorted(
        anchors_by_id.values(),
        key=lambda a: (
            rrf_scores[a.source_id] * section_rrf_factor(a.section_path),
            -section_rank_adjustment(a.section_path),
            -a.chunk_index,
        ),
        reverse=True,
    )
    return ordered[:limit]
