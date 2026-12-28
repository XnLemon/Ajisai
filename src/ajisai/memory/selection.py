"""Choose grounded passages for multi-paper comparisons."""

import re
from collections import Counter
from collections.abc import Iterable
from itertools import zip_longest

from ajisai.memory.local_index import _FTS_STOPWORDS, LocalIndexStore
from ajisai.models.domain import PaperRecord, SourceAnchor


def select_evidence(
    candidates: Iterable[SourceAnchor],
    *,
    max_anchors: int,
    required_doc_ids: Iterable[str],
) -> list[SourceAnchor]:
    """Cover requested papers once, then fill by rank and restore input order.

    The earliest ranked paper wins when the budget cannot cover every paper.
    Missing papers consume no slots. Drafts can fill spare slots but never
    count as paper coverage. The caller controls the ranking and scope.
    """
    if max_anchors <= 0:
        return []
    remaining = set(required_doc_ids)
    ranked: dict[str, SourceAnchor] = {}
    selected: set[str] = set()
    for anchor in candidates:
        if anchor.source_id in ranked:
            continue
        ranked[anchor.source_id] = anchor
        if anchor.kind == "paper" and anchor.doc_id in remaining:
            selected.add(anchor.source_id)
            remaining.remove(anchor.doc_id)
            if len(selected) == max_anchors:
                break

    for source_id in ranked:
        if len(selected) >= max_anchors:
            break
        selected.add(source_id)
    return [anchor for sid, anchor in ranked.items() if sid in selected]


def _paper_question(task: str, paper: PaperRecord) -> str:
    """Find a question explicitly addressed to this title or document ID."""
    for line in task.splitlines():
        for label in (paper.title, paper.paper_id):
            if not label.strip():
                continue
            match = re.search(
                r"(?<!\w)" + re.escape(label) + r"\s*[\]】]?\s*[:：|]\s*(.+)", line, re.I
            )
            if match:
                return match.group(1).strip()
    return ""


_METHOD = re.compile(r"method|approach|framework|architecture|方法|框架", re.I)
_RESULT = re.compile(r"results?|evaluation|experiment|ablation|analysis|结果|实验|评测|分析", re.I)
_LIMIT = re.compile(r"limitation|threats to validity|局限|不足", re.I)
_BACK = re.compile(r"appendi[xc]|references|bibliography|acknowledg|附录|参考文献|致谢", re.I)
_NUMERIC = re.compile(r"\d+(?:\.\d+)?\s*%|\b\d+\.\d+\b")
_FOCUS_STOPWORDS = _FTS_STOPWORDS | {"used", "uses", "paper", "papers", "study", "studies"}


def _section(anchor: SourceAnchor) -> str:
    # Preserve useful parents such as Experiments > HotpotQA.
    path = re.split(r"\s+(?:>|:::)\s+", anchor.section_path)
    if path[0].strip().casefold() == anchor.doc_title.strip().casefold():
        path.pop(0)
    return " ".join(path)


def _dimensions(hits: list[SourceAnchor]) -> list[SourceAnchor]:
    """Find main-text results, methods and limitations for the comparison columns."""
    body = [a for a in hits if not _BACK.search(_section(a))]
    results = [a for a in body if _RESULT.search(_section(a))]
    methods = [a for a in body if _METHOD.search(_section(a))]
    limits = [a for a in body if _LIMIT.search(_section(a))]
    results.sort(key=lambda a: not _NUMERIC.search(a.text))
    return results[:1] + methods[:1] + limits[:1]


def _interleave(lists: Iterable[list[SourceAnchor]]) -> list[SourceAnchor]:
    return [a for group in zip_longest(*lists) for a in group if a is not None]


def _unique(anchors: Iterable[SourceAnchor]) -> list[SourceAnchor]:
    return list({a.source_id: a for a in anchors}.values())


async def comparison_evidence(
    store: LocalIndexStore,
    project_id: str,
    papers: list[PaperRecord],
    task: str,
    candidates: list[SourceAnchor],
    *,
    max_anchors: int = 20,
    memory_ids: frozenset[str] = frozenset(),
    explicit_scope: bool = True,
    search_queries: list[str] | None = None,
    excluded_ids: frozenset[str] = frozenset(),
) -> list[SourceAnchor]:
    """Protect upstream recall and fill each paper's evidence gaps before truncation."""
    if max_anchors <= 0:
        return []
    candidates = [a for a in candidates if a.source_id not in excluded_ids]
    if not papers:
        return candidates[:max_anchors]
    draft = [a for a in candidates if a.kind == "draft"][:1]
    budget = max_anchors - len(draft)
    questions = {p.paper_id: _paper_question(task, p) for p in papers}
    shared = {pid: [] for pid in questions}
    for a in candidates:
        if a.kind == "paper" and a.doc_id in shared:
            shared[a.doc_id].append(a)
    # In a large library, explicit requests and upstream rank outrank citation count.
    priority = [pid for pid, q in questions.items() if q]
    priority.extend(a.doc_id for a in candidates if a.kind == "paper" and a.doc_id in shared)
    # Avoid padding an unscoped large library with unrelated high-citation papers.
    if explicit_scope or len(questions) <= budget or not priority:
        priority.extend(questions)
    docs = list(dict.fromkeys(priority))[:budget]
    if not docs:
        return draft

    # Subqueries add lexical matches only. A miss must not vote for opening pages.
    addressed = {q for q in questions.values() if q}
    general = "\n".join(
        line for line in task.splitlines() if not any(line.rstrip().endswith(q) for q in addressed)
    )
    for paper in papers:
        title = paper.title.strip()
        if len(title) >= 8 and title in general:
            general = general.replace(title, "")
    parts = [s.strip() for s in re.split(r"[?？;；\n]", general) if s.strip()]
    extra = []
    if len(parts) > 1 and not all(questions[pid] for pid in docs):
        extra = _interleave(
            [
                await store.search_anchors_fts(
                    project_id, part, kind="paper", doc_ids=docs, limit=5, fallback=False
                )
                for part in parts[:6]
            ]
        )

    # A concept repeated across planner queries can identify a relevant subsection.
    terms = Counter(
        term
        for query in (search_queries or [])[:3]
        for term in set(re.findall(r"[a-z]{4,}", query.lower()))
        if term not in _FOCUS_STOPWORDS
    )
    focus_patterns = [
        re.compile(rf"\b{re.escape(term.removesuffix('s'))}\w*\b", re.I)
        for term, count in sorted(terms.items())
        if count >= 2
    ]
    queues = []
    for pid in docs:
        upstream = shared[pid]
        question = questions[pid]
        targeted = (
            await store.search_anchors_fts(
                project_id, question, kind="paper", doc_ids=[pid], limit=5, fallback=False
            )
            if question
            else [a for a in extra if a.doc_id == pid]
        )
        # A document-specific question is more precise than a global lexical hit.
        # Keep linked memories even in this case, and protect upstream rank otherwise.
        linked = [a for a in upstream if a.source_id in memory_ids]
        protected = linked[:1] or ([] if question and targeted else upstream[:1])
        ranked = _unique([*protected, *targeted])
        # Reuse the planner's vocabulary for cross-language requests.
        if search_queries and not question and len(ranked) * len(docs) < budget:
            translated = await store.search_anchors_multi_rrf(
                project_id,
                search_queries[:3],
                kind="paper",
                doc_ids=[pid],
                limit=16,
                fallback=False,
            )
            specific = (
                [
                    a
                    for a in translated
                    if not _BACK.search(_section(a))
                    and any(pat.search(_section(a)) for pat in focus_patterns)
                ]
                if focus_patterns
                else []
            )
            translated_pick = _unique([*specific[:2], *translated[:2]])[:2]
            ranked = _unique([*ranked, *translated_pick])
        if len(ranked) * len(docs) < budget:
            hits = await store.search_anchors_multi_rrf(
                project_id,
                [
                    general,
                    "proposed method approach architecture framework 方法",
                    "experimental results performance evaluation datasets limitations 实验 结果 局限",
                ],
                kind="paper",
                doc_ids=[pid],
                limit=32,
                query_weights=[1.35, 1.0, 1.0],
                fallback=False,
            )
            ranked = _unique([*ranked, *_dimensions([*upstream, *hits]), *upstream, *hits])
        else:
            ranked = _unique([*ranked, *upstream])
        ranked = [a for a in ranked if a.source_id not in excluded_ids]
        if not ranked:
            fallback = await store.search_anchors_fts(
                project_id, "", kind="paper", doc_ids=[pid], limit=1 + len(excluded_ids), fallback=True
            )
            ranked = [a for a in fallback if a.source_id not in excluded_ids][:1]
        queues.append(ranked)
    return draft + select_evidence(_interleave(queues), max_anchors=budget, required_doc_ids=docs)
