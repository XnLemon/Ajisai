"""Lightweight local SQLite index for projects, drafts, papers, source anchors, and run traces."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import aiosqlite

from ajisai.models.agent import ResearchRunResult, TraceEvent
from ajisai.models.domain import (
    DraftDocument,
    DraftSection,
    PaperRecord,
    Project,
    ResolvedCitation,
    SourceAnchor,
    utc_now,
)

_FTS_ASCII_RE = re.compile(r"[A-Za-z0-9_]{2,}")
_FTS_CJK_RE = re.compile(r"[\u4e00-\u9fff]{2,}")
_FTS_STOPWORDS = frozenset(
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


def _section_rank_adjustment(section_path: str) -> float:
    """Adjust SQLite BM25 score (more negative = better) to prefer core academic sections."""
    low = section_path.strip().lower()
    if _LOW_VALUE_SECTION_RE.search(low):
        return 10.0
    if low == "front matter":
        return 1.5
    if _CORE_SECTION_RE.search(low):
        return -2.0
    return 0.0


def _to_fts_query(raw: str) -> str:
    """Build a balanced bilingual FTS5 query so Chinese tasks still match English paper anchors."""
    seen: set[str] = set()
    ascii_terms: list[str] = []
    for tok in _FTS_ASCII_RE.findall(raw):
        low = tok.lower()
        if low in _FTS_STOPWORDS or low in seen:
            continue
        seen.add(low)
        ascii_terms.append(f'"{tok}"')
        if len(ascii_terms) >= 18:
            break

    cjk_terms: list[str] = []
    for tok in _FTS_CJK_RE.findall(raw):
        if tok in seen:
            continue
        seen.add(tok)
        cjk_terms.append(f'"{tok}"')
        if len(cjk_terms) >= 8:
            break

    combined = [*ascii_terms, *cjk_terms]
    return " OR ".join(combined)


class LocalIndexStore:
    """Async SQLite store keeping Ajisai metadata and lightweight `source_id -> Anchor` index."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)

    @property
    def db_path(self) -> Path:
        return self._db_path

    @asynccontextmanager
    async def _connect(self) -> AsyncIterator[aiosqlite.Connection]:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self._db_path) as conn:
            conn.row_factory = aiosqlite.Row
            await conn.execute("PRAGMA journal_mode=WAL;")
            await conn.execute("PRAGMA foreign_keys=ON;")
            yield conn

    async def init(self) -> None:
        async with self._connect() as conn:
            await conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    project_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    scope_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS drafts (
                    draft_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
                    title TEXT NOT NULL,
                    source_path TEXT,
                    format TEXT NOT NULL,
                    raw_text TEXT NOT NULL,
                    sections_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS papers (
                    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
                    paper_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    authors_json TEXT NOT NULL,
                    year INTEGER,
                    venue TEXT,
                    abstract TEXT NOT NULL DEFAULT '',
                    doi TEXT,
                    arxiv_id TEXT,
                    openalex_id TEXT,
                    s2_paper_id TEXT,
                    url TEXT,
                    pdf_url TEXT,
                    citation_count INTEGER,
                    source_provider TEXT NOT NULL DEFAULT 'unknown',
                    local_pdf_path TEXT,
                    ingested INTEGER NOT NULL DEFAULT 0,
                    anchor_count INTEGER NOT NULL DEFAULT 0,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (project_id, paper_id)
                );

                CREATE TABLE IF NOT EXISTS anchors (
                    source_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
                    scope_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    doc_title TEXT NOT NULL,
                    section_path TEXT NOT NULL,
                    page_start INTEGER NOT NULL,
                    page_end INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    bbox_json TEXT,
                    text TEXT NOT NULL,
                    excerpt TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    synced_to_powercontext INTEGER NOT NULL DEFAULT 0,
                    powercontext_ref TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_anchors_project_doc
                    ON anchors(project_id, doc_id, chunk_index);
                CREATE INDEX IF NOT EXISTS idx_anchors_project_kind
                    ON anchors(project_id, kind);

                CREATE VIRTUAL TABLE IF NOT EXISTS anchors_fts USING fts5(
                    source_id UNINDEXED,
                    project_id UNINDEXED,
                    doc_title,
                    section_path,
                    text
                );

                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
                    draft_id TEXT,
                    task TEXT NOT NULL,
                    status TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    completed_at TEXT
                );

                CREATE TABLE IF NOT EXISTS trace_events (
                    event_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    project_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    event_type TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_trace_events_run_seq
                    ON trace_events(run_id, seq);
                """
            )
            await conn.commit()

    # --- Projects ---

    async def create_project(self, project: Project) -> Project:
        async with self._connect() as conn:
            await conn.execute(
                """
                INSERT INTO projects (project_id, title, description, scope_id, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    project.project_id,
                    project.title,
                    project.description,
                    project.scope_id,
                    project.created_at.isoformat(),
                    project.updated_at.isoformat(),
                ),
            )
            await conn.commit()
        return project

    async def get_project(self, project_id: str) -> Project | None:
        async with self._connect() as conn:
            cur = await conn.execute(
                "SELECT * FROM projects WHERE project_id = ?", (project_id,)
            )
            row = await cur.fetchone()
        return self._row_to_project(row) if row else None

    async def list_projects(self) -> list[Project]:
        async with self._connect() as conn:
            cur = await conn.execute("SELECT * FROM projects ORDER BY updated_at DESC")
            rows = await cur.fetchall()
        return [self._row_to_project(r) for r in rows]

    async def update_project_scope(self, project_id: str, scope_id: str) -> None:
        async with self._connect() as conn:
            await conn.execute(
                "UPDATE projects SET scope_id = ?, updated_at = ? WHERE project_id = ?",
                (scope_id, utc_now().isoformat(), project_id),
            )
            await conn.commit()

    @staticmethod
    def _row_to_project(row: aiosqlite.Row) -> Project:
        return Project(
            project_id=row["project_id"],
            title=row["title"],
            description=row["description"],
            scope_id=row["scope_id"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    # --- Drafts ---

    async def save_draft(self, draft: DraftDocument) -> DraftDocument:
        sections_json = json.dumps(
            [s.model_dump(mode="json") for s in draft.sections], ensure_ascii=False
        )
        async with self._connect() as conn:
            await conn.execute(
                """
                INSERT INTO drafts (
                    draft_id, project_id, title, source_path, format, raw_text,
                    sections_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(draft_id) DO UPDATE SET
                    title = excluded.title,
                    source_path = excluded.source_path,
                    format = excluded.format,
                    raw_text = excluded.raw_text,
                    sections_json = excluded.sections_json,
                    updated_at = excluded.updated_at
                """,
                (
                    draft.draft_id,
                    draft.project_id,
                    draft.title,
                    draft.source_path,
                    draft.format,
                    draft.raw_text,
                    sections_json,
                    draft.created_at.isoformat(),
                    draft.updated_at.isoformat(),
                ),
            )
            await conn.commit()
        return draft

    async def get_draft(self, draft_id: str) -> DraftDocument | None:
        async with self._connect() as conn:
            cur = await conn.execute("SELECT * FROM drafts WHERE draft_id = ?", (draft_id,))
            row = await cur.fetchone()
        return self._row_to_draft(row) if row else None

    async def list_drafts(self, project_id: str) -> list[DraftDocument]:
        async with self._connect() as conn:
            cur = await conn.execute(
                "SELECT * FROM drafts WHERE project_id = ? ORDER BY updated_at DESC",
                (project_id,),
            )
            rows = await cur.fetchall()
        return [self._row_to_draft(r) for r in rows]

    @staticmethod
    def _row_to_draft(row: aiosqlite.Row) -> DraftDocument:
        sections_raw = json.loads(row["sections_json"])
        return DraftDocument(
            draft_id=row["draft_id"],
            project_id=row["project_id"],
            title=row["title"],
            source_path=row["source_path"],
            format=row["format"],
            raw_text=row["raw_text"],
            sections=[DraftSection.model_validate(s) for s in sections_raw],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    # --- Papers ---

    async def upsert_paper(self, project_id: str, paper: PaperRecord) -> PaperRecord:
        async with self._connect() as conn:
            await conn.execute(
                """
                INSERT INTO papers (
                    project_id, paper_id, title, authors_json, year, venue, abstract,
                    doi, arxiv_id, openalex_id, s2_paper_id, url, pdf_url,
                    citation_count, source_provider, local_pdf_path, ingested,
                    anchor_count, metadata_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(project_id, paper_id) DO UPDATE SET
                    title = excluded.title,
                    authors_json = excluded.authors_json,
                    year = COALESCE(excluded.year, papers.year),
                    venue = COALESCE(excluded.venue, papers.venue),
                    abstract = CASE WHEN length(excluded.abstract) > length(papers.abstract)
                                    THEN excluded.abstract ELSE papers.abstract END,
                    doi = COALESCE(excluded.doi, papers.doi),
                    arxiv_id = COALESCE(excluded.arxiv_id, papers.arxiv_id),
                    openalex_id = COALESCE(excluded.openalex_id, papers.openalex_id),
                    s2_paper_id = COALESCE(excluded.s2_paper_id, papers.s2_paper_id),
                    url = COALESCE(excluded.url, papers.url),
                    pdf_url = COALESCE(excluded.pdf_url, papers.pdf_url),
                    citation_count = COALESCE(excluded.citation_count, papers.citation_count),
                    local_pdf_path = COALESCE(excluded.local_pdf_path, papers.local_pdf_path),
                    ingested = MAX(papers.ingested, excluded.ingested),
                    anchor_count = MAX(papers.anchor_count, excluded.anchor_count),
                    metadata_json = excluded.metadata_json
                """,
                (
                    project_id,
                    paper.paper_id,
                    paper.title,
                    json.dumps(paper.authors, ensure_ascii=False),
                    paper.year,
                    paper.venue,
                    paper.abstract,
                    paper.doi,
                    paper.arxiv_id,
                    paper.openalex_id,
                    paper.s2_paper_id,
                    paper.url,
                    paper.pdf_url,
                    paper.citation_count,
                    paper.source_provider,
                    paper.local_pdf_path,
                    int(paper.ingested),
                    paper.anchor_count,
                    json.dumps(paper.metadata, ensure_ascii=False),
                    utc_now().isoformat(),
                ),
            )
            await conn.commit()
        return paper

    async def get_paper(self, project_id: str, paper_id: str) -> PaperRecord | None:
        async with self._connect() as conn:
            cur = await conn.execute(
                "SELECT * FROM papers WHERE project_id = ? AND paper_id = ?",
                (project_id, paper_id),
            )
            row = await cur.fetchone()
        return self._row_to_paper(row) if row else None

    async def list_papers(
        self, project_id: str, *, ingested_only: bool = False
    ) -> list[PaperRecord]:
        sql = "SELECT * FROM papers WHERE project_id = ?"
        params: list[Any] = [project_id]
        if ingested_only:
            sql += " AND ingested = 1"
        sql += " ORDER BY ingested DESC, citation_count DESC, created_at DESC"
        async with self._connect() as conn:
            cur = await conn.execute(sql, params)
            rows = await cur.fetchall()
        return [self._row_to_paper(r) for r in rows]

    async def mark_paper_ingested(
        self,
        project_id: str,
        paper_id: str,
        *,
        anchor_count: int,
        local_pdf_path: str | None = None,
    ) -> None:
        async with self._connect() as conn:
            await conn.execute(
                """
                UPDATE papers
                SET ingested = 1,
                    anchor_count = ?,
                    local_pdf_path = COALESCE(?, local_pdf_path)
                WHERE project_id = ? AND paper_id = ?
                """,
                (anchor_count, local_pdf_path, project_id, paper_id),
            )
            await conn.commit()

    @staticmethod
    def _row_to_paper(row: aiosqlite.Row) -> PaperRecord:
        return PaperRecord(
            paper_id=row["paper_id"],
            title=row["title"],
            authors=json.loads(row["authors_json"]),
            year=row["year"],
            venue=row["venue"],
            abstract=row["abstract"],
            doi=row["doi"],
            arxiv_id=row["arxiv_id"],
            openalex_id=row["openalex_id"],
            s2_paper_id=row["s2_paper_id"],
            url=row["url"],
            pdf_url=row["pdf_url"],
            citation_count=row["citation_count"],
            source_provider=row["source_provider"],
            local_pdf_path=row["local_pdf_path"],
            ingested=bool(row["ingested"]),
            anchor_count=int(row["anchor_count"]),
            metadata=json.loads(row["metadata_json"]),
        )

    # --- Source Anchors (Lightweight Local Index) ---

    async def upsert_anchors(self, anchors: list[SourceAnchor]) -> int:
        if not anchors:
            return 0
        async with self._connect() as conn:
            for anchor in anchors:
                await conn.execute(
                    """
                    INSERT INTO anchors (
                        source_id, project_id, scope_id, kind, doc_id, doc_title,
                        section_path, page_start, page_end, chunk_index, bbox_json,
                        text, excerpt, content_sha256, synced_to_powercontext,
                        powercontext_ref, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(source_id) DO UPDATE SET
                        scope_id = excluded.scope_id,
                        doc_title = excluded.doc_title,
                        section_path = excluded.section_path,
                        page_start = excluded.page_start,
                        page_end = excluded.page_end,
                        bbox_json = excluded.bbox_json,
                        text = excluded.text,
                        excerpt = excluded.excerpt,
                        content_sha256 = excluded.content_sha256,
                        synced_to_powercontext = MAX(
                            anchors.synced_to_powercontext, excluded.synced_to_powercontext
                        ),
                        powercontext_ref = COALESCE(
                            excluded.powercontext_ref, anchors.powercontext_ref
                        )
                    """,
                    (
                        anchor.source_id,
                        anchor.project_id,
                        anchor.scope_id,
                        anchor.kind,
                        anchor.doc_id,
                        anchor.doc_title,
                        anchor.section_path,
                        anchor.page_start,
                        anchor.page_end,
                        anchor.chunk_index,
                        json.dumps(anchor.bbox) if anchor.bbox is not None else None,
                        anchor.text,
                        anchor.excerpt,
                        anchor.content_sha256,
                        int(anchor.synced_to_powercontext),
                        anchor.powercontext_ref,
                        anchor.created_at.isoformat(),
                    ),
                )
                await conn.execute(
                    "DELETE FROM anchors_fts WHERE source_id = ?", (anchor.source_id,)
                )
                await conn.execute(
                    """
                    INSERT INTO anchors_fts (source_id, project_id, doc_title, section_path, text)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        anchor.source_id,
                        anchor.project_id,
                        anchor.doc_title,
                        anchor.section_path,
                        anchor.text,
                    ),
                )
            await conn.commit()
        return len(anchors)

    async def mark_anchors_synced(
        self, source_ids: list[str], refs: dict[str, str] | None = None
    ) -> None:
        if not source_ids:
            return
        ref_map = refs or {}
        async with self._connect() as conn:
            for sid in source_ids:
                await conn.execute(
                    """
                    UPDATE anchors
                    SET synced_to_powercontext = 1,
                        powercontext_ref = COALESCE(?, powercontext_ref)
                    WHERE source_id = ?
                    """,
                    (ref_map.get(sid), sid),
                )
            await conn.commit()

    async def get_anchor(self, source_id: str) -> SourceAnchor | None:
        async with self._connect() as conn:
            cur = await conn.execute(
                "SELECT * FROM anchors WHERE source_id = ?", (source_id,)
            )
            row = await cur.fetchone()
        return self._row_to_anchor(row) if row else None

    async def get_anchors_by_ids(self, source_ids: list[str]) -> dict[str, SourceAnchor]:
        if not source_ids:
            return {}
        placeholders = ",".join("?" for _ in source_ids)
        async with self._connect() as conn:
            cur = await conn.execute(
                f"SELECT * FROM anchors WHERE source_id IN ({placeholders})",
                source_ids,
            )
            rows = await cur.fetchall()
        return {row["source_id"]: self._row_to_anchor(row) for row in rows}

    async def list_anchors(
        self,
        project_id: str,
        *,
        kind: Literal["paper", "draft"] | None = None,
        doc_id: str | None = None,
        limit: int = 200,
    ) -> list[SourceAnchor]:
        sql = "SELECT * FROM anchors WHERE project_id = ?"
        params: list[Any] = [project_id]
        if kind is not None:
            sql += " AND kind = ?"
            params.append(kind)
        if doc_id is not None:
            sql += " AND doc_id = ?"
            params.append(doc_id)
        sql += " ORDER BY doc_id, chunk_index ASC LIMIT ?"
        params.append(limit)
        async with self._connect() as conn:
            cur = await conn.execute(sql, params)
            rows = await cur.fetchall()
        return [self._row_to_anchor(r) for r in rows]

    async def search_anchors_fts(
        self,
        project_id: str,
        query: str,
        *,
        kind: Literal["paper", "draft"] | None = None,
        doc_ids: list[str] | None = None,
        limit: int = 12,
        fallback: bool = True,
    ) -> list[SourceAnchor]:
        fts_query = _to_fts_query(query)
        pool_limit = max(limit * 3, 24)
        async with self._connect() as conn:
            if fts_query:
                sql = """
                    SELECT a.*, bm25(anchors_fts, 0.0, 0.0, 0.5, 1.5, 1.0) AS rank_score
                    FROM anchors_fts f
                    JOIN anchors a ON a.source_id = f.source_id
                    WHERE f.anchors_fts MATCH ? AND a.project_id = ?
                """
                params: list[Any] = [fts_query, project_id]
                if kind is not None:
                    sql += " AND a.kind = ?"
                    params.append(kind)
                if doc_ids:
                    placeholders = ",".join("?" for _ in doc_ids)
                    sql += f" AND a.doc_id IN ({placeholders})"
                    params.extend(doc_ids)
                sql += " ORDER BY bm25(anchors_fts, 0.0, 0.0, 0.5, 1.5, 1.0) LIMIT ?"
                params.append(pool_limit)
                cur = await conn.execute(sql, params)
                rows = await cur.fetchall()
                if rows:
                    ranked = sorted(
                        rows,
                        key=lambda r: float(r["rank_score"])
                        + _section_rank_adjustment(str(r["section_path"])),
                    )
                    return [self._row_to_anchor(r) for r in ranked[:limit]]

            if not fallback:
                return []

            # Fallback to recent anchors in scope if FTS yields no lexical match
            sql = "SELECT * FROM anchors WHERE project_id = ?"
            params = [project_id]
            if kind is not None:
                sql += " AND kind = ?"
                params.append(kind)
            if doc_ids:
                placeholders = ",".join("?" for _ in doc_ids)
                sql += f" AND doc_id IN ({placeholders})"
                params.extend(doc_ids)
            sql += " ORDER BY chunk_index ASC LIMIT ?"
            params.append(pool_limit)
            cur = await conn.execute(sql, params)
            rows = await cur.fetchall()
        anchors = [self._row_to_anchor(r) for r in rows]
        anchors.sort(key=lambda a: (_section_rank_adjustment(a.section_path), a.chunk_index))
        return anchors[:limit]

    async def search_anchors_multi_rrf(
        self,
        project_id: str,
        queries: list[str],
        *,
        kind: Literal["paper", "draft"] | None = None,
        doc_ids: list[str] | None = None,
        limit: int = 12,
        per_query_limit: int = 12,
        query_weights: list[float] | None = None,
        rrf_k: float = 40.0,
        fallback: bool = True,
    ) -> list[SourceAnchor]:
        """Fuse ranked FTS hits across multiple queries with weighted Reciprocal Rank Fusion."""
        weighted_queries: list[tuple[str, float]] = []
        for idx, raw_q in enumerate(queries):
            cleaned = raw_q.strip()
            if not cleaned:
                continue
            weight = (
                float(query_weights[idx])
                if query_weights is not None and idx < len(query_weights)
                else 1.0
            )
            weighted_queries.append((cleaned, weight))

        if not weighted_queries:
            return await self.search_anchors_fts(
                project_id, "", kind=kind, doc_ids=doc_ids, limit=limit, fallback=fallback
            )
        if len(weighted_queries) == 1:
            return await self.search_anchors_fts(
                project_id, weighted_queries[0][0], kind=kind, doc_ids=doc_ids, limit=limit, fallback=fallback
            )

        fetch_limit = max(per_query_limit, limit)
        rrf_scores: dict[str, float] = {}
        anchors_by_id: dict[str, SourceAnchor] = {}

        for query_text, weight in weighted_queries:
            hits = await self.search_anchors_fts(
                project_id, query_text, kind=kind, doc_ids=doc_ids, limit=fetch_limit, fallback=fallback
            )
            seen_in_query: set[str] = set()
            for rank_idx, anchor in enumerate(hits, start=1):
                sid = anchor.source_id
                if sid in seen_in_query:
                    continue
                seen_in_query.add(sid)
                anchors_by_id[sid] = anchor
                rrf_scores[sid] = rrf_scores.get(sid, 0.0) + weight / (rrf_k + rank_idx)

        def _section_rrf_factor(section_path: str) -> float:
            adj = _section_rank_adjustment(section_path)
            if adj >= 5.0:
                return 0.25
            if adj > 0.0:
                return 0.8
            if adj < 0.0:
                return 1.1
            return 1.0

        ordered = sorted(
            anchors_by_id.values(),
            key=lambda a: (
                rrf_scores[a.source_id] * _section_rrf_factor(a.section_path),
                -_section_rank_adjustment(a.section_path),
                -a.chunk_index,
            ),
            reverse=True,
        )
        return ordered[:limit]

    async def resolve_citations(self, source_ids: list[str]) -> list[ResolvedCitation]:
        """Deterministically resolve citation IDs against verified local anchors."""
        if not source_ids:
            return []
        unique_ids = list(dict.fromkeys(source_ids))
        found = await self.get_anchors_by_ids(unique_ids)
        resolved: list[ResolvedCitation] = []
        for sid in unique_ids:
            anchor = found.get(sid)
            if anchor is not None:
                resolved.append(
                    ResolvedCitation(
                        source_id=anchor.source_id,
                        doc_id=anchor.doc_id,
                        doc_title=anchor.doc_title,
                        section_path=anchor.section_path,
                        page_start=anchor.page_start,
                        page_end=anchor.page_end,
                        bbox=anchor.bbox,
                        excerpt=anchor.excerpt,
                        verified=True,
                        formatted=anchor.format_citation(),
                    )
                )
            else:
                resolved.append(
                    ResolvedCitation(
                        source_id=sid,
                        doc_id="unknown",
                        doc_title="Unverified Citation",
                        section_path="Unknown",
                        page_start=0,
                        page_end=0,
                        excerpt="",
                        verified=False,
                        formatted=f"[UNVERIFIED: {sid}]",
                    )
                )
        return resolved

    @staticmethod
    def _row_to_anchor(row: aiosqlite.Row) -> SourceAnchor:
        return SourceAnchor(
            source_id=row["source_id"],
            project_id=row["project_id"],
            scope_id=row["scope_id"],
            kind=row["kind"],
            doc_id=row["doc_id"],
            doc_title=row["doc_title"],
            section_path=row["section_path"],
            page_start=int(row["page_start"]),
            page_end=int(row["page_end"]),
            chunk_index=int(row["chunk_index"]),
            bbox=json.loads(row["bbox_json"]) if row["bbox_json"] else None,
            text=row["text"],
            excerpt=row["excerpt"],
            content_sha256=row["content_sha256"],
            synced_to_powercontext=bool(row["synced_to_powercontext"]),
            powercontext_ref=row["powercontext_ref"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    # --- Runs & Trace Events ---

    async def save_run(self, run: ResearchRunResult) -> ResearchRunResult:
        async with self._connect() as conn:
            await conn.execute(
                """
                INSERT INTO runs (
                    run_id, project_id, draft_id, task, status,
                    result_json, created_at, completed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    status = excluded.status,
                    result_json = excluded.result_json,
                    completed_at = excluded.completed_at
                """,
                (
                    run.run_id,
                    run.project_id,
                    run.draft_id,
                    run.task,
                    run.status,
                    run.model_dump_json(),
                    run.created_at.isoformat(),
                    run.completed_at.isoformat() if run.completed_at else None,
                ),
            )
            await conn.commit()
        return run

    async def get_run(self, run_id: str) -> ResearchRunResult | None:
        async with self._connect() as conn:
            cur = await conn.execute("SELECT result_json FROM runs WHERE run_id = ?", (run_id,))
            row = await cur.fetchone()
        if not row:
            return None
        return ResearchRunResult.model_validate_json(row["result_json"])

    async def list_runs(self, project_id: str) -> list[ResearchRunResult]:
        async with self._connect() as conn:
            cur = await conn.execute(
                "SELECT result_json FROM runs WHERE project_id = ? ORDER BY created_at DESC",
                (project_id,),
            )
            rows = await cur.fetchall()
        return [ResearchRunResult.model_validate_json(r["result_json"]) for r in rows]

    async def append_trace_event(self, event: TraceEvent) -> TraceEvent:
        async with self._connect() as conn:
            await conn.execute(
                """
                INSERT INTO trace_events (
                    event_id, run_id, project_id, seq, event_type, timestamp, payload_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.run_id,
                    event.project_id,
                    event.seq,
                    event.event_type,
                    event.timestamp.isoformat(),
                    json.dumps(event.payload, ensure_ascii=False),
                ),
            )
            await conn.commit()
        return event

    async def list_trace_events(self, run_id: str, *, after_seq: int = 0) -> list[TraceEvent]:
        async with self._connect() as conn:
            cur = await conn.execute(
                """
                SELECT * FROM trace_events
                WHERE run_id = ? AND seq > ?
                ORDER BY seq ASC
                """,
                (run_id, after_seq),
            )
            rows = await cur.fetchall()
        return [
            TraceEvent(
                event_id=r["event_id"],
                run_id=r["run_id"],
                project_id=r["project_id"],
                seq=int(r["seq"]),
                event_type=r["event_type"],
                timestamp=datetime.fromisoformat(r["timestamp"]),
                payload=json.loads(r["payload_json"]),
            )
            for r in rows
        ]
