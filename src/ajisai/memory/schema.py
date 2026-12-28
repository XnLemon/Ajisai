"""SQLite schema DDL for Ajisai's local metadata, anchor, and trace index."""

LOCAL_INDEX_SCHEMA_SQL = """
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
