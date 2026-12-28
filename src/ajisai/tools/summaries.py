"""Compact SSE trace summaries for all controlled Ajisai tools."""

from __future__ import annotations

from typing import Any


def summarize_tool_data(tool_name: str, data: dict[str, Any]) -> dict[str, Any]:
    """Keep SSE trace payloads compact while preserving diagnostic metadata."""
    if tool_name == "search_papers":
        return {"query": data.get("query"), "count": data.get("count", 0)}
    if tool_name == "trace_paper_references":
        return {
            "seed_paper_ids": data.get("seed_paper_ids", []),
            "count": data.get("count", 0),
        }
    if tool_name == "download_and_ingest_paper":
        return {
            "paper_id": data.get("paper_id"),
            "mode": data.get("ingested_mode"),
            "anchor_count": data.get("anchor_count", 0),
        }
    if tool_name == "recall_memory":
        return {
            "backend": data.get("backend"),
            "memory_hit_count": data.get("memory_hit_count", 0),
            "anchor_count": data.get("anchor_count", 0),
        }
    if tool_name == "search_passages":
        return {"query": data.get("query"), "count": data.get("count", 0)}
    if tool_name == "read_passage":
        return {
            "source_id": data.get("requested_source_id"),
            "doc_id": data.get("doc_id"),
            "count": data.get("count", 0),
        }
    if tool_name == "find_evidence":
        return {
            "mode_executed": data.get("mode_executed"),
            "downgraded_reason": data.get("downgraded_reason"),
            "replan_count": data.get("replan_count", 0),
            "replan_accepted": data.get("replan_accepted"),
            "count": data.get("count", 0),
        }
    if tool_name == "extract_evidence_facts":
        return {"count": data.get("count", 0)}
    if tool_name == "update_plan":
        return {"subtask_count": data.get("subtask_count", 0)}
    if tool_name in {"submit_augment", "submit_compare", "submit_rewrite"}:
        return {
            k: data.get(k)
            for k in ("staged", "suggestion_count", "row_count", "edit_count", "citation_count")
            if k in data
        }
    if tool_name == "get_paper_details":
        paper = data.get("paper") or {}
        return {"paper_id": paper.get("paper_id"), "ingested": paper.get("ingested")}
    return {k: v for k, v in data.items() if k in {"found", "draft_id", "compared_count"}}
