"""Present existing trace events without changing their persisted or SSE representation."""

from ajisai.locales import DEFAULT_LOCALE, Locale, tool_label, translate
from ajisai.models.agent import TraceEvent


def format_progress(event: TraceEvent, locale: Locale = DEFAULT_LOCALE) -> str:
    kind, data = event.event_type, event.payload
    tool = data.get("tool", "")
    summary = data.get("summary") or {}
    values: dict[str, object] = {}
    key = f"progress.{kind}"

    if kind == "plan_created":
        values = {
            "tasks": len(data.get("subtasks", [])),
            "queries": len(data.get("search_queries", [])),
        }
    elif kind in {"tool_called", "tool_succeeded", "tool_failed"}:
        values = {"tool": tool_label(tool, locale)}
        if kind == "tool_called" and tool == "search_papers":
            key = "progress.search"
            values = {"query": (data.get("arguments") or {}).get("query", "")}
        elif kind == "tool_succeeded" and tool in {"search_papers", "trace_paper_references"} and "count" in summary:
            key = "progress.found"
            values = {"count": summary["count"]}
        elif kind == "tool_succeeded" and tool == "recall_memory" and "anchor_count" in summary:
            key = "progress.recalled"
            values = {"count": summary["anchor_count"]}
    elif kind == "paper_ingested":
        if data.get("mode") == "abstract_fallback":
            key = "progress.abstract"
        values = {
            "title": data.get("title") or data.get("paper_id", ""),
            "count": data.get("anchor_count", 0),
        }
    elif kind == "evaluation_completed":
        key = "progress.sufficient" if data.get("sufficient") else "progress.insufficient"
        values = {"round": data.get("round", "?")}
    elif kind == "replan_triggered":
        values = {"count": len(data.get("rewritten_queries", []))}
        if data.get("missing_aspects"):
            key = "progress.replan_gaps"
            values["gaps"] = translate("list.separator", locale=locale).join(
                data["missing_aspects"]
            )
    elif kind == "workflow_completed":
        action = data.get("action")
        field = {
            "augment": "suggestion_count",
            "compare": "row_count",
            "rewrite": "edit_count",
        }.get(action)
        if field and field in data:
            key = f"progress.{action}"
            values = {"count": data[field]}

    return translate(key, locale=locale, **values)
