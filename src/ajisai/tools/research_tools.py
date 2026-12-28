"""Native harness research tools: passage lookup, full read, find_evidence, fact extraction, and plan updates."""

from __future__ import annotations

import contextlib
from typing import Any, Literal

from ajisai.agent.evidence import (
    EvidencePipelineConfig,
    extract_evidence_items,
    retrieve_and_extract_evidence,
)
from ajisai.prompts.tools import TOOL_DESCRIPTIONS
from ajisai.providers.metering import MeteredLLMProvider
from ajisai.tools.registry import ControlledTool, ToolContext, resolve_authorized_doc_ids


class SearchPassagesTool(ControlledTool):
    """Fast local BM25/FTS passage lookup over authorized ingested papers without LLM reranking."""

    name = "search_passages"
    description = TOOL_DESCRIPTIONS[name]
    read_only = True
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Keyword or section query for local FTS."},
            "paper_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional non-empty subset of authorized paper_ids.",
            },
            "limit": {"type": "integer", "default": 6, "minimum": 1, "maximum": 12},
        },
        "required": ["query"],
    }

    async def execute(self, ctx: ToolContext, **kwargs: Any) -> dict[str, Any]:
        query = str(kwargs["query"]).strip()
        if not query:
            raise ValueError("`query` must be non-empty.")
        doc_ids = resolve_authorized_doc_ids(ctx, kwargs.get("paper_ids"))
        limit = max(1, min(int(kwargs.get("limit", 6)), 12))

        anchors = await ctx.local_index.search_anchors_fts(
            ctx.project_id,
            query,
            kind="paper",
            doc_ids=doc_ids,
            limit=limit,
            fallback=False,
        )
        for anchor in anchors:
            ctx.visible_source_ids.add(anchor.source_id)

        return {
            "query": query,
            "count": len(anchors),
            "passages": [
                {
                    "source_id": a.source_id,
                    "doc_id": a.doc_id,
                    "doc_title": a.doc_title,
                    "section_path": a.section_path,
                    "page_start": a.page_start,
                    "preview": a.text[:500],
                }
                for a in anchors
            ],
        }


class ReadPassageTool(ControlledTool):
    """Read verbatim passage text and bounded neighboring chunks for a known `source_id`."""

    name = "read_passage"
    description = TOOL_DESCRIPTIONS[name]
    read_only = True
    parameters = {
        "type": "object",
        "properties": {
            "source_id": {"type": "string", "description": "Known exact source_id to read."},
            "window": {
                "type": "integer",
                "default": 0,
                "minimum": 0,
                "maximum": 2,
                "description": "Number of neighboring chunks before/after to include (0..2).",
            },
        },
        "required": ["source_id"],
    }

    async def execute(self, ctx: ToolContext, **kwargs: Any) -> dict[str, Any]:
        source_id = str(kwargs["source_id"]).strip()
        if not source_id:
            raise ValueError("`source_id` must be non-empty.")
        window = max(0, min(int(kwargs.get("window", 0)), 2))

        anchor = await ctx.local_index.get_anchor(source_id)
        if anchor is None or anchor.project_id != ctx.project_id:
            raise ValueError(f"Anchor `{source_id}` not found in this project.")
        if (
            anchor.kind == "paper"
            and ctx.allowed_paper_ids is not None
            and anchor.doc_id not in ctx.allowed_paper_ids
        ):
            raise ValueError(
                f"Anchor `{source_id}` belongs to unauthorized paper `{anchor.doc_id}`."
            )

        if window > 0:
            passages = await ctx.local_index.get_neighbor_anchors(
                ctx.project_id, anchor.doc_id, anchor.chunk_index, window=window
            )
        else:
            passages = [anchor]

        for p in passages:
            ctx.visible_source_ids.add(p.source_id)

        return {
            "requested_source_id": source_id,
            "doc_id": anchor.doc_id,
            "count": len(passages),
            "passages": [
                {
                    "source_id": p.source_id,
                    "doc_id": p.doc_id,
                    "section_path": p.section_path,
                    "page_start": p.page_start,
                    "page_end": p.page_end,
                    "chunk_index": p.chunk_index,
                    "is_target": p.source_id == source_id,
                    "text": p.text,
                }
                for p in passages
            ],
        }


class FindEvidenceTool(ControlledTool):
    """Encapsulates Ajisai's Evidence Pipeline (Multi-RRF + rerank + tail guard, optional verify)."""

    name = "find_evidence"
    description = TOOL_DESCRIPTIONS[name]
    read_only = True
    parameters = {
        "type": "object",
        "properties": {
            "question": {"type": "string", "description": "Specific sub-question to find evidence for."},
            "paper_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Non-empty list of authorized ingested paper_ids to search.",
            },
            "queries": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional 1-3 focused search queries used directly for RRF recall.",
            },
            "mode": {
                "type": "string",
                "enum": ["rank", "verify"],
                "default": "rank",
                "description": "`rank` runs Multi-RRF + rerank + tail guard; `verify` adds 1 local replan + diff audit.",
            },
            "top_k": {"type": "integer", "default": 5, "minimum": 1, "maximum": 8},
            "subtask_id": {"type": "string", "description": "Optional subtask ID this search serves."},
        },
        "required": ["question", "paper_ids"],
    }

    async def execute(self, ctx: ToolContext, **kwargs: Any) -> dict[str, Any]:
        if ctx.find_evidence_mode == "disabled":
            raise ValueError("`find_evidence` is disabled for this run configuration.")
        if ctx.llm is None:
            raise ValueError("LLM provider is required for `find_evidence`.")

        question = str(kwargs["question"]).strip()
        if not question:
            raise ValueError("`question` must be non-empty.")

        doc_ids = resolve_authorized_doc_ids(
            ctx, kwargs.get("paper_ids"), require_non_empty=True
        )
        assert doc_ids is not None

        # Verify requested papers exist and are ingested inside this project
        missing_or_uningested: list[str] = []
        titles: list[str] = []
        for pid in doc_ids:
            paper = await ctx.local_index.get_paper(ctx.project_id, pid)
            if paper is None or not paper.ingested:
                missing_or_uningested.append(pid)
            else:
                titles.append(paper.title)
        if missing_or_uningested:
            raise ValueError(
                f"Papers not ingested in this project (ingest first): {', '.join(missing_or_uningested)}"
            )

        requested_mode: Literal["rank", "verify"] = (
            "verify" if kwargs.get("mode") == "verify" else "rank"
        )
        effective_mode: Literal["rank", "verify"] = requested_mode
        downgraded_reason = ""
        if requested_mode == "verify":
            if ctx.find_evidence_mode != "verify":
                effective_mode = "rank"
                downgraded_reason = "verify_mode_disallowed_by_policy"
            elif ctx.verify_rounds_remaining <= 0:
                effective_mode = "rank"
                downgraded_reason = "verify_budget_exhausted"

        top_k = max(1, min(int(kwargs.get("top_k", 5)), 8))
        pool_k = max(10, top_k * 2)
        raw_queries = [str(q).strip() for q in (kwargs.get("queries") or []) if str(q).strip()]
        queries = list(dict.fromkeys(raw_queries))[:3]

        initial_pool = None
        if queries:
            initial_pool = await ctx.local_index.search_anchors_multi_rrf(
                ctx.project_id,
                [question, *queries],
                kind="paper",
                doc_ids=doc_ids,
                limit=pool_k,
                per_query_limit=pool_k,
                query_weights=[1.35, *([1.0] * len(queries))],
            )

        config = EvidencePipelineConfig(
            top_k=top_k,
            pool_k=pool_k,
            expand_queries=not bool(queries),
            rerank=True,
            retrieval_prior_guard=True,
            evidence_replan=(effective_mode == "verify"),
            replan_acceptance_gate=(effective_mode == "verify"),
            extract_evidence=False,
            decision_temperature=0.0,
        )

        context_title = titles[0] if len(titles) == 1 else ""
        meter_cm = (
            ctx.llm.scoped(call_group=f"find_evidence:{effective_mode}")
            if isinstance(ctx.llm, MeteredLLMProvider)
            else contextlib.nullcontext()
        )
        with meter_cm:
            pipe_res = await retrieve_and_extract_evidence(
                query=question,
                project_id=ctx.project_id,
                local_index=ctx.local_index,
                llm=ctx.llm,
                config=config,
                context_title=context_title,
                kind="paper",
                doc_ids=doc_ids,
                initial_pool=initial_pool,
                planner_queries=queries or None,
            )

        if effective_mode == "verify":
            ctx.verify_rounds_remaining = max(0, ctx.verify_rounds_remaining - 1)

        for anchor in pipe_res.anchors:
            ctx.visible_source_ids.add(anchor.source_id)

        run_record = {
            "subtask_id": kwargs.get("subtask_id"),
            "question": question,
            "paper_ids": doc_ids,
            "mode_requested": requested_mode,
            "mode_executed": effective_mode,
            "downgraded_reason": downgraded_reason,
            "queries_used": queries or pipe_res.queries.get("initial", [question]),
            "replan_count": pipe_res.replan_count,
            "replan_accepted": pipe_res.replan_accepted,
            "replan_reason": pipe_res.replan_reason,
            "sub_tool_calls": pipe_res.tool_calls,
            "source_ids": [a.source_id for a in pipe_res.anchors],
        }
        ctx.runtime_artifacts.setdefault("find_evidence_runs", []).append(run_record)

        return {
            "question": question,
            "paper_ids": doc_ids,
            "mode_executed": effective_mode,
            "downgraded_reason": downgraded_reason or None,
            "queries_used": run_record["queries_used"],
            "replan_count": pipe_res.replan_count,
            "replan_accepted": pipe_res.replan_accepted,
            "replan_reason": pipe_res.replan_reason or None,
            "count": len(pipe_res.anchors),
            "passages": [
                {
                    "source_id": a.source_id,
                    "doc_id": a.doc_id,
                    "doc_title": a.doc_title,
                    "section_path": a.section_path,
                    "page_start": a.page_start,
                    "preview": a.text[:700],
                }
                for a in pipe_res.anchors
            ],
        }


class ExtractEvidenceFactsTool(ControlledTool):
    """Extract structured verbatim EvidenceItem records from already-seen anchors."""

    name = "extract_evidence_facts"
    description = TOOL_DESCRIPTIONS[name]
    read_only = True
    parameters = {
        "type": "object",
        "properties": {
            "question": {"type": "string", "description": "Focus question for fact extraction."},
            "source_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Seen source_ids to extract structured facts from (up to 12).",
            },
        },
        "required": ["question", "source_ids"],
    }

    async def execute(self, ctx: ToolContext, **kwargs: Any) -> dict[str, Any]:
        if ctx.llm is None:
            raise ValueError("LLM provider is required for `extract_evidence_facts`.")
        question = str(kwargs["question"]).strip()
        requested_ids = list(
            dict.fromkeys(str(s).strip() for s in (kwargs.get("source_ids") or []) if str(s).strip())
        )[:12]
        if not requested_ids:
            raise ValueError("`source_ids` must be non-empty.")

        unseen = [sid for sid in requested_ids if sid not in ctx.visible_source_ids]
        if unseen:
            raise ValueError(
                f"Cannot extract from unseen source_ids (read/search first): {', '.join(unseen)}"
            )
        anchor_map = await ctx.local_index.get_anchors_by_ids(requested_ids)
        anchors = []
        for sid in requested_ids:
            anchor = anchor_map.get(sid)
            if anchor is None or anchor.project_id != ctx.project_id:
                raise ValueError(f"Anchor `{sid}` not found in project.")
            if (
                anchor.kind == "paper"
                and ctx.allowed_paper_ids is not None
                and anchor.doc_id not in ctx.allowed_paper_ids
            ):
                raise ValueError(f"Anchor `{sid}` is outside authorized paper scope.")
            anchors.append(anchor)

        meter_cm = (
            ctx.llm.scoped(call_group="extract_evidence_facts")
            if isinstance(ctx.llm, MeteredLLMProvider)
            else contextlib.nullcontext()
        )
        with meter_cm:
            items = await extract_evidence_items(
                llm=ctx.llm,
                query=question,
                anchors=anchors,
                temperature=0.0,
            )
        dumped = [item.model_dump() for item in items]
        ctx.runtime_artifacts.setdefault("extracted_evidence", []).extend(dumped)
        return {"question": question, "count": len(dumped), "items": dumped}


class UpdatePlanTool(ControlledTool):
    """Optional lightweight user-visible plan/progress update."""

    name = "update_plan"
    description = TOOL_DESCRIPTIONS[name]
    read_only = False
    parameters = {
        "type": "object",
        "properties": {
            "subtasks": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "subtask_id": {"type": "string"},
                        "goal": {"type": "string"},
                        "status": {
                            "type": "string",
                            "enum": ["pending", "done", "skipped"],
                            "default": "pending",
                        },
                    },
                    "required": ["subtask_id", "goal"],
                },
            }
        },
        "required": ["subtasks"],
    }

    async def execute(self, ctx: ToolContext, **kwargs: Any) -> dict[str, Any]:
        raw = kwargs.get("subtasks") or []
        if not isinstance(raw, list):
            raise ValueError("`subtasks` must be a list of objects.")
        cleaned = []
        for idx, item in enumerate(raw[:8], start=1):
            if not isinstance(item, dict):
                continue
            goal = str(item.get("goal") or "").strip()
            if not goal:
                continue
            status = str(item.get("status") or "pending")
            if status not in {"pending", "done", "skipped"}:
                status = "pending"
            cleaned.append(
                {
                    "subtask_id": str(item.get("subtask_id") or f"s{idx}"),
                    "goal": goal,
                    "status": status,
                }
            )
        ctx.runtime_artifacts["plan_updates"] = cleaned
        return {"updated": True, "subtask_count": len(cleaned), "subtasks": cleaned}
