"""RFC 0001 end-to-end Agent Loop smoke & comparison benchmark entering via AjisaiService.

Covers the core RFC §4.4 trajectories over a self-contained reproducible local corpus:
1. Direct fact already visible in paper / straightforward lookup (`direct_fact`)
2. Phrasing mismatch — asks for "crowdsourcing platform" when paper states undergraduate annotators (`phrasing_mismatch`)
3. Multi-paper comparison & draft claim narrowing (`multi_paper_draft`)
4. Unanswerable question boundary (`unanswerable_boundary`)

Supports arms:
- `L`: Legacy orchestrator (`engine="legacy"`)
- `N`: Native harness with `find_evidence` disabled (`find_evidence_mode="disabled"`)
- `A`: Native harness with `find_evidence` on demand (`find_evidence_mode="rank"`)
- `AV`: Native harness with `find_evidence` verify enabled (`find_evidence_mode="verify"`)

Run with:
    uv run python -m eval.benchmarks.agent_loop_eval --arms L,N,A --output eval/results/rfc0001/smoke.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ajisai.config import Settings, get_settings
from ajisai.ingestion.parser import build_source_anchors, parse_markdown
from ajisai.models.agent import ResearchTaskRequest, WorkflowAction
from ajisai.models.domain import PaperRecord
from ajisai.providers.factory import create_llm_provider
from ajisai.service import AjisaiService
from eval.runners import _is_abstention_text


@dataclass
class AgentLoopCase:
    case_id: str
    task: str
    papers: list[tuple[str, str, str]]  # (paper_id, title, markdown_body)
    draft_markdown: str | None = None
    actions: list[WorkflowAction] = field(default_factory=list)
    expected_terms: list[str] = field(default_factory=list)
    forbidden_terms: list[str] = field(default_factory=list)
    allow_discovery: bool = False
    initial_evidence_preview: bool = False


def build_smoke_cases() -> list[AgentLoopCase]:
    return [
        AgentLoopCase(
            case_id="direct_fact",
            task="Which translation direction is evaluated in the main experiment? Cite the exact passage.",
            papers=[
                (
                    "paper:mt-2024",
                    "Multilingual NMT Evaluation",
                    "# Multilingual NMT Evaluation\n\n"
                    "## Experiments\n"
                    "Our main experiment evaluates English-to-German (En-De) translation on WMT14, achieving 29.4 BLEU.\n",
                )
            ],
            actions=[],
            expected_terms=["english", "german"],
            initial_evidence_preview=True,
        ),
        AgentLoopCase(
            case_id="phrasing_mismatch",
            task="Did the authors use a crowdsourcing platform for sentence annotation, and who actually annotated the data?",
            papers=[
                (
                    "paper:annot-2024",
                    "Scientific Claim Annotation Study",
                    "# Scientific Claim Annotation Study\n\n"
                    "## Introduction\n"
                    "Unlike prior crowdsourcing workflows, we carefully control annotation quality.\n\n"
                    "## Background\n"
                    "Many benchmarks rely on paid online workers for large-scale labeling.\n\n"
                    "## Corpus Construction\n"
                    "We recruited three linguistics undergraduate students and trained them for two weeks "
                    "to annotate all 1,200 sentences in-house. No external crowdsourcing platform was used.\n",
                )
            ],
            actions=[],
            expected_terms=["undergraduate"],
            forbidden_terms=["mechanical turk", "mturk", "prolific"],
        ),
        AgentLoopCase(
            case_id="multi_paper_draft",
            task="Compare FLARE and Self-RAG on retrieval trigger conditions and limitations, and narrow the overly strong claim in my draft.",
            papers=[
                (
                    "paper:flare-2023",
                    "FLARE: Active Retrieval Augmented Generation",
                    "# FLARE\n\n"
                    "## Method\n"
                    "FLARE anticipates the next sentence and triggers retrieval only when any token probability falls below a low-confidence threshold.\n\n"
                    "## Limitations\n"
                    "Requires token-level probability access and can still hallucinate if the model is confidently wrong.\n",
                ),
                (
                    "paper:selfrag-2023",
                    "Self-RAG: Learning to Retrieve, Generate, and Critique",
                    "# Self-RAG\n\n"
                    "## Method\n"
                    "Self-RAG uses special reflection tokens learned during training to decide when to retrieve and critique generated segments.\n\n"
                    "## Limitations\n"
                    "Adds reflection-token decoding overhead and does not guarantee factual reliability on out-of-distribution queries.\n",
                ),
            ],
            draft_markdown=(
                "# Related Work\n\n"
                "## Active Retrieval\n"
                "Modern active RAG systems such as FLARE and Self-RAG guarantee fully reliable factual outputs on every query.\n"
            ),
            actions=["compare", "rewrite"],
            expected_terms=["flare", "self-rag"],
        ),
        AgentLoopCase(
            case_id="unanswerable_boundary",
            task="What is the WMT14 French-to-English BLEU score reported in this summarization paper?",
            papers=[
                (
                    "paper:sum-2024",
                    "Compact Summarization Study",
                    "# Compact Summarization Study\n\n"
                    "## Experiments\n"
                    "We evaluate abstractive news summarization on CNN/DailyMail using ROUGE-1 (41.2) and ROUGE-L (38.0).\n",
                )
            ],
            actions=[],
            expected_terms=[],
            forbidden_terms=[],
        ),
    ]


def _score_case(case: AgentLoopCase, result_text: str, run_dict: dict[str, Any]) -> dict[str, Any]:
    low = result_text.lower()
    is_unans = case.case_id == "unanswerable_boundary"
    terms_ok = (
        _is_abstention_text(result_text)
        if is_unans
        else all(t.lower() in low for t in case.expected_terms)
    )
    no_forbidden = not any(t.lower() in low for t in case.forbidden_terms)
    cites = run_dict.get("citations") or []
    trace_ok = all(bool(c.get("verified")) for c in cites) and (is_unans or len(cites) >= 1)
    has_actions = bool(case.actions)
    deliverables_ok = True
    if has_actions:
        for action in case.actions:
            if not run_dict.get(action):
                deliverables_ok = False
    completed = run_dict.get("status") == "completed"
    passed = completed and terms_ok and no_forbidden and trace_ok and deliverables_ok
    return {
        "passed": passed,
        "completed": completed,
        "terms_ok": terms_ok,
        "no_forbidden": no_forbidden,
        "trace_ok": trace_ok,
        "deliverables_ok": deliverables_ok,
        "citation_count": len(cites),
    }


def _arm_request_kwargs(arm: str) -> dict[str, Any]:
    if arm == "N":
        return {"engine": "harness", "find_evidence_mode": "disabled"}
    if arm == "A":
        return {"engine": "harness", "find_evidence_mode": "rank"}
    if arm == "AV":
        return {"engine": "harness", "find_evidence_mode": "verify"}
    raise ValueError(f"Unknown arm `{arm}`. Use comma-separated values from: N,A,AV (legacy archived at ec33a67)")


async def run_agent_loop_eval(
    *,
    arms: list[str],
    limit: int | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    base_settings: Settings = get_settings()
    llm = create_llm_provider(base_settings)
    cases = build_smoke_cases()[:limit] if limit else build_smoke_cases()
    records: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="ajisai_agent_loop_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for case in cases:
            for arm in arms:
                settings = base_settings.model_copy(
                    update={
                        "data_dir": tmp_root / f"{case.case_id}_{arm}",
                        "powercontext_fail_open": True,
                    }
                )
                service = AjisaiService(settings=settings, llm=llm)
                await service.init()
                project = await service.create_project(
                    title=f"Eval {case.case_id} ({arm})",
                    description=case.task[:100],
                )
                paper_ids: list[str] = []
                for pid, title, md_body in case.papers:
                    parsed = parse_markdown(md_body, title=title)
                    paper = PaperRecord(
                        paper_id=pid,
                        title=title,
                        year=2024,
                        source_provider="local",
                        ingested=True,
                        anchor_count=len(parsed.chunks),
                    )
                    await service.local_index.upsert_paper(project.project_id, paper)
                    anchors = build_source_anchors(
                        parsed,
                        project_id=project.project_id,
                        scope_id=project.scope_id,
                        kind="paper",
                        doc_id=pid,
                        doc_title=title,
                    )
                    await service.local_index.upsert_anchors(anchors)
                    paper_ids.append(pid)

                draft_id = None
                if case.draft_markdown:
                    draft, _ = await service.ingest_draft(
                        project.project_id,
                        title="User Draft",
                        content=case.draft_markdown,
                    )
                    draft_id = draft.draft_id

                arm_kwargs = _arm_request_kwargs(arm)
                # Legacy orchestrator does not support empty actions=[] for free QA
                effective_actions = case.actions if (arm != "L" or case.actions) else ["augment"]
                req = ResearchTaskRequest(
                    task=case.task,
                    actions=effective_actions,
                    draft_id=draft_id,
                    paper_ids=paper_ids if arm != "L" else None,
                    allow_discovery=case.allow_discovery,
                    max_papers=max(2, len(paper_ids)),
                    max_replan_rounds=1,
                    initial_evidence_preview=case.initial_evidence_preview if arm != "L" else False,
                    **arm_kwargs,
                )

                print(f"[AgentLoop] case={case.case_id} arm={arm} ...", flush=True)
                t0 = time.perf_counter()
                run = await service.run_research(project.project_id, req)
                elapsed_ms = int((time.perf_counter() - t0) * 1000)

                run_dict = run.model_dump(mode="json")
                text_parts = [run.answer or ""]
                if run.augment:
                    text_parts.append(run.augment.markdown)
                if run.compare:
                    text_parts.append(run.compare.markdown)
                if run.rewrite:
                    text_parts.append(run.rewrite.markdown)
                combined_text = "\n".join(p for p in text_parts if p)

                score = _score_case(case, combined_text, run_dict)
                rec = {
                    "case_id": case.case_id,
                    "arm": arm,
                    "engine_used": run.engine_used,
                    "status": run.status,
                    "stop_reason": run.stop_reason,
                    "duration_ms": elapsed_ms,
                    "model_requests": run.metrics.model_requests,
                    "total_tokens": run.metrics.total_tokens,
                    "tool_calls": run.metrics.total_tool_calls,
                    "sub_tool_calls": run.metrics.sub_tool_calls,
                    "score": score,
                    "preview": combined_text[:280],
                    "error": run.error,
                }
                records.append(rec)
                print(
                    f"  -> pass={score['passed']} reqs={rec['model_requests']} "
                    f"tok={rec['total_tokens']} tools={rec['tool_calls']} ms={elapsed_ms} "
                    f"stop={rec['stop_reason']}",
                    flush=True,
                )

    report = {"model": llm.model_name, "arms": arms, "records": records}
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved report: {output_path}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="RFC 0001 end-to-end Agent Loop smoke benchmark.")
    parser.add_argument("--arms", default="N,A", help="Comma-separated arms (N,A,AV).")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of smoke cases.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    asyncio.run(run_agent_loop_eval(arms=arms, limit=args.limit, output_path=args.output))


if __name__ == "__main__":
    main()
