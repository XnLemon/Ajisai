"""Deterministic delivery validation for free-QA answers and staged structured deliverables."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ajisai.agent.harness.session import AgentSession
from ajisai.models.agent import ResearchTaskRequest
from ajisai.models.domain import ResolvedCitation
from ajisai.providers.base import ChatResponse
from ajisai.tools.delivery_tools import validate_and_resolve_citations
from ajisai.tools.registry import ToolContext
from ajisai.workflows.rendering import replace_inline_citations


@dataclass
class DeliveryOutcome:
    """Result of validating a candidate assistant completion prior to committing the turn."""

    committed: bool
    feedback: str = ""
    answer: str | None = None
    citations: list[ResolvedCitation] | None = None
    failed_permanently: bool = False


class DeliveryValidator:
    """Deterministic checks for scope atomicity, truncation, required deliverables, and citations."""

    def __init__(self, *, max_retries: int = 1) -> None:
        self._max_retries = max_retries

    async def try_deliver(
        self,
        *,
        session: AgentSession,
        request: ResearchTaskRequest,
        reply: ChatResponse,
        tool_ctx: ToolContext,
        scope_version_at_sample: int,
    ) -> DeliveryOutcome:
        # 1. Atomic check against mid-turn steering updates or scope shifts during sampling
        if session.has_pending_input() or session.scope_version != scope_version_at_sample:
            return DeliveryOutcome(
                committed=False,
                feedback="New user constraint arrived before delivery; reconsider with the updated scope.",
            )

        # 2. Transport completeness: reject truncated completions
        if reply.finish_reason == "length":
            return self._reject(
                session,
                "Your previous response was truncated (`finish_reason=length`). Produce a concise, complete response.",
            )

        # 3. Mandatory fact extraction check when explicitly requested
        if request.extract_evidence is True and not tool_ctx.artifacts.extracted_evidence:
            return self._reject(
                session,
                "Mandatory step missing: call `extract_evidence_facts` on the relevant seen `source_id` anchors before delivering.",
            )

        # 4. Structured deliverables mode (`augment` / `compare` / `rewrite`)
        if request.actions:
            missing = [
                action
                for action in dict.fromkeys(request.actions)
                if action not in tool_ctx.staged_deliverables
            ]
            if missing:
                tools_needed = ", ".join(f"`submit_{a}`" for a in missing)
                return self._reject(
                    session,
                    f"Missing required structured deliverable(s): {', '.join(missing)}. "
                    f"Call {tools_needed} to validate and stage them before finishing.",
                )
            all_citations = self.collect_staged_citations(
                tool_ctx.staged_deliverables, request.actions
            )
            return DeliveryOutcome(
                committed=True,
                answer=reply.content.strip() or None,
                citations=all_citations,
            )

        # 5. Free-QA direct delivery mode (`actions == []`)
        raw_answer = reply.content.strip()
        if not raw_answer:
            return self._reject(
                session,
                "Empty response cannot be delivered. Answer concisely with `[cite:<source_id>]` or state clearly that evidence is insufficient.",
            )

        try:
            resolved, by_id = await validate_and_resolve_citations(tool_ctx, [], raw_answer)
        except ValueError as exc:
            return self._reject(session, str(exc))

        return DeliveryOutcome(
            committed=True,
            answer=replace_inline_citations(raw_answer, by_id),
            citations=resolved,
        )

    def _reject(self, session: AgentSession, feedback: str) -> DeliveryOutcome:
        if session.delivery_retries >= self._max_retries:
            return DeliveryOutcome(
                committed=False,
                feedback=feedback,
                failed_permanently=True,
            )
        session.delivery_retries += 1
        return DeliveryOutcome(committed=False, feedback=feedback)

    @staticmethod
    def collect_staged_citations(
        staged: dict[str, Any], actions: list[str]
    ) -> list[ResolvedCitation]:
        citations: list[ResolvedCitation] = []
        for action in dict.fromkeys(actions):
            out = staged.get(action)
            if out is None:
                continue
            if action == "augment":
                citations.extend(c for s in out.suggestions for c in s.citations)
            elif action == "compare":
                citations.extend(c for r in out.rows for c in r.citations)
            elif action == "rewrite":
                citations.extend(c for e in out.edits for c in e.citations)
        return citations
