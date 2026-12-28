"""Session state, atomic tool-pair context compaction, observation cache, and mid-turn steering."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from ajisai.agent.state import ResearchState
from ajisai.models.domain import SourceAnchor
from ajisai.providers.base import ChatMessage, ChatResponse


@dataclass
class PendingSteeringInput:
    """User instruction injected mid-turn (e.g. narrowing paper scope or adding constraints)."""

    seq: int
    instruction: str
    paper_ids: list[str] | None = None
    allow_discovery: bool | None = None


def canonical_args_key(tool_name: str, arguments: dict[str, Any], scope_ids: set[str] | None, scope_version: int) -> str:
    """Stable deduplication key scoped by tool name, normalized args, authorized papers, and scope version."""
    scope_part = sorted(scope_ids) if scope_ids is not None else ["*"]
    payload = {
        "tool": tool_name,
        "args": arguments,
        "scope": scope_part,
        "version": scope_version,
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _split_atomic_groups(messages: list[ChatMessage]) -> list[list[ChatMessage]]:
    """Group each assistant(tool_calls) together with its immediately following role=tool results."""
    groups: list[list[ChatMessage]] = []
    idx = 0
    while idx < len(messages):
        msg = messages[idx]
        if msg.role == "assistant" and msg.tool_calls:
            group = [msg]
            idx += 1
            while idx < len(messages) and messages[idx].role == "tool":
                group.append(messages[idx])
                idx += 1
            groups.append(group)
        else:
            groups.append([msg])
            idx += 1
    return groups


def _group_chars(group: list[ChatMessage]) -> int:
    total = 0
    for msg in group:
        total += len(msg.content)
        for tc in msg.tool_calls:
            total += len(tc.name) + len(tc.raw_arguments or json.dumps(tc.arguments, ensure_ascii=False))
    return total


@dataclass
class AgentSession:
    """Holds one research turn's conversation transcript, visibility ledger, and steering queue."""

    system_prompt: str
    initial_user_prompt: str
    state: ResearchState
    allowed_paper_ids: set[str] | None = None
    allow_discovery: bool = True
    scope_version: int = 1
    messages: list[ChatMessage] = field(default_factory=list)
    visible_source_ids: set[str] = field(default_factory=set)
    observation_cache: dict[str, str] = field(default_factory=dict)
    pending_inputs: list[PendingSteeringInput] = field(default_factory=list)
    next_input_seq: int = 1
    delivery_retries: int = 0
    delivered_answer: str | None = None
    verified_ledger: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.messages:
            self.messages = [
                ChatMessage(role="system", content=self.system_prompt),
                ChatMessage(role="user", content=self.initial_user_prompt),
            ]
        self.state.scope_version = self.scope_version
        self.state.allowed_paper_ids = (
            sorted(self.allowed_paper_ids) if self.allowed_paper_ids is not None else None
        )

    def enqueue_steering(
        self,
        instruction: str,
        *,
        paper_ids: list[str] | None = None,
        allow_discovery: bool | None = None,
    ) -> PendingSteeringInput:
        item = PendingSteeringInput(
            seq=self.next_input_seq,
            instruction=instruction.strip(),
            paper_ids=list(paper_ids) if paper_ids is not None else None,
            allow_discovery=allow_discovery,
        )
        self.next_input_seq += 1
        self.pending_inputs.append(item)
        return item

    def has_pending_input(self) -> bool:
        return bool(self.pending_inputs)

    def apply_pending_inputs(self, staged_deliverables: dict[str, Any]) -> list[PendingSteeringInput]:
        """Drain queued steering instructions, bump scope_version, and prune invalidated staged outputs."""
        if not self.pending_inputs:
            return []
        applied = list(self.pending_inputs)
        self.pending_inputs.clear()

        for item in applied:
            scope_changed = False
            if item.paper_ids is not None:
                cleaned = {pid.strip() for pid in item.paper_ids if pid.strip()}
                if self.allowed_paper_ids is not None:
                    self.allowed_paper_ids = self.allowed_paper_ids & cleaned
                else:
                    self.allowed_paper_ids = cleaned
                scope_changed = True
            if item.allow_discovery is not None and item.allow_discovery != self.allow_discovery:
                self.allow_discovery = item.allow_discovery
                scope_changed = True
            if scope_changed:
                self.scope_version += 1
                self.state.scope_version = self.scope_version
                self.state.allowed_paper_ids = (
                    sorted(self.allowed_paper_ids) if self.allowed_paper_ids is not None else None
                )
                # Drop any staged deliverables containing citations outside the narrowed scope
                if self.allowed_paper_ids is not None:
                    self._prune_staged_deliverables(staged_deliverables)
                    self.verified_ledger = [
                        rec
                        for rec in self.verified_ledger
                        if not rec.get("doc_id") or rec["doc_id"] in self.allowed_paper_ids
                    ]
            note = item.instruction
            if item.paper_ids is not None:
                note += f"\n[Updated authorized paper_ids (scope v{self.scope_version}): {', '.join(sorted(self.allowed_paper_ids or set()))}]"
            if item.allow_discovery is not None:
                note += f"\n[External discovery allowed: {'yes' if self.allow_discovery else 'no'}]"
            self.messages.append(ChatMessage(role="user", content=f"[Mid-turn update] {note}"))
        return applied

    def _prune_staged_deliverables(self, staged: dict[str, Any]) -> None:
        if self.allowed_paper_ids is None:
            return
        allowed = self.allowed_paper_ids
        to_drop: list[str] = []
        for action, out in staged.items():
            invalid = False
            if action == "augment":
                for sug in getattr(out, "suggestions", []):
                    if any(c.kind == "paper" and c.doc_id not in allowed for c in sug.citations):
                        invalid = True
            elif action == "compare":
                for row in getattr(out, "rows", []):
                    if (not row.is_user_draft and row.doc_id not in allowed) or any(
                        c.kind == "paper" and c.doc_id not in allowed for c in row.citations
                    ):
                        invalid = True
            elif action == "rewrite":
                for edit in getattr(out, "edits", []):
                    if any(c.kind == "paper" and c.doc_id not in allowed for c in edit.citations):
                        invalid = True
            if invalid:
                to_drop.append(action)
        for action in to_drop:
            staged.pop(action, None)

    def record_assistant(self, reply: ChatResponse) -> None:
        self.messages.append(
            ChatMessage(
                role="assistant",
                content=reply.content,
                tool_calls=list(reply.tool_calls),
            )
        )

    def record_tool_results(self, tool_messages: list[ChatMessage]) -> None:
        self.messages.extend(tool_messages)

    def record_feedback(self, content: str) -> None:
        self.messages.append(ChatMessage(role="user", content=content))

    def record_visible_anchors(self, anchors: list[SourceAnchor], *, source_tool: str = "") -> int:
        added = 0
        for anchor in anchors:
            if anchor.source_id not in self.visible_source_ids:
                self.visible_source_ids.add(anchor.source_id)
                added += 1
                self.verified_ledger.append(
                    {
                        "source_id": anchor.source_id,
                        "doc_id": anchor.doc_id,
                        "section_path": anchor.section_path,
                        "page_start": anchor.page_start,
                        "source_tool": source_tool,
                    }
                )
        self.state.visible_source_ids = sorted(self.visible_source_ids)
        return added

    def sync_visible_from_context(self, ctx_visible: set[str]) -> int:
        new_ids = ctx_visible - self.visible_source_ids
        if new_ids:
            self.visible_source_ids.update(new_ids)
            self.state.visible_source_ids = sorted(self.visible_source_ids)
        return len(new_ids)

    def build_bounded_messages(self, *, max_chars: int = 36000) -> list[ChatMessage]:
        """Return a context-bounded view keeping tool_call / tool result groups strictly atomic."""
        groups = _split_atomic_groups(self.messages)
        total = sum(_group_chars(g) for g in groups)
        if total <= max_chars or len(groups) <= 4:
            return [m for g in groups for m in g]

        # Keep head (system + initial task), always keep latest steering updates and trailing 4 groups.
        head = groups[:2]
        tail_count = min(4, len(groups) - 2)
        middle = groups[2 : len(groups) - tail_count]
        tail = groups[len(groups) - tail_count :]

        kept_middle: list[list[ChatMessage]] = []
        dropped_count = 0
        budget = max_chars - sum(_group_chars(g) for g in head) - sum(_group_chars(g) for g in tail)

        # Preserve mid-turn steering updates unconditionally; keep newest remaining middle groups.
        for g in reversed(middle):
            is_steering = len(g) == 1 and g[0].role == "user" and g[0].content.startswith("[Mid-turn update]")
            g_size = _group_chars(g)
            if is_steering or budget >= g_size:
                kept_middle.append(g)
                budget -= g_size
            else:
                dropped_count += 1
        kept_middle.reverse()

        if dropped_count > 0:
            self.state.compaction_count += 1
            seen_note = ", ".join(sorted(self.visible_source_ids)[-18:]) or "(none)"
            summary_msg = ChatMessage(
                role="user",
                content=(
                    f"[Context compacted: {dropped_count} earlier step group(s) removed to stay within window. "
                    f"Already-seen source_ids remain verifiable via `read_passage`: {seen_note}]"
                ),
            )
            return [*(m for g in head for m in g), summary_msg, *(m for g in kept_middle for m in g), *(m for g in tail for m in g)]
        return [*(m for g in head for m in g), *(m for g in kept_middle for m in g), *(m for g in tail for m in g)]
