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


def canonical_args_key(
    tool_name: str,
    arguments: dict[str, Any],
    scope_ids: set[str] | None,
    scope_version: int,
) -> str:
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
            total += len(tc.name) + len(
                tc.raw_arguments or json.dumps(tc.arguments, ensure_ascii=False)
            )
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
    full_read_source_ids: set[str] = field(default_factory=set)
    visible_order: list[str] = field(default_factory=list)
    source_doc_map: dict[str, tuple[str, str]] = field(default_factory=dict)  # sid -> (kind, doc_id)
    inspected_paper_details: set[str] = field(default_factory=set)
    observation_cache: dict[str, str] = field(default_factory=dict)
    pending_inputs: list[PendingSteeringInput] = field(default_factory=list)
    next_input_seq: int = 1
    delivery_retries: int = 0
    _last_dropped_groups: int = 0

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

    def authorize_discovered_paper(self, paper_id: str) -> None:
        """Expand authorized paper scope when discovery is enabled and a new paper is added."""
        if self.allow_discovery and self.allowed_paper_ids is not None and paper_id:
            if paper_id not in self.allowed_paper_ids:
                self.allowed_paper_ids.add(paper_id)
                self.state.allowed_paper_ids = sorted(self.allowed_paper_ids)

    def apply_pending_inputs(
        self,
        staged_deliverables: dict[str, Any],
        *,
        tool_ctx: Any | None = None,
        draft_id: str | None = None,
    ) -> list[PendingSteeringInput]:
        """Drain queued steering instructions, bump scope_version, and prune invalidated state."""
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
                if self.allowed_paper_ids is not None:
                    self._prune_scope(
                        staged_deliverables,
                        tool_ctx=tool_ctx,
                        draft_id=draft_id,
                    )
            note = item.instruction
            if item.paper_ids is not None:
                note += (
                    f"\n[Updated authorized paper_ids (scope v{self.scope_version}): "
                    f"{', '.join(sorted(self.allowed_paper_ids or set()))}]"
                )
            if item.allow_discovery is not None:
                note += f"\n[External discovery allowed: {'yes' if self.allow_discovery else 'no'}]"
            self.messages.append(ChatMessage(role="user", content=f"[Mid-turn update] {note}"))
        return applied

    def _prune_scope(
        self,
        staged: dict[str, Any],
        *,
        tool_ctx: Any | None,
        draft_id: str | None,
    ) -> None:
        if self.allowed_paper_ids is None:
            return
        allowed = self.allowed_paper_ids

        # 1. Prune staged deliverables citing papers outside the narrowed scope
        to_drop: list[str] = []
        for action, out in staged.items():
            invalid = False
            if action == "augment":
                for sug in getattr(out, "suggestions", []):
                    if any(c.kind == "paper" and c.doc_id not in allowed for c in sug.citations):
                        invalid = True
            elif action == "compare":
                for row in getattr(out, "rows", []):
                    if row.is_user_draft:
                        if draft_id is None or row.doc_id != draft_id:
                            invalid = True
                    elif row.doc_id not in allowed:
                        invalid = True
                    if any(c.kind == "paper" and c.doc_id not in allowed for c in row.citations):
                        invalid = True
            elif action == "rewrite":
                for edit in getattr(out, "edits", []):
                    if any(c.kind == "paper" and c.doc_id not in allowed for c in edit.citations):
                        invalid = True
            if invalid:
                to_drop.append(action)
        for action in to_drop:
            staged.pop(action, None)

        # 2. Prune revoked paper source IDs from session + tool_ctx + extracted evidence
        revoked: set[str] = set()
        for sid, (kind, doc_id) in list(self.source_doc_map.items()):
            if kind == "paper" and doc_id not in allowed:
                revoked.add(sid)
        if revoked:
            self.visible_source_ids -= revoked
            self.full_read_source_ids -= revoked
            self.visible_order = [sid for sid in self.visible_order if sid not in revoked]
            self.state.visible_source_ids = list(self.visible_order)
            if tool_ctx is not None:
                tool_ctx.visible_source_ids -= revoked
                tool_ctx.full_read_source_ids -= revoked
                tool_ctx.artifacts.extracted_evidence = [
                    rec
                    for rec in tool_ctx.artifacts.extracted_evidence
                    if rec.get("source_id") not in revoked
                ]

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
        del source_tool
        added = 0
        for anchor in anchors:
            self.source_doc_map[anchor.source_id] = (anchor.kind, anchor.doc_id)
            if anchor.source_id not in self.visible_source_ids:
                self.visible_source_ids.add(anchor.source_id)
                self.visible_order.append(anchor.source_id)
                added += 1
        self.state.visible_source_ids = list(self.visible_order)
        return added

    def sync_from_context(self, ctx_visible: set[str], ctx_full_read: set[str]) -> tuple[int, int]:
        """Sync newly seen and newly full-read source IDs; return `(new_visible, new_full_read)`."""
        new_vis = ctx_visible - self.visible_source_ids
        if new_vis:
            for sid in sorted(new_vis):
                self.visible_source_ids.add(sid)
                self.visible_order.append(sid)
            self.state.visible_source_ids = list(self.visible_order)
        new_full = ctx_full_read - self.full_read_source_ids
        if new_full:
            self.full_read_source_ids.update(new_full)
        return len(new_vis), len(new_full)

    def build_bounded_messages(self, *, max_chars: int = 36000) -> list[ChatMessage]:
        """Return a context-bounded view keeping tool_call / tool result groups strictly atomic."""
        groups = _split_atomic_groups(self.messages)
        total = sum(_group_chars(g) for g in groups)
        if total <= max_chars or len(groups) <= 4:
            return [m for g in groups for m in g]

        head = groups[:2]
        tail_count = min(4, len(groups) - 2)
        middle = groups[2 : len(groups) - tail_count]
        tail = groups[len(groups) - tail_count :]

        kept_middle: list[list[ChatMessage]] = []
        dropped_count = 0
        budget = max_chars - sum(_group_chars(g) for g in head) - sum(_group_chars(g) for g in tail)

        for g in reversed(middle):
            is_steering = (
                len(g) == 1
                and g[0].role == "user"
                and g[0].content.startswith("[Mid-turn update]")
            )
            g_size = _group_chars(g)
            if is_steering or budget >= g_size:
                kept_middle.append(g)
                budget -= g_size
            else:
                dropped_count += 1
        kept_middle.reverse()

        if dropped_count > 0:
            if dropped_count > self._last_dropped_groups:
                self.state.compaction_count += 1
                self._last_dropped_groups = dropped_count
            seen_note = ", ".join(self.visible_order[-18:]) or "(none)"
            summary_msg = ChatMessage(
                role="user",
                content=(
                    f"[Context compacted: {dropped_count} earlier step group(s) removed to stay within window. "
                    f"Recent authorized source_ids remain verifiable via `read_passage`: {seen_note}]"
                ),
            )
            return [
                *(m for g in head for m in g),
                summary_msg,
                *(m for g in kept_middle for m in g),
                *(m for g in tail for m in g),
            ]
        return [
            *(m for g in head for m in g),
            *(m for g in kept_middle for m in g),
            *(m for g in tail for m in g),
        ]
