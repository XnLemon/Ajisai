"""Explicit execution budget and stagnation stop controls for the native Agent Harness."""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class RunBudget:
    """Tracks model steps, tool invocations, verify rounds, token caps, wall deadline, and stagnation."""

    max_model_steps: int = 10
    max_tool_calls: int = 24
    max_papers: int = 5
    max_verify_rounds: int = 2
    max_tokens: int | None = None
    deadline_seconds: float | None = None
    max_stagnant_steps: int = 2

    model_steps_used: int = 0
    tool_calls_used: int = 0
    verify_rounds_used: int = 0
    tokens_used: int = 0
    stagnant_steps: int = 0
    _started_at: float = field(default_factory=time.monotonic)
    _stop_reason: str = ""

    def elapsed_seconds(self) -> float:
        return time.monotonic() - self._started_at

    def remaining_tool_calls(self) -> int:
        return max(0, self.max_tool_calls - self.tool_calls_used)

    def remaining_verify_rounds(self) -> int:
        return max(0, self.max_verify_rounds - self.verify_rounds_used)

    def record_tokens(self, total_tokens: int) -> None:
        self.tokens_used = max(self.tokens_used, total_tokens)

    def can_sample(self) -> bool:
        """Return True if another primary LLM turn may start within all active budgets."""
        if self._stop_reason:
            return False
        if self.model_steps_used >= self.max_model_steps:
            self._stop_reason = "max_model_steps"
            return False
        if self.max_tokens is not None and self.tokens_used >= self.max_tokens:
            self._stop_reason = "max_tokens"
            return False
        if self.deadline_seconds is not None and self.elapsed_seconds() >= self.deadline_seconds:
            self._stop_reason = "deadline_exceeded"
            return False
        return True

    def consume_model_step(self) -> None:
        self.model_steps_used += 1

    def reserve_tool_batch(self, count: int) -> int:
        """Reserve up to `count` tool slots and return how many slots are actually granted."""
        granted = max(0, min(count, self.remaining_tool_calls()))
        self.tool_calls_used += granted
        return granted

    def consume_verify_round(self) -> bool:
        if self.verify_rounds_used >= self.max_verify_rounds:
            return False
        self.verify_rounds_used += 1
        return True

    def record_step_progress(self, *, has_new_material: bool) -> bool:
        """Update stagnation counter; return True if consecutive zero-progress stops the turn."""
        if has_new_material:
            self.stagnant_steps = 0
            return False
        self.stagnant_steps += 1
        if self.stagnant_steps >= self.max_stagnant_steps:
            self._stop_reason = "stagnation_stop"
            return True
        return False

    def stop_reason(self) -> str:
        return self._stop_reason

    def summary_dict(self) -> dict[str, int | float | None]:
        return {
            "max_model_steps": self.max_model_steps,
            "max_tool_calls": self.max_tool_calls,
            "max_papers": self.max_papers,
            "max_verify_rounds": self.max_verify_rounds,
            "max_tokens": self.max_tokens,
        }
