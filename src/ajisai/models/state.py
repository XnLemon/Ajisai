"""Shared Pydantic research-state schemas (kept free of agent/orchestrator imports)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class EvidenceRecord(BaseModel):
    """Tracks one retrieved anchor's lifecycle status across planning/replan rounds."""

    source_id: str
    status: Literal["candidate", "accepted", "rejected"] = "candidate"
    support_type: Literal["direct", "indirect", "contradiction"] = "indirect"
    round_added: int = 1
    aspect_id: str | None = None
    doc_id: str = ""
    section_path: str = ""
    page_start: int | None = None
    quote: str = ""
    qualifier: str = ""
    source_tool: str = ""


class ResearchAspect(BaseModel):
    """Represents one sub-question or research dimension tracked across rounds."""

    aspect_id: str
    question: str
    status: Literal["pending", "partial", "supported", "conflicting"] = "pending"
    evidence_ids: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)


class RoundMetrics(BaseModel):
    """Auditable per-round progress metrics used for marginal-gain termination."""

    round_index: int
    new_papers: int = 0
    new_evidence: int = 0
    duplicate_ratio: float = 0.0
    coverage_gain: float = 0.0
    replan_accepted: bool | None = None


class MemoryPolicy(BaseModel):
    """Controls when scoped long-term memory participates in planning, retrieval, generation, and persistence."""

    scenario: Literal[
        "single_paper_first_turn",
        "workspace_followup",
        "multi_paper_research",
    ] = "multi_paper_research"
    use_for_planning: bool = True
    use_for_retrieval: bool = True
    use_for_generation: bool = True
    persist_findings: bool = True


class RetrievalPolicy(BaseModel):
    """Adaptive retrieval configuration selected per task complexity."""

    profile: Literal["single_paper_qa", "multi_paper_synthesis"] = "single_paper_qa"
    top_k: int = 5
    pool_k: int = 10
    max_preview_chars: int = 1400
    expand_queries: bool = True
    rerank: bool = True
    retrieval_prior_guard: bool = True
    evidence_replan: bool = True
    replan_acceptance_gate: bool = True
    extract_evidence: bool = False


class ResearchState(BaseModel):
    """Unified state object maintained deterministically across the agent research loop."""

    objective: str
    aspects: list[ResearchAspect] = Field(default_factory=list)
    evidence: list[EvidenceRecord] = Field(default_factory=list)
    unresolved_questions: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    executed_queries: list[str] = Field(default_factory=list)
    visited_papers: list[str] = Field(default_factory=list)
    round_metrics: list[RoundMetrics] = Field(default_factory=list)
    memory_policy: MemoryPolicy | None = None
    retrieval_policy: RetrievalPolicy | None = None
    stop_reason: str = ""
    ranked_source_ids: list[str] = Field(default_factory=list)
    evidence_replan_accepted: bool | None = None
    evidence_fallback: bool = False
    visible_source_ids: list[str] = Field(default_factory=list)
    scope_version: int = 1
    compaction_count: int = 0
    allowed_paper_ids: list[str] | None = None

    @classmethod
    def from_plan(cls, plan: Any) -> ResearchState:
        """Initialize research aspects deterministically from a ResearchPlan-like object."""
        aspects: list[ResearchAspect] = []
        subtasks = getattr(plan, "subtasks", None) or []
        for idx, st in enumerate(subtasks, start=1):
            goal = str(getattr(st, "goal", "") or "").strip()
            if not goal:
                continue
            aid = str(getattr(st, "subtask_id", "") or f"aspect_{idx}")
            aspects.append(ResearchAspect(aspect_id=aid, question=goal))

        if not aspects:
            gaps = getattr(plan, "draft_gaps_hypothesized", None) or []
            for idx, gap in enumerate(gaps, start=1):
                cleaned = str(gap).strip()
                if cleaned:
                    aspects.append(ResearchAspect(aspect_id=f"gap_{idx}", question=cleaned))

        objective = str(getattr(plan, "objective", "") or "").strip()
        if not aspects and objective:
            aspects.append(ResearchAspect(aspect_id="main", question=objective))

        return cls(objective=objective, aspects=aspects)

    def _evidence_map(self) -> dict[str, EvidenceRecord]:
        return {rec.source_id: rec for rec in self.evidence}

    def record_query(self, query: str) -> None:
        cleaned = query.strip()
        if cleaned and cleaned not in self.executed_queries:
            self.executed_queries.append(cleaned)

    def record_papers(self, paper_ids: list[str]) -> None:
        for pid in paper_ids:
            if pid and pid not in self.visited_papers:
                self.visited_papers.append(pid)

    def register_candidates(
        self,
        source_ids: list[str],
        *,
        round_idx: int,
        aspect_id: str | None = None,
    ) -> tuple[int, float]:
        """Register retrieved anchors as `candidate` and return `(new_count, duplicate_ratio)`."""
        unique_ids = list(dict.fromkeys(sid for sid in source_ids if sid))
        if not unique_ids:
            return 0, 0.0
        existing = self._evidence_map()
        new_count = 0
        for sid in unique_ids:
            if sid in existing:
                continue
            rec = EvidenceRecord(
                source_id=sid,
                status="candidate",
                round_added=round_idx,
                aspect_id=aspect_id,
            )
            self.evidence.append(rec)
            existing[sid] = rec
            new_count += 1
        duplicate_ratio = round(1.0 - (new_count / len(unique_ids)), 4)
        return new_count, duplicate_ratio

    def promote_accepted(
        self,
        source_ids: list[str],
        *,
        round_idx: int,
        support_type: Literal["direct", "indirect", "contradiction"] = "direct",
    ) -> None:
        """Promote selected anchors to `accepted` status (adding any unseen IDs first)."""
        existing = self._evidence_map()
        for sid in dict.fromkeys(s for s in source_ids if s):
            rec = existing.get(sid)
            if rec is None:
                rec = EvidenceRecord(
                    source_id=sid,
                    status="accepted",
                    support_type=support_type,
                    round_added=round_idx,
                )
                self.evidence.append(rec)
                existing[sid] = rec
            else:
                rec.status = "accepted"
                rec.support_type = support_type

    def apply_replan_decision(
        self,
        round1_ids: list[str],
        proposed_ids: list[str],
        *,
        accepted: bool,
        round_idx: int = 2,
    ) -> list[str]:
        """Commit an accepted replan proposal or reject it while preserving round-1 evidence."""
        r1_unique = list(dict.fromkeys(s for s in round1_ids if s))
        prop_unique = list(dict.fromkeys(s for s in proposed_ids if s))
        existing = self._evidence_map()

        if accepted:
            prop_set = set(prop_unique)
            for sid in r1_unique:
                if sid not in prop_set and sid in existing:
                    existing[sid].status = "rejected"
            self.promote_accepted(prop_unique, round_idx=round_idx, support_type="direct")
            return prop_unique

        r1_set = set(r1_unique)
        for sid in prop_unique:
            if sid not in r1_set:
                rec = existing.get(sid)
                if rec is None:
                    rec = EvidenceRecord(
                        source_id=sid,
                        status="rejected",
                        round_added=round_idx,
                    )
                    self.evidence.append(rec)
                    existing[sid] = rec
                else:
                    rec.status = "rejected"
        self.promote_accepted(r1_unique, round_idx=round_idx, support_type="direct")
        return r1_unique

    def record_evidence_selection(
        self, ranked: list[str], records: list[EvidenceRecord], accepted: bool | None
    ) -> None:
        """Merge the final selection without attributing rejected passages to subtasks."""
        self.ranked_source_ids = ranked
        self.evidence_replan_accepted = accepted
        existing = self._evidence_map()
        for record in records:
            prior = existing.get(record.source_id)
            if prior is None:
                self.evidence.append(record)
            elif record.status != "candidate":
                prior.status = record.status
                prior.support_type = record.support_type
        rejected = {r.source_id for r in records if r.status == "rejected"}
        for aspect in self.aspects:
            if rejected.intersection(aspect.evidence_ids):
                aspect.evidence_ids = [sid for sid in aspect.evidence_ids if sid not in rejected]
                aspect.status = "partial" if aspect.evidence_ids else "pending"
                aspect.missing_information = [aspect.question]

    def record_evaluation_round(
        self,
        *,
        round_index: int,
        new_papers: int,
        new_evidence: int,
        duplicate_ratio: float,
        coverage_score: float,
        status: str,
        missing_aspects: list[str],
        conflicts_detected: list[str],
        accepted_evidence_ids: list[str] | None = None,
        aspect_sources: dict[str, list[str]] | None = None,
        replan_accepted: bool | None = None,
    ) -> RoundMetrics:
        """Update unresolved gaps, aspect states, and append auditable RoundMetrics."""
        self.unresolved_questions = [m.strip() for m in missing_aspects if m.strip()]
        self.contradictions = [c.strip() for c in conflicts_detected if c.strip()]

        prev_coverage = sum(rm.coverage_gain for rm in self.round_metrics)
        coverage_gain = round(coverage_score - prev_coverage, 4)

        allowed = set(accepted_evidence_ids or [])
        for aspect in self.aspects:
            ids = (aspect_sources or {}).get(aspect.aspect_id, [])
            verified = [sid for sid in ids if sid in allowed]
            if verified:
                aspect.evidence_ids = list(dict.fromkeys([*aspect.evidence_ids, *verified]))
                aspect.status = "supported" if status == "sufficient" else "partial"
                aspect.missing_information = []
            elif not aspect.evidence_ids:
                aspect.status = "pending"
                aspect.missing_information = [aspect.question]

        rm = RoundMetrics(
            round_index=round_index,
            new_papers=new_papers,
            new_evidence=new_evidence,
            duplicate_ratio=round(duplicate_ratio, 4),
            coverage_gain=coverage_gain,
            replan_accepted=replan_accepted,
        )
        self.round_metrics.append(rm)
        return rm

    def should_stop_on_marginal_gain(self) -> str | None:
        """Return a stop reason if a replan round yielded zero new papers and zero new evidence."""
        if not self.round_metrics:
            return None
        latest = self.round_metrics[-1]
        if latest.round_index <= 1:
            return None
        if latest.new_papers == 0 and latest.new_evidence == 0:
            self.stop_reason = "no_marginal_gain"
            return self.stop_reason
        if latest.duplicate_ratio >= 1.0 and latest.new_papers == 0:
            self.stop_reason = "duplicate_saturation"
            return self.stop_reason
        return None
