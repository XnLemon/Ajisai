"""Objective retrieval, attribution, and ALCE citation-grounding metrics."""

from __future__ import annotations

import re
from collections import Counter

from ajisai.models.domain import PaperRecord, ResolvedCitation, SourceAnchor
from ajisai.providers.base import ChatMessage, LLMProvider
from eval.schemas import (
    ALCEJudgeOutput,
    ALCEScores,
    ArmName,
    ArmSummary,
    CaseResult,
    ReferenceAlignmentOutput,
    RubricJudgeOutput,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]")
_ARXIV_RE = re.compile(r"([0-9]{4}\.[0-9]{4,5})")
_DOI_RE = re.compile(r"(10\.\d{4,9}/[-._;()/:a-zA-Z0-9]+)", re.IGNORECASE)


def normalize_tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def token_f1(prediction: str, reference: str) -> float:
    """Standard SQuAD / QASPER bag-of-tokens F1."""
    pred_toks = normalize_tokens(prediction)
    ref_toks = normalize_tokens(reference)
    if not pred_toks or not ref_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(ref_toks)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    prec = overlap / len(pred_toks)
    rec = overlap / len(ref_toks)
    return round(2 * prec * rec / (prec + rec), 4)


def best_token_f1(prediction: str, references: list[str]) -> float:
    if not references:
        return 0.0
    return max(token_f1(prediction, ref) for ref in references)


def paper_matches_target(
    candidate: PaperRecord,
    *,
    target_title: str,
    target_url: str = "",
) -> bool:
    """Check whether a retrieved PaperRecord matches a CiteME ground-truth target paper."""
    # 1. Exact arXiv ID or DOI match from target URL
    if target_url:
        m_arxiv = _ARXIV_RE.search(target_url)
        if m_arxiv and candidate.arxiv_id and candidate.arxiv_id.startswith(m_arxiv.group(1)):
            return True
        m_doi = _DOI_RE.search(target_url)
        if m_doi and candidate.doi and candidate.doi.lower() == m_doi.group(1).lower():
            return True

    # 2. High lexical title overlap (handles punctuation / subtitle differences)
    cand_toks = set(normalize_tokens(candidate.title))
    targ_toks = set(normalize_tokens(target_title))
    if not cand_toks or not targ_toks:
        return False
    if cand_toks == targ_toks:
        return True
    overlap = len(cand_toks & targ_toks)
    jaccard = overlap / len(cand_toks | targ_toks)
    containment = overlap / min(len(cand_toks), len(targ_toks))
    return jaccard >= 0.72 or (len(targ_toks) >= 4 and containment >= 0.88)


def recall_at_k_and_mrr(
    candidates: list[PaperRecord],
    *,
    target_title: str,
    target_url: str = "",
    ks: tuple[int, ...] = (1, 3, 5),
) -> dict[str, float]:
    """Compute Recall@K (hit@K for single gold target) and MRR."""
    first_hit_rank: int | None = None
    for idx, paper in enumerate(candidates, start=1):
        if paper_matches_target(paper, target_title=target_title, target_url=target_url):
            first_hit_rank = idx
            break
    out: dict[str, float] = {}
    for k in ks:
        out[f"recall@{k}"] = 1.0 if (first_hit_rank is not None and first_hit_rank <= k) else 0.0
    out["mrr"] = round(1.0 / first_hit_rank, 4) if first_hit_rank is not None else 0.0
    return out


def evidence_passage_matches(anchor_text: str, gold_evidence: str) -> bool:
    """Determine whether a retrieved chunk covers a QASPER gold evidence paragraph."""
    if not anchor_text.strip() or not gold_evidence.strip():
        return False
    a_norm = " ".join(normalize_tokens(anchor_text))
    g_norm = " ".join(normalize_tokens(gold_evidence))
    if not a_norm or not g_norm:
        return False
    if g_norm in a_norm or a_norm in g_norm:
        return True
    a_set = set(a_norm.split())
    g_set = set(g_norm.split())
    containment = len(a_set & g_set) / max(1, min(len(a_set), len(g_set)))
    return containment >= 0.55 or token_f1(anchor_text, gold_evidence) >= 0.45


def evidence_recall_at_k(
    anchors: list[SourceAnchor],
    gold_evidences: list[str],
    *,
    ks: tuple[int, ...] = (1, 3, 5),
) -> dict[str, float]:
    """Compute evidence Recall@K over QASPER gold evidence paragraphs."""
    valid_gold = [g for g in gold_evidences if g and g.strip() and not g.startswith("FLOAT SELECTED")]
    if not valid_gold:
        return {f"recall@{k}": 1.0 for k in ks}

    scores: dict[str, float] = {}
    for k in ks:
        top_k = anchors[:k]
        matched = sum(
            1
            for g in valid_gold
            if any(evidence_passage_matches(a.text, g) for a in top_k)
        )
        scores[f"recall@{k}"] = round(matched / len(valid_gold), 4)
    return scores


def evidence_ranking_scores(
    anchors: list[SourceAnchor], gold_evidences: list[str]
) -> dict[str, float]:
    """Score first-hit rank separately from paragraph coverage at a fixed depth of five."""
    gold = [g for g in gold_evidences if g.strip() and not g.startswith("FLOAT SELECTED")]
    if not gold:
        return {}
    rank = next(
        (i for i, a in enumerate(anchors[:5], 1)
         if any(evidence_passage_matches(a.text, g) for g in gold)),
        None,
    )
    return {"hit@1": float(rank == 1), "mrr@5": round(1 / rank, 4) if rank else 0.0}


async def evaluate_alce_grounding(
    *,
    llm: LLMProvider | None,
    report_text: str,
    citations: list[ResolvedCitation],
    anchors: list[SourceAnchor],
) -> ALCEScores:
    """Compute ALCE-style Citation Precision, Citation Recall, and Anchor Verification Rate.

    - Anchor Verification Rate is deterministic (verified / total citations).
    - Citation Precision & Recall use LLM NLI entailment when `llm` is provided,
      using lexical checks only when no judge or no evidence is available.
    """
    total_cit = len(citations)
    verified_cit = sum(1 for c in citations if c.verified)
    verification_rate = round(verified_cit / total_cit, 4) if total_cit > 0 else 0.0

    if not report_text.strip():
        return ALCEScores(anchor_verification_rate=verification_rate)

    verified_anchor_map = {a.source_id: a for a in anchors}
    if llm is not None and verified_anchor_map:
        prioritized: list[SourceAnchor] = []
        seen_sids: set[str] = set()
        for c in citations:
            if c.verified and c.source_id in verified_anchor_map and c.source_id not in seen_sids:
                prioritized.append(verified_anchor_map[c.source_id])
                seen_sids.add(c.source_id)
        for sid, anchor in verified_anchor_map.items():
            if sid not in seen_sids:
                prioritized.append(anchor)
                seen_sids.add(sid)
        evidence_lines = [
            f"[{a.source_id}] ({a.doc_title}, §{a.section_path}, p.{a.page_start}): {a.text[:600]}"
            for a in prioritized[:14]
        ]
        verdict = await llm.structured_output(
            [
                ChatMessage(
                    role="system",
                    content=(
                        "You are a strict ALCE citation attribution evaluator. "
                        "Extract up to 8 key factual claims from the generated report. "
                        "For each claim, check whether it includes an explicit citation (`has_citation`) "
                        "and whether the provided verbatim source anchors genuinely entail/support the claim "
                        "(`supported_by_anchors`). Never mark a claim supported if it contradicts or goes beyond the anchors."
                    ),
                ),
                ChatMessage(
                    role="user",
                    content=(
                        f"Generated Report:\n{report_text[:4000]}\n\n"
                        f"Verified Source Anchors:\n" + "\n\n".join(evidence_lines)
                    ),
                ),
            ],
            ALCEJudgeOutput,
            temperature=0.0,
        )
        claims = verdict.claims
        total_claims = len(claims)
        cited_claims = sum(1 for c in claims if c.has_citation)
        supported_cited = sum(
            1 for c in claims if c.has_citation and c.supported_by_anchors
        )
        precision = round(supported_cited / cited_claims, 4) if cited_claims > 0 else 0.0
        recall = round(supported_cited / total_claims, 4) if total_claims > 0 else 0.0
        return ALCEScores(
            total_claims=total_claims,
            cited_claims=cited_claims,
            supported_claims=supported_cited,
            citation_precision=precision,
            citation_recall=recall,
            anchor_verification_rate=verification_rate,
        )

    # Deterministic fallback (offline / non-LLM mode)
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[。！？.!?])\s+|\n+", report_text)
        if len(s.strip()) >= 20
    ][:12]
    total_claims = len(sentences)
    if total_claims == 0:
        return ALCEScores(anchor_verification_rate=verification_rate)

    anchor_texts = [a.text for a in anchors]
    cited = 0
    supported = 0
    for sent in sentences:
        has_cite = ("[" in sent and "]" in sent) or ("§" in sent) or ("p." in sent)
        if has_cite:
            cited += 1
            if any(token_f1(sent, txt) >= 0.12 for txt in anchor_texts) and verification_rate > 0:
                supported += 1

    return ALCEScores(
        total_claims=total_claims,
        cited_claims=cited,
        supported_claims=supported,
        citation_precision=round(supported / cited, 4) if cited > 0 else 0.0,
        citation_recall=round(supported / total_claims, 4),
        anchor_verification_rate=verification_rate,
    )


def compute_unanswerable_metrics(results: list[tuple[bool, bool]]) -> dict[str, float]:
    """Compute answerability accuracy and unanswerable precision/recall/F1.

    Each entry is ``(gold_unanswerable, pred_unanswerable)``.
    """
    if not results:
        return {}
    tp = sum(1 for g, p in results if g and p)
    fp = sum(1 for g, p in results if not g and p)
    fn = sum(1 for g, p in results if g and not p)
    correct = sum(1 for g, p in results if g == p)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "answerability_accuracy": round(correct / len(results), 4),
        "unanswerable_precision": round(prec, 4),
        "unanswerable_recall": round(rec, 4),
        "unanswerable_f1": round(f1, 4),
    }


async def evaluate_rubric_coverage(
    *,
    llm: LLMProvider | None,
    question: str,
    report_text: str,
    rubrics: list[tuple[str, float]],
) -> tuple[float, list[dict[str, object]]]:
    """Score weighted ScholarQA-CS rubric coverage across expert criteria."""
    clean_rubrics = [(c.strip(), max(0.0, float(w))) for c, w in rubrics if c.strip()]
    if not clean_rubrics:
        return 0.0, []
    total_w = sum(w for _, w in clean_rubrics) or float(len(clean_rubrics))

    if llm is not None and report_text.strip():
        rubric_block = "\n".join(
            f"{idx}. (weight={w:.3f}) {crit}"
            for idx, (crit, w) in enumerate(clean_rubrics, start=1)
        )
        verdict = await llm.structured_output(
            [
                ChatMessage(
                    role="system",
                    content=(
                        "You are an expert rubric evaluator for scientific literature synthesis. "
                        "Evaluate each numbered criterion in order and return exactly one check per criterion "
                        "with `covered` (bool), `score` in [0.0, 1.0], and a concise `reason`."
                    ),
                ),
                ChatMessage(
                    role="user",
                    content=(
                        f"Question:\n{question}\n\n"
                        f"Generated Report:\n{report_text[:4500]}\n\n"
                        f"Criteria:\n{rubric_block}"
                    ),
                ),
            ],
            RubricJudgeOutput,
            temperature=0.0,
        )
        details: list[dict[str, object]] = []
        weighted_sum = 0.0
        for idx, (crit, w) in enumerate(clean_rubrics):
            chk = verdict.checks[idx] if idx < len(verdict.checks) else None
            raw_score = chk.score if chk is not None else 0.0
            score = max(0.0, min(1.0, float(raw_score)))
            covered = bool(chk.covered) if chk is not None else score >= 0.5
            weight = w if sum(x[1] for x in clean_rubrics) > 0 else 1.0
            weighted_sum += weight * score
            details.append(
                {
                    "criterion": crit,
                    "weight": w,
                    "covered": covered,
                    "score": round(score, 4),
                    "reason": chk.reason if chk is not None else "",
                }
            )
        return round(weighted_sum / total_w, 4), details

    # Deterministic lexical fallback when no judge LLM is available.
    report_toks = set(normalize_tokens(report_text))
    details = []
    weighted_sum = 0.0
    for crit, w in clean_rubrics:
        crit_toks = set(normalize_tokens(crit))
        ratio = (len(report_toks & crit_toks) / len(crit_toks)) if crit_toks else 0.0
        score = 1.0 if ratio >= 0.25 else min(1.0, ratio / 0.25)
        weight = w if sum(x[1] for x in clean_rubrics) > 0 else 1.0
        weighted_sum += weight * score
        details.append(
            {
                "criterion": crit,
                "weight": w,
                "covered": score >= 0.5,
                "score": round(score, 4),
                "reason": "lexical_fallback",
            }
        )
    return round(weighted_sum / total_w, 4), details


async def evaluate_reference_alignment(
    *,
    llm: LLMProvider | None,
    question: str,
    report_text: str,
    reference_answer: str,
    reference_citations: list[str] | None = None,
) -> dict[str, float]:
    """Compare a generated literature synthesis against an expert reference answer."""
    ref = reference_answer.strip()
    if not ref:
        return {}
    if not report_text.strip():
        return {
            "reference_coverage": 0.0,
            "reference_consistency": 0.0,
            "reference_citation_support": 0.0,
            "reference_alignment": 0.0,
        }

    if llm is not None:
        cit_block = (
            "\n".join(f"- {c}" for c in reference_citations[:12])
            if reference_citations
            else "(none provided)"
        )
        verdict = await llm.structured_output(
            [
                ChatMessage(
                    role="system",
                    content=(
                        "Evaluate how well the generated scientific synthesis aligns with the expert "
                        "reference answer across three [0.0, 1.0] dimensions: "
                        "`coverage` (key points covered), `factual_consistency` (no contradictions or "
                        "unsupported extrapolations), and `citation_support` (inline citations back key claims)."
                    ),
                ),
                ChatMessage(
                    role="user",
                    content=(
                        f"Question:\n{question}\n\n"
                        f"Expert Reference Answer:\n{ref[:3500]}\n\n"
                        f"Reference Source Titles:\n{cit_block}\n\n"
                        f"Generated Report:\n{report_text[:4500]}"
                    ),
                ),
            ],
            ReferenceAlignmentOutput,
            temperature=0.0,
        )
        cov = round(max(0.0, min(1.0, verdict.coverage)), 4)
        cons = round(max(0.0, min(1.0, verdict.factual_consistency)), 4)
        cit = round(max(0.0, min(1.0, verdict.citation_support)), 4)
        return {
            "reference_coverage": cov,
            "reference_consistency": cons,
            "reference_citation_support": cit,
            "reference_alignment": round((cov + cons + cit) / 3.0, 4),
        }

    f1 = token_f1(report_text, ref)
    return {
        "reference_coverage": f1,
        "reference_consistency": f1,
        "reference_citation_support": f1,
        "reference_alignment": f1,
    }


def summarize_arm(arm: ArmName, results: list[CaseResult]) -> ArmSummary:
    """Aggregate CaseResults for one arm into mean summary metrics."""
    if not results:
        return ArmSummary(arm=arm)
    n = len(results)
    completed = sum(1 for r in results if r.completed)
    total_tools = sum(r.tool_calls for r in results)
    ok_tools = sum(r.successful_tool_calls for r in results)

    metric_keys = sorted({k for r in results for k in r.metrics})
    avg_metrics: dict[str, float] = {}
    for k in metric_keys:
        vals = [r.metrics[k] for r in results if k in r.metrics]
        avg_metrics[k] = round(sum(vals) / len(vals), 4) if vals else 0.0

    return ArmSummary(
        arm=arm,
        case_count=n,
        completion_rate=round(completed / n, 4),
        tool_accuracy=round(ok_tools / total_tools, 4) if total_tools > 0 else 0.0,
        avg_duration_ms=round(sum(r.duration_ms for r in results) / n, 1),
        avg_replan_count=round(sum(r.replan_count for r in results) / n, 3),
        metrics=avg_metrics,
    )
