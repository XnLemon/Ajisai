"""QASPER CS full-text evidence QA loader (auto-download official v0.3 dev JSON or built-in sample)."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import httpx
from pydantic import BaseModel, Field

DEFAULT_CACHE_DIR = Path("eval/.cache")
QASPER_DEV_TGZ_URL = "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz"


class QasperCase(BaseModel):
    case_id: str
    paper_id: str
    paper_title: str
    sections: list[tuple[str, list[str]]]
    question: str
    gold_answers: list[str] = Field(default_factory=list)
    gold_evidences: list[str] = Field(default_factory=list)
    gold_sections: list[str] = Field(default_factory=list)


SAMPLE_QASPER_CASES: list[QasperCase] = [
    QasperCase(
        case_id="qasper_sample_01",
        paper_id="2401.00001",
        paper_title="Hierarchical Memory Planning for Scientific Literature Agents",
        sections=[
            (
                "1. Introduction",
                [
                    "Scientific literature reviews require aggregating evidence across multiple full-text papers.",
                    "Static single-pass retrieval often misses nuanced evaluation baselines buried in later sections.",
                ],
            ),
            (
                "3. Method",
                [
                    "Our agent separates episodic working notes from durable atomic paper cards stored per project scope.",
                    "During retrieval, section-aware reranking downweights References and Appendices while boosting Method and Experiments sections.",
                ],
            ),
            (
                "4. Experiments",
                [
                    "We evaluate on 200 multi-paper CS queries measuring Recall@5, task completion rate, and page-level citation verification.",
                    "Compared to flat chunk RAG, section-aware memory indexing improves Recall@5 from 0.64 to 0.86 and reduces prompt tokens by 41%.",
                ],
            ),
            (
                "References",
                [
                    "Lewis et al. 2020. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. Recall@5 benchmark citations.",
                    "Yao et al. 2023. ReAct: Synergizing Reasoning and Acting in Language Models. Prompt tokens baseline.",
                ],
            ),
        ],
        question="By how much does section-aware memory indexing improve Recall@5 and reduce prompt tokens compared to flat chunk RAG?",
        gold_answers=[
            "It improves Recall@5 from 0.64 to 0.86 and reduces prompt tokens by 41%."
        ],
        gold_evidences=[
            "Compared to flat chunk RAG, section-aware memory indexing improves Recall@5 from 0.64 to 0.86 and reduces prompt tokens by 41%."
        ],
        gold_sections=["4. Experiments"],
    ),
    QasperCase(
        case_id="qasper_sample_02",
        paper_id="2402.00002",
        paper_title="Deterministic Anchor Grounding for Academic Citation Verification",
        sections=[
            (
                "Abstract",
                [
                    "We present AnchorCheck, a deterministic provenance layer that maps generated citation IDs to verified PDF page numbers and bounding boxes.",
                ],
            ),
            (
                "2. Architecture",
                [
                    "Each parsed PDF section chunk receives a content-addressed SHA-256 source identifier stored alongside its page range and bounding box.",
                    "At generation time, any citation handle missing from the local anchor index is flagged as unverified instead of silently rendered.",
                ],
            ),
            (
                "5. Results",
                [
                    "On 150 academic synthesis reports, AnchorCheck lowers fabricated page citations from 23.5% to 0.0% while adding less than 4 ms latency.",
                ],
            ),
            (
                "Appendix A Hyperparameters",
                [
                    "We use temperature 0.2, chunk size 1600 characters, and fabricated page citations test seeds 42 and 123.",
                ],
            ),
        ],
        question="What reduction in fabricated page citations and latency overhead does AnchorCheck achieve?",
        gold_answers=[
            "It lowers fabricated page citations from 23.5% to 0.0% with less than 4 ms latency overhead."
        ],
        gold_evidences=[
            "On 150 academic synthesis reports, AnchorCheck lowers fabricated page citations from 23.5% to 0.0% while adding less than 4 ms latency."
        ],
        gold_sections=["5. Results"],
    ),
]


def _extract_qasper_cases(raw_data: dict[str, dict], *, limit: int) -> list[QasperCase]:
    cases: list[QasperCase] = []
    for paper_id, entry in raw_data.items():
        title = str(entry.get("title") or paper_id).strip()
        sections: list[tuple[str, list[str]]] = []
        abstract = str(entry.get("abstract") or "").strip()
        if abstract:
            sections.append(("Abstract", [abstract]))
        for sec in entry.get("full_text") or []:
            sec_name = str(sec.get("section_name") or "Body").strip()
            paras = [str(p).strip() for p in (sec.get("paragraphs") or []) if str(p).strip()]
            if paras:
                sections.append((sec_name, paras))
        if not sections:
            continue

        # Take up to 1 answerable, evidence-bearing question per paper for broad paper coverage
        for qa in entry.get("qas") or []:
            q_text = str(qa.get("question") or "").strip()
            if not q_text:
                continue
            gold_answers: list[str] = []
            gold_evidences: list[str] = []
            for ann in qa.get("answers") or []:
                ans = ann.get("answer") or {}
                if ans.get("unanswerable"):
                    continue
                if ans.get("free_form_answer"):
                    gold_answers.append(str(ans["free_form_answer"]).strip())
                elif ans.get("extractive_spans"):
                    gold_answers.append(" ".join(str(s) for s in ans["extractive_spans"]).strip())
                elif ans.get("yes_no") is not None:
                    gold_answers.append("Yes" if ans["yes_no"] else "No")
                for ev in ans.get("evidence") or []:
                    ev_s = str(ev).strip()
                    if ev_s and not ev_s.startswith("FLOAT SELECTED"):
                        gold_evidences.append(ev_s)
            if not gold_answers or not gold_evidences:
                continue

            # Map gold evidences to their containing section names
            gold_secs: list[str] = []
            for sec_name, paras in sections:
                joined = " ".join(paras)
                if any(ev[:80] in joined for ev in gold_evidences):
                    gold_secs.append(sec_name)

            cases.append(
                QasperCase(
                    case_id=str(qa.get("question_id") or f"qasper_{paper_id}"),
                    paper_id=str(paper_id),
                    paper_title=title,
                    sections=sections,
                    question=q_text,
                    gold_answers=list(dict.fromkeys(gold_answers)),
                    gold_evidences=list(dict.fromkeys(gold_evidences)),
                    gold_sections=list(dict.fromkeys(gold_secs)),
                )
            )
            break

        if len(cases) >= limit:
            break
    return cases


def load_qasper_cases(
    *,
    dataset_path: str | Path | None = None,
    use_sample: bool = False,
    limit: int = 20,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> tuple[list[QasperCase], str]:
    """Load QASPER CS full-text paper QA cases."""
    if use_sample:
        return SAMPLE_QASPER_CASES[:limit], "qasper:builtin-sample"

    if dataset_path is not None:
        path = Path(dataset_path)
        raw = json.loads(path.read_text(encoding="utf-8"))
        return _extract_qasper_cases(raw, limit=limit), f"qasper:local:{path.name}"

    cached = cache_dir / "qasper-dev-v0.3.json"
    if not cached.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        resp = httpx.get(QASPER_DEV_TGZ_URL, follow_redirects=True, timeout=120.0)
        resp.raise_for_status()
        with tarfile.open(fileobj=io.BytesIO(resp.content), mode="r:gz") as tf:
            member = next(
                (m for m in tf.getmembers() if m.name.endswith("qasper-dev-v0.3.json")),
                None,
            )
            if member is None:
                raise RuntimeError("qasper-dev-v0.3.json not found in upstream archive.")
            extracted = tf.extractfile(member)
            assert extracted is not None
            cached.write_bytes(extracted.read())

    raw = json.loads(cached.read_text(encoding="utf-8"))
    return _extract_qasper_cases(raw, limit=limit), "qasper:v0.3-dev"
