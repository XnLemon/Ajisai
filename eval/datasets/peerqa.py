"""PeerQA (NAACL 2025) scientific peer-review QA loader with unanswerable support.

Supports:
- ``--sample`` built-in ML & Geoscience smoke set (2 answerable + 1 unanswerable)
- local ``qa.jsonl`` + ``papers.jsonl`` (or directory containing them)
- auto-download of official ``peerqa-data-v1.0.zip`` into ``eval/.cache/peerqa/``
"""

from __future__ import annotations

import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field

DEFAULT_CACHE_DIR = Path("eval/.cache")
PEERQA_ZIP_URL = (
    "https://tudatalib.ulb.tu-darmstadt.de/bitstream/handle/tudatalib/4467/"
    "peerqa-data-v1.0.zip?sequence=5&isAllowed=y"
)


class PeerQACase(BaseModel):
    case_id: str
    paper_id: str
    paper_title: str
    sections: list[tuple[str, list[str]]]
    question: str
    answerable: bool = True
    gold_answers: list[str] = Field(default_factory=list)
    gold_evidences: list[str] = Field(default_factory=list)
    gold_sections: list[str] = Field(default_factory=list)


SAMPLE_PEERQA_CASES: list[PeerQACase] = [
    PeerQACase(
        case_id="peerqa_sample_01",
        paper_id="openreview/ICLR-2024/peer_ml_01",
        paper_title="Decontextualized Evidence Retrieval for Long Scientific Reviews",
        sections=[
            (
                "Abstract",
                [
                    "We study question answering driven by real peer-review critiques over long scientific manuscripts.",
                    "Prepending section titles to evidence passages significantly narrows the vocabulary gap.",
                ],
            ),
            (
                "3. Method",
                [
                    "Each extracted paragraph is paired with its nearest preceding heading before indexing.",
                    "We evaluate both lexical BM25 and dense retrieval backbones on paragraph-level qrels.",
                ],
            ),
            (
                "4. Experiments",
                [
                    "On 579 peer-review QA pairs, prepending section titles improves paragraph Recall@5 from 0.61 to 0.74.",
                    "The average document length in our evaluation split is approximately 12,000 tokens.",
                ],
            ),
        ],
        question="By how much does prepending section titles improve paragraph Recall@5?",
        answerable=True,
        gold_answers=["It improves paragraph Recall@5 from 0.61 to 0.74."],
        gold_evidences=[
            "On 579 peer-review QA pairs, prepending section titles improves paragraph Recall@5 from 0.61 to 0.74."
        ],
        gold_sections=["4. Experiments"],
    ),
    PeerQACase(
        case_id="peerqa_sample_02",
        paper_id="geoscience/ESSD-2023/peer_geo_02",
        paper_title="Multi-Station Soil Moisture Calibration Across Alpine Catchments",
        sections=[
            (
                "1. Introduction",
                [
                    "Accurate alpine soil moisture monitoring supports snowmelt runoff forecasting and drought tracking.",
                ],
            ),
            (
                "2. Data Collection",
                [
                    "We deployed 42 capacitance probes across three elevation bands between 1,400 m and 2,900 m.",
                    "Measurements were recorded at 30-minute intervals from May 2021 through October 2022.",
                ],
            ),
            (
                "5. Validation",
                [
                    "Site-specific linear calibration reduced root mean square error from 0.089 to 0.041 m3/m3 compared to factory curves.",
                ],
            ),
        ],
        question="How many capacitance probes were deployed and what RMSE did site-specific calibration achieve?",
        answerable=True,
        gold_answers=[
            "42 capacitance probes were deployed, and site-specific calibration achieved an RMSE of 0.041 m3/m3."
        ],
        gold_evidences=[
            "We deployed 42 capacitance probes across three elevation bands between 1,400 m and 2,900 m.",
            "Site-specific linear calibration reduced root mean square error from 0.089 to 0.041 m3/m3 compared to factory curves.",
        ],
        gold_sections=["2. Data Collection", "5. Validation"],
    ),
    PeerQACase(
        case_id="peerqa_sample_03",
        paper_id="openreview/ICLR-2024/peer_ml_03",
        paper_title="Adaptive Sparse Attention for Efficient Document Summarization",
        sections=[
            (
                "1. Introduction",
                [
                    "Long-document summarization suffers from quadratic attention cost in standard transformers.",
                ],
            ),
            (
                "3. Experiments",
                [
                    "We report ROUGE-1, ROUGE-2, and ROUGE-L on GovReport and ArXiv summarization datasets.",
                    "All models were trained on 4 A100 GPUs for 30,000 optimization steps with AdamW.",
                ],
            ),
        ],
        question="What is the BLEU score of the proposed sparse attention model on WMT14 German-English translation?",
        answerable=False,
        gold_answers=[],
        gold_evidences=[],
        gold_sections=[],
    ),
]


def _build_paper_sections(rows: list[dict[str, Any]]) -> tuple[str, list[tuple[str, list[str]]]]:
    """Reconstruct ordered ``(title, [(section_name, [paragraphs...]), ...])`` from PeerQA paper rows."""
    ordered = sorted(
        rows,
        key=lambda r: (int(r.get("idx", 0)), int(r.get("pidx", 0)), int(r.get("sidx", 0))),
    )
    title = ""
    sec_order: list[str] = []
    sec_paras: dict[str, dict[int, list[str]]] = defaultdict(lambda: defaultdict(list))
    pidx_order: dict[str, list[int]] = defaultdict(list)

    for row in ordered:
        content = str(row.get("content") or "").strip()
        if not content:
            continue
        row_type = str(row.get("type") or "").strip().lower()
        if row_type == "title":
            if not title:
                title = content
            continue
        if row_type == "heading":
            continue
        sec_name = str(row.get("last_heading") or "Body").strip() or "Body"
        pidx = int(row.get("pidx", 0))
        if sec_name not in sec_paras:
            sec_order.append(sec_name)
        if pidx not in sec_paras[sec_name]:
            pidx_order[sec_name].append(pidx)
        sec_paras[sec_name][pidx].append(content)

    sections: list[tuple[str, list[str]]] = []
    for sec_name in sec_order:
        paras = [" ".join(sec_paras[sec_name][p]).strip() for p in pidx_order[sec_name]]
        paras = [p for p in paras if p]
        if paras:
            sections.append((sec_name, paras))
    return title, sections


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _extract_peerqa_cases(
    qa_rows: list[dict[str, Any]],
    papers_map: dict[str, list[dict[str, Any]]],
    *,
    aug_map: dict[str, str] | None = None,
    limit: int = 20,
    include_unanswerable: bool = True,
) -> list[PeerQACase]:
    built_papers: dict[str, tuple[str, list[tuple[str, list[str]]]]] = {}
    answerable_cases: list[PeerQACase] = []
    unanswerable_cases: list[PeerQACase] = []

    for row in qa_rows:
        paper_id = str(row.get("paper_id") or "").strip()
        question = str(row.get("question") or "").strip()
        if not paper_id or not question or paper_id not in papers_map:
            continue

        if paper_id not in built_papers:
            parsed_title, sections = _build_paper_sections(papers_map[paper_id])
            if not sections:
                continue
            built_papers[paper_id] = (parsed_title or paper_id, sections)
        title, sections = built_papers[paper_id]

        qid = str(row.get("question_id") or f"peerqa_{paper_id}_{len(answerable_cases) + len(unanswerable_cases)}")
        answerable = bool(row.get("answerable", True))
        if not answerable and not include_unanswerable:
            continue

        if not answerable:
            unanswerable_cases.append(
                PeerQACase(
                    case_id=qid,
                    paper_id=paper_id,
                    paper_title=title,
                    sections=sections,
                    question=question,
                    answerable=False,
                )
            )
            continue

        gold_answers: list[str] = []
        raw_ans = str(row.get("answer_free_form") or "").strip()
        if raw_ans:
            gold_answers.append(raw_ans)
        if aug_map and qid in aug_map and aug_map[qid].strip():
            gold_answers.append(aug_map[qid].strip())

        ev_list = row.get("answer_evidence_sent") or row.get("raw_answer_evidence") or []
        gold_evidences = [str(ev).strip() for ev in ev_list if str(ev).strip()]
        if not gold_evidences:
            continue

        gold_secs: list[str] = []
        for sec_name, paras in sections:
            joined = " ".join(paras)
            if any(ev[:80] in joined for ev in gold_evidences):
                gold_secs.append(sec_name)

        answerable_cases.append(
            PeerQACase(
                case_id=qid,
                paper_id=paper_id,
                paper_title=title,
                sections=sections,
                question=question,
                answerable=True,
                gold_answers=list(dict.fromkeys(gold_answers)),
                gold_evidences=list(dict.fromkeys(gold_evidences)),
                gold_sections=list(dict.fromkeys(gold_secs)),
            )
        )

    if not include_unanswerable:
        return answerable_cases[:limit]

    # Prefer distinct papers first, and interleave answerable + unanswerable so small limits see both.
    def _prioritize_distinct(items: list[PeerQACase]) -> list[PeerQACase]:
        first: list[PeerQACase] = []
        rest: list[PeerQACase] = []
        seen: set[str] = set()
        for item in items:
            if item.paper_id not in seen:
                seen.add(item.paper_id)
                first.append(item)
            else:
                rest.append(item)
        return first + rest

    ans_q = _prioritize_distinct(answerable_cases)
    unans_q = _prioritize_distinct(unanswerable_cases)
    interleaved: list[PeerQACase] = []
    i = 0
    j = 0
    while len(interleaved) < limit and (i < len(ans_q) or j < len(unans_q)):
        # Roughly 2:1 answerable to unanswerable ratio when both are available.
        for _ in range(2):
            if i < len(ans_q) and len(interleaved) < limit:
                interleaved.append(ans_q[i])
                i += 1
        if j < len(unans_q) and len(interleaved) < limit:
            interleaved.append(unans_q[j])
            j += 1
    return interleaved


def _ensure_peerqa_cache(cache_dir: Path) -> Path:
    peerqa_dir = cache_dir / "peerqa"
    qa_file = peerqa_dir / "qa.jsonl"
    papers_file = peerqa_dir / "papers.jsonl"
    if qa_file.exists() and papers_file.exists():
        return peerqa_dir
    peerqa_dir.mkdir(parents=True, exist_ok=True)
    resp = httpx.get(PEERQA_ZIP_URL, follow_redirects=True, timeout=180.0)
    resp.raise_for_status()
    wanted = {"qa.jsonl", "papers.jsonl", "qa-augmented-answers.jsonl"}
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        for member in zf.infolist():
            name = Path(member.filename).name
            if name in wanted and not member.is_dir():
                (peerqa_dir / name).write_bytes(zf.read(member))
    if not qa_file.exists() or not papers_file.exists():
        raise RuntimeError("PeerQA archive missing qa.jsonl or papers.jsonl.")
    return peerqa_dir


def load_peerqa_cases(
    *,
    dataset_path: str | Path | None = None,
    papers_path: str | Path | None = None,
    use_sample: bool = False,
    limit: int = 20,
    include_unanswerable: bool = True,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> tuple[list[PeerQACase], str]:
    """Load PeerQA (NAACL 2025) peer-review QA cases."""
    if use_sample:
        pool = (
            SAMPLE_PEERQA_CASES
            if include_unanswerable
            else [c for c in SAMPLE_PEERQA_CASES if c.answerable]
        )
        return pool[:limit], "peerqa:builtin-sample"

    if dataset_path is not None:
        ds = Path(dataset_path)
        if ds.is_dir():
            qa_file = ds / "qa.jsonl"
            papers_file = Path(papers_path) if papers_path else ds / "papers.jsonl"
            aug_file = ds / "qa-augmented-answers.jsonl"
            source = f"peerqa:local:{ds.name}"
        else:
            qa_file = ds
            papers_file = Path(papers_path) if papers_path else ds.parent / "papers.jsonl"
            aug_file = ds.parent / "qa-augmented-answers.jsonl"
            source = f"peerqa:local:{ds.name}"
    else:
        peerqa_dir = _ensure_peerqa_cache(cache_dir)
        qa_file = peerqa_dir / "qa.jsonl"
        papers_file = peerqa_dir / "papers.jsonl"
        aug_file = peerqa_dir / "qa-augmented-answers.jsonl"
        source = "peerqa:v1.0-UKPLab/PeerQA"

    qa_rows = _load_jsonl(qa_file)
    papers_rows = _load_jsonl(papers_file)
    papers_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in papers_rows:
        pid = str(row.get("paper_id") or "").strip()
        if pid:
            papers_map[pid].append(row)

    aug_map: dict[str, str] = {}
    if aug_file.exists():
        for row in _load_jsonl(aug_file):
            qid = str(row.get("question_id") or "").strip()
            ans = str(row.get("augmented_answer_free_form") or "").strip()
            if qid and ans:
                aug_map[qid] = ans

    cases = _extract_peerqa_cases(
        qa_rows,
        papers_map,
        aug_map=aug_map or None,
        limit=limit,
        include_unanswerable=include_unanswerable,
    )
    return cases, source
