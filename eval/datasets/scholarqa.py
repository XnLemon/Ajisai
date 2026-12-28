"""ScholarQA-CS dataset loader (auto-download official GitHub JSONL or built-in CS sample)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
from pydantic import BaseModel, Field

DEFAULT_CACHE_DIR = Path("eval/.cache")
SCHOLARQA_CS_URL = (
    "https://raw.githubusercontent.com/AkariAsai/ScholarQABench/main/"
    "data/scholarqa_cs/qa_metadata_all.jsonl"
)


class ScholarQACase(BaseModel):
    case_id: str
    question: str
    key_ingredients: list[str] = Field(default_factory=list)
    reference_answer: str = ""


SAMPLE_SCHOLARQA_CASES: list[ScholarQACase] = [
    ScholarQACase(
        case_id="scholarqa_sample_01",
        question=(
            "Compare autonomous planning architectures for LLM-based scientific literature review "
            "agents with traditional single-pass RAG systems, focusing on retrieval strategy, "
            "evaluation benchmarks, and citation grounding."
        ),
    ),
    ScholarQACase(
        case_id="scholarqa_sample_02",
        question=(
            "How do hierarchical and scoped long-term memory architectures improve multi-session "
            "consistency and token efficiency in long-horizon LLM agents compared to flat context retrieval?"
        ),
    ),
    ScholarQACase(
        case_id="scholarqa_sample_03",
        question=(
            "What methods and benchmarks exist for evaluating citation faithfulness and verifiable "
            "source attribution in retrieval-augmented scientific question answering?"
        ),
    ),
]


def _parse_jsonl(path: Path, *, limit: int) -> list[ScholarQACase]:
    cases: list[ScholarQACase] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            question = str(row.get("question") or "").strip()
            if not question:
                continue
            src_answers = row.get("src_answers") or {}
            ref_answer = ""
            if isinstance(src_answers, dict) and src_answers:
                ref_answer = str(next(iter(src_answers.values())))[:3000]
            cases.append(
                ScholarQACase(
                    case_id=f"scholarqa_cs_{row.get('idx', idx)}",
                    question=question,
                    key_ingredients=[str(x) for x in (row.get("key_ingredients") or [])],
                    reference_answer=ref_answer,
                )
            )
            if len(cases) >= limit:
                break
    return cases


def load_scholarqa_cases(
    *,
    dataset_path: str | Path | None = None,
    use_sample: bool = False,
    limit: int = 15,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> tuple[list[ScholarQACase], str]:
    """Load ScholarQA-CS research synthesis questions."""
    if use_sample:
        return SAMPLE_SCHOLARQA_CASES[:limit], "scholarqa-cs:builtin-sample"

    if dataset_path is not None:
        path = Path(dataset_path)
        return _parse_jsonl(path, limit=limit), f"scholarqa-cs:local:{path.name}"

    cached = cache_dir / "scholarqa_cs_qa_metadata_all.jsonl"
    if not cached.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        resp = httpx.get(SCHOLARQA_CS_URL, follow_redirects=True, timeout=60.0)
        resp.raise_for_status()
        cached.write_bytes(resp.content)

    return _parse_jsonl(cached, limit=limit), "scholarqa-cs:AkariAsai/ScholarQABench"
