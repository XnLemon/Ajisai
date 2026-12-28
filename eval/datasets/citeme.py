"""CiteME dataset loader (local CSV/JSONL, HuggingFace gated CSV via HF_TOKEN, or built-in CS sample)."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import httpx
from pydantic import BaseModel

DEFAULT_CACHE_DIR = Path("eval/.cache")
HF_CITEME_CSV_URL = "https://huggingface.co/datasets/bethgelab/CiteME/resolve/main/DATASET.csv"


class CiteMECase(BaseModel):
    case_id: str
    excerpt: str
    target_paper_title: str
    target_paper_url: str = ""
    source_paper_title: str = ""
    year: int | None = None


SAMPLE_CITEME_CASES: list[CiteMECase] = [
    CiteMECase(
        case_id="citeme_sample_01",
        excerpt=(
            "To overcome static single-pass retrieval limitations, interleaved reasoning and acting "
            "trajectories allow language models to generate verbal reasoning traces alongside "
            "external API tool calls to dynamically gather missing facts [CITATION]."
        ),
        target_paper_title="ReAct: Synergizing Reasoning and Acting in Language Models",
        target_paper_url="https://arxiv.org/abs/2210.03629",
        source_paper_title="Ajisai Curated CS Sample",
        year=2023,
    ),
    CiteMECase(
        case_id="citeme_sample_02",
        excerpt=(
            "For scientific literature synthesis, full-text retrieval agents that score passage "
            "relevance before answer generation achieve expert-level accuracy on the LitQA "
            "benchmark requiring cross-paper synthesis [CITATION]."
        ),
        target_paper_title="PaperQA: Retrieval-Augmented Generative Agent for Scientific Research",
        target_paper_url="https://arxiv.org/abs/2312.07559",
        source_paper_title="Ajisai Curated CS Sample",
        year=2024,
    ),
    CiteMECase(
        case_id="citeme_sample_03",
        excerpt=(
            "Automatic evaluation of language model citations measures fluency, correctness, and "
            "citation precision and recall using NLI entailment checks over retrieved passages "
            "across ELI5, ASQA, and QAMPARI [CITATION]."
        ),
        target_paper_title="Enabling Large Language Models to Generate Text with Citations",
        target_paper_url="https://arxiv.org/abs/2305.14627",
        source_paper_title="Ajisai Curated CS Sample",
        year=2023,
    ),
    CiteMECase(
        case_id="citeme_sample_04",
        excerpt=(
            "Rather than relying on purely parametric memory, combining dense passage retrieval "
            "with sequence-to-sequence generation improves factual specificity on knowledge-intensive "
            "NLP tasks [CITATION]."
        ),
        target_paper_title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        target_paper_url="https://arxiv.org/abs/2005.11401",
        source_paper_title="Ajisai Curated CS Sample",
        year=2020,
    ),
    CiteMECase(
        case_id="citeme_sample_05",
        excerpt=(
            "Self-supervised API filtering lets language models teach themselves when and how to "
            "invoke external calculators, search engines, and translation tools without human "
            "annotations [CITATION]."
        ),
        target_paper_title="Toolformer: Language Models Can Teach Themselves to Use Tools",
        target_paper_url="https://arxiv.org/abs/2302.04761",
        source_paper_title="Ajisai Curated CS Sample",
        year=2023,
    ),
]


def _parse_csv(path: Path, *, split: str = "test", limit: int | None = None) -> list[CiteMECase]:
    cases: list[CiteMECase] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, start=1):
            row_split = (row.get("split") or "").strip().lower()
            if split and row_split and row_split != split.lower():
                continue
            excerpt = (row.get("excerpt") or "").strip()
            target_title = (row.get("target_paper_title") or "").strip()
            if not excerpt or not target_title:
                continue
            year_raw = (row.get("year") or "").strip()
            year = int(year_raw) if year_raw.isdigit() else None
            cases.append(
                CiteMECase(
                    case_id=f"citeme_{idx:04d}",
                    excerpt=excerpt,
                    target_paper_title=target_title,
                    target_paper_url=(row.get("target_paper_url") or "").strip(),
                    source_paper_title=(row.get("source_paper_title") or "").strip(),
                    year=year,
                )
            )
            if limit is not None and len(cases) >= limit:
                break
    return cases


def _parse_jsonl(path: Path, *, limit: int | None = None) -> list[CiteMECase]:
    cases: list[CiteMECase] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            cases.append(
                CiteMECase(
                    case_id=str(row.get("case_id") or f"citeme_{idx:04d}"),
                    excerpt=str(row["excerpt"]),
                    target_paper_title=str(row["target_paper_title"]),
                    target_paper_url=str(row.get("target_paper_url") or ""),
                    source_paper_title=str(row.get("source_paper_title") or ""),
                    year=row.get("year"),
                )
            )
            if limit is not None and len(cases) >= limit:
                break
    return cases


def load_citeme_cases(
    *,
    dataset_path: str | Path | None = None,
    use_sample: bool = False,
    split: str = "test",
    limit: int = 30,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> tuple[list[CiteMECase], str]:
    """Load CiteME cases from local file, HuggingFace (with HF_TOKEN), or built-in sample."""
    if use_sample:
        return SAMPLE_CITEME_CASES[:limit], "citeme:builtin-sample"

    if dataset_path is not None:
        path = Path(dataset_path)
        if not path.exists():
            raise FileNotFoundError(f"CiteME dataset file not found: {path}")
        if path.suffix.lower() == ".jsonl":
            return _parse_jsonl(path, limit=limit), f"citeme:local:{path.name}"
        return _parse_csv(path, split=split, limit=limit), f"citeme:local:{path.name}"

    cached = cache_dir / "citeme_DATASET.csv"
    if cached.exists():
        return _parse_csv(cached, split=split, limit=limit), f"citeme:cache:{cached.name}"

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if hf_token:
        cache_dir.mkdir(parents=True, exist_ok=True)
        resp = httpx.get(
            HF_CITEME_CSV_URL,
            headers={"Authorization": f"Bearer {hf_token}"},
            follow_redirects=True,
            timeout=60.0,
        )
        resp.raise_for_status()
        cached.write_bytes(resp.content)
        return _parse_csv(cached, split=split, limit=limit), "citeme:huggingface:bethgelab/CiteME"

    raise RuntimeError(
        "bethgelab/CiteME is gated on HuggingFace (CC-BY-4.0). Either:\n"
        "  1) Accept the license at https://huggingface.co/datasets/bethgelab/CiteME and set HF_TOKEN, or\n"
        "  2) Download DATASET.csv and pass `--dataset path/to/DATASET.csv`, or\n"
        "  3) Pass `--sample` to run the built-in curated CS sample."
    )
