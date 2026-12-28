"""ScholarQA-CS (weighted rubrics) and ScholarQA-Multi (cross-domain references) loaders."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import httpx
from pydantic import BaseModel, Field

from eval.schemas import ScholarQASubset

DEFAULT_CACHE_DIR = Path("eval/.cache")
SCHOLARQA_CS_URL = (
    "https://raw.githubusercontent.com/AkariAsai/ScholarQABench/main/"
    "data/scholarqa_cs/qa_metadata_all.jsonl"
)
SCHOLARQA_CS_RUBRICS_URL = (
    "https://raw.githubusercontent.com/AkariAsai/ScholarQABench/main/"
    "data/scholarqa_cs/test_configs_snippets.json"
)
SCHOLARQA_MULTI_URL = (
    "https://raw.githubusercontent.com/AkariAsai/ScholarQABench/main/"
    "data/scholarqa_multi/human_answers.json"
)


class RubricCriterion(BaseModel):
    criterion: str
    weight: float = 1.0
    name: str = ""


class ScholarQACase(BaseModel):
    case_id: str
    question: str
    subset: Literal["cs", "multi"] = "cs"
    subject: str = "CS"
    key_ingredients: list[str] = Field(default_factory=list)
    rubrics: list[RubricCriterion] = Field(default_factory=list)
    reference_answer: str = ""
    reference_citations: list[str] = Field(default_factory=list)


SAMPLE_SCHOLARQA_CASES: list[ScholarQACase] = [
    ScholarQACase(
        case_id="scholarqa_sample_01",
        subset="cs",
        subject="CS",
        question=(
            "Compare autonomous planning architectures for LLM-based scientific literature review "
            "agents with traditional single-pass RAG systems, focusing on retrieval strategy, "
            "evaluation benchmarks, and citation grounding."
        ),
        rubrics=[
            RubricCriterion(
                name="retrieval_strategy",
                criterion="Contrasts multi-step iterative retrieval or query planning against single-pass RAG.",
                weight=0.4,
            ),
            RubricCriterion(
                name="benchmarks",
                criterion="Mentions concrete scientific literature or QA evaluation benchmarks.",
                weight=0.3,
            ),
            RubricCriterion(
                name="citation_grounding",
                criterion="Discusses verifiable citation grounding or anchor provenance.",
                weight=0.3,
            ),
        ],
    ),
    ScholarQACase(
        case_id="scholarqa_sample_02",
        subset="cs",
        subject="CS",
        question=(
            "How do hierarchical and scoped long-term memory architectures improve multi-session "
            "consistency and token efficiency in long-horizon LLM agents compared to flat context retrieval?"
        ),
        rubrics=[
            RubricCriterion(
                name="scoped_memory",
                criterion="Explains separation of working vs durable scoped long-term memory.",
                weight=0.5,
            ),
            RubricCriterion(
                name="efficiency",
                criterion="Addresses multi-session consistency or token efficiency trade-offs.",
                weight=0.5,
            ),
        ],
    ),
    ScholarQACase(
        case_id="scholarqa_sample_03",
        subset="cs",
        subject="CS",
        question=(
            "What methods and benchmarks exist for evaluating citation faithfulness and verifiable "
            "source attribution in retrieval-augmented scientific question answering?"
        ),
        rubrics=[
            RubricCriterion(
                name="attribution_metrics",
                criterion="Describes citation precision/recall or entailment-based verification metrics.",
                weight=0.5,
            ),
            RubricCriterion(
                name="grounding_benchmarks",
                criterion="Identifies benchmarks testing citation faithfulness in scientific QA.",
                weight=0.5,
            ),
        ],
    ),
]

SAMPLE_SCHOLARQA_MULTI_CASES: list[ScholarQACase] = [
    ScholarQACase(
        case_id="scholarqa_multi_sample_01",
        subset="multi",
        subject="Biomedicine",
        question=(
            "What are the key mechanisms by which lipid nanoparticles form a biomolecular corona "
            "with serum proteins in circulation?"
        ),
        reference_answer=(
            "Upon entering circulation, lipid nanoparticles rapidly adsorb serum proteins through "
            "electrostatic, hydrophobic, and hydrogen-bonding interactions, forming a dynamic hard "
            "and soft biomolecular corona that alters surface charge, biodistribution, and cellular uptake."
        ),
        reference_citations=[
            "The sweet side of the protein corona: effects of glycosylation on nanoparticle-cell interactions"
        ],
    ),
    ScholarQACase(
        case_id="scholarqa_multi_sample_02",
        subset="multi",
        subject="Physics",
        question=(
            "How do topological protection mechanisms reduce decoherence in solid-state quantum "
            "information platforms?"
        ),
        reference_answer=(
            "Topological protection encodes quantum information non-locally across degenerate ground "
            "states separated by an energy gap, suppressing local environmental perturbations unless "
            "errors span the system length scale."
        ),
        reference_citations=[
            "Fault-tolerant quantum computation by anyons"
        ],
    ),
]


def _parse_cs_jsonl(path: Path, *, limit: int) -> list[ScholarQACase]:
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
            ingredients = [str(x).strip() for x in (row.get("key_ingredients") or []) if str(x).strip()]
            cases.append(
                ScholarQACase(
                    case_id=f"scholarqa_cs_{row.get('idx', idx)}",
                    question=question,
                    subset="cs",
                    subject="CS",
                    key_ingredients=ingredients,
                    rubrics=[RubricCriterion(criterion=ing, weight=1.0) for ing in ingredients],
                    reference_answer=ref_answer,
                )
            )
            if len(cases) >= limit:
                break
    return cases


def _parse_cs_rubrics_json(path: Path, *, limit: int) -> list[ScholarQACase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else list(raw.values())
    cases: list[ScholarQACase] = []
    for idx, row in enumerate(items, start=1):
        if not isinstance(row, dict):
            continue
        cfg = (row.get("metric_config") or {}).get("config") or {}
        question = str(row.get("initial_prompt") or cfg.get("question") or "").strip()
        if not question:
            continue
        rubrics: list[RubricCriterion] = []
        for prop in cfg.get("other_properties") or []:
            if not isinstance(prop, dict):
                continue
            crit = str(prop.get("criterion") or "").strip()
            if not crit:
                continue
            weight = float(prop.get("weight", 1.0))
            rubrics.append(
                RubricCriterion(
                    name=str(prop.get("name") or ""),
                    criterion=crit,
                    weight=weight,
                )
            )
        cases.append(
            ScholarQACase(
                case_id=str(row.get("case_id") or f"scholarqa_cs_{idx}"),
                question=question,
                subset="cs",
                subject="CS",
                key_ingredients=[r.criterion for r in rubrics],
                rubrics=rubrics,
            )
        )
        if len(cases) >= limit:
            break
    return cases


def _parse_multi_json(path: Path, *, limit: int) -> list[ScholarQACase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else list(raw.values())
    cases: list[ScholarQACase] = []
    for idx, row in enumerate(items, start=1):
        if not isinstance(row, dict):
            continue
        question = str(row.get("input") or row.get("question") or "").strip()
        if not question:
            continue
        ref_citations: list[str] = []
        for ctx in row.get("ctxs") or []:
            if isinstance(ctx, dict):
                title = str(ctx.get("title") or "").strip()
                if title:
                    ref_citations.append(title)
        cases.append(
            ScholarQACase(
                case_id=f"scholarqa_multi_{row.get('id', idx)}",
                question=question,
                subset="multi",
                subject=str(row.get("subject") or "Multi").strip(),
                reference_answer=str(row.get("output") or "").strip()[:4000],
                reference_citations=list(dict.fromkeys(ref_citations)),
            )
        )
        if len(cases) >= limit:
            break
    return cases


def _download_if_missing(url: str, target: Path) -> Path:
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        resp = httpx.get(url, follow_redirects=True, timeout=60.0)
        resp.raise_for_status()
        target.write_bytes(resp.content)
    return target


def load_scholarqa_cases(
    *,
    subset: ScholarQASubset = "cs",
    dataset_path: str | Path | None = None,
    use_sample: bool = False,
    limit: int = 15,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> tuple[list[ScholarQACase], str]:
    """Load ScholarQA-CS (weighted rubrics), ScholarQA-Multi (cross-domain), or both."""
    if use_sample:
        if subset == "cs":
            return SAMPLE_SCHOLARQA_CASES[:limit], "scholarqa-cs:builtin-sample"
        if subset == "multi":
            return SAMPLE_SCHOLARQA_MULTI_CASES[:limit], "scholarqa-multi:builtin-sample"
        combined: list[ScholarQACase] = []
        for i in range(max(len(SAMPLE_SCHOLARQA_CASES), len(SAMPLE_SCHOLARQA_MULTI_CASES))):
            if i < len(SAMPLE_SCHOLARQA_CASES):
                combined.append(SAMPLE_SCHOLARQA_CASES[i])
            if i < len(SAMPLE_SCHOLARQA_MULTI_CASES):
                combined.append(SAMPLE_SCHOLARQA_MULTI_CASES[i])
        return combined[:limit], "scholarqa-cs+multi:builtin-sample"

    if dataset_path is not None:
        path = Path(dataset_path)
        if subset == "multi":
            if path.suffix.lower() == ".jsonl":
                rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                tmp_cases: list[ScholarQACase] = []
                for idx, row in enumerate(rows, start=1):
                    q = str(row.get("input") or row.get("question") or "").strip()
                    if not q:
                        continue
                    cits = [
                        str(ctx.get("title") or "").strip()
                        for ctx in (row.get("ctxs") or [])
                        if isinstance(ctx, dict) and str(ctx.get("title") or "").strip()
                    ]
                    tmp_cases.append(
                        ScholarQACase(
                            case_id=f"scholarqa_multi_{row.get('id', idx)}",
                            question=q,
                            subset="multi",
                            subject=str(row.get("subject") or "Multi").strip(),
                            reference_answer=str(row.get("output") or "").strip()[:4000],
                            reference_citations=list(dict.fromkeys(cits)),
                        )
                    )
                    if len(tmp_cases) >= limit:
                        break
                return tmp_cases, f"scholarqa-multi:local:{path.name}"
            return _parse_multi_json(path, limit=limit), f"scholarqa-multi:local:{path.name}"

        if path.suffix.lower() == ".json":
            return _parse_cs_rubrics_json(path, limit=limit), f"scholarqa-cs:local:{path.name}"
        return _parse_cs_jsonl(path, limit=limit), f"scholarqa-cs:local:{path.name}"

    if subset == "cs":
        cached = _download_if_missing(
            SCHOLARQA_CS_RUBRICS_URL, cache_dir / "scholarqa_cs_test_configs_snippets.json"
        )
        return _parse_cs_rubrics_json(cached, limit=limit), "scholarqa-cs:AkariAsai/ScholarQABench"

    if subset == "multi":
        cached = _download_if_missing(
            SCHOLARQA_MULTI_URL, cache_dir / "scholarqa_multi_human_answers.json"
        )
        return _parse_multi_json(cached, limit=limit), "scholarqa-multi:AkariAsai/ScholarQABench"

    # subset == "both": interleave CS rubrics and Multi cross-domain cases
    cs_limit = (limit // 2) + (limit % 2)
    multi_limit = limit // 2
    cs_cases, _ = load_scholarqa_cases(subset="cs", limit=cs_limit, cache_dir=cache_dir)
    multi_cases, _ = load_scholarqa_cases(subset="multi", limit=multi_limit, cache_dir=cache_dir)
    merged: list[ScholarQACase] = []
    for i in range(max(len(cs_cases), len(multi_cases))):
        if i < len(cs_cases):
            merged.append(cs_cases[i])
        if i < len(multi_cases):
            merged.append(multi_cases[i])
    return merged[:limit], "scholarqa-cs+multi:AkariAsai/ScholarQABench"
