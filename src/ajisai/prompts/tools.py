"""Tool descriptions and paper extraction prompts."""

from ajisai.models.domain import SourceAnchor
from ajisai.prompts.common import GROUNDING_RULES

# Keys must match the registered tool names. These descriptions go to the model.
# Progress labels shown to users live in the locale catalogs.
TOOL_DESCRIPTIONS = {
    "search_papers": (
        "Search academic literature across arXiv and OpenAlex (plus Semantic Scholar when configured). "
        "Persists discovered paper metadata into the project catalog."
    ),
    "get_paper_details": "Fetch full metadata, abstract, PDF link, and ingestion status for a paper_id.",
    "trace_paper_references": (
        "Trace backward through OpenAlex referenced_works from 1-3 seed papers to recover "
        "foundational or co-cited papers missed by keyword search."
    ),
    "download_and_ingest_paper": (
        "Download a paper PDF (or fall back to its abstract if PDF is unavailable), "
        "parse sections and page anchors, push Content Sources to PowerContext, "
        "and record lightweight provenance anchors locally."
    ),
    "recall_memory": (
        "Query PowerContext memory and local lightweight anchor index for grounded paper/draft evidence "
        "with exact section and page provenance."
    ),
    "inspect_user_draft": (
        "Read the outline or specific section content of the user's draft paper in the current project."
    ),
    "compare_papers": (
        "Compare ingested reference papers (and optionally the user's draft) across "
        "research problem, method, metrics/results, innovations, and limitations with anchor citations."
    ),
}

# compare_papers extracts one paper at a time before assembling the comparison rows.
EXTRACT_PAPER_SYSTEM_PROMPT = f"""Extract factual paper dimensions strictly from the provided source anchors.
{GROUNDING_RULES}"""


def build_extract_paper_prompt(title: str, anchors: list[SourceAnchor]) -> str:
    """Pair each passage from one paper with the source ID the model must cite."""
    evidence = "".join(
        f"[{a.source_id}] (§{a.section_path}, p.{a.page_start})\n{a.text}\n\n" for a in anchors
    )
    return f"Paper: {title}\n\nEvidence:\n{evidence}"
