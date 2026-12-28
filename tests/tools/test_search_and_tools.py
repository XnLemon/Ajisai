"""Tests for academic search clients (arXiv / OpenAlex), deduplication, and controlled tools."""

from __future__ import annotations

from pathlib import Path

import httpx
import pymupdf
import respx

from ajisai.config import Settings
from ajisai.memory.local_index import LocalIndexStore
from ajisai.memory.powercontext_bridge import PowerContextBridge
from ajisai.models.domain import Project
from ajisai.tools.academic_clients import (
    AcademicSearchAggregator,
    ArxivClient,
    OpenAlexClient,
    merge_and_deduplicate_papers,
)
from ajisai.tools.registry import ToolContext, ToolRegistry
from tests.fakes import FakePowerContextClient

SAMPLE_ARXIV_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2405.12345v1</id>
    <published>2024-05-20T00:00:00Z</published>
    <title>ReAct-Survey: Autonomous Research Agents</title>
    <summary>We propose an autonomous planning agent for literature analysis.</summary>
    <author><name>Alice Zhang</name></author>
    <author><name>Bob Li</name></author>
    <arxiv:doi>10.1000/react.2024</arxiv:doi>
    <arxiv:primary_category term="cs.CL"/>
    <link title="pdf" href="https://arxiv.org/pdf/2405.12345v1.pdf" type="application/pdf"/>
  </entry>
</feed>
"""

SAMPLE_OPENALEX_JSON = {
    "results": [
        {
            "id": "https://openalex.org/W4399999999",
            "display_name": "ReAct-Survey: Autonomous Research Agents",
            "publication_year": 2024,
            "cited_by_count": 88,
            "doi": "https://doi.org/10.1000/react.2024",
            "ids": {"arxiv": "https://arxiv.org/abs/2405.12345"},
            "authorships": [{"author": {"display_name": "Alice Zhang"}}],
            "primary_location": {
                "landing_page_url": "https://arxiv.org/abs/2405.12345",
                "source": {"display_name": "ACL 2024"},
            },
            "best_oa_location": {"pdf_url": "https://arxiv.org/pdf/2405.12345v1.pdf"},
            "abstract_inverted_index": {
                "We": [0],
                "propose": [1],
                "autonomous": [2],
                "planning.": [3],
            },
        }
    ]
}


def _make_sample_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text(
        (72, 72),
        "1. Overview\n\nAutonomous agents use iterative query rewriting to boost Recall@5 to 0.89.",
        fontsize=11,
    )
    data = doc.tobytes()
    doc.close()
    return data


@respx.mock
async def test_federated_search_deduplicates_and_controlled_tools_ingest_pdf(tmp_path: Path) -> None:
    respx.get(ArxivClient.BASE_URL).mock(return_value=httpx.Response(200, text=SAMPLE_ARXIV_XML))
    respx.get(OpenAlexClient.BASE_URL).mock(
        return_value=httpx.Response(200, json=SAMPLE_OPENALEX_JSON)
    )
    respx.get("https://arxiv.org/pdf/2405.12345v1.pdf").mock(
        return_value=httpx.Response(200, content=_make_sample_pdf_bytes())
    )

    settings = Settings(data_dir=tmp_path / ".ajisai")
    store = LocalIndexStore(settings.db_path)
    await store.init()

    fake_pc = FakePowerContextClient()
    bridge = PowerContextBridge(settings, store, client=fake_pc)  # type: ignore[arg-type]
    project = Project(
        project_id="proj_tools",
        title="Tool Suite Test",
        scope_id="pc_scope_tools",
    )
    await store.create_project(project)

    async with httpx.AsyncClient() as http_client:
        aggregator = AcademicSearchAggregator(
            settings,
            arxiv_client=ArxivClient(http_client=http_client),
            openalex_client=OpenAlexClient(http_client=http_client),
        )
        registry = ToolRegistry()
        assert len(registry.names()) >= 5

        ctx = ToolContext(
            project_id=project.project_id,
            scope_id=project.scope_id,
            settings=settings,
            local_index=store,
            memory_bridge=bridge,
            search_aggregator=aggregator,
            http_client=http_client,
        )

        # Tool 1: Search papers across arXiv + OpenAlex -> merged into 1 enriched record
        search_res = await registry.invoke("search_papers", ctx, query="autonomous research agents")
        assert search_res.ok is True
        assert search_res.data["count"] == 1
        paper_info = search_res.data["papers"][0]
        assert paper_info["paper_id"] == "arxiv:2405.12345"
        assert paper_info["citation_count"] == 88  # Merged from OpenAlex!

        # Tool 2: Get details
        details_res = await registry.invoke("get_paper_details", ctx, paper_id="arxiv:2405.12345")
        assert details_res.ok is True
        assert details_res.data["paper"]["doi"] == "10.1000/react.2024"

        # Tool 3: Download PDF, parse, push Sources to PowerContext, and store local anchors
        ingest_res = await registry.invoke(
            "download_and_ingest_paper", ctx, paper_id="arxiv:2405.12345"
        )
        assert ingest_res.ok is True
        assert ingest_res.data["ingested_mode"] == "pdf"
        assert ingest_res.data["anchor_count"] >= 1
        assert ingest_res.data["synced_to_powercontext"] == ingest_res.data["anchor_count"]
        assert ingest_res.data["paper_card_remembered"] is True
        # Regression: full-PDF ingest must not block on synchronous flush_memory
        assert fake_pc.flushed_scopes == []
        assert any("arxiv:2405.12345" in r.text for r in fake_pc.remembered)

        # Tool 4: Recall memory
        recall_res = await registry.invoke("recall_memory", ctx, query="Recall@5 query rewriting")
        assert recall_res.ok is True
        assert recall_res.data["anchor_count"] >= 1
        assert any("0.89" in a["excerpt"] for a in recall_res.data["anchors"])

        # Tool 6: Unknown tool gracefully returns structured error
        bad_res = await registry.invoke("nonexistent_tool", ctx)
        assert bad_res.ok is False
        assert "Unknown controlled tool" in (bad_res.error or "")


def test_merge_and_deduplicate_papers_prefers_rich_metadata() -> None:
    arxiv_papers = ArxivClient._parse_feed(SAMPLE_ARXIV_XML)
    oa_papers = [OpenAlexClient._parse_work(SAMPLE_OPENALEX_JSON["results"][0])]
    merged = merge_and_deduplicate_papers([*arxiv_papers, *[p for p in oa_papers if p]])
    assert len(merged) == 1
    assert merged[0].citation_count == 88
    assert merged[0].pdf_url == "https://arxiv.org/pdf/2405.12345v1.pdf"
    assert len(merged[0].authors) == 2


def test_rrf_ranking_prevents_offtopic_high_citation_hijack() -> None:
    from ajisai.models.domain import PaperRecord

    relevant = PaperRecord(
        paper_id="arxiv:2312.07559",
        title="PaperQA: Retrieval-Augmented Generative Agent for Scientific Research",
        abstract="Scientific literature RAG agent with citation grounding and LitQA benchmark.",
        pdf_url="https://arxiv.org/pdf/2312.07559.pdf",
        citation_count=120,
        source_provider="arxiv",
    )
    offtopic = PaperRecord(
        paper_id="arxiv:2405.04760",
        title="Large Language Models for Cyber Security: A Systematic Literature Review",
        abstract="Systematic review of LLMs in cybersecurity applications and threat intelligence.",
        pdf_url="https://arxiv.org/pdf/2405.04760.pdf",
        citation_count=5000,
        source_provider="arxiv",
    )
    # Relevant is rank #1 in both providers, off-topic is rank #5 in one provider
    merged = merge_and_deduplicate_papers(
        [],
        provider_lists=[[relevant, offtopic], [relevant]],
    )
    assert merged[0].paper_id == "arxiv:2312.07559"


@respx.mock
async def test_arxiv_client_retries_on_http_429_rate_limit() -> None:
    route = respx.get(ArxivClient.BASE_URL).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "0"}),
            httpx.Response(200, text=SAMPLE_ARXIV_XML),
        ]
    )
    async with httpx.AsyncClient() as http_client:
        client = ArxivClient(http_client=http_client, min_interval_seconds=0.0, max_retries=2)
        papers = await client.search("autonomous research agents", max_results=3)

    assert len(papers) == 1
    assert papers[0].paper_id == "arxiv:2405.12345"
    assert route.call_count == 2


@respx.mock
async def test_trace_paper_references_batches_openalex_referenced_works(tmp_path: Path) -> None:
    seed_json = {
        "id": "https://openalex.org/W100",
        "display_name": "Tree Search Agent",
        "publication_year": 2024,
        "cited_by_count": 50,
        "ids": {"arxiv": "https://arxiv.org/abs/2401.10000"},
        "referenced_works": ["https://openalex.org/W22100", "https://openalex.org/W20050"],
    }
    batch_json = {
        "results": [
            {
                "id": "https://openalex.org/W22100",
                "display_name": "ReAct: Synergizing Reasoning and Acting in Language Models",
                "publication_year": 2023,
                "cited_by_count": 4000,
                "ids": {"arxiv": "https://arxiv.org/abs/2210.03629"},
            },
            {
                "id": "https://openalex.org/W20050",
                "display_name": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
                "publication_year": 2020,
                "cited_by_count": 8000,
                "ids": {"arxiv": "https://arxiv.org/abs/2005.11401"},
            },
        ]
    }
    respx.get(f"{OpenAlexClient.BASE_URL}/W100").mock(
        return_value=httpx.Response(200, json=seed_json)
    )
    batch_route = respx.get(OpenAlexClient.BASE_URL).mock(
        return_value=httpx.Response(200, json=batch_json)
    )

    settings = Settings(data_dir=tmp_path / ".ajisai")
    store = LocalIndexStore(settings.db_path)
    await store.init()
    project = Project(project_id="proj_refs", title="Refs Test", scope_id="scope_refs")
    await store.create_project(project)
    bridge = PowerContextBridge(settings, store, client=FakePowerContextClient())  # type: ignore[arg-type]

    async with httpx.AsyncClient() as http_client:
        aggregator = AcademicSearchAggregator(
            settings,
            arxiv_client=ArxivClient(http_client=http_client),
            openalex_client=OpenAlexClient(http_client=http_client),
        )
        registry = ToolRegistry()
        ctx = ToolContext(
            project_id=project.project_id,
            scope_id=project.scope_id,
            settings=settings,
            local_index=store,
            memory_bridge=bridge,
            search_aggregator=aggregator,
            http_client=http_client,
        )
        res = await registry.invoke(
            "trace_paper_references", ctx, paper_ids=["openalex:W100"], max_results=5
        )

    assert res.ok is True
    assert res.data["count"] == 2
    assert batch_route.call_count == 1
    assert batch_route.calls[0].request.url.params["filter"] == "openalex:W22100|W20050"
    ids = {p["paper_id"] for p in res.data["papers"]}
    assert ids == {"arxiv:2210.03629", "arxiv:2005.11401"}
    stored = await store.get_paper(project.project_id, "arxiv:2210.03629")
    assert stored is not None


@respx.mock
async def test_openalex_client_sends_bearer_key_and_retries_429() -> None:
    route = respx.get(OpenAlexClient.BASE_URL).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "0"}),
            httpx.Response(200, json=SAMPLE_OPENALEX_JSON),
        ]
    )
    async with httpx.AsyncClient() as http_client:
        client = OpenAlexClient(
            api_key="oa_test_key",
            http_client=http_client,
            min_interval_seconds=0.0,
            max_retries=2,
        )
        papers = await client.search("autonomous research agents", max_results=3)

    assert len(papers) == 1
    assert route.call_count == 2
    assert route.calls[0].request.headers["Authorization"] == "Bearer oa_test_key"
