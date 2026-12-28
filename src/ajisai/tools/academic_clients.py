"""Async academic search clients: arXiv, OpenAlex (primary), and Semantic Scholar (optional)."""

from __future__ import annotations

import asyncio
import logging
import math
import re
import time
import xml.etree.ElementTree as ET
from typing import Any

import httpx

from ajisai.config import Settings
from ajisai.models.domain import PaperRecord

logger = logging.getLogger(__name__)

_ATOM_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}
_ARXIV_ID_RE = re.compile(r"arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5}(?:v\d+)?)", re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def _normalize_title(title: str) -> str:
    return _NON_ALNUM_RE.sub(" ", title.lower()).strip()


def _clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _reconstruct_openalex_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    if not inverted_index:
        return ""
    max_pos = -1
    for positions in inverted_index.values():
        if positions:
            max_pos = max(max_pos, max(positions))
    if max_pos < 0:
        return ""
    words = [""] * (max_pos + 1)
    for word, positions in inverted_index.items():
        for pos in positions:
            if 0 <= pos <= max_pos:
                words[pos] = word
    return _clean_whitespace(" ".join(words))


class ArxivClient:
    """Async arXiv Atom API client with polite rate limiting and 429/503 retry."""

    BASE_URL = "https://export.arxiv.org/api/query"
    _pace_lock: asyncio.Lock | None = None
    _last_request_at: float = 0.0

    def __init__(
        self,
        *,
        timeout: float = 20.0,
        http_client: httpx.AsyncClient | None = None,
        min_interval_seconds: float | None = None,
        max_retries: int = 2,
    ) -> None:
        self._timeout = timeout
        self._http_client = http_client
        # Respect arXiv's 3-second spacing policy on real network calls; keep injected test clients instant.
        if min_interval_seconds is None:
            self._min_interval = 0.0 if http_client is not None else 3.1
        else:
            self._min_interval = max(0.0, min_interval_seconds)
        self._max_retries = max(0, max_retries)

    @classmethod
    async def _pace_request(cls, min_interval: float) -> None:
        if min_interval <= 0:
            return
        if cls._pace_lock is None:
            cls._pace_lock = asyncio.Lock()
        async with cls._pace_lock:
            now = time.monotonic()
            wait = min_interval - (now - cls._last_request_at)
            if wait > 0:
                await asyncio.sleep(wait)
            cls._last_request_at = time.monotonic()

    async def search(self, query: str, *, max_results: int = 8) -> list[PaperRecord]:
        params = {
            "search_query": f"all:{query}",
            "start": 0,
            "max_results": max_results,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
        xml_text = await self._fetch_xml(params)
        return self._parse_feed(xml_text)

    async def get_by_id(self, arxiv_id: str) -> PaperRecord | None:
        clean_id = arxiv_id.removeprefix("arxiv:").strip()
        xml_text = await self._fetch_xml({"id_list": clean_id})
        records = self._parse_feed(xml_text)
        return records[0] if records else None

    async def _fetch_xml(self, params: dict[str, Any]) -> str:
        headers = {"User-Agent": "AjisaiResearchAgent/0.1 (+https://github.com/XnLemon/Ajisai)"}
        for attempt in range(self._max_retries + 1):
            await self._pace_request(self._min_interval)
            if self._http_client is not None:
                resp = await self._http_client.get(
                    self.BASE_URL, params=params, headers=headers, timeout=self._timeout
                )
            else:
                async with httpx.AsyncClient(timeout=self._timeout, follow_redirects=True) as client:
                    resp = await client.get(self.BASE_URL, params=params, headers=headers)

            if resp.status_code in {429, 503} and attempt < self._max_retries:
                retry_after_raw = resp.headers.get("Retry-After", "").strip()
                if retry_after_raw.isdigit():
                    delay = float(retry_after_raw)
                else:
                    delay = self._min_interval * (attempt + 1)
                if delay > 0:
                    await asyncio.sleep(min(delay, 12.0))
                continue

            resp.raise_for_status()
            return resp.text
        raise RuntimeError("arXiv request exhausted retries")

    @classmethod
    def _parse_feed(cls, xml_text: str) -> list[PaperRecord]:
        root = ET.fromstring(xml_text)
        papers: list[PaperRecord] = []
        for entry in root.findall("atom:entry", _ATOM_NS):
            entry_id = _clean_whitespace(entry.findtext("atom:id", default="", namespaces=_ATOM_NS))
            title = _clean_whitespace(entry.findtext("atom:title", default="", namespaces=_ATOM_NS))
            if not title:
                continue
            abstract = _clean_whitespace(
                entry.findtext("atom:summary", default="", namespaces=_ATOM_NS)
            )
            published = entry.findtext("atom:published", default="", namespaces=_ATOM_NS)
            year = int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else None

            authors = [
                _clean_whitespace(a.findtext("atom:name", default="", namespaces=_ATOM_NS))
                for a in entry.findall("atom:author", _ATOM_NS)
            ]
            authors = [a for a in authors if a]

            arxiv_match = _ARXIV_ID_RE.search(entry_id)
            arxiv_id = arxiv_match.group(1) if arxiv_match else entry_id.rsplit("/", 1)[-1]
            arxiv_base_id = re.sub(r"v\d+$", "", arxiv_id)

            doi_el = entry.find("arxiv:doi", _ATOM_NS)
            doi = _clean_whitespace(doi_el.text) if doi_el is not None and doi_el.text else None

            pdf_url = None
            for link in entry.findall("atom:link", _ATOM_NS):
                if link.attrib.get("title") == "pdf" or link.attrib.get("type") == "application/pdf":
                    pdf_url = link.attrib.get("href")
                    break
            if not pdf_url and arxiv_id:
                pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"

            primary_cat = entry.find("arxiv:primary_category", _ATOM_NS)
            venue = primary_cat.attrib.get("term") if primary_cat is not None else "arXiv"

            papers.append(
                PaperRecord(
                    paper_id=f"arxiv:{arxiv_base_id}",
                    title=title,
                    authors=authors,
                    year=year,
                    venue=f"arXiv:{venue}" if venue and not venue.startswith("arXiv") else "arXiv",
                    abstract=abstract,
                    doi=doi,
                    arxiv_id=arxiv_base_id,
                    url=entry_id or f"https://arxiv.org/abs/{arxiv_base_id}",
                    pdf_url=pdf_url,
                    source_provider="arxiv",
                )
            )
        return papers


class OpenAlexClient:
    """Async OpenAlex Works API client (open, rich citations & OA PDFs) with retry."""

    BASE_URL = "https://api.openalex.org/works"
    _pace_lock: asyncio.Lock | None = None
    _last_request_at: float = 0.0

    def __init__(
        self,
        *,
        mailto: str = "",
        api_key: str = "",
        timeout: float = 20.0,
        http_client: httpx.AsyncClient | None = None,
        min_interval_seconds: float | None = None,
        max_retries: int = 2,
    ) -> None:
        self._mailto = mailto
        self._api_key = api_key.strip()
        self._timeout = timeout
        self._http_client = http_client
        if min_interval_seconds is None:
            self._min_interval = 0.0 if http_client is not None else 0.2
        else:
            self._min_interval = max(0.0, min_interval_seconds)
        self._max_retries = max(0, max_retries)

    @classmethod
    async def _pace_request(cls, min_interval: float) -> None:
        if min_interval <= 0:
            return
        if cls._pace_lock is None:
            cls._pace_lock = asyncio.Lock()
        async with cls._pace_lock:
            now = time.monotonic()
            wait = min_interval - (now - cls._last_request_at)
            if wait > 0:
                await asyncio.sleep(wait)
            cls._last_request_at = time.monotonic()

    async def search(self, query: str, *, max_results: int = 8) -> list[PaperRecord]:
        params: dict[str, Any] = {
            "search": query,
            "per-page": max_results,
            "sort": "relevance_score:desc",
        }
        if self._mailto:
            params["mailto"] = self._mailto
        data = await self._get_json(self.BASE_URL, params=params)
        results = data.get("results") or []
        return [p for item in results if (p := self._parse_work(item)) is not None]

    async def get_by_id(self, work_id_or_doi: str) -> PaperRecord | None:
        identifier = work_id_or_doi.removeprefix("openalex:").strip()
        if identifier.startswith("10."):
            identifier = f"https://doi.org/{identifier}"
        params = {"mailto": self._mailto} if self._mailto else {}
        data = await self._get_json(f"{self.BASE_URL}/{identifier}", params=params)
        return self._parse_work(data)

    async def get_referenced_papers(
        self, paper: PaperRecord, *, max_results: int = 10
    ) -> list[PaperRecord]:
        """Resolve OpenAlex `referenced_works` for a seed paper in one batched filter call."""
        ref_ids = list(paper.metadata.get("referenced_works") or [])
        if not ref_ids:
            resolved: PaperRecord | None = None
            lookup = paper.openalex_id or paper.doi
            if lookup:
                resolved = await self.get_by_id(lookup)
            elif paper.title.strip():
                hits = await self.search(paper.title.strip(), max_results=1)
                resolved = hits[0] if hits else None
            if resolved is not None:
                ref_ids = list(resolved.metadata.get("referenced_works") or [])

        clean_ids: list[str] = []
        seen: set[str] = set()
        for raw_ref in ref_ids:
            wid = str(raw_ref).rsplit("/", 1)[-1].removeprefix("openalex:").strip()
            if wid and wid.startswith("W") and wid not in seen:
                seen.add(wid)
                clean_ids.append(wid)
            if len(clean_ids) >= 25:
                break
        if not clean_ids:
            return []

        params: dict[str, Any] = {
            "filter": f"openalex:{'|'.join(clean_ids)}",
            "per-page": min(25, max(max_results * 2, 15)),
            "sort": "cited_by_count:desc",
        }
        if self._mailto:
            params["mailto"] = self._mailto
        data = await self._get_json(self.BASE_URL, params=params)
        results = data.get("results") or []
        parsed = [p for item in results if (p := self._parse_work(item)) is not None]
        return parsed[:max_results]

    async def _get_json(self, url: str, *, params: dict[str, Any]) -> dict[str, Any]:
        headers = {"User-Agent": "AjisaiResearchAgent/0.1 (+https://github.com/XnLemon/Ajisai)"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        for attempt in range(self._max_retries + 1):
            await self._pace_request(self._min_interval)
            if self._http_client is not None:
                resp = await self._http_client.get(
                    url, params=params, headers=headers, timeout=self._timeout
                )
            else:
                async with httpx.AsyncClient(timeout=self._timeout, follow_redirects=True) as client:
                    resp = await client.get(url, params=params, headers=headers)

            if resp.status_code in {429, 503} and attempt < self._max_retries:
                retry_after_raw = resp.headers.get("Retry-After", "").strip()
                if retry_after_raw.isdigit():
                    delay = float(retry_after_raw)
                elif self._min_interval > 0:
                    delay = max(self._min_interval, 0.8) * (attempt + 1)
                else:
                    delay = 0.0
                if delay > 0:
                    await asyncio.sleep(min(delay, 10.0))
                continue

            resp.raise_for_status()
            return resp.json()
        raise RuntimeError("OpenAlex request exhausted retries")

    @classmethod
    def _parse_work(cls, item: dict[str, Any]) -> PaperRecord | None:
        title = _clean_whitespace(item.get("display_name") or item.get("title") or "")
        if not title:
            return None

        raw_id = str(item.get("id") or "")
        openalex_id = raw_id.rsplit("/", 1)[-1] if raw_id else ""

        doi_raw = item.get("doi") or ""
        doi = doi_raw.removeprefix("https://doi.org/").removeprefix("http://doi.org/").strip() or None

        ids = item.get("ids") or {}
        arxiv_id = None
        for candidate_url in (
            str(ids.get("arxiv") or ""),
            str((item.get("primary_location") or {}).get("landing_page_url") or ""),
            str((item.get("best_oa_location") or {}).get("landing_page_url") or ""),
        ):
            m = _ARXIV_ID_RE.search(candidate_url)
            if m:
                arxiv_id = re.sub(r"v\d+$", "", m.group(1))
                break

        authors = [
            _clean_whitespace((auth.get("author") or {}).get("display_name") or "")
            for auth in (item.get("authorships") or [])
        ]
        authors = [a for a in authors if a]

        primary_loc = item.get("primary_location") or {}
        best_oa = item.get("best_oa_location") or {}
        source_info = primary_loc.get("source") or {}
        venue = _clean_whitespace(source_info.get("display_name") or "") or None
        pdf_url = best_oa.get("pdf_url") or primary_loc.get("pdf_url")
        if not pdf_url and arxiv_id:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"

        abstract = _reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
        year = item.get("publication_year")
        citation_count = item.get("cited_by_count")

        ref_ids = [
            str(ref).rsplit("/", 1)[-1]
            for ref in (item.get("referenced_works") or [])
            if ref
        ][:40]

        canonical_id = (
            f"arxiv:{arxiv_id}"
            if arxiv_id
            else (f"doi:{doi.lower()}" if doi else f"openalex:{openalex_id or _normalize_title(title)[:24]}")
        )

        return PaperRecord(
            paper_id=canonical_id,
            title=title,
            authors=authors,
            year=int(year) if isinstance(year, int) else None,
            venue=venue,
            abstract=abstract,
            doi=doi,
            arxiv_id=arxiv_id,
            openalex_id=openalex_id or None,
            url=primary_loc.get("landing_page_url") or raw_id or None,
            pdf_url=pdf_url,
            citation_count=int(citation_count) if isinstance(citation_count, int) else None,
            source_provider="openalex",
            metadata={"referenced_works": ref_ids} if ref_ids else {},
        )


class SemanticScholarClient:
    """Optional Semantic Scholar Graph API client with graceful rate-limit fallback."""

    BASE_URL = "https://api.semanticscholar.org/graph/v1/paper"
    FIELDS = "paperId,title,authors,year,venue,abstract,externalIds,citationCount,url,openAccessPdf"

    def __init__(
        self,
        *,
        api_key: str = "",
        timeout: float = 20.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key
        self._timeout = timeout
        self._http_client = http_client

    async def search(self, query: str, *, max_results: int = 8) -> list[PaperRecord]:
        headers = {"x-api-key": self._api_key} if self._api_key else {}
        params = {"query": query, "limit": max_results, "fields": self.FIELDS}
        data = await self._get_json(f"{self.BASE_URL}/search", params=params, headers=headers)
        return [p for item in (data.get("data") or []) if (p := self._parse_paper(item)) is not None]

    async def get_by_id(self, paper_id: str) -> PaperRecord | None:
        headers = {"x-api-key": self._api_key} if self._api_key else {}
        clean_id = paper_id.removeprefix("s2:").strip()
        data = await self._get_json(
            f"{self.BASE_URL}/{clean_id}", params={"fields": self.FIELDS}, headers=headers
        )
        return self._parse_paper(data)

    async def _get_json(
        self, url: str, *, params: dict[str, Any], headers: dict[str, str]
    ) -> dict[str, Any]:
        if self._http_client is not None:
            resp = await self._http_client.get(
                url, params=params, headers=headers, timeout=self._timeout
            )
            resp.raise_for_status()
            return resp.json()
        async with httpx.AsyncClient(timeout=self._timeout, follow_redirects=True) as client:
            resp = await client.get(url, params=params, headers=headers)
            resp.raise_for_status()
            return resp.json()

    @classmethod
    def _parse_paper(cls, item: dict[str, Any]) -> PaperRecord | None:
        title = _clean_whitespace(item.get("title") or "")
        if not title:
            return None
        ext = item.get("externalIds") or {}
        arxiv_id = ext.get("ArXiv")
        if arxiv_id:
            arxiv_id = re.sub(r"v\d+$", "", str(arxiv_id).strip())
        doi = str(ext.get("DOI")).strip() if ext.get("DOI") else None
        s2_id = item.get("paperId")
        oa_pdf = (item.get("openAccessPdf") or {}).get("url")
        if not oa_pdf and arxiv_id:
            oa_pdf = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        canonical_id = (
            f"arxiv:{arxiv_id}"
            if arxiv_id
            else (f"doi:{doi.lower()}" if doi else f"s2:{s2_id}")
        )
        return PaperRecord(
            paper_id=canonical_id,
            title=title,
            authors=[_clean_whitespace(a.get("name") or "") for a in (item.get("authors") or []) if a.get("name")],
            year=item.get("year"),
            venue=item.get("venue") or None,
            abstract=_clean_whitespace(item.get("abstract") or ""),
            doi=doi,
            arxiv_id=arxiv_id,
            s2_paper_id=s2_id,
            url=item.get("url"),
            pdf_url=oa_pdf,
            citation_count=item.get("citationCount"),
            source_provider="semantic_scholar",
        )


def merge_and_deduplicate_papers(
    papers: list[PaperRecord],
    *,
    provider_lists: list[list[PaperRecord]] | None = None,
) -> list[PaperRecord]:
    """Merge duplicate papers across providers and rank via Reciprocal Rank Fusion (RRF).

    Preserves upstream relevance ordering instead of letting raw citation count
    promote off-topic blockbuster surveys ahead of query-relevant papers.
    """
    lists_to_fuse: list[list[PaperRecord]]
    if provider_lists is not None:
        lists_to_fuse = provider_lists
    else:
        grouped: dict[str, list[PaperRecord]] = {}
        for paper in papers:
            grouped.setdefault(paper.source_provider, []).append(paper)
        lists_to_fuse = list(grouped.values())

    by_key: dict[str, PaperRecord] = {}
    title_index: dict[str, str] = {}
    rrf_scores: dict[str, float] = {}
    rrf_k = 60.0

    for ranked_list in lists_to_fuse:
        seen_in_list: set[str] = set()
        for rank_idx, paper in enumerate(ranked_list, start=1):
            norm_title = _normalize_title(paper.title)
            key = paper.paper_id
            if key not in by_key and norm_title in title_index:
                key = title_index[norm_title]

            if key not in seen_in_list:
                rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (rrf_k + rank_idx)
                seen_in_list.add(key)

            existing = by_key.get(key)
            if existing is None:
                by_key[key] = paper
                if norm_title:
                    title_index[norm_title] = key
                continue

            merged = existing.model_copy(
                update={
                    "authors": (
                        existing.authors
                        if len(existing.authors) >= len(paper.authors)
                        else paper.authors
                    ),
                    "year": existing.year or paper.year,
                    "venue": existing.venue or paper.venue,
                    "abstract": (
                        existing.abstract
                        if len(existing.abstract) >= len(paper.abstract)
                        else paper.abstract
                    ),
                    "doi": existing.doi or paper.doi,
                    "arxiv_id": existing.arxiv_id or paper.arxiv_id,
                    "openalex_id": existing.openalex_id or paper.openalex_id,
                    "s2_paper_id": existing.s2_paper_id or paper.s2_paper_id,
                    "url": existing.url or paper.url,
                    "pdf_url": existing.pdf_url or paper.pdf_url,
                    "citation_count": (
                        max(existing.citation_count, paper.citation_count)
                        if existing.citation_count is not None and paper.citation_count is not None
                        else (
                            existing.citation_count
                            if existing.citation_count is not None
                            else paper.citation_count
                        )
                    ),
                    "metadata": {
                        **existing.metadata,
                        **paper.metadata,
                        **(
                            {
                                "referenced_works": list(
                                    dict.fromkeys(
                                        [
                                            *(existing.metadata.get("referenced_works") or []),
                                            *(paper.metadata.get("referenced_works") or []),
                                        ]
                                    )
                                )[:40]
                            }
                            if (
                                existing.metadata.get("referenced_works")
                                or paper.metadata.get("referenced_works")
                            )
                            else {}
                        ),
                    },
                }
            )
            by_key[key] = merged

    def _score(item: tuple[str, PaperRecord]) -> float:
        key, p = item
        base = rrf_scores.get(key, 0.0)
        pdf_bonus = 0.0025 if p.pdf_url else 0.0
        abstract_bonus = 0.0015 if len(p.abstract) > 60 else 0.0
        cite_bonus = min(0.002, math.log1p(max(0, p.citation_count or 0)) / 5000.0)
        return base + pdf_bonus + abstract_bonus + cite_bonus

    ordered = sorted(by_key.items(), key=_score, reverse=True)
    return [p for _, p in ordered]


class AcademicSearchAggregator:
    """Federated search over arXiv, OpenAlex, and optional Semantic Scholar."""

    def __init__(
        self,
        settings: Settings,
        *,
        arxiv_client: ArxivClient | None = None,
        openalex_client: OpenAlexClient | None = None,
        s2_client: SemanticScholarClient | None = None,
    ) -> None:
        self._settings = settings
        self.arxiv = arxiv_client or ArxivClient(
            timeout=min(settings.search_timeout_seconds, settings.arxiv_timeout_seconds)
        )
        self.openalex = openalex_client or OpenAlexClient(
            mailto=settings.openalex_mailto,
            api_key=settings.openalex_api_key,
            timeout=settings.search_timeout_seconds,
        )
        self.s2 = s2_client or SemanticScholarClient(
            api_key=settings.semantic_scholar_api_key,
            timeout=settings.search_timeout_seconds,
        )
        self.provider_warning_counts: dict[str, int] = {}

    def reset_provider_stats(self) -> None:
        self.provider_warning_counts.clear()

    async def search(
        self,
        query: str,
        *,
        max_results: int = 8,
        providers: list[str] | None = None,
    ) -> tuple[list[PaperRecord], list[str]]:
        """Query selected providers concurrently, returning merged papers and any non-fatal warnings."""
        active = providers or (
            ["arxiv", "openalex", "semantic_scholar"]
            if self._settings.semantic_scholar_api_key
            else ["arxiv", "openalex"]
        )

        async def _call(name: str) -> tuple[str, list[PaperRecord], str | None]:
            try:
                if name == "arxiv":
                    return name, await self.arxiv.search(query, max_results=max_results), None
                if name == "openalex":
                    return name, await self.openalex.search(query, max_results=max_results), None
                if name == "semantic_scholar":
                    return name, await self.s2.search(query, max_results=max_results), None
                return name, [], f"Unknown provider: {name}"
            except Exception as exc:
                # HTTP timeouts often have an empty message. Preserve the failure type.
                reason = str(exc) or type(exc).__name__
                self.provider_warning_counts[name] = self.provider_warning_counts.get(name, 0) + 1
                logger.warning("Academic provider %s failed for query=%r: %s", name, query, reason)
                return name, [], f"{name}: {reason}"

        outcomes = await asyncio.gather(*(_call(p) for p in active))
        provider_lists: list[list[PaperRecord]] = []
        warnings: list[str] = []
        for _, papers, warn in outcomes:
            if papers:
                provider_lists.append(papers)
            if warn:
                warnings.append(warn)

        merged = merge_and_deduplicate_papers([], provider_lists=provider_lists)[:max_results]
        return merged, warnings

    async def get_details(self, paper_id: str) -> PaperRecord | None:
        if paper_id.startswith("arxiv:"):
            return await self.arxiv.get_by_id(paper_id)
        if paper_id.startswith("openalex:") or paper_id.startswith("doi:"):
            lookup = paper_id.removeprefix("doi:")
            return await self.openalex.get_by_id(lookup)
        if paper_id.startswith("s2:"):
            return await self.s2.get_by_id(paper_id)
        # Fallback: try OpenAlex first, then arXiv
        try:
            res = await self.openalex.get_by_id(paper_id)
            if res is not None:
                return res
        except Exception:
            pass
        try:
            return await self.arxiv.get_by_id(paper_id)
        except Exception:
            return None

    async def get_references(
        self, paper: PaperRecord, *, max_results: int = 8
    ) -> tuple[list[PaperRecord], list[str]]:
        """Trace referenced papers for a seed work via OpenAlex with graceful warning reporting."""
        try:
            refs = await self.openalex.get_referenced_papers(paper, max_results=max_results)
            return refs, []
        except Exception as exc:
            reason = str(exc) or type(exc).__name__
            self.provider_warning_counts["openalex_refs"] = (
                self.provider_warning_counts.get("openalex_refs", 0) + 1
            )
            logger.warning("OpenAlex reference lookup failed for paper=%r: %s", paper.paper_id, reason)
            return [], [f"openalex_refs: {reason}"]
