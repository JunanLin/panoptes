"""OpenAlex citation traversal with optional Semantic Scholar metadata enrichment."""

from __future__ import annotations

import json
import logging
import random
import re
import sqlite3
import time
from collections.abc import Iterable, Iterator
from contextlib import closing
from pathlib import Path
from urllib.parse import quote

import httpx

from .config import CitationConfig, LimitsConfig, PathsConfig
from .models import ForwardCitationEdge, PaperRecord, make_key, normalized
from .zotero import ZoteroLibrary

OA = "https://api.openalex.org/works"
S2 = "https://api.semanticscholar.org/graph/v1/paper"
FIELDS = "title,year,authors,externalIds,abstract,venue,citationCount,openAccessPdf"
log = logging.getLogger(__name__)


class CitationError(RuntimeError):
    pass


class ApiCache:
    def __init__(self, path: Path, ttl_hours: int):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.ttl = path, ttl_hours * 3600
        with closing(sqlite3.connect(path)) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS api_cache(
                cache_key TEXT PRIMARY KEY, payload_json TEXT, fetched_at REAL)""")

    def get(self, key: str):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute(
                "SELECT payload_json FROM api_cache WHERE cache_key=? AND fetched_at>?",
                (key, time.time() - self.ttl),
            ).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, data) -> None:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO api_cache VALUES (?,?,?)",
                (key, json.dumps(data), time.time()),
            )


def _abstract(index: dict | None) -> str | None:
    words = sorted((pos, word) for word, positions in (index or {}).items() for pos in positions)
    return " ".join(word for _, word in words) or None


def _openalex(work: dict) -> PaperRecord:
    title = work.get("title") or work.get("display_name") or "Untitled work"
    authors = [
        a["author"]["display_name"]
        for a in work.get("authorships", [])
        if (a.get("author") or {}).get("display_name")
    ]
    year = work.get("publication_year")
    location = work.get("primary_location") or {}
    return PaperRecord(
        citekey=make_key(authors, year, title),
        title=title,
        authors=authors,
        year=year,
        venue=(location.get("source") or {}).get("display_name"),
        doi=work.get("doi") or (work.get("ids") or {}).get("doi"),
        openalex_id=work["id"],
        citation_count=work.get("cited_by_count"),
        abstract=_abstract(work.get("abstract_inverted_index")),
        open_access_url=(work.get("open_access") or {}).get("oa_url") or location.get("pdf_url"),
        source="openalex",
    )


def _semantic(work: dict) -> PaperRecord:
    ids = work.get("externalIds") or {}
    title = work["title"]
    authors = [a["name"] for a in work.get("authors", []) if a.get("name")]
    return PaperRecord(
        citekey=make_key(authors, work.get("year"), title),
        title=title,
        authors=authors,
        year=work.get("year"),
        venue=work.get("venue") or None,
        doi=ids.get("DOI"),
        arxiv_id=ids.get("ArXiv"),
        s2_id=work.get("paperId"),
        abstract=work.get("abstract"),
        citation_count=work.get("citationCount"),
        open_access_url=(work.get("openAccessPdf") or {}).get("url"),
        source="semantic_scholar",
    )


def _fill(paper: PaperRecord, extra: PaperRecord) -> PaperRecord:
    data = paper.model_dump()
    for key, value in extra.model_dump().items():
        if data[key] is None or data[key] in ([], ""):
            data[key] = value
    return PaperRecord.model_validate(data)


def _same_title(a: PaperRecord, b: PaperRecord) -> bool:
    return normalized(a.title) == normalized(b.title) and (not a.year or a.year == b.year)


def _aliases(p: PaperRecord) -> Iterable[tuple[str, str]]:
    for name in ("doi", "openalex_id", "s2_id"):
        if value := getattr(p, name):
            yield name, value
    if p.title != "Untitled work":
        yield "title", normalized(p.title)


class CitationClient:
    def __init__(
        self,
        library: ZoteroLibrary | None = None,
        paths: PathsConfig | None = None,
        config: CitationConfig | None = None,
        limits: LimitsConfig | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
    ):
        self.library = library
        self.config = config or CitationConfig()
        self.limits = limits or LimitsConfig()
        self.cache = ApiCache((paths or PathsConfig()).cache_db_path, self.limits.cache_ttl_hours)
        self.transport = transport

    def _request(self, url: str, params: dict | None = None, body: dict | None = None):
        params = dict(params or {})
        cache_key = json.dumps([url, params, body], sort_keys=True)
        if (cached := self.cache.get(cache_key)) is not None:
            return cached
        cfg = self.config
        headers = {"User-Agent": "panoptes/0.1 (https://github.com/JunanLin/panoptes)"}
        if url.startswith(OA):
            if cfg.mailto:
                params["mailto"] = cfg.mailto
                headers["User-Agent"] += f" (mailto:{cfg.mailto})"
            if cfg.openalex_api_key:
                params["api_key"] = cfg.openalex_api_key
        elif cfg.s2_api_key:
            headers["x-api-key"] = cfg.s2_api_key
        with httpx.Client(transport=self.transport, timeout=cfg.timeout_s) as client:
            for attempt in range(cfg.retries + 1):
                try:
                    response = client.request(
                        "POST" if body else "GET", url, params=params, headers=headers, json=body
                    )
                except httpx.TransportError as exc:
                    if attempt == cfg.retries:
                        raise CitationError(
                            f"Citation service unavailable ({type(exc).__name__})"
                        ) from None
                else:
                    if response.status_code == 404:
                        return {}
                    if response.is_success:
                        result = response.json()
                        self.cache.put(cache_key, result)
                        return result
                    if (
                        response.status_code != 429 and response.status_code < 500
                    ) or attempt == cfg.retries:
                        raise CitationError(
                            f"{response.request.url.host} returned {response.status_code}"
                        )
                time.sleep(2**attempt + random.uniform(0, 0.5))

    def _s2(self, path: str, *, ids: list[str] | None = None, query: str | None = None):
        params = {"fields": FIELDS}
        if query:
            params["query"] = query
        try:
            return self._request(f"{S2}/{path}", params, {"ids": ids} if ids else None)
        except CitationError as exc:
            log.warning("Skipping optional Semantic Scholar data (%s)", exc)
            return {}

    def _by_doi(self, doi: str) -> PaperRecord | None:
        work = self._request(f"{OA}/https://doi.org/{quote(doi, safe='/')}")
        return _openalex(work) if work else None

    def resolve_work(self, paper: PaperRecord) -> PaperRecord:
        if paper.openalex_id:
            return paper
        if paper.doi and (work := self._by_doi(paper.doi)):
            return _fill(paper, work)
        if paper.arxiv_id:
            arxiv = re.sub(r"(?i)^arxiv:\s*|v\d+$", "", paper.arxiv_id)
            if work := self._by_doi("10.48550/arXiv." + arxiv):
                return _fill(paper, work)
            if hit := self._s2("ARXIV:" + quote(arxiv, safe="")):
                matched = _semantic(hit)
                paper = _fill(paper, matched)
                if matched.doi and (work := self._by_doi(matched.doi)):
                    return _fill(paper, work)
        params = {"search": paper.title, "per_page": 10}
        if paper.year:
            params["filter"] = f"publication_year:{paper.year}"
        for item in self._request(OA, params).get("results", []):
            candidate = _openalex(item)
            if _same_title(paper, candidate) and not (
                paper.doi and candidate.doi and paper.doi != candidate.doi
            ):
                return _fill(paper, candidate)
        raise CitationError(f"No matching OpenAlex work for {paper.citekey}")

    def _enrich(self, papers: list[PaperRecord]) -> list[PaperRecord]:
        pending = {}
        for index, p in enumerate(papers):
            if p.abstract and p.venue and p.citation_count is not None:
                continue
            if p.doi or p.arxiv_id or p.s2_id:
                pending[index] = p.s2_id or ("DOI:" + p.doi if p.doi else f"ARXIV:{p.arxiv_id}")
            else:
                hits = self._s2("search/match", query=p.title).get("data") or []
                if hits and _same_title(p, match := _semantic(hits[0])):
                    papers[index] = _fill(p, match)
        for start in range(0, len(pending), 500):
            indices = list(pending)[start : start + 500]
            hits = self._s2("batch", ids=[pending[i] for i in indices])
            if isinstance(hits, list):
                for i, hit in zip(indices, hits, strict=False):
                    if hit:
                        extra = _semantic(hit)
                        if not (extra.doi and papers[i].doi and extra.doi != papers[i].doi):
                            papers[i] = _fill(papers[i], extra)
        return papers

    def _citers(self, seed: PaperRecord, year: int | None, limit: int) -> Iterator[PaperRecord]:
        filters = f"cites:{seed.openalex_id}"
        if year is not None:
            filters += f",from_publication_date:{year:04d}-01-01"
        seen = set()
        cursor = "*"
        count = 0
        while cursor and cursor not in seen and count < limit:
            seen.add(cursor)
            page = self._request(
                OA,
                {
                    "filter": filters,
                    "cursor": cursor,
                    "per_page": min(limit, 100),
                    "sort": "cited_by_count:desc",
                },
            )
            if not page.get("results"):
                break
            for item in page["results"]:
                p = _openalex(item)
                if year and (p.year or 0) < year:
                    continue
                yield p
                count += 1
                if count >= limit:
                    return
            cursor = (page.get("meta") or {}).get("next_cursor")

    def fetch_forward_citations(
        self,
        seed_works: list[PaperRecord],
        min_year: int | None = None,
        per_seed_limit: int = 25,
        *,
        prioritize_multi_seed: bool = True,
    ) -> list[ForwardCitationEdge]:
        if not 1 <= per_seed_limit <= self.limits.max_citing_per_seed:
            raise ValueError("Requested citations exceed the configured per-seed limit")
        # Maintain every alias, including those introduced by a later, richer record.
        aliases = {}
        groups: dict[int, tuple[PaperRecord, list[str]]] = {}
        serial = 0
        for seed in seed_works:
            work = self.resolve_work(seed)
            for paper in self._citers(work, min_year, per_seed_limit):
                matches = sorted({aliases[a] for a in _aliases(paper) if a in aliases})
                serial += 1
                index = matches[0] if matches else serial
                current, ids = groups.get(index, (paper, []))
                current = _fill(current, paper)
                for other in matches[1:]:
                    previous, seeds = groups.pop(other)
                    current = _fill(current, previous)
                    ids.extend(seeds)
                    for alias, target in aliases.items():
                        if target == other:
                            aliases[alias] = index
                groups[index] = current, list(dict.fromkeys([*ids, seed.citekey]))
                for alias in _aliases(paper):
                    aliases[alias] = index
        papers = self._enrich([p for p, _ in groups.values()])
        edges = []
        reserved = {p.citekey: p for p in seed_works}
        if self.library:
            # A preview can already have registered papers that weren't selected.
            reserved.update({key: entry.paper for key, entry in self.library.entries.items()})
        for paper, (_, ids) in zip(papers, groups.values(), strict=True):
            if self.library and (local := self.library.match(paper)):
                paper = _fill(paper, local)
                paper.in_zotero = True
                paper.citekey = local.citekey
                paper.zotero_key = local.zotero_key
            base = paper.citekey
            suffix = 1
            while paper.citekey in reserved and not set(_aliases(paper)).intersection(
                _aliases(reserved[paper.citekey])
            ):
                suffix += 1
                paper.citekey = f"{base}-{suffix}"
            reserved[paper.citekey] = paper
            edges.append(
                ForwardCitationEdge(
                    citing_paper=paper, cited_seed_ids=ids, is_multi_seed=len(ids) > 1
                )
            )
        edges.sort(
            key=lambda e: (
                -(prioritize_multi_seed and e.is_multi_seed),
                -(e.citing_paper.year or 0),
                -(e.citing_paper.citation_count or 0),
                e.citing_paper.citekey,
            )
        )
        return edges[: self.limits.max_total_citing_analyzed]
