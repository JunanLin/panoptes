import sqlite3
from contextlib import closing

import httpx
import pytest

from panoptes.citations import OA, ApiCache, CitationClient, CitationError
from panoptes.config import CitationConfig, LimitsConfig
from panoptes.zotero import ZoteroLibrary


def test_traversal_aliases_cursors_enrichment_and_ranking(responses):
    lib = ZoteroLibrary()
    client = CitationClient(lib, transport=responses)
    seeds = lib.resolve_seeds(["Lin2020", "Kim2021"])
    edges = client.fetch_forward_citations(seeds, 2023, 10)
    assert len(edges) == 2
    assert edges[0].is_multi_seed and edges[0].cited_seed_ids == ["Lin2020", "Kim2021"]
    shared = edges[0].citing_paper
    assert (
        shared.citation_count == 12
        and shared.venue == "Test Conference"
        and shared.s2_id == "shared"
    )
    assert shared.in_zotero and shared.zotero_key == "CITER003" and shared.citekey == "Zhao2024"
    assert edges[1].citing_paper.abstract == "Caches reduce latency."
    client.limits = LimitsConfig(max_total_citing_analyzed=1)
    edges = client.fetch_forward_citations(seeds, 2023, 10, prioritize_multi_seed=False)
    assert len(edges) == 1 and not edges[0].is_multi_seed
    with pytest.raises(ValueError):
        client.fetch_forward_citations(seeds, 2023, 26)


def test_cache_expiry(tmp_path, monkeypatch):
    path = tmp_path / "cache.sqlite"
    cache = ApiCache(path, 1)
    monkeypatch.setattr("panoptes.citations.time.time", lambda: 10)
    cache.put("key", {"id": "W1"})
    assert ApiCache(path, 1).get("key") == {"id": "W1"}
    monkeypatch.setattr("panoptes.citations.time.time", lambda: 3610)
    assert cache.get("key") is None


def test_retry_cache_and_politeness(monkeypatch):
    calls, delays = [], []

    def respond(request):
        calls.append(request)
        assert "panoptes" in request.headers["user-agent"]
        if "openalex" in request.url.host:
            assert request.url.params["mailto"] == "a@example.org"
            assert "x-api-key" not in request.headers
        else:
            assert request.headers["x-api-key"] == "S2secret"
        return httpx.Response({1: 429, 2: 503}.get(len(calls), 200), json={"foo": 123})

    monkeypatch.setattr("panoptes.citations.time.sleep", delays.append)
    monkeypatch.setattr("panoptes.citations.random.uniform", lambda *_: 0.25)
    cfg = CitationConfig(mailto="a@example.org", s2_api_key="S2secret", openalex_api_key="OAsecret")
    client = CitationClient(config=cfg, transport=httpx.MockTransport(respond))
    assert client._request(OA) == client._request(OA) == {"foo": 123}
    assert len(calls) == 3 and delays == [1.25, 2.25]
    client._s2("search/match", query="sample")
    with closing(sqlite3.connect(client.cache.path)) as db:
        assert "secret" not in str(db.execute("SELECT * FROM api_cache").fetchall())


def test_fallback_by_title_and_year(responses, paper):
    client = CitationClient(transport=responses)
    paper.title = "SPARSE Retrieval on small devices!"
    paper.doi = None
    assert client.resolve_work(paper).openalex_id == "W1"
    paper.year = 2010
    with pytest.raises(CitationError):
        client.resolve_work(paper)


def test_arxiv_resolution(paper):
    def mock(request):
        assert "10.48550/arXiv.2301.00123" in request.url.path
        return httpx.Response(200, json={"title": paper.title, "id": "W123"})

    paper.doi = None
    paper.arxiv_id = "2301.00123v2"
    assert (
        CitationClient(transport=httpx.MockTransport(mock)).resolve_work(paper).openalex_id
        == "W123"
    )


def test_identity_variants_merge_across_three_seeds(paper, monkeypatch):
    client = CitationClient()
    seeds = [
        paper.model_copy(update={"openalex_id": f"W{i}", "citekey": f"Seed{i}", "doi": None})
        for i in range(3)
    ]
    variants = [("W40", "One Method"), ("W40", "One Method (revised)"), ("W50", "ONE method!")]

    def citers(seed, year, limit):
        identifier, title = variants[int(seed.openalex_id[1:])]
        yield paper.model_copy(
            update={
                "doi": None,
                "title": title,
                "openalex_id": identifier,
                "abstract": "Known.",
                "venue": "Journal",
                "citation_count": 1,
                "citekey": "Shared",
            }
        )

    monkeypatch.setattr(client, "_citers", citers)
    edges = client.fetch_forward_citations(seeds)
    assert len(edges) == 1 and edges[0].is_multi_seed
    assert edges[0].cited_seed_ids == ["Seed0", "Seed1", "Seed2"]
