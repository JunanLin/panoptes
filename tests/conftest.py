import json
import os
import socket
from pathlib import Path

import httpx
import pytest

from panoptes.models import PaperRecord

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    for key in list(os.environ):
        if key.startswith(("PANOPTES_", "ZOTERO_", "OPENALEX_", "S2_", "ANTHROPIC_", "OPENAI_")):
            monkeypatch.delenv(key)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PANOPTES_ZOTERO_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("PANOPTES_ZOTERO_EXPORT_PATH", str(FIXTURES / "zotero.json"))

    def reject(*args, **kwargs):
        raise AssertionError("Tests must not use the network")

    monkeypatch.setattr(socket.socket, "connect", reject)
    monkeypatch.setattr(socket, "getaddrinfo", reject)


@pytest.fixture
def paper():
    return PaperRecord(
        citekey="A2020",
        title="R&D 50% #1_data",
        authors=["Lee Three"],
        year=2020,
        doi="10.5555/a_b",
        source="zotero",
        in_zotero=True,
    )


@pytest.fixture
def responses():
    data = json.loads((FIXTURES / "openalex.json").read_text())

    def handle(request):
        path = request.url.path
        params = request.url.params
        if path.endswith("/batch"):
            assert json.loads(request.content)["ids"] == ["DOI:10.5555/shared"]
            return httpx.Response(
                200,
                json=[
                    {
                        "title": "Adaptive sketches",
                        "paperId": "shared",
                        "citationCount": 12,
                        "abstract": "Sketches reduce memory.",
                        "venue": "Test Conference",
                        "externalIds": {"DOI": "10.5555/shared"},
                    }
                ],
            )
        if "/works/" in path:
            key = {"seed.a": "W1", "seed.b": "W2"}.get(path.split("/")[-1])
            return httpx.Response(200, json=data[key]) if key else httpx.Response(404)
        if "search" in params:
            return httpx.Response(200, json={"results": [data["W1"], data["W2"]]})
        assert path == "/works"
        seed_filter, _comma, cutoff = params["filter"].partition(",")
        assert cutoff in ("", "from_publication_date:2023-01-01")
        assert seed_filter in {"cites:W1", "cites:W2"}
        first = seed_filter == "cites:W1"
        page = params["cursor"]
        key = ("W3" if page == "*" else "W4") if first else "W5"
        return httpx.Response(
            200,
            json={
                "results": [data[key]],
                "meta": {"next_cursor": "second" if first and page == "*" else None},
            },
        )

    return httpx.MockTransport(handle)
