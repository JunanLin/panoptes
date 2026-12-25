import sqlite3
from pathlib import Path

import httpx
import pytest

from panoptes.config import CitationConfig, PathsConfig
from panoptes.zotero import ZoteroLibrary, snapshot


def test_snapshot_includes_wal_and_is_readonly(tmp_path):
    path = tmp_path / "zotero.sqlite"
    live = sqlite3.connect(path)
    try:
        live.execute("PRAGMA journal_mode=WAL")
        live.executescript("""
        CREATE TABLE items(itemID INTEGER, key TEXT);
        CREATE TABLE fields(fieldID INTEGER, fieldName TEXT);
        CREATE TABLE itemData(itemID INTEGER, fieldID INTEGER,valueID INTEGER);
        CREATE TABLE itemDataValues(valueID INTEGER,value TEXT);
        CREATE TABLE creators(creatorID INTEGER,firstName TEXT,lastName TEXT);
        CREATE TABLE itemCreators(itemID INTEGER,creatorID INTEGER,orderIndex INTEGER);
        CREATE TABLE itemNotes(itemID INTEGER,parentItemID INTEGER,note TEXT);
        CREATE TABLE itemAnnotations(itemID INTEGER,parentItemID INTEGER,text TEXT,comment TEXT);
        CREATE TABLE itemAttachments(itemID INTEGER,parentItemID INTEGER,path TEXT);
        CREATE TABLE tags(tagID INTEGER,name TEXT);
        CREATE TABLE itemTags(itemID INTEGER,tagID INTEGER);
        INSERT INTO items VALUES (1,'ROOT'),(2,'FILE'),(3,'NOTE'),(4,'ANNOTATE');
        INSERT INTO fields VALUES (1,'title'),(2,'date');
        INSERT INTO itemData VALUES (1,1,1),(1,2,2);
        INSERT INTO itemDataValues VALUES (1,'The original paper'),(2,'2020-10-12');
        INSERT INTO creators VALUES (1,'Ada','Jones');
        INSERT INTO itemCreators VALUES(1,1,0);
        INSERT INTO itemNotes VALUES (3,1,'<p>Memory cost</p>');
        INSERT INTO itemAnnotations VALUES (4,2,'important quote','test comment');
        INSERT INTO itemAttachments VALUES (2,1,'storage:missing.pdf');
        INSERT INTO tags VALUES (1,'latency');
        INSERT INTO itemTags VALUES (1,1);
        """)
        live.execute("BEGIN IMMEDIATE")
        with snapshot(path) as db:
            target = Path(db.execute("PRAGMA database_list").fetchone()[2])
            assert target != path and target.is_file()
            assert Path(str(target) + "-wal").exists() and Path(str(target) + "-shm").exists()
            with pytest.raises(sqlite3.OperationalError):
                db.execute("DELETE FROM items")
        assert not target.exists()
        paths = PathsConfig(zotero_data_dir=tmp_path)
        library = ZoteroLibrary(paths)
        assert library.search_library("latency")[0].citekey == "Jones2020Original"
        bbt = sqlite3.connect(tmp_path / "better-bibtex.sqlite")
        bbt.executescript(
            "CREATE TABLE citationkey(itemID INTEGER,citationKey TEXT);"
            "INSERT INTO citationkey VALUES(1,'RealBBTKey');"
        )
        bbt.close()
        library = ZoteroLibrary(paths)
        record = library.resolve_seeds(["ROOT", "RealBBTKey", "The origina paper"])[0]
        assert record.citekey == "RealBBTKey"
        assert library.search_library("important") == [record]
        ctx = library.extract_seed_context(record, 100)
        assert "Memory cost" in ctx["notes"] and "test comment" in ctx["notes"]
        assert not ctx["pdf_text"]
        assert live.execute("SELECT count(*) FROM items").fetchone()[0] == 4
    finally:
        live.close()


def test_export_resolution_and_bounded_pdf(monkeypatch, tmp_path):
    lib = ZoteroLibrary()
    record = lib.resolve_seeds(["DOI:10.5555/Seed.A", "SEEDA001", "Lin2020"])[0]
    assert record.doi == "10.5555/seed.a" and lib.search_library("battery") == [record]
    path = tmp_path / "book.pdf"
    path.write_bytes(b"%PDF")
    lib.entries[record.citekey].pdfs.append(path)

    class Page:
        def extract_text(self):
            return "0123456789"

    class Reader:
        is_encrypted = False
        pages = [Page(), Page()]

        def __init__(self, stream):
            assert stream.read() == b"%PDF"

    monkeypatch.setattr("panoptes.zotero.PdfReader", Reader)
    ctx = lib.extract_seed_context(record, 7)
    assert ctx["pdf_text"] == "0123456" and len(ctx["notes"]) <= 7
    Reader.is_encrypted = True
    assert lib.extract_seed_context(record, 100)["pdf_text"] == ""


def test_bibtex_and_web_fallback(tmp_path, monkeypatch):
    path = tmp_path / "papers.bib"
    path.write_text("@article{RealKey, title={A test}, author={Smith, Alex}, year={2023}}")
    paths = PathsConfig(zotero_export_path=path)
    assert ZoteroLibrary(paths).resolve_seeds(["RealKey"])[0].year == 2023
    config = CitationConfig(zotero_library_id="0", zotero_api_base="https://z.invalid/api")

    def get(self, url, params):
        assert url == "https://z.invalid/api/users/0/items"
        return httpx.Response(
            200,
            request=httpx.Request("GET", url),
            json=[
                {"data": {"key": "ROOT", "title": "A test", "itemType": "journalArticle"}},
                {"data": {"parentItem": "ROOT", "itemType": "note", "note": "<p>Example</p>"}},
            ],
        )

    monkeypatch.setattr(httpx.Client, "get", get)
    paths.zotero_export_path = None
    assert not ZoteroLibrary(paths, config, offline=True).entries
    assert ZoteroLibrary(paths, config).search_library("example")[0].zotero_key == "ROOT"
