"""Read a run-local Zotero index without acquiring a lock on the live library."""

from __future__ import annotations

import html
import json
import logging
import re
import shutil
import sqlite3
import tempfile
import threading
from collections import defaultdict
from collections.abc import Generator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

import httpx
from pybtex.database import parse_file
from pybtex.exceptions import PybtexError
from pypdf import PdfReader

from .config import CitationConfig, PathsConfig
from .models import KEY_PATTERN, PaperRecord, make_key, normalize_doi, normalized

log = logging.getLogger(__name__)


@contextmanager
def snapshot(path: Path) -> Generator[sqlite3.Connection, None, None]:
    with tempfile.TemporaryDirectory(prefix="panoptes-") as folder:
        target = Path(folder) / path.name
        sources = [Path(str(path) + suffix) for suffix in ("", "-wal", "-shm")]

        def versions():
            result = {}
            for source in sources:
                if source.exists():
                    stat = source.stat()
                    result[source] = stat.st_size, stat.st_mtime_ns, stat.st_ino
            return result

        for _ in range(3):
            try:
                before = versions()
                for source in before:
                    shutil.copyfile(source, target.parent / source.name)
                if target.exists() and before == versions():
                    break
            except FileNotFoundError:
                pass  # A WAL checkpoint may remove sidecars while they are being copied.
            for source in sources:
                (target.parent / source.name).unlink(missing_ok=True)
        else:
            raise OSError("Library changed repeatedly while copying the snapshot")
        with closing(sqlite3.connect(target.as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA query_only=ON")
            yield db


def _tables(db: sqlite3.Connection) -> set[str]:
    return {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def _bbt(path: Path) -> dict[int, str]:
    if path.is_file():
        try:
            with snapshot(path) as db:
                for table in sorted(_tables(db)):
                    ident = '"' + table.replace('"', '""') + '"'
                    columns = {r[1].lower() for r in db.execute(f"PRAGMA table_info({ident})")}
                    for col in ("citationkey", "citekey"):
                        if {col, "itemid"} <= columns:
                            return dict(db.execute(f"SELECT itemID,{col} FROM {ident}"))
        except (OSError, sqlite3.Error) as exc:
            log.warning("Cannot read Better BibTeX keys (%s)", type(exc).__name__)
    return {}


def _clean(value: str | None) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]*>", " ", value or "")).split())


def _author(creator: dict) -> str:
    return creator.get("name") or " ".join(
        filter(None, (creator.get("firstName"), creator.get("lastName")))
    )


@dataclass
class Entry:
    paper: PaperRecord
    tags: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    pdfs: list[Path] = field(default_factory=list)


def _entry(row: dict) -> Entry | None:
    title = _clean(row.get("title", ""))
    if not title or row.get("itemType") in {"note", "attachment", "annotation"}:
        return None
    authors = row.get("authors") or [
        _author(c) for c in row.get("creators", []) if c.get("creatorType", "author") == "author"
    ]
    match = re.search(r"\b(\d{4})\b", str(row.get("date") or row.get("year")))
    year = int(match[1]) if match else None
    extra = str(row.get("extra", ""))
    pinned = re.search(r"(?im)^citation key:\s*(\S+)", extra)
    key = row.get("citationKey") or row.get("citekey") or (pinned and pinned[1])
    if not key or not re.fullmatch(KEY_PATTERN, key):
        key = make_key(authors, year, title)
    arxiv = re.search(
        r"(?:arxiv[:/]\s*|arxiv.org/abs/)([\w./-]+)", extra + " " + str(row.get("url", "")), re.I
    )
    doi = normalize_doi(row.get("DOI") or row.get("doi") or "")
    paper = PaperRecord(
        citekey=key,
        title=title,
        authors=authors,
        year=year,
        venue=row.get("publicationTitle") or row.get("proceedingsTitle") or row.get("venue"),
        doi=doi if re.fullmatch(r"10\.\d{4,9}/[^\s<>{}]+", doi) else None,
        arxiv_id=row.get("arxiv_id")
        or (arxiv and arxiv[1])
        or (row.get("archiveID") if str(row.get("repository")).lower() == "arxiv" else None),
        abstract=_clean(row.get("abstractNote") or row.get("abstract")) or None,
        zotero_key=row.get("key") or row.get("itemKey") or row.get("zotero_key"),
        in_zotero=True,
        source="zotero",
        open_access_url=row.get("open_access_url"),
    )
    tags = [t["tag"] if isinstance(t, dict) else t for t in row.get("tags", [])]
    notes = [_clean(n.get("note", "") if isinstance(n, dict) else n) for n in row.get("notes", [])]
    return Entry(paper, tags, notes)


class ZoteroLibrary:
    def __init__(
        self,
        paths: PathsConfig | None = None,
        config: CitationConfig | None = None,
        *,
        offline: bool = False,
    ):
        self.paths = paths or PathsConfig()
        self.config = config or CitationConfig()
        self.offline = offline
        self._entries: dict[str, Entry] | None = None
        self._ids: dict[str, PaperRecord] = {}
        self._titles: dict[str, list[PaperRecord]] = defaultdict(list)
        self._lock = threading.RLock()

    def _attachment(self, path: str, key: str) -> Path | None:
        if not path.lower().endswith(".pdf"):
            return None
        if path.startswith("storage:"):
            return self.paths.zotero_data_dir / "storage" / key / Path(path[8:]).name
        if path.startswith("attachments:"):
            base = self.paths.zotero_attachment_base
            return base / path[12:] if base else None
        linked = Path(path).expanduser()
        return linked if linked.is_absolute() else None

    def _sqlite(self) -> list[Entry]:
        root = self.paths.zotero_data_dir
        keys = _bbt(root / "better-bibtex.sqlite")
        with snapshot(root / "zotero.sqlite") as db:
            tables = _tables(db)
            deleted = (
                {r[0] for r in db.execute("SELECT itemID FROM deletedItems")}
                if "deletedItems" in tables
                else set()
            )
            rows = {
                i: {"key": k}
                for i, k in db.execute("SELECT itemID,key FROM items")
                if i not in deleted
            }
            for i, name, value in db.execute("""
                SELECT d.itemID, f.fieldName, v.value FROM itemData d
                JOIN fields f USING(fieldID) JOIN itemDataValues v USING(valueID)"""):
                if i in rows:
                    rows[i][name] = value
            if {"itemCreators", "creators"} <= tables:
                author_filter = (
                    "WHERE creatorTypeID IN (SELECT creatorTypeID FROM creatorTypes "
                    "WHERE creatorType IN ('author','bookAuthor'))"
                    if "creatorTypes" in tables
                    else ""
                )
                for i, first, last in db.execute(f"""
                    SELECT itemID, firstName, lastName FROM itemCreators
                    JOIN creators USING(creatorID) {author_filter} ORDER BY itemID, orderIndex"""):
                    if i in rows:
                        rows[i].setdefault("authors", []).append(
                            f"{first or ''} {last or ''}".strip()
                        )
            attachments = {}
            if "itemAttachments" in tables:
                for i, parent, path in db.execute(
                    "SELECT itemID,parentItemID,path FROM itemAttachments"
                ):
                    if i in rows:
                        attachments[i] = (parent, path or "", rows.pop(i)["key"])
            for table, cols in (("itemNotes", "note"), ("itemAnnotations", "text,comment")):
                if table in tables:
                    for i, parent, *texts in db.execute(
                        f"SELECT itemID,parentItemID,{cols} FROM {table}"
                    ):
                        rows.pop(i, None)
                        if parent in attachments:
                            parent = attachments[parent][0]
                        if i not in deleted and parent in rows:
                            rows[parent].setdefault("notes", []).extend(t for t in texts if t)
            if {"itemTags", "tags"} <= tables:
                for i, tag in db.execute("SELECT itemID,name FROM itemTags JOIN tags USING(tagID)"):
                    if i in rows:
                        rows[i].setdefault("tags", []).append(tag)
            entries = {}
            for i, row in rows.items():
                if keys.get(i):
                    row["citationKey"] = keys[i]
                if entry := _entry(row):
                    entries[i] = entry
            for parent, path, key in attachments.values():
                if parent in entries and (pdf := self._attachment(path, key)):
                    entries[parent].pdfs.append(pdf)
            return list(entries.values())

    def _json(self, items: list[dict], root: Path | None = None) -> list[Entry]:
        rows = [item.get("data", item) for item in items]
        entries = [entry for row in rows if (entry := _entry(row))]
        by_key = {e.paper.zotero_key: e for e in entries if e.paper.zotero_key}
        parents = {
            r.get("key"): r.get("parentItem") for r in rows if r.get("itemType") == "attachment"
        }
        for row in rows:
            parent = row.get("parentItem")
            if parent and (entry := by_key.get(parents.get(parent, parent))):
                entry.notes.extend(
                    _clean(row[k])
                    for k in ("note", "annotationText", "annotationComment")
                    if row.get(k)
                )
            if root and (entry := by_key.get(row.get("key") or row.get("itemKey"))):
                for attachment in row.get("attachments", []):
                    path = attachment.get("path", "")
                    if path.lower().endswith(".pdf"):
                        entry.pdfs.append(root / path)
        return entries

    def _export(self, path: Path) -> list[Entry]:
        if path.suffix.lower() == ".json":
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            return self._json(data if isinstance(data, list) else data["items"], path.parent)
        entries = []
        for key, item in parse_file(str(path), bib_format="bibtex").entries.items():
            f = item.fields
            if entry := _entry(
                {
                    **f,
                    "citekey": key,
                    "arxiv_id": f.get("eprint")
                    if f.get("archiveprefix", "").casefold() == "arxiv"
                    else None,
                    "venue": f.get("journal") or f.get("booktitle"),
                    "authors": [str(a) for a in item.persons.get("author", [])],
                    "notes": [f.get("note", "")],
                    "tags": f.get("keywords", "").split(","),
                }
            ):
                entries.append(entry)
        return entries

    def _api(self) -> list[Entry]:
        cfg = self.config
        headers = {"Zotero-API-Version": "3"}
        if cfg.zotero_api_key:
            headers["Zotero-API-Key"] = cfg.zotero_api_key
        library = cfg.zotero_library_id or "0"
        if not library.startswith(("users/", "groups/")):
            library = "users/" + library
        url = f"{cfg.zotero_api_base.rstrip('/')}/{library}/items"
        items = []
        with httpx.Client(headers=headers, timeout=cfg.timeout_s) as client:
            while True:
                response = client.get(url, params={"limit": 100, "start": len(items)})
                response.raise_for_status()
                page = response.json()
                items.extend(page)
                if len(page) < 100 or len(items) >= int(
                    response.headers.get("Total-Results", 2**63)
                ):
                    break
        return self._json(items)

    def _load(self) -> list[Entry]:
        if (self.paths.zotero_data_dir / "zotero.sqlite").is_file():
            try:
                if entries := self._sqlite():
                    return entries
            except (sqlite3.Error, OSError) as exc:
                log.warning("Zotero snapshot unavailable (%s)", type(exc).__name__)
        path = self.paths.zotero_export_path
        if path and path.is_file():
            try:
                if entries := self._export(path):
                    return entries
            except (ValueError, KeyError, OSError, PybtexError) as exc:
                log.warning("Zotero export unavailable (%s)", type(exc).__name__)
        if not self.offline and self.config.zotero_library_id:
            return self._api()
        return []

    @property
    def entries(self) -> dict[str, Entry]:
        with self._lock:
            if self._entries is None:
                entries = {}
                for entry in self._load():
                    paper = entry.paper
                    key = paper.citekey
                    number = 1
                    while paper.citekey in entries:
                        number += 1
                        paper.citekey = f"{key}-{number}"
                    entries[paper.citekey] = entry
                    for identifier in (paper.citekey, paper.doi, paper.zotero_key):
                        if identifier:
                            self._ids[identifier.casefold()] = paper
                    self._titles[normalized(paper.title)].append(paper)
                self._entries = entries
            return self._entries

    def search_library(self, query: str, limit: int = 15) -> list[PaperRecord]:
        tokens = set(normalized(query).split()) - {
            "a",
            "an",
            "the",
            "on",
            "of",
            "in",
            "for",
            "and",
            "to",
        }
        ranked = []
        for entry in self.entries.values():
            p = entry.paper
            score = sum(
                weight * len(tokens & set(normalized(text).split()))
                for weight, text in (
                    (5, p.title),
                    (4, " ".join(entry.tags)),
                    (3, " ".join(p.authors)),
                    (2, " ".join(entry.notes)),
                    (1, p.abstract or ""),
                    (5, p.citekey),
                )
            )
            if score or not tokens:
                ranked.append((score, p))
        ranked.sort(key=lambda pair: (-pair[0], pair[1].citekey))
        return [paper for _, paper in ranked[: max(0, limit)]]

    def match(self, paper: PaperRecord) -> PaperRecord | None:
        if not self.entries:
            return None
        if paper.doi and paper.doi in self._ids:
            return self._ids[paper.doi]
        return next(
            (
                p
                for p in self._titles.get(normalized(paper.title), [])
                if not (p.doi and paper.doi and p.doi != paper.doi)
                and (not p.year or not paper.year or p.year == paper.year)
            ),
            None,
        )

    def resolve_seeds(self, identifiers: list[str]) -> list[PaperRecord]:
        if not self.entries:
            return []
        found = {}
        for identifier in identifiers:
            paper = self._ids.get(normalize_doi(identifier))
            if not paper and len(title := normalized(identifier)) >= 3:
                best = max(
                    ((SequenceMatcher(None, title, t).ratio(), t) for t in self._titles),
                    default=(0, ""),
                )
                if best[0] >= 0.85:
                    paper = self._titles[best[1]][0]
            if paper:
                found[paper.citekey] = paper
        return list(found.values())

    def extract_seed_context(self, paper: PaperRecord, max_chars: int) -> dict:
        if max_chars < 0:
            raise ValueError("max_chars cannot be negative")
        entry = self.entries.get(paper.citekey, Entry(paper))
        text = ""
        for path in entry.pdfs:
            if len(text) >= max_chars:
                break
            try:
                with path.open("rb") as stream:
                    reader = PdfReader(stream)
                    if reader.is_encrypted and not reader.decrypt(""):
                        continue
                    for page in reader.pages:
                        text += ((page.extract_text() or "") + "\n")[: max_chars - len(text)]
                        if len(text) >= max_chars:
                            break
            except Exception as exc:
                # PDF parsers can raise decoding, compression and format-specific errors.
                log.debug("PDF unavailable (%s)", type(exc).__name__)
        return {
            "paper": paper.model_dump(mode="json"),
            "tags": entry.tags,
            "notes": "\n".join(entry.notes)[:max_chars],
            "pdf_text": text.strip(),
        }
