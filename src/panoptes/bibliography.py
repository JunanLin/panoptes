"""BibTeX is always reconstructed from retrieved metadata."""

from __future__ import annotations

import re
from collections.abc import Iterable

from .models import PaperRecord

ESCAPES = {c: "\\" + c for c in "&%_#${}"}
ESCAPES.update({"\\": r"\textbackslash{}", "^": r"\textasciicircum{}", "~": r"\textasciitilde{}"})


def latex_escape(value: str) -> str:
    return "".join(ESCAPES.get(c, c) for c in " ".join(value.split()))


def render_bibtex(records: Iterable[PaperRecord]) -> str:
    entries = []
    for p in records:
        kind = "misc"
        if p.venue:
            kind = (
                "inproceedings"
                if re.search(
                    r"\b(proceedings|conference|workshop|symposium|ICML|NeurIPS|ICLR|CVPR|ACL|AAAI)\b",
                    p.venue,
                    re.I,
                )
                else "article"
            )
        fields = {
            "title": p.title,
            "author": " and ".join(p.authors),
            "year": p.year,
            "booktitle" if kind == "inproceedings" else "journal": p.venue,
            "doi": p.doi,
            "url": p.open_access_url or (f"https://doi.org/{p.doi}" if p.doi else None),
            "eprint": p.arxiv_id,
        }
        body = ",\n".join(
            f"  {key} = {{{latex_escape(str(value))}}}" for key, value in fields.items() if value
        )
        entries.append(f"@{kind}{{{p.citekey},\n{body}\n}}\n")
    return "\n".join(entries)
