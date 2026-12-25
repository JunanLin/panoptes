"""Render a review and a matching, registry-backed reference list."""

from __future__ import annotations

import json
import re
import tempfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from .bibliography import render_bibtex
from .config import BackendConfig
from .hooks import CitationRegistry, cited_keys, validate_and_prune_citations
from .models import ForwardCitationEdge, LandscapeSynthesis, ResearchProposal, SeedAnalysis


def slugify(value: str) -> str:
    slug = re.sub(r"[^\w-]+", "-", value.casefold()).strip("-_")
    return slug.encode()[:72].decode(errors="ignore").rstrip("-") or "review"


def _text(value) -> str:
    if isinstance(value, dict):
        return " · ".join(
            f"**{k.replace('_', ' ').capitalize()}** {_text(v)}" for k, v in value.items()
        )
    if isinstance(value, list):
        return ", ".join(map(_text, value))
    return str(value).replace("\n", " ").strip()


def _matrix(rows: list[dict]) -> str:
    columns = list(dict.fromkeys(k for row in rows for k in row))
    if not columns:
        return "_No comparable measurements supplied._"

    def line(values):
        return "| " + " | ".join(_text(v).replace("|", r"\|") for v in values) + " |"

    return "\n".join(
        [
            line(k.replace("_", " ").title() for k in columns),
            line(["---"] * len(columns)),
            *(line(row.get(k, "—") for k in columns) for row in rows),
        ]
    )


def render_review(
    idea: str,
    seeds: list[SeedAnalysis],
    edges: list[ForwardCitationEdge],
    synthesis: LandscapeSynthesis,
    proposals: list[ResearchProposal],
    related_work: str,
    *,
    dry_run: bool = False,
) -> str:
    lines = [f"# {idea}", "## Executive Summary"]
    if dry_run:
        lines.append(
            "**Offline dry run.** This is a metadata preview. Citation lookup and model analysis were skipped."
        )
    else:
        lines.append(
            f"This review traces {len(seeds)} seed works to {len(edges)} citing papers. "
            f"{sum(e.is_multi_seed for e in edges)} cite multiple seeds."
        )
        if synthesis.persistent_bottlenecks:
            lines.append(_text(synthesis.persistent_bottlenecks[0]))
        if proposals:
            lines.append(
                f"The first proposed experiment is **{proposals[0].title}**. "
                + proposals[0].mechanism
            )
    lines.append("## Seed Lineage & Deep Analysis")
    for a in seeds:
        lines.extend(
            [f"### {a.paper.title} [@{a.paper.citekey}]", a.core_problem, a.method_summary]
        )
        for heading, items in (
            ("Datasets and metrics", a.datasets_and_metrics),
            ("Stated limitations", a.stated_limitations),
            ("Key terms", a.key_terms),
        ):
            lines.append(f"**{heading}** " + (_text(items) or "Not reported."))
        if a.notes_excerpt:
            lines.append("**Notes** " + _text(a.notes_excerpt))
    lines.append("## Forward-Citation Landscape")
    if related_work:
        lines.append(related_work)
    for heading, items in (
        ("Direct Improvements", synthesis.direct_improvements),
        ("Paradigm Shifts", synthesis.paradigm_shifts),
        ("Persistent Bottlenecks", synthesis.persistent_bottlenecks),
    ):
        lines.extend(
            [
                f"### {heading}",
                "\n".join("- " + _text(x) for x in items) or "_No evidence recorded._",
            ]
        )
    lines.extend(
        [
            "### Comparison Matrix",
            _matrix(synthesis.comparison_matrix),
            "## Proposed Next Steps & Finalized Ideas",
        ]
    )
    for p in proposals:
        lines.extend(
            [
                f"### {p.rank}. {p.title}",
                "**Target bottlenecks** " + _text(p.target_bottlenecks),
                p.mechanism,
                "**Prior work** " + p.why_prior_citers_missed_it,
                "**Validation plan** " + _text(p.validation_plan),
                f"**Compute scope** {p.compute_scope}",
                "**Confidence** " + p.confidence_notes,
            ]
        )
    return "\n\n".join(line for line in lines if line)


@dataclass
class Artifacts:
    markdown_path: Path
    bibtex_path: Path
    dropped: list[str]


def write_artifacts(
    *,
    output_dir: Path,
    slug: str,
    markdown_body: str,
    registry: CitationRegistry,
    idea: str,
    run_id: str,
    backend: BackendConfig | None = None,
    seed_keys: list[str] | None = None,
    citekeys: list[str] | None = None,
    dry_run: bool = False,
) -> Artifacts:
    slug = slugify(slug)
    today = date.today()
    folder = output_dir / f"{today:%Y%m%d}_{slug}"
    folder.mkdir(parents=True, exist_ok=True)
    if folder.is_symlink():
        raise ValueError("Refusing a symbolic link as the review folder")
    body, _, dropped = validate_and_prune_citations(markdown_body, "", registry)
    records = {}
    for key in [*cited_keys(body), *(seed_keys or [])]:
        if p := registry.by_key(key):
            records[key] = p
        elif key not in dropped:
            dropped.append(key)
    for key in citekeys or []:
        if not registry.by_key(key) and key not in dropped:
            dropped.append(key)
    meta = {
        "run_id": run_id,
        "date": today.isoformat(),
        "research_idea": idea,
        "provider": backend.provider if backend else None,
        "preset": backend.preset if backend else None,
        "model": backend.model if backend else None,
        "verified_citations_count": len(records),
        "dry_run": dry_run,
    }
    front = "\n".join(
        f"{key}: {json.dumps(value, ensure_ascii=False)}" for key, value in meta.items()
    )
    bibliography = []
    for p in records.values():
        url = p.open_access_url or (
            f"https://doi.org/{p.doi}"
            if p.doi
            else f"https://openalex.org/{p.openalex_id}"
            if p.openalex_id
            else None
        )
        zotero = p.zotero_key or ("yes" if p.in_zotero else "no")
        bibliography.append(
            f"- [@{p.citekey}] {_text(p.authors)} ({p.year or 'n.d.'}). "
            f"{_text(p.title)}. DOI {p.doi or 'unavailable'} · "
            f"URL {url or 'unavailable'} · Zotero {zotero}"
        )
    md = (
        f"---\n{front}\n---\n\n{body.strip()}\n\n## Verified Bibliography\n\n"
        + "\n".join(bibliography)
        + "\n"
    )
    md, bib, removed = validate_and_prune_citations(md, render_bibtex(records.values()), registry)
    paths = Artifacts(
        folder / f"{slug}_deep_review.md",
        folder / f"{slug}_references.bib",
        list(dict.fromkeys(dropped + removed)),
    )
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        for path, content in ((paths.markdown_path, md), (paths.bibtex_path, bib)):
            (Path(tmp) / path.name).write_text(content, encoding="utf8")
        for path in (paths.markdown_path, paths.bibtex_path):
            (Path(tmp) / path.name).replace(path)
    return paths
