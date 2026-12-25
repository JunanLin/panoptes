"""Domain schemas. Use model_dump(mode="json") or model_dump_json() at boundaries."""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from urllib.parse import unquote

from pydantic import BaseModel, ConfigDict, Field, field_validator


def normalize_doi(value: str) -> str:
    return re.sub(
        r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", unquote(value.strip()).lower()
    ).rstrip(".,")


def normalized(value: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", value).casefold()))


def make_key(authors: list[str], year: int | None, title: str) -> str:
    name = (authors or ["Anon"])[0].split(",")[0].split()
    word = next((w for w in normalized(title).split() if w not in {"a", "an", "the"}), "Work")
    surname = re.sub(r"[^\w]", "", name[-1]) if name else "Anon"
    return f"{surname or 'Anon'}{year or 'nd'}{word.capitalize()}"


KEY_PATTERN = r"[\w:.+/-]+"


class Schema(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, str_strip_whitespace=True, validate_assignment=True
    )


class PaperRecord(Schema):
    citekey: str = Field(pattern=f"^{KEY_PATTERN}$")
    title: str = Field(min_length=1)
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    openalex_id: str | None = None
    s2_id: str | None = None
    abstract: str | None = None
    citation_count: int | None = Field(None, ge=0)
    zotero_key: str | None = None
    in_zotero: bool = False
    open_access_url: str | None = None
    source: Literal["zotero", "openalex", "semantic_scholar"]

    @field_validator("doi")
    @classmethod
    def clean_doi(cls, value: str | None) -> str | None:
        if not value:
            return None
        doi = normalize_doi(value)
        if not re.fullmatch(r"10\.\d{4,9}/[^\s<>{}]+", doi):
            raise ValueError("Invalid DOI")
        return doi

    @field_validator("openalex_id")
    @classmethod
    def short_id(cls, value: str | None) -> str | None:
        return value.rstrip("/").split("/")[-1].upper() if value else None


class SeedAnalysis(Schema):
    paper: PaperRecord
    core_problem: str
    method_summary: str
    datasets_and_metrics: list[str]
    stated_limitations: list[str]
    key_terms: list[str]
    notes_excerpt: str | None = None


class ForwardCitationEdge(Schema):
    citing_paper: PaperRecord
    cited_seed_ids: list[str] = Field(min_length=1)
    is_multi_seed: bool
    citation_context_snippets: list[str] = Field(default_factory=list)


class LandscapeSynthesis(Schema):
    direct_improvements: list[dict]
    paradigm_shifts: list[str]
    persistent_bottlenecks: list[dict]
    comparison_matrix: list[dict]


class ResearchProposal(Schema):
    rank: int = Field(ge=1)
    title: str = Field(min_length=1)
    target_bottlenecks: list[str]
    mechanism: str
    why_prior_citers_missed_it: str
    validation_plan: dict
    compute_scope: Literal["low", "medium", "high"]
    confidence_notes: str


class SearchRequest(Schema):
    research_idea: str = Field(min_length=1)
    seed_ids: list[str] = Field(default_factory=list)
    auto_seed_from_zotero: bool = True
    min_citing_year: int | None = Field(None, ge=1, le=9999)
    prioritize_multi_seed: bool = True
    finalized_idea_indices: list[int] | None = None
    output_slug: str | None = None
    dry_run: bool = False


Stage = Literal[
    "triage", "seed_study", "forward_citations", "synthesis", "proposals", "export", "error"
]
Status = Literal["started", "progress", "completed", "skipped"]


class StageEvent(Schema):
    stage: Stage
    status: Status
    message: str
    payload: dict = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class SearchResult(Schema):
    run_id: str
    request: SearchRequest
    selected_seeds: list[SeedAnalysis]
    citing_edges: list[ForwardCitationEdge]
    synthesis: LandscapeSynthesis
    proposals: list[ResearchProposal]
    markdown_path: Path
    bibtex_path: Path
    verified_registry_count: int
    dropped_unverified_citations: list[str]
