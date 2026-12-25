"""Terminal interface. Keep stdout clean for MCP stdio."""

from __future__ import annotations

import asyncio
import json
from typing import Annotated, TypedDict

import httpx
import typer
from pydantic import ValidationError

from .agent import PanoptesSession
from .citations import CitationError
from .config import BackendConfig, PathsConfig, Provider
from .mcp_server import create_server
from .models import PaperRecord, SearchRequest, SearchResult, StageEvent
from .runner import probe_backend
from .zotero import ZoteroLibrary

app = typer.Typer(
    no_args_is_help=True, help="Trace research ideas through Zotero and forward citations."
)
Idea = Annotated[str, typer.Option("--idea", help="Research topic or question.")]


def _candidates(papers: list[PaperRecord]):
    for p in papers:
        typer.echo(f"{p.citekey}  {p.year or 'n.d.'}  {p.title}")
    if not papers:
        typer.echo("No matching Zotero papers.")


async def _progress(event: StageEvent):
    typer.echo(f"[{event.stage} · {event.status}] {event.message}", err=True)


def _display(result: SearchResult):
    typer.echo(str(result.markdown_path))
    typer.echo(str(result.bibtex_path))
    if result.dropped_unverified_citations:
        typer.echo(
            "Unverified references removed — " + ", ".join(result.dropped_unverified_citations),
            err=True,
        )


@app.command()
def check_backend():
    """Report Zotero detection, model availability and endpoint latency."""
    paths = PathsConfig()
    typer.echo(f"Zotero DB detected = {(paths.zotero_data_dir / 'zotero.sqlite').is_file()}")
    typer.echo(
        f"Zotero export detected = {bool(paths.zotero_export_path and paths.zotero_export_path.is_file())}"
    )
    try:
        cfg = BackendConfig()
    except ValidationError as exc:
        if all(e["type"] == "missing" and e["loc"] == ("model",) for e in exc.errors()):
            typer.echo(
                "No model configured. Endpoint probe skipped. Set PANOPTES_MODEL to enable it."
            )
            return
        raise
    result = probe_backend(cfg)
    typer.echo(json.dumps(result, ensure_ascii=False))
    if result.get("error") or result.get("status", 500) >= 400 or result["available"] is False:
        raise typer.Exit(1)


@app.command()
def search_seeds(idea: Idea, limit: Annotated[int, typer.Option(min=1, max=100)] = 10):
    """Preview candidate seeds without contacting a model."""
    _candidates(ZoteroLibrary().search_library(idea, limit))


class BackendOverrides(TypedDict, total=False):
    provider: Provider
    preset: str


@app.command()
def run(
    idea: Idea,
    seed: Annotated[list[str] | None, typer.Option("--seed")] = None,
    min_year: Annotated[int | None, typer.Option("--min-year")] = None,
    provider: Provider | None = None,
    preset: str | None = None,
    dry_run: bool = False,
):
    """Build a review or write an offline metadata preview with --dry-run."""
    req = SearchRequest(
        research_idea=idea, seed_ids=seed or [], min_citing_year=min_year, dry_run=dry_run
    )
    overrides: BackendOverrides = {}
    if provider:
        overrides["provider"] = provider
    if preset:
        overrides["preset"] = preset
    backend = None if dry_run else BackendConfig(**overrides)

    async def workflow():
        session = PanoptesSession(req, _progress, backend=backend)
        await session.run_initial_landscape()
        _display(await session.finalize_and_export([p.rank for p in session.proposals]))

    asyncio.run(workflow())


async def _interactive(idea: str):
    session = PanoptesSession(SearchRequest(research_idea=idea), _progress)
    papers = await session.preview_seeds()
    _candidates(papers)
    default = ", ".join(p.citekey for p in papers[: session.tools.limits.max_seed_papers])
    ids = typer.prompt("Seed keys or DOIs separated by commas", default=default or None)
    await session.select_seeds([key.strip() for key in ids.split(",")])
    synthesis = await session.run_initial_landscape()
    typer.echo(session.related_work)
    typer.echo(synthesis.model_dump_json(indent=2))
    while True:
        for p in session.proposals:
            typer.echo(
                f"{p.rank}. {p.title} ({p.compute_scope})\n{p.mechanism}\n{p.validation_plan}"
            )
        feedback = typer.prompt("Refinement feedback, 'export' or 'quit'", default="export")
        if feedback == "quit":
            return
        if feedback == "export":
            ranks = typer.prompt(
                "Choose ranks", default=",".join(str(p.rank) for p in session.proposals)
            )
            try:
                selected = [int(rank) for rank in ranks.split(",")]
                _display(await session.finalize_and_export(selected))
                return
            except ValueError as exc:
                typer.echo(str(exc), err=True)
        else:
            await session.refine_ideas(feedback)


@app.command()
def interactive(idea: Idea):
    """Select seeds, inspect the landscape, refine proposals and export."""
    asyncio.run(_interactive(idea))


@app.command()
def mcp():
    """Start the stdio FastMCP server."""
    create_server().run(transport="stdio")


def main():
    try:
        app()
    except (ValueError, OSError, CitationError, RuntimeError, httpx.HTTPError) as exc:
        typer.echo(f"Panoptes — {exc}", err=True)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
