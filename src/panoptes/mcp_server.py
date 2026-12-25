"""The four FastMCP tools and their run-local state."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel

from .citations import CitationClient
from .config import BackendConfig, CitationConfig, LimitsConfig, PathsConfig
from .exporter import Artifacts, write_artifacts
from .hooks import CitationRegistry, guard_write
from .models import ForwardCitationEdge, PaperRecord
from .zotero import ZoteroLibrary

if TYPE_CHECKING:
    from claude_agent_sdk.types import McpSdkServerConfig


class ExportResponse(BaseModel):
    markdown_path: str
    bibtex_path: str
    dropped: list[str]


class ResearchTools:
    def __init__(
        self,
        *,
        idea: str = "",
        paths: PathsConfig | None = None,
        limits: LimitsConfig | None = None,
        config: CitationConfig | None = None,
        backend: BackendConfig | None = None,
        dry_run: bool = False,
        prioritize_multi_seed: bool = True,
    ):
        self.idea = idea
        self.run_id = uuid4().hex
        self.paths = paths or PathsConfig()
        self.limits = limits or LimitsConfig()
        self.config = config or CitationConfig()
        self.backend = backend
        self.dry_run = dry_run
        self.prioritize_multi_seed = prioritize_multi_seed
        self.registry = CitationRegistry()
        self.library = ZoteroLibrary(self.paths, self.config, offline=dry_run)
        self.citations = (
            None if dry_run else CitationClient(self.library, self.paths, self.config, self.limits)
        )
        self.seed_keys: list[str] = []
        self._slots = asyncio.Semaphore(backend.max_concurrency if backend else 1)

    async def search(self, query: str, limit: int = 10) -> list[PaperRecord]:
        if not 1 <= limit <= 100:
            raise ValueError("Search limit must be between 1 and 100")
        async with self._slots:
            papers = await asyncio.to_thread(self.library.search_library, query, limit)
            self.registry.ingest(papers)
            if not self.idea:
                self.idea = query
            return papers

    def resolve(self, identifiers: list[str]) -> list[PaperRecord]:
        if not 1 <= len(identifiers) <= self.limits.max_seed_papers:
            raise ValueError("Choose between 1 and the configured maximum number of seeds")
        papers = {}
        for name in identifiers:
            found = self.library.resolve_seeds([name])
            if not found:
                raise ValueError(f"Unknown Zotero seed {name!r}")
            paper = found[0]
            self.registry.register(paper)
            papers[paper.citekey] = paper
        return list(papers.values())

    async def contexts(self, identifiers: list[str]) -> list[dict]:
        async with self._slots:
            papers = await asyncio.to_thread(self.resolve, identifiers)
            contexts = [
                await asyncio.to_thread(
                    self.library.extract_seed_context, p, self.limits.max_pdf_chars_per_paper
                )
                for p in papers
            ]
            self.seed_keys = [p.citekey for p in papers]
            return contexts

    async def traverse(
        self, seed_identifiers: list[str], min_year: int | None = None, per_seed_limit: int = 25
    ) -> list[ForwardCitationEdge]:
        if not self.citations:
            raise ValueError("Citation lookup is disabled during a dry run")
        if not 1 <= per_seed_limit <= self.limits.max_citing_per_seed:
            raise ValueError("Per-seed citation limit exceeded")
        async with self._slots:
            seeds = await asyncio.to_thread(self.resolve, seed_identifiers)
            works = [
                self.registry.register(await asyncio.to_thread(self.citations.resolve_work, p))
                for p in seeds
            ]
            edges = await asyncio.to_thread(
                self.citations.fetch_forward_citations,
                works,
                min_year,
                per_seed_limit,
                prioritize_multi_seed=self.prioritize_multi_seed,
            )
            for edge in edges:
                self.registry.register(edge.citing_paper)
            return edges

    async def export(
        self,
        slug: str,
        markdown_body: str,
        citekeys: list[str],
        output_dir: str,
        *,
        seeds: list[str] | None = None,
    ) -> Artifacts:
        guard_write(self.idea, self.limits.max_citing_per_seed, self.limits)
        root = self.paths.output_dir.expanduser().resolve()
        directory = await asyncio.to_thread(lambda: Path(output_dir).expanduser().resolve())
        if not directory.is_relative_to(root):
            raise ValueError("Choose a directory under the configured output directory")
        async with self._slots:
            return await asyncio.to_thread(
                write_artifacts,
                output_dir=directory,
                slug=slug,
                markdown_body=markdown_body,
                registry=self.registry,
                idea=self.idea,
                run_id=self.run_id,
                backend=self.backend,
                seed_keys=self.seed_keys if seeds is None else seeds,
                citekeys=citekeys,
                dry_run=self.dry_run,
            )


def create_server(tools: ResearchTools | None = None) -> FastMCP:
    service = tools or ResearchTools(idea=os.getenv("PANOPTES_RESEARCH_IDEA", ""))
    mcp = FastMCP("panoptes", log_level="WARNING")

    @mcp.tool()
    async def zotero_search_seeds(query: str, limit: int = 10) -> list[PaperRecord]:
        """Find Zotero candidates. The first query sets the review topic if none is configured."""
        return await service.search(query, limit)

    @mcp.tool()
    async def zotero_get_seed_context(identifiers: list[str]) -> list[dict]:
        """Get bounded metadata, notes, annotations and PDF text for selected seeds."""
        return await service.contexts(identifiers)

    @mcp.tool()
    async def citations_forward_traverse(
        seed_identifiers: list[str], min_year: int | None = None, per_seed_limit: int = 25
    ) -> list[ForwardCitationEdge]:
        """Resolve Zotero seeds and find ranked papers citing them via OpenAlex."""
        return await service.traverse(seed_identifiers, min_year, per_seed_limit)

    @mcp.tool()
    async def export_review_artifacts(
        slug: str, markdown_body: str, citekeys: list[str], output_dir: str
    ) -> ExportResponse:
        """Export checked Markdown and cited references under the configured output root."""
        result = await service.export(slug, markdown_body, citekeys, output_dir)
        return ExportResponse(
            markdown_path=str(result.markdown_path),
            bibtex_path=str(result.bibtex_path),
            dropped=result.dropped,
        )

    return mcp


def sdk_server(server: FastMCP) -> McpSdkServerConfig:
    # The SDK consumes MCP's underlying Server (the same handlers used by stdio).
    return {"type": "sdk", "name": "panoptes", "instance": server._mcp_server}
