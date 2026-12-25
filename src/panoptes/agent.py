"""Async orchestration for one-shot reviews and interactive refinement."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from functools import wraps

from .config import BackendConfig, CitationConfig, LimitsConfig, PathsConfig
from .exporter import render_review
from .mcp_server import ResearchTools
from .models import (
    ForwardCitationEdge,
    LandscapeSynthesis,
    PaperRecord,
    ResearchProposal,
    SearchRequest,
    SearchResult,
    SeedAnalysis,
    Stage,
    StageEvent,
    Status,
    normalized,
)
from .runner import StageRunner

EventHandler = Callable[[StageEvent], Awaitable[None]]


def _reported(method):
    @wraps(method)
    async def wrapper(self, *args, **kwargs):
        try:
            return await method(self, *args, **kwargs)
        except Exception as exc:
            await self._event(
                "error", "completed", f"{method.__name__} failed ({type(exc).__name__})"
            )
            raise

    return wrapper


def _summary(text: str | None, idea: str, cap: int) -> str:
    """Extract short, relevant evidence sentences, retaining their source order."""
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text or "")
    terms = set(normalized(idea).split()) | {"limitation", "dataset", "metric", "results", "method"}
    ranked = sorted(
        range(len(sentences)), key=lambda i: -len(terms & set(normalized(sentences[i]).split()))
    )
    return " ".join(sentences[i] for i in sorted(ranked[:3]))[:cap]


def _empty() -> LandscapeSynthesis:
    return LandscapeSynthesis(
        direct_improvements=[], paradigm_shifts=[], persistent_bottlenecks=[], comparison_matrix=[]
    )


class PanoptesSession:
    def __init__(
        self,
        request: SearchRequest,
        on_event: EventHandler | None = None,
        *,
        backend: BackendConfig | None = None,
        paths: PathsConfig | None = None,
        limits: LimitsConfig | None = None,
        config: CitationConfig | None = None,
    ):
        self.request = request.model_copy(deep=True)
        self.on_event = on_event
        self.backend = backend if request.dry_run else backend or BackendConfig()
        self.tools = ResearchTools(
            idea=request.research_idea,
            backend=self.backend,
            paths=paths,
            limits=limits,
            config=config,
            dry_run=request.dry_run,
            prioritize_multi_seed=request.prioritize_multi_seed,
        )
        self.runner = (
            StageRunner(self.backend, self.tools) if self.backend and not request.dry_run else None
        )
        self.seeds: list[SeedAnalysis] = []
        self.edges: list[ForwardCitationEdge] = []
        self.synthesis = _empty()
        self.proposals: list[ResearchProposal] = []
        self.related_work = ""
        self._ready = False

    async def _event(self, stage: Stage, status: Status, message: str, **payload):
        if self.on_event:
            await self.on_event(
                StageEvent(stage=stage, status=status, message=message, payload=payload)
            )

    @property
    def compact(self) -> bool:
        return self.backend is not None and self.backend.max_concurrency == 1

    async def preview_seeds(self, limit: int = 10) -> list[PaperRecord]:
        return await self.tools.search(self.request.research_idea, limit)

    @_reported
    async def select_seeds(self, ids: list[str]) -> list[PaperRecord]:
        papers = await asyncio.to_thread(self.tools.resolve, ids)
        self.request.seed_ids = [p.citekey for p in papers]
        self._ready = False
        return papers

    async def _study(self, context: dict) -> SeedAnalysis:
        paper = PaperRecord.model_validate(context["paper"])
        if not self.runner:
            return SeedAnalysis(
                paper=paper,
                core_problem="Analysis skipped in dry run.",
                method_summary="",
                datasets_and_metrics=[],
                stated_limitations=[],
                key_terms=context["tags"],
            )
        idea = self.request.research_idea
        if self.compact:
            context = {
                "citekey": paper.citekey,
                "title": paper.title,
                "year": paper.year,
                "evidence": _summary(paper.abstract, idea, 480),
                "notes_summary": _summary(context["notes"], idea, 400),
                "text_summary": _summary(context["pdf_text"], idea, 800),
                "tags": context["tags"][:12],
            }
        data = await self.runner.run("seed_analyst", {"idea": idea, "seed": context})
        # Reattach the trusted source, ignoring any model-supplied metadata.
        study = SeedAnalysis.model_validate({**data, "paper": paper})
        await self._event("seed_study", "progress", f"Studied {paper.citekey}")
        return study

    def _evidence(self) -> dict:
        idea = self.request.research_idea
        seeds = [
            {
                "citekey": s.paper.citekey,
                "title": s.paper.title,
                **s.model_dump(exclude={"paper", "notes_excerpt"}),
            }
            for s in self.seeds
        ]
        papers = []
        for edge in self.edges:
            p = edge.citing_paper
            papers.append(
                {
                    "citekey": p.citekey,
                    "title": p.title,
                    "year": p.year,
                    "cites": edge.cited_seed_ids,
                    "venue": p.venue,
                    "evidence": _summary(p.abstract, idea, 240)
                    if self.compact
                    else (p.abstract or "")[:1800],
                }
            )
        return {"idea": idea, "seeds": seeds, "citers": papers}

    async def _propose(self, feedback: str = "") -> list[ResearchProposal]:
        if not self.runner:
            raise ValueError("Cannot refine an offline preview")
        await self._event(
            "proposals", "started", "Refining proposals" if feedback else "Drafting proposals"
        )
        data = {
            "idea": self.request.research_idea,
            "synthesis": self.synthesis.model_dump(),
            "related_work": self.related_work,
            "seed_keys": [s.paper.citekey for s in self.seeds],
            "citer_keys": [e.citing_paper.citekey for e in self.edges],
        }
        if feedback:
            data.update(feedback=feedback, previous=[p.model_dump() for p in self.proposals])
        result = await self.runner.run("hypothesis_architect", data)
        proposals = sorted(
            (ResearchProposal.model_validate(p) for p in result["proposals"]), key=lambda p: p.rank
        )
        if not (1 if feedback else 3) <= len(proposals) <= 5 or (
            [p.rank for p in proposals] != list(range(1, len(proposals) + 1))
        ):
            raise ValueError("Expected consecutive ranks from 1 and a valid proposal count")
        self.proposals = proposals
        await self._event("proposals", "completed", f"Prepared {len(proposals)} proposals")
        return proposals

    @_reported
    async def run_initial_landscape(self) -> LandscapeSynthesis:
        self._ready = False
        req = self.request
        limits = self.tools.limits
        await self._event("triage", "started", "Resolving Zotero seeds")
        ids = req.seed_ids
        if not ids and req.auto_seed_from_zotero:
            ids = [p.citekey for p in await self.preview_seeds(limits.max_seed_papers)]
        if not ids and not (req.dry_run and req.auto_seed_from_zotero):
            raise ValueError("No seeds selected. Specify a Zotero key or check the library path.")
        papers = await asyncio.to_thread(self.tools.resolve, ids) if ids else []
        ids = [p.citekey for p in papers]
        await self._event("triage", "completed", f"Selected {len(ids)} seeds", citekeys=ids)
        await self._event("seed_study", "started", "Reading seed contexts")
        contexts = await self.tools.contexts(ids) if ids else []
        self.seeds = []
        width = self.backend.max_concurrency if self.backend else 1
        for start in range(0, len(contexts), width):
            batch = contexts[start : start + width]
            if width == 1:
                self.seeds.append(await self._study(batch[0]))
            else:
                tasks = [asyncio.create_task(self._study(c)) for c in batch]
                try:
                    self.seeds.extend(await asyncio.gather(*tasks))
                finally:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
        await self._event(
            "seed_study",
            "completed",
            "Seed metadata collected" if req.dry_run else "Seeds analyzed",
        )
        if self.runner is None:
            for stage in ("forward_citations", "synthesis", "proposals"):
                await self._event(stage, "skipped", "Offline dry run")
        else:
            await self._event(
                "forward_citations", "started", "Resolving works and traversing citations"
            )
            self.edges = await self.tools.traverse(
                ids, req.min_citing_year, limits.max_citing_per_seed
            )
            for seed in self.seeds:
                seed.paper = self.tools.registry.by_key(seed.paper.citekey) or seed.paper
            await self._event(
                "forward_citations",
                "completed",
                f"Found {len(self.edges)} citing papers",
                multi_seed=sum(e.is_multi_seed for e in self.edges),
            )
            await self._event("synthesis", "started", "Comparing methods and limitations")
            result = await self.runner.run("landscape_synthesizer", self._evidence())
            self.synthesis = LandscapeSynthesis.model_validate(result["synthesis"])
            self.related_work = result["related_work"]
            if not isinstance(self.related_work, str) or not self.related_work.strip():
                raise ValueError("Missing related-work prose")
            await self._event("synthesis", "completed", "Landscape ready")
            await self._propose()
        self._ready = True
        return self.synthesis

    @_reported
    async def refine_ideas(self, feedback: str) -> list[ResearchProposal]:
        if not self._ready or not feedback.strip():
            raise ValueError("Run the landscape and provide refinement feedback")
        return await self._propose(feedback)

    @_reported
    async def finalize_and_export(self, idea_indices: list[int]) -> SearchResult:
        if not self._ready:
            raise ValueError("Run the initial landscape first")
        selected = [p for p in self.proposals if p.rank in idea_indices]
        if len(selected) != len(idea_indices) or (not selected and not self.request.dry_run):
            raise ValueError("Choose unique displayed proposal ranks starting at 1")
        await self._event("export", "started", "Checking citations and writing the review")
        req = self.request.model_copy(deep=True)
        req.finalized_idea_indices = idea_indices
        body = render_review(
            req.research_idea,
            self.seeds,
            self.edges,
            self.synthesis,
            selected,
            self.related_work,
            dry_run=req.dry_run,
        )
        paths = await self.tools.export(
            req.output_slug or req.research_idea,
            body,
            [],
            str(self.tools.paths.output_dir),
            seeds=[s.paper.citekey for s in self.seeds],
        )
        result = SearchResult(
            run_id=self.tools.run_id,
            request=req,
            selected_seeds=self.seeds,
            citing_edges=self.edges,
            synthesis=self.synthesis,
            proposals=selected,
            markdown_path=paths.markdown_path,
            bibtex_path=paths.bibtex_path,
            verified_registry_count=len(self.tools.registry),
            dropped_unverified_citations=paths.dropped,
        )
        await self._event(
            "export",
            "completed",
            "Review exported",
            markdown=str(paths.markdown_path),
            bibtex=str(paths.bibtex_path),
            dropped=paths.dropped,
        )
        return result


async def run_deep_search(
    request: SearchRequest, on_event: EventHandler | None = None
) -> SearchResult:
    session = PanoptesSession(request, on_event)
    await session.run_initial_landscape()
    indices = request.finalized_idea_indices
    return await session.finalize_and_export(
        indices if indices is not None else [p.rank for p in session.proposals]
    )
