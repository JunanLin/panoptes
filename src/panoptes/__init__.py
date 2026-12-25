"""Public embedding API for Panoptes."""

from typing import TYPE_CHECKING

from .config import BackendConfig, CitationConfig, LimitsConfig, PathsConfig
from .models import (
    ForwardCitationEdge,
    LandscapeSynthesis,
    PaperRecord,
    ResearchProposal,
    SearchRequest,
    SearchResult,
    SeedAnalysis,
    StageEvent,
)

if TYPE_CHECKING:
    from .agent import PanoptesSession, run_deep_search


def __getattr__(name: str):
    """Keep standalone domain imports independent of both agent and MCP runtimes."""
    if name in {"PanoptesSession", "run_deep_search"}:
        from . import agent

        return getattr(agent, name)
    raise AttributeError(name)


__all__ = [
    "BackendConfig",
    "CitationConfig",
    "ForwardCitationEdge",
    "LandscapeSynthesis",
    "LimitsConfig",
    "PanoptesSession",
    "PaperRecord",
    "PathsConfig",
    "ResearchProposal",
    "SearchRequest",
    "SearchResult",
    "SeedAnalysis",
    "StageEvent",
    "run_deep_search",
]
