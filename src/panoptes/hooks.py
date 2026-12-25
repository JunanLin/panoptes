"""Run-scoped provenance and guards shared across SDK and MCP calls."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from threading import RLock
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from .bibliography import render_bibtex
from .config import LimitsConfig
from .models import KEY_PATTERN, PaperRecord, normalize_doi, normalized

if TYPE_CHECKING:
    from claude_agent_sdk.types import HookJSONOutput

READ_TOOLS = {"zotero_search_seeds", "zotero_get_seed_context", "citations_forward_traverse"}
BRACKET = re.compile(r"\[([^\[\]\n]*?@" + KEY_PATTERN + r"[^\[\]\n]*)\]")
AT_KEY = re.compile(r"(?<![\w@])@(" + KEY_PATTERN + r")")
CITE = re.compile(r"\\cite\{([^{}]+)\}")
BIB_KEY = re.compile(r"@\w+\s*[{(]\s*([^,\s]+)\s*,")
DOI = re.compile(r"(?i)(?:https?://(?:dx\.)?doi\.org/|doi:\s*)?10\.\d{4,9}/[^\s,<>\"'\]\[{}]+")


class CitationRegistry:
    def __init__(self):
        self._keys: dict[str, PaperRecord] = {}
        self._ids: dict[str, str] = {}
        self._lock = RLock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._keys)

    def register(self, paper: PaperRecord) -> PaperRecord:
        with self._lock:
            old = self._keys.get(paper.citekey)
            if old:
                if (old.doi and paper.doi and old.doi != paper.doi) or (
                    normalized(old.title) != normalized(paper.title)
                    and not (old.doi and old.doi == paper.doi)
                ):
                    raise ValueError(f"Conflicting metadata for {paper.citekey}")
                data = old.model_dump()
                data.update(
                    {k: v for k, v in paper.model_dump().items() if v not in (None, "", [])}
                )
                paper = PaperRecord.model_validate(data)
            self._keys[paper.citekey] = paper.model_copy(deep=True)
            for value in (paper.doi, paper.openalex_id, paper.s2_id):
                if value:
                    self._ids[value.casefold()] = paper.citekey
            return paper

    def get(self, key: str) -> PaperRecord | None:
        with self._lock:
            alias = normalize_doi(key).removeprefix("https://openalex.org/")
            p = self._keys.get(key) or self._keys.get(self._ids.get(alias, ""))
            return p.model_copy(deep=True) if p else None

    def by_key(self, key: str) -> PaperRecord | None:
        with self._lock:
            paper = self._keys.get(key)
            return paper.model_copy(deep=True) if paper else None

    def ingest(self, payload) -> None:
        if isinstance(payload, PaperRecord):
            self.register(payload)
        elif isinstance(payload, str):
            if payload.lstrip().startswith(("[", "{")):
                try:
                    self.ingest(json.loads(payload))
                except json.JSONDecodeError:
                    pass
        elif isinstance(payload, (list, tuple)):
            for item in payload:
                self.ingest(item)
        elif isinstance(payload, dict):
            if "citekey" in payload:
                try:
                    self.register(PaperRecord.model_validate(payload))
                except ValidationError:
                    pass
            else:
                # Never parse JSON in notes, PDFs, abstracts or other free text.
                for key in (
                    "paper",
                    "citing_paper",
                    "content",
                    "structuredContent",
                    "result",
                    "papers",
                    "edges",
                    "seeds",
                    "contexts",
                    "text",
                    "items",
                ):
                    if key in payload:
                        self.ingest(payload[key])


def guard_write(idea: str, requested: int, limits: LimitsConfig) -> None:
    if not idea.strip():
        raise ValueError("A research idea is required for export")
    if not 1 <= requested <= limits.max_citing_per_seed:
        raise ValueError("Per-seed citation limit exceeded")


class ToolGuards:
    def __init__(self, registry: CitationRegistry, research_idea: str, limits: LimitsConfig):
        self.registry, self.idea, self.limits = registry, research_idea, limits

    async def pre_tool_use(
        self, data: Mapping[str, Any], tool_use_id=None, context=None
    ) -> HookJSONOutput:
        name = data["tool_name"].split("__")[-1].lower()
        args = data.get("tool_input", {})
        try:
            cap = self.limits.max_citing_per_seed
            requested = int(args.get("per_seed_limit", args.get("max_citing_per_seed", cap)))
            if "export" in name or "write" in name or name in ("edit", "multiedit"):
                guard_write(self.idea, requested, self.limits)
            elif name == "citations_forward_traverse" and not 1 <= requested <= cap:
                raise ValueError("Per-seed citation limit exceeded")
        except (TypeError, ValueError) as exc:
            return {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": str(exc),
                }
            }
        return {}

    async def post_tool_use(
        self, data: Mapping[str, Any], tool_use_id=None, context=None
    ) -> HookJSONOutput:
        name = data["tool_name"]
        if name in READ_TOOLS or name in {"mcp__panoptes__" + t for t in READ_TOOLS}:
            self.registry.ingest(data.get("tool_response"))
        return {}


def cited_keys(text: str) -> list[str]:
    keys = [key for block in BRACKET.findall(text) for key in AT_KEY.findall(block)]
    keys.extend(key.strip() for group in CITE.findall(text) for key in group.split(","))
    return list(dict.fromkeys(keys))


def validate_and_prune_citations(
    markdown: str, bibtex: str, registry: CitationRegistry
) -> tuple[str, str, list[str]]:
    dropped = []

    def unknown(key: str) -> str:
        if key not in dropped:
            dropped.append(key)
        return f"[UNVERIFIED: {key}]"

    def bracket(match: re.Match) -> str:
        # Place warnings outside the group so surviving Pandoc markers stay parseable.
        warnings = []
        parts = []
        for part in match[1].split(";"):

            def keep_verified(token: re.Match) -> str:
                if registry.by_key(token[1]):
                    return token[0]
                warnings.append(unknown(token[1]))
                return ""

            kept = AT_KEY.sub(keep_verified, part)
            if AT_KEY.search(kept) or kept == part:
                parts.append(kept.strip())
        group = "[" + "; ".join(parts) + "]" if parts else ""
        return " ".join(filter(None, (group, *warnings)))

    def cite(match: re.Match) -> str:
        ok, bad = [], []
        for token in match[1].split(","):
            key = token.strip()
            if registry.by_key(key):
                ok.append(key)
            else:
                bad.append(unknown(key))
        return (r"\cite{" + ",".join(ok) + "}" if ok else "") + "".join(bad)

    def doi(match: re.Match) -> str:
        value = match[0].rstrip(".;:")
        while value.endswith(")") and value.count(")") > value.count("("):
            value = value[:-1]
        key = normalize_doi(re.sub(r"\\([_&%#])", r"\1", value))
        if registry.get(key):
            return match[0]
        unknown(key)
        return "[UNVERIFIED DOI]" + match[0][len(value) :]

    cleaned = DOI.sub(doi, CITE.sub(cite, BRACKET.sub(bracket, markdown)))
    DOI.sub(doi, bibtex)
    records = {}
    for key in BIB_KEY.findall(bibtex):
        if record := registry.by_key(key):
            records[key] = record
        else:
            unknown(key)
    return cleaned, render_bibtex(records.values()), dropped
