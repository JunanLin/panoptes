import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from panoptes.config import LimitsConfig
from panoptes.hooks import CitationRegistry, ToolGuards, cited_keys, validate_and_prune_citations


def test_registry_thread_safety_and_integrity(paper):
    registry = CitationRegistry()
    paper.openalex_id = "https://openalex.org/W123"
    paper.s2_id = "S2"
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(registry.register, [paper] * 40))
    assert len(registry) == 1
    for k in ("W123", "https://openalex.org/W123", "S2", "https://doi.org/10.5555/A_B", "A2020"):
        assert registry.get(k) == paper
    changed = paper.model_copy(update={"doi": "10.5555/b"})
    with pytest.raises(ValueError):
        registry.register(changed)
    paper.title = "Changed"
    assert registry.by_key("A2020").title != "Changed"


async def test_hooks_guard_and_ingest_trusted_results(paper):
    registry = CitationRegistry()
    guards = ToolGuards(registry, " ", LimitsConfig())
    for tool in ("mcp__panoptes__export_review_artifacts", "Write"):
        result = await guards.pre_tool_use({"tool_name": tool})
        assert result["hookSpecificOutput"]["permissionDecision"] == "deny"
    guards.idea = "research"
    assert await guards.pre_tool_use({"tool_name": "Write"}) == {}
    assert await guards.pre_tool_use(
        {"tool_name": "Write", "tool_input": {"max_citing_per_seed": 99}}
    )
    payload = {
        "paper": paper.model_dump(),
        "notes": paper.model_copy(update={"citekey": "Fake"}).model_dump_json(),
    }
    response = {"content": [{"type": "text", "text": json.dumps(payload)}]}
    await guards.post_tool_use({"tool_name": "Other", "tool_response": response})
    assert not len(registry)
    await guards.post_tool_use(
        {"tool_name": "mcp__panoptes__zotero_get_seed_context", "tool_response": response}
    )
    assert len(registry) == 1 and registry.get("A2020") == paper


def test_forged_references_rebuilt_from_registry(paper):
    reg = CitationRegistry()
    reg.register(paper)
    md = (
        r"Evidence [@A2020] [@Fake] \cite{Ghost,A2020} https://doi.org/10.5555/lies. "
        r"Verified DOI 10.5555/a_b."
    )
    draft = r"""@article{A2020, title={Fabricated}, doi={10.5555/spoof}}
               @misc{Unknown, title={{nested}}, doi={10.5555/unknown}}"""
    clean, bib, dropped = validate_and_prune_citations(md, draft, reg)
    assert "[UNVERIFIED: Fake]" in clean and r"\cite{A2020}" in clean
    assert "10.5555/lies" not in clean and "10.5555/a_b" in clean
    assert "Fabricated" not in bib and "Unknown" not in bib and "spoof" not in bib
    assert r"10.5555/a\_b" in bib
    assert set(dropped) == {
        "Fake",
        "Ghost",
        "Unknown",
        "10.5555/lies",
        "10.5555/spoof",
        "10.5555/unknown",
    }


def test_mixed_cite_groups_keep_verified_keys(paper):
    reg = CitationRegistry()
    reg.register(paper)
    clean, _, dropped = validate_and_prune_citations("[@bad; @A2020, p. 4]", "", reg)
    assert cited_keys(clean) == ["A2020"] and "@bad" not in clean and dropped == ["bad"]
