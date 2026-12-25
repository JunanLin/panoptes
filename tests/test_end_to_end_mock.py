import asyncio
import json

import httpx
import pytest
from claude_agent_sdk import ResultMessage
from mcp.types import CallToolRequest, CallToolRequestParams
from typer.testing import CliRunner

from panoptes import BackendConfig, PanoptesSession, SearchRequest, SearchResult, run_deep_search
from panoptes.citations import CitationClient
from panoptes.cli import app
from panoptes.hooks import BIB_KEY, cited_keys
from panoptes.mcp_server import ResearchTools, create_server, sdk_server


def reply(prompt):
    if "seed" in prompt:
        return {
            "core_problem": "Memory pressure.",
            "method_summary": "Compress an index.",
            "datasets_and_metrics": ["Memory"],
            "stated_limitations": ["Latency"],
            "key_terms": ["retrieval"],
            "paper": {"citekey": "Invented"},
        }
    if "citers" in prompt:
        assert prompt["citers"][0]["citekey"] == "Zhao2024"
        return {
            "related_work": "Sketches reduce memory [@Zhao2024]. Unverified [@Fake] 10.5555/nope.",
            "synthesis": {
                "direct_improvements": [{"evidence": "Smaller index [@Zhao2024]"}],
                "paradigm_shifts": [],
                "persistent_bottlenecks": [{"issue": "Latency"}],
                "comparison_matrix": [{"paper": "[@Zhao2024]", "metric": "memory | energy"}],
            },
        }
    return {
        "proposals": [
            {
                "rank": i,
                "title": prompt.get("feedback", f"Experiment {i}"),
                "target_bottlenecks": ["Latency"],
                "mechanism": "Partition sketches.",
                "why_prior_citers_missed_it": "Unmeasured.",
                "validation_plan": {"metric": "p95"},
                "compute_scope": "low",
                "confidence_notes": "Hypothesis only.",
            }
            for i in range(1, 2 if "feedback" in prompt else 4)
        ]
    }


@pytest.fixture
def pipeline(monkeypatch, responses):
    state = {"active": 0, "peak": 0, "prompts": []}

    class FakeSDK:
        def __init__(self, options):
            assert options.mcp_servers["panoptes"]["type"] == "sdk"
            assert set(options.agents) == {
                "seed_analyst",
                "landscape_synthesizer",
                "hypothesis_architect",
            }
            assert options.hooks.keys() == {"PreToolUse", "PostToolUse"}

        async def __aenter__(self):
            state["active"] += 1
            state["peak"] = max(state["active"], state["peak"])
            await asyncio.sleep(0)
            return self

        async def __aexit__(self, *args):
            state["active"] -= 1

        async def query(self, prompt):
            self.data = json.loads(prompt)
            state["prompts"].append(self.data)

        async def receive_response(self):
            yield ResultMessage(
                "success", 2, 1, False, 1, "mock", result=json.dumps(reply(self.data))
            )

    monkeypatch.setattr("panoptes.runner.ClaudeSDKClient", FakeSDK)
    monkeypatch.setattr(
        "panoptes.mcp_server.CitationClient",
        lambda *args: CitationClient(*args, transport=responses),
    )
    monkeypatch.setenv("PANOPTES_MODEL", "fixture")
    return state


async def test_full_mock_search(pipeline):
    events = []

    async def capture(event):
        events.append(event)

    req = SearchRequest(research_idea="retrieval", min_citing_year=2023, finalized_idea_indices=[2])
    result = await run_deep_search(req, capture)
    assert SearchResult.model_validate_json(result.model_dump_json()) == result
    assert pipeline["peak"] == 2 and len(result.selected_seeds) == 2
    assert result.citing_edges[0].is_multi_seed and result.verified_registry_count == 4
    assert set(result.dropped_unverified_citations) == {"Fake", "10.5555/nope"}
    text = result.markdown_path.read_text()
    bib = result.bibtex_path.read_text()
    assert "Experiment 2" in text and "Experiment 1" not in text
    assert "10.5555/nope" not in text and "Invented" not in text and "Fake" not in bib
    assert set(cited_keys(text)) == set(BIB_KEY.findall(bib)) == {"Lin2020", "Kim2021", "Zhao2024"}
    assert [e.stage for e in events if e.status == "completed"] == [
        "triage",
        "seed_study",
        "forward_citations",
        "synthesis",
        "proposals",
        "export",
    ]


async def test_interactive_compact_and_refine(pipeline):
    session = PanoptesSession(
        SearchRequest(research_idea="test", min_citing_year=2023),
        backend=BackendConfig(max_concurrency=1),
    )
    await session.select_seeds(["SEEDA001", "Kim2021"])
    await session.run_initial_landscape()
    assert pipeline["peak"] == 1
    assert "pdf_text" not in str(pipeline["prompts"]) and "abstract" not in str(pipeline["prompts"])
    proposals = await session.refine_ideas("Merge ideas")
    assert len(proposals) == 1 and proposals[0].title == "Merge ideas"
    with pytest.raises(ValueError):
        await session.finalize_and_export([0])
    assert (await session.finalize_and_export([1])).markdown_path.exists()


async def test_openai_adapter(monkeypatch, pipeline):
    async def post(self, url, headers, **kwargs):
        assert url == "https://model.invalid/v1/chat/completions"
        assert headers == {"Authorization": "Bearer fixture"}
        data = json.loads(kwargs["json"]["messages"][1]["content"])
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={"choices": [{"message": {"content": json.dumps(reply(data))}}]},
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    cfg = BackendConfig(
        provider="vllm", base_url="https://model.invalid", auth_scheme="bearer", api_key="fixture"
    )
    session = PanoptesSession(
        SearchRequest(research_idea="retrieval", min_citing_year=2023), backend=cfg
    )
    await session.run_initial_landscape()
    assert len(session.proposals) == 3 and not pipeline["prompts"]


async def test_mcp_underlying_sdk_handlers(pipeline):
    tools = ResearchTools()
    mcp = create_server(tools)
    assert {t.name for t in await mcp.list_tools()} == {
        "zotero_search_seeds",
        "zotero_get_seed_context",
        "citations_forward_traverse",
        "export_review_artifacts",
    }
    server = sdk_server(mcp)["instance"]

    async def call(name, **args):
        request = CallToolRequest(
            method="tools/call", params=CallToolRequestParams(name=name, arguments=args)
        )
        result = await server.request_handlers[CallToolRequest](request)
        assert not result.root.isError, result.root.content
        return result.root.content

    assert "Lin2020" in str(await call("zotero_search_seeds", query="retrieval"))
    await call("zotero_get_seed_context", identifiers=["Lin2020", "Kim2021"])
    assert "Zhao2024" in str(
        await call(
            "citations_forward_traverse", seed_identifiers=["Lin2020", "Kim2021"], min_year=2023
        )
    )
    assert "references.bib" in str(
        await call(
            "export_review_artifacts",
            slug="demo",
            markdown_body="Results [@Zhao2024]",
            citekeys=["Zhao2024"],
            output_dir="outputs",
        )
    )
    with pytest.raises(ValueError):
        await tools.export("unsafe", "", [], "../outside")


def test_offline_cli():
    runner = CliRunner()
    assert "probe skipped" in runner.invoke(app, ["check-backend"]).output
    assert "Lin2020" in runner.invoke(app, ["search-seeds", "--idea", "retrieval"]).output
    result = runner.invoke(app, ["run", "--idea", "retrieval", "--seed", "Lin2020", "--dry-run"])
    assert result.exit_code == 0 and "references.bib" in result.output


async def test_stdio_round_trip(tmp_path):
    import os
    import sys

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "panoptes.cli", "mcp"],
        cwd=tmp_path,
        env={k: v for k, v in os.environ.items() if k.startswith("PANOPTES_")},
    )
    async with stdio_client(server) as (reader, writer), ClientSession(reader, writer) as client:
        await client.initialize()
        assert len((await client.list_tools()).tools) == 4
        seeds = await client.call_tool("zotero_search_seeds", {"query": "retrieval"})
        assert len(seeds.structuredContent["result"]) == 2
        context = await client.call_tool("zotero_get_seed_context", {"identifiers": ["Lin2020"]})
        assert "Battery" in context.structuredContent["result"][0]["notes"]
        exported = await client.call_tool(
            "export_review_artifacts",
            {
                "slug": "test",
                "citekeys": ["Lin2020"],
                "markdown_body": "[@Lin2020] [@unverified]",
                "output_dir": "outputs",
            },
        )
        assert not exported.isError, exported.content
        assert exported.structuredContent["dropped"] == ["unverified"]
        assert exported.structuredContent["bibtex_path"].endswith("test_references.bib")


async def test_invalid_seed_emits_error():
    events = []

    async def handler(event):
        events.append(event.stage)

    with pytest.raises(ValueError, match="Unknown Zotero"):
        await run_deep_search(
            SearchRequest(research_idea="retrieval", seed_ids=["Unknown"], dry_run=True), handler
        )
    assert events == ["triage", "error"]


def test_interactive_cli_refinement(pipeline, tmp_path):
    result = CliRunner().invoke(
        app,
        ["interactive", "--idea", "retrieval"],
        input="Lin2020, Kim2021\nKeep compute low\nexport\n1\n",
    )
    assert result.exit_code == 0, result.output
    assert "Keep compute low" in next(tmp_path.glob("outputs/*/*.md")).read_text()
