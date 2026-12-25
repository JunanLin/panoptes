# Panoptes

Start with papers in Zotero, find later papers that cite them, and turn that evidence into a related-work draft and ranked experiments. Panoptes runs as a Python library, a CLI, or a stdio MCP server. It writes a Markdown review and a matching BibTeX file.

## Try it offline

Use Python 3.10 or newer and [uv](https://docs.astral.sh/uv/). Run these commands from a checkout. The first sync needs access to package downloads.

```sh
uv sync --locked
uv run --offline pytest

(
  export PANOPTES_ZOTERO_DATA_DIR=tests/fixtures
  export PANOPTES_ZOTERO_EXPORT_PATH=tests/fixtures/zotero.json
  uv run --offline panoptes search-seeds --idea "sparse retrieval"
  uv run --offline panoptes run --idea "sparse retrieval" --seed Lin2020 --seed Kim2021 --dry-run
)
```

The fixture contains fictional papers. The subshell keeps its settings separate from your real library. A dry run reads only local data, skips the model and citation APIs, and exports a labeled metadata preview. It can run without a model. A preview with zero seeds means the query found no matches. Use `--dry-run` for application-level offline behavior. The `uv --offline` option alone only controls dependency downloads.

A standard pip fallback in an existing Python environment is `python -m pip install -e .`. For tests, also install `pytest` and `pytest-asyncio`. The executable is `panoptes`.

## Run a review

Copy [`.env.example`](.env.example) to `.env` and fill in your settings. The model ID and any private endpoint or token are deployment choices. No local model is assumed.

```sh
uv run panoptes check-backend
uv run panoptes search-seeds --idea "sparse retrieval" --limit 10
uv run panoptes run --idea "sparse retrieval" --min-year 2023
uv run panoptes interactive --idea "sparse retrieval"
```

Repeat `--seed` to choose specific citekeys, Zotero keys, DOIs or titles. Otherwise the top matches are selected automatically. The `run` command also accepts `--provider` and `--preset`. In the interactive loop, confirm the comma-separated seeds, inspect the comparison, then enter feedback such as “Merge proposals 1 and 3 and keep compute low.” Enter `export` and select the displayed ranks, starting at 1.

Each run writes two files under `outputs/YYYYMMDD_<slug>/`.

- `<slug>_deep_review.md` includes provenance, seed analyses, related work, a comparison matrix, selected proposals and a bibliography.
- `<slug>_references.bib` contains the cited records and selected seeds. The exporter regenerates every entry from retrieved metadata. Unknown references are flagged in the text and returned in `dropped_unverified_citations`.

Runs on the same day with the same slug replace the previous pair. Use a separate output directory for previews or set `SearchRequest.output_slug` to preserve another run. `verified_registry_count` counts records seen during the run, including preview candidates. The review's `verified_citations_count` counts exported references. A registered citation establishes provenance only. Check the paper, the model's interpretation and the proposed experiments before publication.

## Backends

Explicit settings take priority over environment variables, then `.env`, then the selected JSON preset and built-in defaults. Use the `PANOPTES_` prefix for the fields in [config.py](src/panoptes/config.py), or pass keyword arguments to `BackendConfig`. For a normal run, set `PANOPTES_MODEL`. Set `PANOPTES_BASE_URL` for a private deployment, and `PANOPTES_API_KEY` only if credentials are required.

| `PANOPTES_PROVIDER` | Runner | Endpoint and authentication |
| --- | --- | --- |
| `anthropic` (default) | Claude Agent SDK | Uses the Anthropic API or a base override. Supports `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL` and `ANTHROPIC_BASE_URL`. |
| `custom-anthropic` | Claude Agent SDK | Requires a Messages-compatible endpoint, including a self-hosted server such as Strata. A final `/v1` is removed. |
| `openai-compatible` | HTTP Chat Completions | For gateways, LM Studio, SGLang or the OpenAI API. Without an override this targets the OpenAI cloud API. Set `bearer` for standard OpenAI authentication. |
| `ollama`, `vllm`, `llama-cpp` | HTTP Chat Completions | Supply the server's OpenAI-compatible base. Panoptes appends `/v1` once and uses `/chat/completions`. |

- `PANOPTES_AUTH_SCHEME` accepts `x-api-key` (default), `bearer` or `none`. Custom Anthropic bearer mode sets `ANTHROPIC_AUTH_TOKEN` and clears `ANTHROPIC_API_KEY`. Unauthenticated mode clears both. Choose `custom-anthropic` for private Messages endpoints to isolate cloud credentials.
- For direct Claude Agent SDK use with an OpenAI-only service, supply a proxy that translates Anthropic Messages, streaming and tool calls and choose `custom-anthropic`. The native Chat Completions path uses the same Python stages and MCP service functions. It does not use Claude-specific hooks or model-driven tool calls.
- `PANOPTES_SUBAGENT_MODEL` overrides the model used by the three specialist roles. A single model is sufficient. `PANOPTES_CLI_PATH` overrides the discovered `claude` executable. The SDK can use its bundled executable when none is on PATH.
- `PANOPTES_MAX_CONCURRENCY` defaults to 2. Set it to 1 for a single-slot backend. This serializes studies, disables optional model-directed reads and sends short extracts in place of raw PDF and abstract fields. `PANOPTES_REQUEST_TIMEOUT_S` defaults to 180.
- `check-backend` requests the provider's model list with the configured headers. It reports HTTP status, latency, model availability and local Zotero detection. It skips the request when no model is configured. A server without a models endpoint, or a CLI-only login, may require a separate generation test.

Optional presets live in `~/.config/panoptes/presets.json` or `PANOPTES_PRESETS_PATH`. For example, keep the URL, model ID and token in the environment and select this profile with `--preset single` or `PANOPTES_PRESET=single`.

```json
{
  "single": {
    "provider": "custom-anthropic",
    "auth_scheme": "bearer",
    "max_concurrency": 1
  }
}
```

## Sources and privacy

1. Panoptes copies `~/Zotero/zotero.sqlite` and any WAL/SHM sidecars to a temporary directory, opens the copy read-only and removes it afterward. Set `PANOPTES_ZOTERO_DATA_DIR` to change the root. Better BibTeX keys take precedence over generated author/year/title keys. Set `PANOPTES_ZOTERO_ATTACHMENT_BASE` for relative linked files.
2. The fallback is a trusted Better BibTeX JSON or BibTeX file at `PANOPTES_ZOTERO_EXPORT_PATH`. The last fallback reads the [Zotero API](https://www.zotero.org/support/dev/web_api/v3/basics) when `ZOTERO_LIBRARY_ID` is set. Use a numeric user ID or `groups/<id>`, and `ZOTERO_API_KEY` for private libraries. For a local API, supply its API root in `ZOTERO_API_BASE` and library ID `0`. API fallback reads metadata, notes and annotations. It does not download PDFs.
3. Live runs send paper identifiers and sometimes titles to [OpenAlex](https://help.openalex.org/api/) and [Semantic Scholar](https://www.semanticscholar.org/product/api) for matching, traversal and enrichment. Configure `OPENALEX_MAILTO`, optional `OPENALEX_API_KEY` and optional `S2_API_KEY`. The local SQLite response cache defaults to `.cache/panoptes_cache.sqlite` with a 168-hour TTL. A seed without a matching OpenAlex work stops traversal. Check its DOI, arXiv ID, title and year.
4. The configured model receives the idea, selected paper data, available notes, extracted text and citation evidence. Read tools may access additional Zotero candidates during SDK runs. Treat source documents, generated reviews, caches and runtime logs as private. Choose a backend you trust with those materials. Missing, encrypted or scanned PDFs can leave only metadata and notes. There is no OCR.

The default limits are 5 seeds, 25 citing papers per seed, 60 distinct citing papers analyzed and 12,000 PDF characters per paper. The [example settings](.env.example) list all overrides. Results are a bounded sample. Multi-seed citers rank first by default, followed by publication year and citation count. The graph records citation links. Context snippets remain empty when no citing passage is available.

## Embed in an app

```python
import asyncio
from panoptes import SearchRequest, StageEvent, run_deep_search

async def report(event: StageEvent) -> None:
    print(event.stage, event.status, event.message)

async def main() -> None:
    result = await run_deep_search(
        SearchRequest(research_idea="sparse retrieval", min_citing_year=2023),
        on_event=report,
    )
    print(result.markdown_path, result.bibtex_path)
    print(result.dropped_unverified_citations)

asyncio.run(main())
```

For interactive use, keep one session per review. The following goes inside an async function. You can pass `backend`, `paths`, `limits` and citation `config` directly to the constructor.

```python
from panoptes import PanoptesSession, SearchRequest

session = PanoptesSession(SearchRequest(research_idea="sparse retrieval"))
candidates = await session.preview_seeds()
if candidates:
    await session.select_seeds([p.citekey for p in candidates[:2]])
    landscape = await session.run_initial_landscape()
    proposals = await session.refine_ideas("Keep compute low and include a cache ablation.")
    result = await session.finalize_and_export([proposals[0].rank])
```

Use `model_dump(mode="json")` or `model_dump_json()` on result and event objects. Errors during a stage emit an `error` event and propagate to the caller.

## MCP and development

Run `uv run panoptes mcp` from the configured working directory. For another working directory, point the MCP host at the installed `panoptes` executable with the argument `mcp` and pass settings in its environment. Use one server process per review to keep the citation registry separate.

| Tool | Arguments |
| --- | --- |
| `zotero_search_seeds` | `query`, `limit=10` |
| `zotero_get_seed_context` | `identifiers` |
| `citations_forward_traverse` | `seed_identifiers`, `min_year=None`, `per_seed_limit=25` |
| `export_review_artifacts` | `slug`, `markdown_body`, `citekeys`, `output_dir` |

The first search query establishes the topic unless the process environment sets `PANOPTES_RESEARCH_IDEA`. Fetch seed contexts before exporting. The output directory must be inside the configured output root. Only records retrieved in this process are eligible for export.

The domain modules are independent of agent and CLI libraries. [FastMCP](src/panoptes/mcp_server.py) shares its handlers with the SDK. [PanoptesSession](src/panoptes/agent.py) manages the workflow. The [runner](src/panoptes/runner.py) dispatches the seed analyst, landscape synthesizer and hypothesis architect directly, with explicit structured context for refinements.

```sh
uv lock                 # after dependency changes
uv sync --locked
uv run --offline pytest
uv run ruff check src tests
uv run ruff format --check src tests
uv build
```

Tests use generated SQLite databases, synthetic fixtures, mocked HTTP responses and SDK messages. They also exercise the stdio server in a subprocess. No live service credentials are required.

## License

[Apache License 2.0](LICENSE)
