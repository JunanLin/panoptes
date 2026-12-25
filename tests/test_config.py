import ast
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from panoptes import BackendConfig, LimitsConfig, PathsConfig
from panoptes.runner import probe_backend


def test_required_model_and_no_cloud_fallback(monkeypatch):
    with pytest.raises(ValidationError):
        BackendConfig()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "cloud")
    monkeypatch.setenv("ANTHROPIC_MODEL", "remote")
    assert BackendConfig().to_sdk_env()["ANTHROPIC_API_KEY"] == "cloud"
    with pytest.raises(ValidationError):
        BackendConfig(provider="custom-anthropic", model="fixture")
    backend = BackendConfig(
        provider="custom-anthropic",
        model="fixture",
        auth_scheme="none",
        base_url="https://proxy.invalid/prefix/v1/",
    )
    env = backend.to_sdk_env()
    assert env["ANTHROPIC_BASE_URL"] == "https://proxy.invalid/prefix"
    assert env["ANTHROPIC_API_KEY"] == env["ANTHROPIC_AUTH_TOKEN"] == ""
    assert env["CLAUDE_CODE_SUBAGENT_MODEL"] == "fixture"
    assert all(
        env[f"ANTHROPIC_DEFAULT_{tier}_MODEL"] == "fixture" for tier in ("HAIKU", "SONNET", "OPUS")
    )


@pytest.mark.parametrize("provider", ["openai-compatible", "ollama", "vllm", "llama-cpp"])
def test_openai_normalization(provider):
    cfg = BackendConfig(
        model="fixture",
        provider=provider,
        base_url="https://test.invalid/x/v1/",
        api_key="token",
        auth_scheme="bearer",
    )
    assert cfg.to_sdk_env() == {
        "OPENAI_BASE_URL": "https://test.invalid/x/v1",
        "OPENAI_API_KEY": "token",
        "OPENAI_MODEL": "fixture",
    }
    assert cfg.headers() == {"Authorization": "Bearer token"}


def test_presets_env_and_explicit_settings(tmp_path, monkeypatch):
    profile = {
        "test": {
            "provider": "custom-anthropic",
            "base_url": "https://test.invalid",
            "model": "preset",
            "auth_scheme": "bearer",
            "max_concurrency": 1,
        }
    }
    path = tmp_path / "profiles.json"
    path.write_text(json.dumps(profile))
    (tmp_path / ".env").write_text(
        f"PANOPTES_PRESETS_PATH={path}\nPANOPTES_PRESET=test\n"
        "PANOPTES_API_KEY=token\nPANOPTES_MAX_SEED_PAPERS=4\n"
    )
    assert BackendConfig().model == "preset"
    monkeypatch.setenv("PANOPTES_MODEL", "environ")
    assert BackendConfig().model == "environ"
    cfg = BackendConfig(model="explicit")
    assert cfg.model == "explicit" and cfg.max_concurrency == 1
    assert cfg.to_sdk_env()["ANTHROPIC_API_KEY"] == ""
    assert cfg.to_sdk_env()["ANTHROPIC_AUTH_TOKEN"] == "token"
    assert BackendConfig(auth_scheme="x-api-key").to_sdk_env()["ANTHROPIC_API_KEY"] == "token"
    assert LimitsConfig().max_seed_papers == 4
    assert PathsConfig(zotero_data_dir=tmp_path).zotero_data_dir == tmp_path
    with pytest.raises(ValidationError):
        BackendConfig(preset="unknown")


def test_probe(monkeypatch):
    import httpx

    def mock_get(url, headers, timeout):
        assert url == "https://proxy.invalid/v1/models"
        assert headers["x-api-key"] == "test"
        return httpx.Response(200, json={"data": [{"id": "demo"}]})

    monkeypatch.setattr(httpx, "get", mock_get)
    result = probe_backend(
        BackendConfig(model="demo", base_url="https://proxy.invalid/v1", api_key="test")
    )
    assert result["available"] and result["latency_ms"] >= 0


def test_core_imports():
    import panoptes

    for name in ("config", "models", "zotero", "citations", "exporter"):
        tree = ast.parse(Path(panoptes.__file__).with_name(name + ".py").read_text())
        for node in ast.walk(tree):
            modules = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else ([node.module] if isinstance(node, ast.ImportFrom) else [])
            )
            for module in modules:
                assert module.split(".")[0] not in {
                    "claude_agent_sdk",
                    "openai",
                    "typer",
                    "click",
                    "rich",
                }
