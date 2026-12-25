"""Configuration shared by the library, CLI and MCP host."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="PANOPTES_",
        env_file=".env",
        env_ignore_empty=True,
        extra="ignore",
        populate_by_name=True,
        str_strip_whitespace=True,
        hide_input_in_errors=True,
    )


Provider = Literal[
    "anthropic", "openai-compatible", "ollama", "vllm", "llama-cpp", "custom-anthropic"
]


class BackendConfig(Settings):
    provider: Provider = "anthropic"
    api_key: str | None = Field(None, repr=False)
    base_url: str | None = None
    auth_scheme: Literal["x-api-key", "bearer", "none"] = "x-api-key"
    preset: str | None = None
    presets_path: Path = Path("~/.config/panoptes/presets.json")
    model: str = Field(min_length=1)
    subagent_model: str | None = None
    cli_path: str | None = Field(default_factory=lambda: shutil.which("claude"))
    max_concurrency: int = Field(2, ge=1)
    request_timeout_s: float = Field(180.0, gt=0)
    # Conventional cloud variables are used only for their own protocol.
    anthropic_key: str | None = Field(
        None, validation_alias="ANTHROPIC_API_KEY", exclude=True, repr=False
    )
    anthropic_model: str | None = Field(None, validation_alias="ANTHROPIC_MODEL", exclude=True)
    anthropic_base: str | None = Field(None, validation_alias="ANTHROPIC_BASE_URL", exclude=True)
    openai_key: str | None = Field(
        None, validation_alias="OPENAI_API_KEY", exclude=True, repr=False
    )

    @model_validator(mode="before")
    @classmethod
    def profile(cls, values: dict) -> dict:
        if name := values.get("preset"):
            path = Path(values.get("presets_path", cls.model_fields["presets_path"].default))
            try:
                profile = json.loads(path.expanduser().read_text(encoding="utf8"))[name]
            except (OSError, KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"Cannot load preset {name!r} from {path}") from exc
            if not isinstance(profile, dict) or profile.keys() - cls.model_fields.keys():
                raise ValueError(f"Invalid fields for preset {name!r}")
            values = {**profile, **values}
        if values.get("provider", "anthropic") == "anthropic":
            for field, var in (
                ("model", "ANTHROPIC_MODEL"),
                ("base_url", "ANTHROPIC_BASE_URL"),
                ("api_key", "ANTHROPIC_API_KEY"),
            ):
                if values.get(var):
                    values.setdefault(field, values[var])
        return values

    @property
    def anthropic_wire(self) -> bool:
        return self.provider in {"anthropic", "custom-anthropic"}

    @model_validator(mode="after")
    def normalize(self) -> BackendConfig:
        if self.provider != "anthropic":
            self.subagent_model = self.subagent_model or self.model
        if self.provider == "openai-compatible" and not self.base_url:
            self.base_url = "https://api.openai.com"
            self.api_key = self.api_key or self.openai_key
        if not self.base_url and self.provider != "anthropic":
            raise ValueError("Set PANOPTES_BASE_URL for this provider")
        if self.base_url:
            parsed = urlsplit(self.base_url)
            if (
                parsed.scheme not in ("http", "https")
                or not parsed.hostname
                or parsed.query
                or parsed.fragment
                or parsed.username
            ):
                raise ValueError("Expected an HTTP(S) base URL without credentials or query")
            root = self.base_url.rstrip("/").removesuffix("/v1").rstrip("/")
            self.base_url = root if self.anthropic_wire else root + "/v1"
        return self

    def to_sdk_env(self) -> dict[str, str]:
        if not self.anthropic_wire:
            return {
                "OPENAI_BASE_URL": self.base_url or "",
                "OPENAI_MODEL": self.model,
                "OPENAI_API_KEY": "" if self.auth_scheme == "none" else self.api_key or "",
            }
        env = {
            "ANTHROPIC_MODEL": self.model,
            "API_TIMEOUT_MS": str(int(self.request_timeout_s * 1000)),
        }
        if self.base_url:
            env["ANTHROPIC_BASE_URL"] = self.base_url
        if self.provider == "custom-anthropic":
            env.update(
                {
                    f"ANTHROPIC_DEFAULT_{tier}_MODEL": self.model
                    for tier in ("HAIKU", "SONNET", "OPUS")
                }
            )
            env.update(
                ANTHROPIC_API_KEY="",
                ANTHROPIC_AUTH_TOKEN="",
                CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
            )
        if self.subagent_model:
            env["CLAUDE_CODE_SUBAGENT_MODEL"] = self.subagent_model
        if self.auth_scheme == "bearer":
            env.update(ANTHROPIC_API_KEY="", ANTHROPIC_AUTH_TOKEN=self.api_key or "")
        elif self.auth_scheme == "none":
            env.update(ANTHROPIC_API_KEY="", ANTHROPIC_AUTH_TOKEN="")
        elif self.api_key:
            env.update(ANTHROPIC_API_KEY=self.api_key, ANTHROPIC_AUTH_TOKEN="")
        return env

    def headers(self) -> dict[str, str]:
        headers = {"anthropic-version": "2023-06-01"} if self.anthropic_wire else {}
        if self.api_key and self.auth_scheme != "none":
            if self.auth_scheme == "bearer":
                headers["Authorization"] = f"Bearer {self.api_key}"
            else:
                headers["x-api-key"] = self.api_key
        return headers


class LimitsConfig(Settings):
    max_seed_papers: int = Field(5, ge=1)
    max_citing_per_seed: int = Field(25, ge=1)
    max_total_citing_analyzed: int = Field(60, ge=1)
    max_pdf_chars_per_paper: int = Field(12000, ge=0)
    cache_ttl_hours: int = Field(168, ge=0)


class PathsConfig(Settings):
    zotero_data_dir: Path = Field(
        Path.home() / "Zotero",
        validation_alias=AliasChoices("PANOPTES_ZOTERO_DATA_DIR", "ZOTERO_DATA_DIR"),
    )
    zotero_export_path: Path | None = Field(
        None, validation_alias=AliasChoices("PANOPTES_ZOTERO_EXPORT_PATH", "ZOTERO_EXPORT_PATH")
    )
    zotero_attachment_base: Path | None = None
    cache_db_path: Path = Path(".cache/panoptes_cache.sqlite")
    output_dir: Path = Path("outputs")

    @field_validator("*")
    @classmethod
    def expand(cls, path: Path | None) -> Path | None:
        return path.expanduser() if path else None


class CitationConfig(Settings):
    mailto: str | None = Field(
        None, validation_alias=AliasChoices("PANOPTES_MAILTO", "OPENALEX_MAILTO")
    )
    openalex_api_key: str | None = Field(None, validation_alias="OPENALEX_API_KEY", repr=False)
    s2_api_key: str | None = Field(None, validation_alias="S2_API_KEY", repr=False)
    zotero_api_key: str | None = Field(None, validation_alias="ZOTERO_API_KEY", repr=False)
    zotero_library_id: str | None = Field(None, validation_alias="ZOTERO_LIBRARY_ID")
    zotero_api_base: str = Field("https://api.zotero.org", validation_alias="ZOTERO_API_BASE")
    timeout_s: float = Field(20, gt=0)
    retries: int = Field(3, ge=0, le=8)
