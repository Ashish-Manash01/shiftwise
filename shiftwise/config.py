"""Pydantic models for ``shiftwise.yaml`` plus the loader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

DEFAULT_CONFIG_NAME = "shiftwise.yaml"
ALL_COMPARATORS = (
    "exact",
    "json_valid",
    "json_structure",
    "json_schema",
    "tool_calls",
    "regex",
    "semantic",
    "llm_judge",
    "length",
    "refusal",
    "latency",
    "cost",
)
DEFAULT_COMPARATORS = [
    "json_valid",
    "json_structure",
    "tool_calls",
    "semantic",
    "refusal",
    "length",
]


class ConfigError(Exception):
    """Raised for missing or invalid configuration. Maps to exit code 2."""


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class ModelsConfig(_Base):
    from_: str | None = Field(default=None, alias="from")
    to: str | None = None
    judge: str | None = None
    fixer: str | None = None
    embedding: str | None = None


class MockProfile(_Base):
    """A named MockProvider behaviour profile."""

    default: list[str] = Field(default_factory=lambda: ["gold"])
    by_prompt: dict[str, list[str]] = Field(default_factory=dict)
    latency_ms: float = 400.0

    @field_validator("default", mode="before")
    @classmethod
    def _listify(cls, v: Any) -> Any:
        return [v] if isinstance(v, str) else v


class ProviderConfig(_Base):
    type: Literal["openai", "anthropic", "google", "openai_compatible", "mock"]
    base_url: str | None = None
    api_key_env: str | None = None
    api: Literal["responses", "chat"] | None = None  # OpenAI only
    api_version: str | None = None  # Anthropic only
    inference_geo: str | None = None  # Anthropic only ("us" -> 1.1x price on 4.6+)
    rate_limit_rps: float | None = None
    max_retries: int = 3
    profiles: dict[str, MockProfile] = Field(default_factory=dict)  # mock only


class DataConfig(_Base):
    source: str | None = None
    format: str | None = None
    sample: int | None = None
    stratify_by: str = "prompt_id"
    dedup: bool = True
    seed: int = 42


class ReplayConfig(_Base):
    concurrency: int = Field(default=8, ge=1)
    repeats: int = Field(default=1, ge=1)
    timeout_s: float = 60.0
    cache: bool = True


class BudgetConfig(_Base):
    max_budget_usd: float | None = None


class CustomPattern(_Base):
    name: str
    regex: str


class PrivacyConfig(_Base):
    redact: bool = False
    custom_patterns: list[CustomPattern] = Field(default_factory=list)


class ComparatorsConfig(_Base):
    default: list[str] = Field(default_factory=lambda: list(DEFAULT_COMPARATORS))
    semantic_threshold: float = 0.85
    judge_threshold: float = 0.7
    length_min_ratio: float = 0.5
    length_max_ratio: float = 2.0
    latency_max_ratio: float = 2.0
    latency_min_delta_ms: float = 500.0
    tool_order_matters: bool = True
    must_match: list[str] = Field(default_factory=list)
    must_not_match: list[str] = Field(default_factory=list)

    @field_validator("default")
    @classmethod
    def _known(cls, v: list[str]) -> list[str]:
        unknown = [c for c in v if c not in ALL_COMPARATORS]
        if unknown:
            raise ValueError(
                f"unknown comparator(s) {unknown}; choose from {list(ALL_COMPARATORS)}"
            )
        return v


class PromptConfig(_Base):
    tags: list[str] = Field(default_factory=list)
    comparators: list[str] | None = None
    expected_schema: str | dict[str, Any] | None = None
    monthly_calls: int | None = None
    source: str | None = None  # file holding the prompt, used by `shiftwise apply`
    must_match: list[str] = Field(default_factory=list)
    must_not_match: list[str] = Field(default_factory=list)

    @field_validator("comparators")
    @classmethod
    def _known(cls, v: list[str] | None) -> list[str] | None:
        if v is not None:
            unknown = [c for c in v if c not in ALL_COMPARATORS]
            if unknown:
                raise ValueError(f"unknown comparator(s) {unknown}")
        return v


class FixConfig(_Base):
    enabled: bool = False
    max_iterations: int = Field(default=3, ge=1)
    candidates_per_iteration: int = Field(default=3, ge=1)
    holdout_ratio: float = Field(default=0.3, ge=0.0, lt=1.0)
    seed: int = 42
    temperature: float = 0.0


class OptimizeConfig(_Base):
    baseline: str | None = None  # defaults to models.from
    candidates: list[str] = Field(default_factory=list)
    min_prompt_pass_rate: float = 0.95  # a prompt is "safe" on a model at or above this


class VerdictConfig(_Base):
    go_threshold: float = 0.95
    severity_overrides: dict[str, Literal["none", "low", "medium", "high", "critical"]] = Field(
        default_factory=dict
    )


class Config(_Base):
    version: int = 1
    project: str = "shiftwise-project"
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)
    data: DataConfig = Field(default_factory=DataConfig)
    replay: ReplayConfig = Field(default_factory=ReplayConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    comparators: ComparatorsConfig = Field(default_factory=ComparatorsConfig)
    prompts: dict[str, PromptConfig] = Field(default_factory=dict)
    fix: FixConfig = Field(default_factory=FixConfig)
    optimize: OptimizeConfig = Field(default_factory=OptimizeConfig)
    verdict: VerdictConfig = Field(default_factory=VerdictConfig)
    pricing: dict[str, dict[str, Any]] = Field(default_factory=dict)  # per-model overrides
    judge_temperature: float = 0.0

    # Not part of the YAML: the directory relative paths are resolved against.
    base_dir: Path = Field(default_factory=Path.cwd, exclude=True)

    @field_validator("version")
    @classmethod
    def _version(cls, v: int) -> int:
        if v != 1:
            raise ValueError("only config version 1 is supported")
        return v

    def resolve_path(self, p: str | Path) -> Path:
        """Resolve a path from the config relative to the config file's directory."""
        path = Path(p)
        return path if path.is_absolute() else (self.base_dir / path).resolve()

    def prompt_config(self, prompt_id: str) -> PromptConfig:
        """Return per-prompt overrides (empty defaults when not configured)."""
        return self.prompts.get(prompt_id, PromptConfig())

    def comparators_for(self, prompt_id: str) -> list[str]:
        """Comparators enabled for a prompt (per-prompt list wins over the global default)."""
        pc = self.prompts.get(prompt_id)
        if pc and pc.comparators is not None:
            return list(pc.comparators)
        return list(self.comparators.default)

    def schema_for(self, prompt_id: str) -> dict[str, Any] | None:
        """Load the expected JSON schema configured for a prompt, if any."""
        pc = self.prompts.get(prompt_id)
        if not pc or pc.expected_schema is None:
            return None
        if isinstance(pc.expected_schema, dict):
            return pc.expected_schema
        path = self.resolve_path(pc.expected_schema)
        try:
            data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as e:
            raise ConfigError(
                f"expected_schema file not found for prompt '{prompt_id}': {path}"
            ) from e
        except json.JSONDecodeError as e:
            raise ConfigError(f"expected_schema for '{prompt_id}' is not valid JSON: {e}") from e
        return data


def load_config(path: str | Path | None = None, *, required: bool = False) -> Config:
    """Load and validate a config file.

    If ``path`` is None, looks for ``shiftwise.yaml`` in the current directory. When no
    file is found and ``required`` is False, returns a default config.
    """
    p = Path(path) if path else Path.cwd() / DEFAULT_CONFIG_NAME
    if not p.exists():
        if path or required:
            raise ConfigError(f"Config file not found: {p}. Run `shiftwise init` to create one.")
        return Config(base_dir=Path.cwd())
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"Could not parse {p}: {e}") from e
    if not isinstance(raw, dict):
        raise ConfigError(f"{p} must contain a YAML mapping at the top level")
    try:
        cfg = Config.model_validate(raw)
    except ValidationError as e:
        lines = []
        for err in e.errors():
            loc = ".".join(str(x) for x in err["loc"])
            lines.append(f"  - {loc}: {err['msg']}")
        raise ConfigError(f"Invalid config {p}:\n" + "\n".join(lines)) from e
    cfg.base_dir = p.resolve().parent
    return cfg
