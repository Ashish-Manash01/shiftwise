"""Provider interface, errors, retry helper and registry."""

from __future__ import annotations

import asyncio
import logging
import os
import random
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any, TypeVar

from shiftwise.core.models import ModelOutput, TestCase

if TYPE_CHECKING:
    from shiftwise.config import Config, ProviderConfig

log = logging.getLogger("shiftwise.providers")
T = TypeVar("T")

DEFAULT_KEY_ENV = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "google": "GOOGLE_API_KEY",
}
# Built-in OpenAI-compatible endpoints usable without any config.
BUILTIN_COMPATIBLE = {
    "ollama": {"base_url": "http://localhost:11434/v1", "api_key_env": "OLLAMA_API_KEY"},
    "vllm": {"base_url": "http://localhost:8000/v1", "api_key_env": "VLLM_API_KEY"},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "api_key_env": "OPENROUTER_API_KEY"},
}
RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}


class ProviderError(Exception):
    """A provider call failed in a way the user should hear about."""


class MissingAPIKeyError(ProviderError):
    """The API key environment variable for a provider is not set."""


class RetiredModelError(ProviderError):
    """The provider says the model no longer exists (retired / shut down)."""


def parse_model_string(model: str) -> tuple[str, str]:
    """Split ``provider/model-name`` into ``(provider, model-name)``.

    Model names may themselves contain slashes (e.g. ``openrouter/meta-llama/llama-3``).
    """
    if not model or "/" not in model:
        raise ProviderError(
            f"Invalid model '{model}'. Use the form provider/model-name, e.g. openai/gpt-4o."
        )
    provider, name = model.split("/", 1)
    if not provider or not name:
        raise ProviderError(f"Invalid model '{model}'. Use the form provider/model-name.")
    return provider, name


def get_api_key(provider_name: str, env_var: str) -> str:
    """Read an API key from the environment or raise a friendly, actionable error."""
    key = os.environ.get(env_var)
    if not key:
        raise MissingAPIKeyError(
            f"{env_var} not set. Export it or set `api_key_env` for provider "
            f"'{provider_name}' in shiftwise.yaml."
        )
    return key


def status_code_of(exc: BaseException) -> int | None:
    """Best-effort extraction of an HTTP status code from an SDK exception."""
    for attr in ("status_code", "code", "status"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    resp = getattr(exc, "response", None)
    val = getattr(resp, "status_code", None)
    return val if isinstance(val, int) else None


def is_retryable(exc: BaseException) -> bool:
    """True for rate limits, server errors, timeouts and connection failures."""
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError, ConnectionError)):
        return True
    code = status_code_of(exc)
    if code is not None:
        return code in RETRYABLE_STATUS
    name = type(exc).__name__.lower()
    return "timeout" in name or "connection" in name or "ratelimit" in name


def is_not_found(exc: BaseException) -> bool:
    """True when the provider reports the model as not found (typically retired)."""
    code = status_code_of(exc)
    text = str(exc).lower()
    return (
        code == 404 or "not_found" in text or "model_not_found" in text or "does not exist" in text
    )


async def with_retries(
    fn: Callable[[], Awaitable[T]],
    *,
    max_retries: int = 3,
    base_delay: float = 1.0,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> T:
    """Call ``fn`` with exponential backoff + jitter on retryable errors."""
    attempt = 0
    while True:
        try:
            return await fn()
        except Exception as exc:
            if attempt >= max_retries or not is_retryable(exc):
                raise
            delay = base_delay * (2**attempt) + random.uniform(0, base_delay / 2)
            log.debug(
                "retrying after %s (attempt %d, sleeping %.1fs)",
                type(exc).__name__,
                attempt + 1,
                delay,
            )
            attempt += 1
            await sleep(delay)


class Provider(ABC):
    """Abstract LLM provider. Implementations translate ``TestCase`` to native format and back."""

    #: Default sampling params the provider silently drops (with a one-time warning).
    def __init__(
        self, name: str, config: ProviderConfig | None = None, settings: Config | None = None
    ):
        self.name = name
        self.config = config
        self.settings = settings
        self._warned: set[str] = set()

    @abstractmethod
    async def complete(self, case: TestCase, model: str, params: dict[str, Any]) -> ModelOutput:
        """Run one completion for ``case`` on ``model`` (name without provider prefix)."""

    async def embed(self, texts: list[str], model: str) -> list[list[float]]:
        """Return one embedding vector per text."""
        raise ProviderError(
            f"Provider '{self.name}' does not support embeddings. Set models.embedding to an "
            "openai/, google/ or local/ embedding model."
        )

    def warn_once(self, key: str, message: str) -> None:
        """Log a warning only the first time ``key`` is seen for this provider instance."""
        if key not in self._warned:
            self._warned.add(key)
            log.warning(message)

    @property
    def max_retries(self) -> int:
        return self.config.max_retries if self.config else 3


class ProviderRegistry:
    """Creates and caches provider instances by provider name."""

    def __init__(self, settings: Config | None = None):
        from shiftwise.config import Config

        self.settings = settings or Config()
        self._instances: dict[str, Provider] = {}

    def register(self, name: str, provider: Provider) -> None:
        """Register a pre-built provider instance (handy in tests)."""
        self._instances[name] = provider

    def provider_config(self, name: str) -> ProviderConfig | None:
        """Return the effective config for a provider name (explicit, built-in or None)."""
        from shiftwise.config import ProviderConfig

        if name in self.settings.providers:
            return self.settings.providers[name]
        if name in BUILTIN_COMPATIBLE:
            b = BUILTIN_COMPATIBLE[name]
            return ProviderConfig(
                type="openai_compatible", base_url=b["base_url"], api_key_env=b["api_key_env"]
            )
        if name in ("openai", "anthropic", "google", "mock"):
            return ProviderConfig(type=name)  # type: ignore[arg-type]
        return None

    def get(self, name: str) -> Provider:
        """Return (building on first use) the provider registered under ``name``."""
        if name in self._instances:
            return self._instances[name]
        cfg = self.provider_config(name)
        if cfg is None:
            raise ProviderError(
                f"Unknown provider '{name}'. Built-ins: openai, anthropic, google, mock, "
                f"{', '.join(BUILTIN_COMPATIBLE)}; or declare it under `providers:` in shiftwise.yaml."
            )
        provider = self._build(name, cfg)
        self._instances[name] = provider
        return provider

    def resolve(self, model: str) -> tuple[Provider, str]:
        """Return ``(provider, model_name)`` for a full ``provider/model`` string."""
        pname, mname = parse_model_string(model)
        if pname == "local":
            from shiftwise.providers.local_embed import LocalEmbeddingProvider

            if "local" not in self._instances:
                self._instances["local"] = LocalEmbeddingProvider("local")
            return self._instances["local"], mname
        return self.get(pname), mname

    def _build(self, name: str, cfg: ProviderConfig) -> Provider:
        if cfg.type == "mock":
            from shiftwise.providers.mock import MockProvider

            return MockProvider(name, cfg, self.settings)
        if cfg.type == "openai":
            from shiftwise.providers.openai_provider import OpenAIProvider

            return OpenAIProvider(name, cfg, self.settings)
        if cfg.type == "openai_compatible":
            from shiftwise.providers.openai_compatible import OpenAICompatibleProvider

            return OpenAICompatibleProvider(name, cfg, self.settings)
        if cfg.type == "anthropic":
            from shiftwise.providers.anthropic_provider import AnthropicProvider

            return AnthropicProvider(name, cfg, self.settings)
        if cfg.type == "google":
            from shiftwise.providers.google_provider import GoogleProvider

            return GoogleProvider(name, cfg, self.settings)
        raise ProviderError(f"Unsupported provider type '{cfg.type}'")  # pragma: no cover
