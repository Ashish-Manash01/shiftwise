"""Anthropic provider (Messages API) via the official SDK.

Quirk handled (Appendix C.1): from API version ``2026-10-21`` the sampling parameters
``temperature``, ``top_p`` and ``top_k`` are removed and return HTTP 400, so they are dropped
with a one-time warning and recorded in ``raw["dropped_params"]``.
"""

from __future__ import annotations

from typing import Any

from shiftwise.core.models import Message, ModelOutput, TestCase, ToolSpec
from shiftwise.providers.base import (
    DEFAULT_KEY_ENV,
    Provider,
    RetiredModelError,
    get_api_key,
    is_not_found,
    with_retries,
)

DEFAULT_API_VERSION = "2026-10-21"
SAMPLING_REMOVED_FROM = "2026-10-21"
SAMPLING_PARAMS = ("temperature", "top_p", "top_k")
_ALLOWED = {
    "max_tokens",
    "temperature",
    "top_p",
    "top_k",
    "stop_sequences",
    "metadata",
    "thinking",
    "tool_choice",
}
DEFAULT_MAX_TOKENS = 1024


def anthropic_messages(messages: list[Message]) -> tuple[str | None, list[dict[str, Any]]]:
    """Translate normalized messages into Anthropic ``system`` + ``messages``.

    Tool results become ``tool_result`` blocks inside a user turn; consecutive turns with the
    same role are merged so tool results directly follow the assistant ``tool_use`` turn.
    """
    system = [m.text() for m in messages if m.role == "system"]
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "system":
            continue
        blocks: list[dict[str, Any]] = []
        if m.role == "tool":
            role = "user"
            blocks.append(
                {"type": "tool_result", "tool_use_id": m.tool_call_id or "", "content": m.text()}
            )
        else:
            role = m.role
            if m.text():
                blocks.append({"type": "text", "text": m.text()})
            for i, tc in enumerate(m.tool_calls):
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc.get("id") or f"toolu_{i}",
                        "name": tc["name"],
                        "input": tc.get("arguments", {}),
                    }
                )
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": blocks})
    return ("\n\n".join(system) if system else None), out


def anthropic_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    """Translate tool specs into Anthropic ``tools``."""
    return [
        {"name": t.name, "description": t.description or "", "input_schema": t.parameters}
        for t in tools
    ]


class AnthropicProvider(Provider):
    """Claude models via the Anthropic Messages API."""

    def __init__(
        self, name: str = "anthropic", config: Any = None, settings: Any = None, client: Any = None
    ):
        super().__init__(name, config, settings)
        self._client = client

    @property
    def api_version(self) -> str:
        return (self.config.api_version if self.config else None) or DEFAULT_API_VERSION

    @property
    def sampling_removed(self) -> bool:
        """True when the configured API version no longer accepts sampling params."""
        return self.api_version >= SAMPLING_REMOVED_FROM

    @property
    def client(self) -> Any:
        if self._client is None:
            from anthropic import AsyncAnthropic

            env = (self.config.api_key_env if self.config else None) or DEFAULT_KEY_ENV["anthropic"]
            kwargs: dict[str, Any] = {
                "api_key": get_api_key(self.name, env),
                "max_retries": 0,
                "default_headers": {"anthropic-version": self.api_version},
            }
            if self.config and self.config.base_url:
                kwargs["base_url"] = self.config.base_url
            self._client = AsyncAnthropic(**kwargs)
        return self._client

    def build_params(self, params: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        """Filter/rename params for Anthropic. Returns ``(kwargs, dropped_sampling_params)``."""
        kwargs: dict[str, Any] = {}
        dropped: list[str] = []
        for k, v in params.items():
            if k in SAMPLING_PARAMS and self.sampling_removed:
                dropped.append(k)
                continue
            if k == "stop":
                kwargs["stop_sequences"] = [v] if isinstance(v, str) else v
            elif k in ("max_completion_tokens", "max_output_tokens"):
                kwargs["max_tokens"] = v
            elif k in _ALLOWED:
                kwargs[k] = v
        kwargs.setdefault("max_tokens", DEFAULT_MAX_TOKENS)
        if dropped:
            self.warn_once(
                "sampling",
                f"Anthropic API {self.api_version} removed {', '.join(SAMPLING_PARAMS)}; dropping "
                f"{', '.join(dropped)}. Output variance may differ from the baseline.",
            )
        return kwargs, dropped

    async def complete(self, case: TestCase, model: str, params: dict[str, Any]) -> ModelOutput:
        system, messages = anthropic_messages(case.messages)
        kwargs, dropped = self.build_params(params)
        kwargs.update({"model": model, "messages": messages})
        if system:
            kwargs["system"] = system
        if case.tools:
            kwargs["tools"] = anthropic_tools(case.tools)
        try:
            resp = await with_retries(
                lambda: self.client.messages.create(**kwargs), max_retries=self.max_retries
            )
        except Exception as e:
            if is_not_found(e):
                raise RetiredModelError(
                    f"{self.name}/{model} returned not_found_error; the model is probably retired. "
                    "Use baseline outputs from logs for retired models."
                ) from e
            raise
        texts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for block in getattr(resp, "content", None) or []:
            btype = getattr(block, "type", None)
            if btype == "text":
                texts.append(block.text)
            elif btype == "tool_use":
                tool_calls.append(
                    {"id": block.id, "name": block.name, "arguments": dict(block.input or {})}
                )
        usage = getattr(resp, "usage", None)
        raw: dict[str, Any] = {}
        try:
            raw = resp.model_dump()
        except Exception:
            raw = {}
        if dropped:
            raw["dropped_params"] = dropped
        return ModelOutput(
            text="".join(texts) if texts else None,
            tool_calls=tool_calls,
            finish_reason=getattr(resp, "stop_reason", None),
            input_tokens=getattr(usage, "input_tokens", None),
            output_tokens=getattr(usage, "output_tokens", None),
            cached_input_tokens=getattr(usage, "cache_read_input_tokens", None),
            raw=raw,
        )
