"""OpenAI provider supporting both the Responses API and Chat Completions."""

from __future__ import annotations

import json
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

_PASSTHROUGH_CHAT = {
    "temperature",
    "top_p",
    "stop",
    "seed",
    "response_format",
    "reasoning_effort",
    "tool_choice",
    "presence_penalty",
    "frequency_penalty",
    "logit_bias",
    "n",
}
_PASSTHROUGH_RESPONSES = {"temperature", "top_p", "reasoning", "tool_choice", "truncation", "store"}


def _parse_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        val = json.loads(raw or "{}")
        return val if isinstance(val, dict) else {"_value": val}
    except (json.JSONDecodeError, TypeError):
        return {"_raw": raw}


def _dump(obj: Any) -> dict[str, Any] | None:
    try:
        d = obj.model_dump()
        return d if isinstance(d, dict) else None
    except Exception:
        return None


def chat_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Translate normalized messages into Chat Completions format."""
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "tool":
            out.append({"role": "tool", "tool_call_id": m.tool_call_id or "", "content": m.text()})
            continue
        msg: dict[str, Any] = {"role": m.role, "content": m.content}
        if m.name:
            msg["name"] = m.name
        if m.role == "assistant" and m.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.get("id") or f"call_{i}",
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": json.dumps(tc.get("arguments", {})),
                    },
                }
                for i, tc in enumerate(m.tool_calls)
            ]
            if not m.content:
                msg["content"] = None
        out.append(msg)
    return out


def chat_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    """Translate tool specs into Chat Completions ``tools``."""
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description or "",
                "parameters": t.parameters,
            },
        }
        for t in tools
    ]


def responses_input(messages: list[Message]) -> tuple[str | None, list[dict[str, Any]]]:
    """Translate normalized messages into Responses API ``instructions`` + ``input`` items."""
    system = [m.text() for m in messages if m.role == "system"]
    items: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "system":
            continue
        if m.role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": m.tool_call_id or "",
                    "output": m.text(),
                }
            )
            continue
        if m.text():
            items.append({"role": m.role, "content": m.text()})
        for i, tc in enumerate(m.tool_calls):
            items.append(
                {
                    "type": "function_call",
                    "call_id": tc.get("id") or f"call_{i}",
                    "name": tc["name"],
                    "arguments": json.dumps(tc.get("arguments", {})),
                }
            )
    return ("\n\n".join(system) if system else None), items


def responses_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    """Translate tool specs into Responses API ``tools``."""
    return [
        {
            "type": "function",
            "name": t.name,
            "description": t.description or "",
            "parameters": t.parameters,
        }
        for t in tools
    ]


class OpenAIProvider(Provider):
    """OpenAI via the official SDK. ``api: responses | chat`` (default: responses for gpt-6*)."""

    default_key_env = DEFAULT_KEY_ENV["openai"]
    use_max_completion_tokens = True

    def __init__(
        self, name: str = "openai", config: Any = None, settings: Any = None, client: Any = None
    ):
        super().__init__(name, config, settings)
        self._client = client

    # ---- client ------------------------------------------------------------------
    def _api_key(self) -> str:
        env = (self.config.api_key_env if self.config else None) or self.default_key_env
        return get_api_key(self.name, env)

    @property
    def client(self) -> Any:
        if self._client is None:
            from openai import AsyncOpenAI

            base_url = self.config.base_url if self.config else None
            self._client = AsyncOpenAI(api_key=self._api_key(), base_url=base_url, max_retries=0)
        return self._client

    def api_for(self, model: str) -> str:
        """Which OpenAI API to use for ``model``."""
        if self.config and self.config.api:
            return self.config.api
        return "responses" if model.startswith("gpt-6") else "chat"

    # ---- calls -------------------------------------------------------------------
    async def complete(self, case: TestCase, model: str, params: dict[str, Any]) -> ModelOutput:
        try:
            if self.api_for(model) == "responses":
                return await self._responses(case, model, params)
            return await self._chat(case, model, params)
        except Exception as e:
            if is_not_found(e):
                raise RetiredModelError(
                    f"{self.name}/{model} was not found; it may have been shut down. "
                    "Use baseline outputs from logs for retired models."
                ) from e
            raise

    async def _chat(self, case: TestCase, model: str, params: dict[str, Any]) -> ModelOutput:
        kwargs: dict[str, Any] = {"model": model, "messages": chat_messages(case.messages)}
        if case.tools:
            kwargs["tools"] = chat_tools(case.tools)
        for k, v in params.items():
            if k in ("max_tokens", "max_completion_tokens"):
                kwargs[
                    "max_completion_tokens" if self.use_max_completion_tokens else "max_tokens"
                ] = v
            elif k in _PASSTHROUGH_CHAT:
                kwargs[k] = v
        resp = await with_retries(
            lambda: self.client.chat.completions.create(**kwargs), max_retries=self.max_retries
        )
        choice = resp.choices[0]
        msg = choice.message
        tool_calls = [
            {"id": tc.id, "name": tc.function.name, "arguments": _parse_args(tc.function.arguments)}
            for tc in (getattr(msg, "tool_calls", None) or [])
        ]
        usage = getattr(resp, "usage", None)
        details = getattr(usage, "prompt_tokens_details", None)
        return ModelOutput(
            text=getattr(msg, "content", None),
            tool_calls=tool_calls,
            finish_reason=getattr(choice, "finish_reason", None),
            input_tokens=getattr(usage, "prompt_tokens", None),
            output_tokens=getattr(usage, "completion_tokens", None),
            cached_input_tokens=getattr(details, "cached_tokens", None),
            raw=_dump(resp),
        )

    async def _responses(self, case: TestCase, model: str, params: dict[str, Any]) -> ModelOutput:
        instructions, items = responses_input(case.messages)
        kwargs: dict[str, Any] = {"model": model, "input": items}
        if instructions:
            kwargs["instructions"] = instructions
        if case.tools:
            kwargs["tools"] = responses_tools(case.tools)
        for k, v in params.items():
            if k in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
                kwargs["max_output_tokens"] = v
            elif k == "response_format" and isinstance(v, dict):
                fmt = dict(v)
                if fmt.get("type") == "json_schema" and isinstance(fmt.get("json_schema"), dict):
                    fmt = {"type": "json_schema", **fmt["json_schema"]}
                kwargs["text"] = {"format": fmt}
            elif k in _PASSTHROUGH_RESPONSES:
                kwargs[k] = v
        resp = await with_retries(
            lambda: self.client.responses.create(**kwargs), max_retries=self.max_retries
        )
        texts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for item in getattr(resp, "output", None) or []:
            itype = getattr(item, "type", None)
            if itype == "function_call":
                tool_calls.append(
                    {
                        "id": getattr(item, "call_id", None),
                        "name": item.name,
                        "arguments": _parse_args(getattr(item, "arguments", "{}")),
                    }
                )
            elif itype == "message":
                for part in getattr(item, "content", None) or []:
                    if getattr(part, "type", None) in ("output_text", "text"):
                        texts.append(part.text)
        usage = getattr(resp, "usage", None)
        details = getattr(usage, "input_tokens_details", None)
        incomplete = getattr(resp, "incomplete_details", None)
        finish = getattr(incomplete, "reason", None) or ("tool_calls" if tool_calls else "stop")
        return ModelOutput(
            text="".join(texts) if texts else None,
            tool_calls=tool_calls,
            finish_reason=finish,
            input_tokens=getattr(usage, "input_tokens", None),
            output_tokens=getattr(usage, "output_tokens", None),
            cached_input_tokens=getattr(details, "cached_tokens", None),
            raw=_dump(resp),
        )

    async def embed(self, texts: list[str], model: str) -> list[list[float]]:
        resp = await with_retries(
            lambda: self.client.embeddings.create(model=model, input=texts),
            max_retries=self.max_retries,
        )
        return [list(d.embedding) for d in resp.data]
