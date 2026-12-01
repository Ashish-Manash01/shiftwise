"""Google Gemini provider via the official ``google-genai`` SDK.

Quirk handled (Appendix C.7): deprecated Gemini models may be silently routed to a different
model. The ``model_version`` returned by the API is recorded and a mismatch with the requested
model is flagged in ``raw["model_mismatch"]``.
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


def google_contents(messages: list[Message]) -> tuple[str | None, list[dict[str, Any]]]:
    """Translate normalized messages into Gemini ``system_instruction`` + ``contents``."""
    system = [m.text() for m in messages if m.role == "system"]
    contents: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "system":
            continue
        if m.role == "tool":
            contents.append(
                {
                    "role": "user",
                    "parts": [
                        {
                            "function_response": {
                                "name": m.name or "tool",
                                "response": {"result": m.text()},
                            }
                        }
                    ],
                }
            )
            continue
        parts: list[dict[str, Any]] = []
        if m.text():
            parts.append({"text": m.text()})
        for tc in m.tool_calls:
            parts.append({"function_call": {"name": tc["name"], "args": tc.get("arguments", {})}})
        contents.append({"role": "model" if m.role == "assistant" else "user", "parts": parts})
    return ("\n\n".join(system) if system else None), contents


def google_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    """Translate tool specs into Gemini ``tools``."""
    return [
        {
            "function_declarations": [
                {"name": t.name, "description": t.description or "", "parameters": t.parameters}
                for t in tools
            ]
        }
    ]


class GoogleProvider(Provider):
    """Gemini models via ``google-genai``."""

    def __init__(
        self, name: str = "google", config: Any = None, settings: Any = None, client: Any = None
    ):
        super().__init__(name, config, settings)
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            from google import genai

            env = (self.config.api_key_env if self.config else None) or DEFAULT_KEY_ENV["google"]
            self._client = genai.Client(api_key=get_api_key(self.name, env))
        return self._client

    @staticmethod
    def build_config(
        system: str | None, tools: list[ToolSpec], params: dict[str, Any]
    ) -> dict[str, Any]:
        """Build the ``GenerateContentConfig`` dict from params."""
        cfg: dict[str, Any] = {}
        if system:
            cfg["system_instruction"] = system
        if tools:
            cfg["tools"] = google_tools(tools)
        for k, v in params.items():
            if k in ("temperature", "top_p", "top_k", "seed", "stop_sequences", "thinking_config"):
                cfg[k] = v
            elif k == "stop":
                cfg["stop_sequences"] = [v] if isinstance(v, str) else v
            elif k in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
                cfg["max_output_tokens"] = v
            elif (
                k == "response_format"
                and isinstance(v, dict)
                and v.get("type") in ("json_object", "json_schema")
            ):
                cfg["response_mime_type"] = "application/json"
                schema = (v.get("json_schema") or {}).get("schema")
                if schema:
                    cfg["response_json_schema"] = schema
        return cfg

    async def complete(self, case: TestCase, model: str, params: dict[str, Any]) -> ModelOutput:
        system, contents = google_contents(case.messages)
        config = self.build_config(system, case.tools, params)
        try:
            resp = await with_retries(
                lambda: self.client.aio.models.generate_content(
                    model=model, contents=contents, config=config
                ),
                max_retries=self.max_retries,
            )
        except Exception as e:
            if is_not_found(e):
                raise RetiredModelError(
                    f"{self.name}/{model} was not found; it may be retired."
                ) from e
            raise
        texts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        finish: str | None = None
        candidates = getattr(resp, "candidates", None) or []
        if candidates:
            cand = candidates[0]
            fr = getattr(cand, "finish_reason", None)
            finish = getattr(fr, "name", None) or (str(fr) if fr is not None else None)
            content = getattr(cand, "content", None)
            for part in getattr(content, "parts", None) or []:
                fc = getattr(part, "function_call", None)
                if fc is not None:
                    tool_calls.append(
                        {
                            "id": getattr(fc, "id", None),
                            "name": fc.name,
                            "arguments": dict(fc.args or {}),
                        }
                    )
                elif getattr(part, "text", None) and not getattr(part, "thought", False):
                    texts.append(part.text)
        usage = getattr(resp, "usage_metadata", None)
        out_tokens = getattr(usage, "candidates_token_count", None)
        thoughts = getattr(usage, "thoughts_token_count", None) or 0
        raw: dict[str, Any] = {}
        version = getattr(resp, "model_version", None)
        if version:
            raw["model_version"] = version
            if not str(version).startswith(model):
                raw["model_mismatch"] = True
                self.warn_once(
                    f"mismatch:{model}",
                    f"Requested google/{model} but the response came from '{version}'. "
                    "The model may have been silently re-routed.",
                )
        return ModelOutput(
            text="".join(texts) if texts else None,
            tool_calls=tool_calls,
            finish_reason=finish,
            input_tokens=getattr(usage, "prompt_token_count", None),
            # Gemini output prices include thinking tokens.
            output_tokens=(out_tokens + thoughts) if out_tokens is not None else None,
            cached_input_tokens=getattr(usage, "cached_content_token_count", None),
            raw=raw,
        )

    async def embed(self, texts: list[str], model: str) -> list[list[float]]:
        resp = await with_retries(
            lambda: self.client.aio.models.embed_content(model=model, contents=texts),
            max_retries=self.max_retries,
        )
        return [list(e.values) for e in resp.embeddings]
