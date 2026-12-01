"""Real-provider translation tests using fake SDK clients (no network)."""

from __future__ import annotations

import json
from types import SimpleNamespace as NS
from typing import Any

import pytest

from shiftwise.config import Config, ProviderConfig
from shiftwise.core.models import Message, TestCase, ToolSpec
from shiftwise.providers.anthropic_provider import AnthropicProvider, anthropic_messages
from shiftwise.providers.base import (
    MissingAPIKeyError,
    ProviderError,
    ProviderRegistry,
    RetiredModelError,
    is_retryable,
    parse_model_string,
    with_retries,
)
from shiftwise.providers.google_provider import GoogleProvider
from shiftwise.providers.openai_compatible import OpenAICompatibleProvider
from shiftwise.providers.openai_provider import OpenAIProvider, chat_messages, responses_input

TOOL = ToolSpec(
    name="get_weather",
    description="w",
    parameters={"type": "object", "properties": {"city": {"type": "string"}}},
)


def tool_case() -> TestCase:
    return TestCase(
        prompt_id="w",
        messages=[
            Message(role="system", content="sys"),
            Message(role="user", content="Weather in Pune?"),
            Message(
                role="assistant",
                content="",
                tool_calls=[{"id": "c1", "name": "get_weather", "arguments": {"city": "Pune"}}],
            ),
            Message(role="tool", content="31C", tool_call_id="c1", name="get_weather"),
            Message(role="user", content="And tomorrow?"),
        ],
        tools=[TOOL],
    )


class Recorder:
    """Async callable that records kwargs and returns queued responses or raises."""

    def __init__(self, *responses: Any):
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        r = self.responses.pop(0)
        if isinstance(r, BaseException):
            raise r
        return r


class HTTPError(Exception):
    def __init__(self, status_code: int, msg: str = "err"):
        super().__init__(msg)
        self.status_code = status_code


# ------------------------------------------------------------------ helpers
def test_parse_model_string() -> None:
    assert parse_model_string("openai/gpt-4o") == ("openai", "gpt-4o")
    assert parse_model_string("openrouter/meta/llama") == ("openrouter", "meta/llama")
    for bad in ("gpt-4o", "/x", "x/", ""):
        with pytest.raises(ProviderError):
            parse_model_string(bad)


def test_is_retryable() -> None:
    assert is_retryable(HTTPError(429)) and is_retryable(HTTPError(503))
    assert not is_retryable(HTTPError(400))
    assert is_retryable(TimeoutError())

    class APIConnectionError(Exception):
        pass

    assert is_retryable(APIConnectionError())
    assert not is_retryable(ValueError())


async def test_with_retries_backoff() -> None:
    sleeps: list[float] = []

    async def fake_sleep(d: float) -> None:
        sleeps.append(d)

    rec = Recorder(HTTPError(429), HTTPError(500), "ok")
    assert await with_retries(lambda: rec(), sleep=fake_sleep, base_delay=1) == "ok"
    assert len(sleeps) == 2 and sleeps[1] > sleeps[0]
    rec = Recorder(HTTPError(400))
    with pytest.raises(HTTPError):
        await with_retries(lambda: rec(), sleep=fake_sleep)
    rec = Recorder(*[HTTPError(429)] * 3)
    with pytest.raises(HTTPError):
        await with_retries(lambda: rec(), sleep=fake_sleep, max_retries=2)


def test_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    reg = ProviderRegistry(
        Config(providers={"local": ProviderConfig(type="openai_compatible", base_url="http://x")})
    )
    assert isinstance(reg.get("mock").__class__.__name__, str)
    assert isinstance(reg.get("local"), OpenAICompatibleProvider)
    assert isinstance(reg.get("ollama"), OpenAICompatibleProvider)
    assert isinstance(reg.get("openai"), OpenAIProvider)
    assert isinstance(reg.get("anthropic"), AnthropicProvider)
    assert isinstance(reg.get("google"), GoogleProvider)
    assert reg.get("openai") is reg.get("openai")
    p, name = reg.resolve("ollama/llama3")
    assert name == "llama3" and p.config.base_url.startswith("http://localhost:11434")
    with pytest.raises(ProviderError, match="Unknown provider"):
        reg.get("nope")
    local, _mname = reg.resolve("local/all-MiniLM")
    assert local.name == "local"


def test_missing_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("MY_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError, match="OPENAI_API_KEY not set"):
        _ = OpenAIProvider().client
    with pytest.raises(MissingAPIKeyError, match="MY_KEY"):
        _ = AnthropicProvider(config=ProviderConfig(type="anthropic", api_key_env="MY_KEY")).client
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError):
        _ = GoogleProvider().client


def test_real_clients_construct_with_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("GOOGLE_API_KEY", "g-test")
    assert OpenAIProvider().client is not None
    assert (
        AnthropicProvider(
            config=ProviderConfig(type="anthropic", base_url="http://localhost:1")
        ).client
        is not None
    )
    assert GoogleProvider().client is not None
    assert OpenAICompatibleProvider(
        config=ProviderConfig(type="openai_compatible", base_url="http://localhost:1")
    ).client
    with pytest.raises(ProviderError, match="base_url"):
        _ = OpenAICompatibleProvider(config=ProviderConfig(type="openai_compatible")).client


# ------------------------------------------------------------------ OpenAI
def chat_resp(content: str | None = "hi", tool_calls: list[Any] | None = None) -> Any:
    msg = NS(content=content, tool_calls=tool_calls)
    usage = NS(prompt_tokens=10, completion_tokens=5, prompt_tokens_details=NS(cached_tokens=4))
    return NS(choices=[NS(message=msg, finish_reason="stop")], usage=usage)


async def test_openai_chat_translation() -> None:
    rec = Recorder(
        chat_resp(
            None, [NS(id="t1", function=NS(name="get_weather", arguments='{"city": "Pune"}'))]
        )
    )
    client = NS(chat=NS(completions=NS(create=rec)))
    p = OpenAIProvider(client=client)
    out = await p.complete(tool_case(), "gpt-4o", {"temperature": 0, "max_tokens": 50, "bogus": 1})
    kw = rec.calls[0]
    assert kw["model"] == "gpt-4o" and kw["max_completion_tokens"] == 50 and "bogus" not in kw
    assert kw["tools"][0]["function"]["name"] == "get_weather"
    msgs = kw["messages"]
    assert (
        msgs[2]["tool_calls"][0]["function"]["arguments"] == '{"city": "Pune"}'
        and msgs[2]["content"] is None
    )
    assert msgs[3] == {"role": "tool", "tool_call_id": "c1", "content": "31C"}
    assert out.tool_calls == [{"id": "t1", "name": "get_weather", "arguments": {"city": "Pune"}}]
    assert out.input_tokens == 10 and out.cached_input_tokens == 4


async def test_openai_responses_translation() -> None:
    resp = NS(
        output=[
            NS(type="reasoning"),
            NS(
                type="message",
                content=[NS(type="output_text", text="Hel"), NS(type="output_text", text="lo")],
            ),
            NS(
                type="function_call", call_id="fc1", name="get_weather", arguments='{"city":"Pune"}'
            ),
        ],
        usage=NS(input_tokens=20, output_tokens=7, input_tokens_details=NS(cached_tokens=0)),
        incomplete_details=None,
    )
    rec = Recorder(resp)
    p = OpenAIProvider(client=NS(responses=NS(create=rec)))
    assert p.api_for("gpt-6.1-sol") == "responses" and p.api_for("gpt-4o") == "chat"
    params = {
        "max_tokens": 9,
        "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {}}},
        "reasoning": {"mode": "pro"},
    }
    out = await p.complete(tool_case(), "gpt-6.1-sol", params)
    kw = rec.calls[0]
    assert kw["instructions"] == "sys" and kw["max_output_tokens"] == 9
    assert kw["text"] == {"format": {"type": "json_schema", "name": "x", "schema": {}}}
    assert kw["reasoning"] == {"mode": "pro"}
    types = [i.get("type", "msg") for i in kw["input"]]
    assert types == ["msg", "function_call", "function_call_output", "msg"]
    assert kw["tools"][0]["name"] == "get_weather"
    assert (
        out.text == "Hello"
        and out.tool_calls[0]["id"] == "fc1"
        and out.finish_reason == "tool_calls"
    )


async def test_openai_api_override_and_embed() -> None:
    rec = Recorder(chat_resp("x"))
    emb = Recorder(NS(data=[NS(embedding=[1.0, 0.0]), NS(embedding=[0.0, 1.0])]))
    client = NS(chat=NS(completions=NS(create=rec)), embeddings=NS(create=emb))
    p = OpenAIProvider(config=ProviderConfig(type="openai", api="chat"), client=client)
    assert p.api_for("gpt-6") == "chat"
    assert (await p.complete(tool_case(), "gpt-6", {})).text == "x"
    assert await p.embed(["a", "b"], "text-embedding-3-small") == [[1.0, 0.0], [0.0, 1.0]]


async def test_openai_not_found_is_retired() -> None:
    rec = Recorder(HTTPError(404, "The model `gpt-4` does not exist"))
    p = OpenAIProvider(client=NS(chat=NS(completions=NS(create=rec))))
    with pytest.raises(RetiredModelError):
        await p.complete(tool_case(), "gpt-4", {})
    rec = Recorder(HTTPError(400, "bad"))
    p = OpenAIProvider(client=NS(chat=NS(completions=NS(create=rec))))
    with pytest.raises(HTTPError):
        await p.complete(tool_case(), "gpt-4", {})


async def test_openai_compatible_uses_max_tokens() -> None:
    rec = Recorder(chat_resp("hey"))
    p = OpenAICompatibleProvider(
        config=ProviderConfig(type="openai_compatible", base_url="http://x"),
        client=NS(chat=NS(completions=NS(create=rec))),
    )
    await p.complete(tool_case(), "llama3", {"max_tokens": 5})
    assert rec.calls[0]["max_tokens"] == 5 and p.api_for("gpt-6") == "chat"


def test_message_helpers() -> None:
    msgs = chat_messages([Message(role="user", content="x", name="bob")])
    assert msgs[0]["name"] == "bob"
    instr, items = responses_input([Message(role="user", content="only")])
    assert instr is None and items == [{"role": "user", "content": "only"}]


# ------------------------------------------------------------------ Anthropic
def anth_resp() -> Any:
    return NS(
        content=[
            NS(type="text", text="Looking up. "),
            NS(type="tool_use", id="tu1", name="get_weather", input={"city": "Pune"}),
        ],
        usage=NS(input_tokens=11, output_tokens=6, cache_read_input_tokens=2),
        stop_reason="tool_use",
        model_dump=lambda: {"id": "msg"},
    )


async def test_anthropic_translation_and_dropped_sampling(caplog: pytest.LogCaptureFixture) -> None:
    rec = Recorder(anth_resp(), anth_resp())
    p = AnthropicProvider(client=NS(messages=NS(create=rec)))
    assert p.sampling_removed
    out = await p.complete(
        tool_case(), "claude-sonnet-5-5", {"temperature": 0, "top_p": 1, "stop": "END", "seed": 3}
    )
    kw = rec.calls[0]
    assert "temperature" not in kw and "top_p" not in kw and "seed" not in kw
    assert kw["stop_sequences"] == ["END"] and kw["max_tokens"] == 1024 and kw["system"] == "sys"
    assert kw["tools"][0]["input_schema"]["type"] == "object"
    roles = [m["role"] for m in kw["messages"]]
    assert roles == ["user", "assistant", "user"]  # tool_result merged with the next user turn
    assert kw["messages"][2]["content"][0]["type"] == "tool_result"
    assert out.raw and out.raw["dropped_params"] == ["temperature", "top_p"]
    assert out.text == "Looking up. " and out.tool_calls[0]["arguments"] == {"city": "Pune"}
    assert out.cached_input_tokens == 2
    await p.complete(tool_case(), "claude-sonnet-5-5", {"temperature": 0})
    assert sum("removed" in r.message for r in caplog.records) == 1  # warned once


async def test_anthropic_old_version_keeps_sampling() -> None:
    rec = Recorder(anth_resp())
    p = AnthropicProvider(
        config=ProviderConfig(type="anthropic", api_version="2023-06-01"),
        client=NS(messages=NS(create=rec)),
    )
    out = await p.complete(
        tool_case(), "claude-sonnet-4-6", {"temperature": 0.2, "max_output_tokens": 77}
    )
    assert rec.calls[0]["temperature"] == 0.2 and rec.calls[0]["max_tokens"] == 77
    assert "dropped_params" not in (out.raw or {})


async def test_anthropic_retired() -> None:
    rec = Recorder(HTTPError(404, "not_found_error: model"))
    p = AnthropicProvider(client=NS(messages=NS(create=rec)))
    with pytest.raises(RetiredModelError):
        await p.complete(tool_case(), "claude-3-haiku-20240307", {})
    rec = Recorder(HTTPError(401, "unauthorized"))
    p = AnthropicProvider(client=NS(messages=NS(create=rec)))
    with pytest.raises(HTTPError):
        await p.complete(tool_case(), "x", {})
    with pytest.raises(ProviderError, match="embeddings"):
        await p.embed(["a"], "x")


def test_anthropic_messages_no_system() -> None:
    system, msgs = anthropic_messages(
        [Message(role="user", content="a"), Message(role="user", content="b")]
    )
    assert system is None and len(msgs) == 1 and len(msgs[0]["content"]) == 2


# ------------------------------------------------------------------ Google
def g_resp(version: str = "gemini-3.8-flash-001") -> Any:
    parts = [
        NS(text="thinking", thought=True, function_call=None),
        NS(text="Sunny", function_call=None),
        NS(function_call=NS(name="get_weather", args={"city": "Pune"}, id=None), text=None),
    ]
    return NS(
        candidates=[NS(content=NS(parts=parts), finish_reason=NS(name="STOP"))],
        usage_metadata=NS(
            prompt_token_count=12,
            candidates_token_count=4,
            thoughts_token_count=6,
            cached_content_token_count=None,
        ),
        model_version=version,
    )


async def test_google_translation() -> None:
    rec = Recorder(g_resp())
    p = GoogleProvider(client=NS(aio=NS(models=NS(generate_content=rec))))
    out = await p.complete(
        tool_case(),
        "gemini-3.8-flash",
        {
            "temperature": 0,
            "max_tokens": 10,
            "stop": "X",
            "response_format": {
                "type": "json_schema",
                "json_schema": {"schema": {"type": "object"}},
            },
        },
    )
    kw = rec.calls[0]
    cfg = kw["config"]
    assert (
        cfg["system_instruction"] == "sys"
        and cfg["max_output_tokens"] == 10
        and cfg["stop_sequences"] == ["X"]
    )
    assert cfg["response_mime_type"] == "application/json" and cfg["response_json_schema"] == {
        "type": "object"
    }
    assert cfg["tools"][0]["function_declarations"][0]["name"] == "get_weather"
    roles = [c["role"] for c in kw["contents"]]
    assert roles == ["user", "model", "user", "user"]
    assert kw["contents"][2]["parts"][0]["function_response"]["name"] == "get_weather"
    assert out.text == "Sunny" and out.tool_calls[0]["name"] == "get_weather"
    assert out.output_tokens == 10  # includes thinking tokens
    assert out.finish_reason == "STOP" and out.raw == {"model_version": "gemini-3.8-flash-001"}


async def test_google_silent_reroute_flagged() -> None:
    rec = Recorder(g_resp("gemini-3.8-flash"))
    emb = Recorder(NS(embeddings=[NS(values=[0.1, 0.2])]))
    p = GoogleProvider(client=NS(aio=NS(models=NS(generate_content=rec, embed_content=emb))))
    out = await p.complete(tool_case(), "gemini-2.5-pro", {})
    assert out.raw and out.raw["model_mismatch"] is True
    assert await p.embed(["a"], "text-embedding-004") == [[0.1, 0.2]]


async def test_google_retired() -> None:
    class ClientError(Exception):
        code = 404

    rec = Recorder(ClientError("models/gemini-1.0 is not found"))
    p = GoogleProvider(client=NS(aio=NS(models=NS(generate_content=rec))))
    with pytest.raises(RetiredModelError):
        await p.complete(tool_case(), "gemini-1.0", {})


async def test_local_embedding_provider_errors() -> None:
    from shiftwise.providers.local_embed import LocalEmbeddingProvider

    p = LocalEmbeddingProvider()
    with pytest.raises(ProviderError, match="embedding-only"):
        await p.complete(tool_case(), "x", {})
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        with pytest.raises(ProviderError, match="shiftwise\\[local\\]"):
            await p.embed(["a"], "all-MiniLM-L6-v2")


def test_json_dump_helper() -> None:
    from shiftwise.providers.openai_provider import _dump, _parse_args

    assert _dump(NS()) is None
    assert _parse_args("[1]") == {"_value": [1]} and _parse_args({"a": 1}) == {"a": 1}
    assert json.loads(json.dumps(_parse_args("{bad"))) == {"_raw": "{bad"}
