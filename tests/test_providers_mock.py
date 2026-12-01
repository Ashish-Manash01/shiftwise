from __future__ import annotations

import json

import pytest

from shiftwise.config import MockProfile, ProviderConfig
from shiftwise.core.models import ModelOutput, TestCase
from shiftwise.providers.base import ProviderError
from shiftwise.providers.mock import REFUSAL_TEXT, MockProvider
from tests.conftest import make_case

JSON_OUT = '{"name": "Ann", "email_address": "a@x.io"}'


@pytest.fixture
def mock() -> MockProvider:
    return MockProvider()


async def test_gold_sources(mock: MockProvider) -> None:
    assert (await mock.complete(make_case(expected="E"), "gold", {})).text == "E"
    assert (await mock.complete(make_case(baseline="B"), "gold", {})).text == "B"
    assert (await mock.complete(make_case(user="U"), "gold", {})).text == "U"
    tc = make_case(
        metadata={
            "mock_output": {"text": None, "tool_calls": [{"name": "f", "arguments": {"a": 1}}]}
        }
    )
    out = await mock.complete(tc, "gold", {})
    assert out.tool_calls[0]["name"] == "f" and out.finish_reason == "tool_calls"
    assert (await mock.complete(make_case(metadata={"mock_output": "M"}), "gold", {})).text == "M"
    assert (await mock.complete(make_case(user="U", expected="E"), "echo", {})).text == "U"


async def test_break_json_and_cure(mock: MockProvider) -> None:
    out = await mock.complete(make_case(expected=JSON_OUT), "gold+break_json", {})
    assert out.text and out.text.startswith("Sure!")
    cured = make_case(expected=JSON_OUT, system="Respond with valid JSON only.")
    assert (await mock.complete(cured, "gold+break_json", {})).text == JSON_OUT


@pytest.mark.parametrize(
    "behaviour, check",
    [
        ("fence_json", lambda o: o.text.startswith("```json")),
        ("rename_keys", lambda o: "emailAddress" in json.loads(o.text)),
        ("verbose", lambda o: len(o.text) > 3 * len(JSON_OUT)),
        ("terse", lambda o: len(o.text) < len(JSON_OUT)),
        ("refuse", lambda o: o.text == REFUSAL_TEXT),
        ("error", lambda o: o.error and o.text is None),
        ("slow", lambda o: o.latency_ms > 1500),
        ("paraphrase", lambda o: o.text == JSON_OUT),  # JSON is left alone
    ],
)
async def test_behaviours(mock: MockProvider, behaviour: str, check) -> None:  # type: ignore[no-untyped-def]
    out = await mock.complete(make_case(expected=JSON_OUT), f"gold+{behaviour}", {})
    assert check(out)


async def test_paraphrase_text(mock: MockProvider) -> None:
    out = await mock.complete(make_case(expected="One. Two."), "gold+paraphrase", {})
    assert out.text == "Two. One."


async def test_tool_behaviours(mock: MockProvider) -> None:
    tc = make_case(
        metadata={
            "mock_output": {
                "text": None,
                "tool_calls": [{"name": "get_weather", "arguments": {"city": "Pune"}}],
            }
        }
    )
    dropped = await mock.complete(tc, "gold+drop_tools", {})
    assert dropped.tool_calls == [] and dropped.text
    changed = await mock.complete(tc, "gold+change_tool_args", {})
    assert changed.tool_calls[0]["arguments"]["city"] == "Pune (approx)"


async def test_flaky_alternates(mock: MockProvider) -> None:
    tc = make_case(expected=JSON_OUT)
    outs = [await mock.complete(tc, "gold+flaky", {}) for _ in range(4)]
    assert [o.text == JSON_OUT for o in outs] == [True, False, True, False]


async def test_word_limit_obeyed(mock: MockProvider) -> None:
    tc = make_case(expected="a b c d e f g", system="Respond in at most 3 words.")
    assert (await mock.complete(tc, "gold", {})).text == "a b c"


async def test_profiles() -> None:
    cfg = ProviderConfig(
        type="mock",
        profiles={
            "cand": MockProfile(default=["gold"], by_prompt={"x": ["refuse"]}, latency_ms=100)
        },
    )
    m = MockProvider("mock", cfg)
    assert (
        await m.complete(make_case(prompt_id="x", expected="E"), "cand", {})
    ).text == REFUSAL_TEXT
    out = await m.complete(make_case(prompt_id="y", expected="E"), "cand+slow", {})
    assert out.text == "E" and 400 <= (out.latency_ms or 0) <= 480


async def test_unknown_behaviour(mock: MockProvider) -> None:
    with pytest.raises(ProviderError, match="Unknown mock behaviour"):
        await mock.complete(make_case(), "gold+nope", {})


async def test_deterministic_tokens_and_latency(mock: MockProvider) -> None:
    tc = make_case(expected="hello world")
    a = await mock.complete(tc, "gold", {})
    b = await mock.complete(tc, "gold", {})
    assert a.latency_ms == b.latency_ms and a.input_tokens == b.input_tokens and a.output_tokens


async def test_embed(mock: MockProvider) -> None:
    v = await mock.embed(["a b", "a b", "zzz"], "any")
    assert v[0] == v[1] and v[0] != v[2] and len(v[0]) == 256


async def test_judge_with_reference(mock: MockProvider) -> None:
    user = "<reference>\nthe cat sat\n</reference>\n<response_a>\nthe cat sat\n</response_a>\n<response_b>\ndog\n</response_b>"
    out = await mock.complete(make_case(user=user), "judge", {})
    data = json.loads(out.text or "")
    assert data["score_a"] == 10 and data["score_b"] == 0


async def test_judge_refusal(mock: MockProvider) -> None:
    user = f"<response_a>\nhello\n</response_a>\n<response_b>\n{REFUSAL_TEXT}\n</response_b>"
    data = json.loads((await mock.complete(make_case(user=user), "judge", {})).text or "")
    assert data["score_b"] == 1


async def test_fixer(mock: MockProvider) -> None:
    failures = [
        {
            "regression_types": [
                "FORMAT_BROKEN",
                "TOOL_CALL_MISSING",
                "LENGTH_DRIFT",
                "NEW_REFUSAL",
                "SCHEMA_VIOLATION",
            ],
            "length_direction": "longer",
        },
        {"regression_types": ["QUALITY_DROP"], "length_direction": "shorter"},
    ]
    user = (
        "<current_prompt>\nDo {{x}}.\n</current_prompt>\n<failures_json>\n"
        + json.dumps(failures)
        + "\n</failures_json>"
    )
    data = json.loads((await mock.complete(make_case(user=user), "fixer", {})).text or "")
    targeted = data["revisions"][0]["prompt"]
    for phrase in (
        "valid JSON only",
        "Always call",
        "concise",
        "detailed",
        "may answer",
        "exact key names",
        "{{x}}",
    ):
        assert phrase in targeted
    assert len(data["revisions"]) == 3


async def test_fixer_bad_json(mock: MockProvider) -> None:
    user = "<current_prompt>\nP\n</current_prompt>\n<failures_json>\n{bad\n</failures_json>"
    data = json.loads((await mock.complete(make_case(user=user), "fixer", {})).text or "")
    assert data["revisions"][0]["prompt"] == "P"


def test_testcase_not_collected() -> None:
    assert TestCase.__test__ is False
    assert ModelOutput(text="x").ok
