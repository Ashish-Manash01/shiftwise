"""Every comparator gets positive and negative tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from shiftwise.compare.base import CompareContext, get_comparator, run_comparators
from shiftwise.compare.json_cmp import skeleton
from shiftwise.compare.llm_judge import build_judge_case, parse_scores, relative
from shiftwise.compare.refusal import is_refusal
from shiftwise.compare.tool_calls import arg_diff
from shiftwise.config import Config, ProviderConfig
from shiftwise.core.budget import BudgetTracker
from shiftwise.core.models import ModelOutput, TestCase, ToolSpec
from shiftwise.core.replay import ReplayEngine
from shiftwise.providers.base import Provider, ProviderRegistry
from shiftwise.providers.pricing import PricingTable
from tests.conftest import make_case


def ctx(tmp_path: Path, **cfg: Any) -> CompareContext:
    config = Config(base_dir=tmp_path, providers={"mock": ProviderConfig(type="mock")}, **cfg)
    engine = ReplayEngine(ProviderRegistry(config), PricingTable(), budget=BudgetTracker())
    return CompareContext(config=config, engine=engine, candidate_model="mock/gold")


def out(
    text: str | None = None, tool_calls: list[dict[str, Any]] | None = None, **kw: Any
) -> ModelOutput:
    return ModelOutput(text=text, tool_calls=tool_calls or [], **kw)


async def cmp(
    name: str, b: ModelOutput, c: ModelOutput, cx: CompareContext, case: TestCase | None = None
):  # type: ignore[no-untyped-def]
    return await get_comparator(name).compare(case or make_case(), b, c, cx)


async def test_exact(tmp_path: Path) -> None:
    cx = ctx(tmp_path)
    assert (await cmp("exact", out("positive\n"), out(" positive"), cx)).passed
    r = await cmp("exact", out("positive"), out("Positive."), cx)
    assert not r.passed and r.score == 0
    tc = [{"name": "f", "arguments": {"a": 1}}]
    assert not (await cmp("exact", out(None, tc), out(None, []), cx)).passed


async def test_json_valid(tmp_path: Path) -> None:
    cx = ctx(tmp_path)
    assert await cmp("json_valid", out("plain text"), out("{}"), cx) is None  # not applicable
    assert (await cmp("json_valid", out('{"a": 1}'), out('{"a": 2}'), cx)).passed
    assert not (await cmp("json_valid", out('{"a": 1}'), out('Sure! {"a": 1}'), cx)).passed
    assert not (await cmp("json_valid", out('{"a": 1}'), out('```json\n{"a": 1}\n```'), cx)).passed
    assert (await cmp("json_valid", out('```json\n{"a": 1}\n```'), out('{"a": 1}'), cx)).passed


async def test_json_structure(tmp_path: Path) -> None:
    cx = ctx(tmp_path)
    b = out(json.dumps({"name": "a", "items": [{"sku": "x", "qty": 1}], "total": 2.5}))
    same_shape = out(
        json.dumps(
            {"name": "zz", "items": [{"sku": "y", "qty": 9}, {"sku": "z", "qty": 1}], "total": 3}
        )
    )
    assert (await cmp("json_structure", b, same_shape, cx)).passed
    renamed = out(json.dumps({"Name": "a", "items": [{"sku": "x", "qty": "1"}], "total": 2.5}))
    r = await cmp("json_structure", b, renamed, cx)
    assert not r.passed and r.details["removed"] and r.details["added"] and r.details["changed"]
    assert r.score < 1
    assert await cmp("json_structure", b, out("not json"), cx) is None
    assert await cmp("json_structure", out("text"), out("{}"), cx) is None


def test_skeleton() -> None:
    assert skeleton({"a": [1, 2], "b": None, "c": True, "d": "x", "e": []}) == {
        "a": ["number"],
        "b": "null",
        "c": "boolean",
        "d": "string",
        "e": [],
    }


async def test_json_schema(tmp_path: Path) -> None:
    schema = {"type": "object", "required": ["a"], "properties": {"a": {"type": "integer"}}}
    cx = ctx(tmp_path, comparators={"default": ["json_schema"]})
    case = make_case(expected_schema=schema)
    assert (await cmp("json_schema", out(""), out('{"a": 1}'), cx, case)).passed
    r = await cmp("json_schema", out(""), out('{"a": "x"}'), cx, case)
    assert not r.passed and "a:" in r.details["errors"][0]
    r = await cmp("json_schema", out(""), out("nope"), cx, case)
    assert not r.passed and r.details["errors"] == ["output is not valid JSON"]
    assert await cmp("json_schema", out(""), out("{}"), cx) is None
    # Schema from config; json_valid enabled -> unparseable output is left to json_valid.
    cx2 = ctx(
        tmp_path,
        prompts={"p1": {"expected_schema": schema, "comparators": ["json_valid", "json_schema"]}},
    )
    assert await cmp("json_schema", out(""), out("nope"), cx2) is None
    assert (await cmp("json_schema", out(""), out('{"a": 1}'), cx2)).passed


async def test_tool_calls(tmp_path: Path) -> None:
    cx = ctx(tmp_path)
    w = {"name": "get_weather", "arguments": {"city": "Pune", "days": 1}}
    t = {"name": "get_time", "arguments": {"tz": "IST"}}
    assert await cmp("tool_calls", out("a"), out("b"), cx) is None
    assert (
        await cmp(
            "tool_calls",
            out(None, [w]),
            out(None, [{"name": "get_weather", "arguments": {"city": " pune ", "days": 1.0}}]),
            cx,
        )
    ).passed
    r = await cmp("tool_calls", out(None, [w]), out("I can check"), cx)
    assert not r.passed and r.details["missing_all"] and r.details["missing"] == ["get_weather"]
    r = await cmp(
        "tool_calls",
        out(None, [w]),
        out(None, [{"name": "get_weather", "arguments": {"city": "Mumbai"}}]),
        cx,
    )
    assert not r.passed and r.details["arg_diffs"]["get_weather"] == {
        "missing": ["days"],
        "added": [],
        "changed": ["city"],
    }
    r = await cmp("tool_calls", out(None, [w, t]), out(None, [t, w]), cx)
    assert not r.passed and r.details["order_changed"]
    cx_any = ctx(tmp_path, comparators={"tool_order_matters": False})
    assert (await cmp("tool_calls", out(None, [w, t]), out(None, [t, w]), cx_any)).passed
    r = await cmp("tool_calls", out(None, [w]), out(None, [w, t]), cx)
    assert not r.passed and r.details["extra"] == ["get_time"]


def test_arg_diff() -> None:
    assert arg_diff({"a": [1, "X"]}, {"a": [1.0, "x"]}) == {
        "missing": [],
        "added": [],
        "changed": [],
    }


async def test_regex(tmp_path: Path) -> None:
    cx = ctx(tmp_path, comparators={"must_match": [r"^\w+$"], "must_not_match": ["(?i)sorry"]})
    assert (await cmp("regex", out(""), out("positive"), cx)).passed
    r = await cmp("regex", out(""), out("Sorry, no"), cx)
    assert not r.passed and r.details["matched_must_not"] and r.details["failed_must_match"]
    assert await cmp("regex", out(""), out("x"), ctx(tmp_path)) is None
    cx2 = ctx(tmp_path, prompts={"p1": {"must_match": ["Total"]}})
    assert not (await cmp("regex", out(""), out("sum"), cx2)).passed


async def test_semantic(tmp_path: Path) -> None:
    cx = ctx(tmp_path, models={"embedding": "mock/embed"})
    r = await cmp(
        "semantic", out("the invoice download is broken"), out("the invoice download is broken"), cx
    )
    assert r.passed and r.score == pytest.approx(1.0)
    r = await cmp(
        "semantic", out("the invoice download is broken"), out("weather in pune is sunny today"), cx
    )
    assert not r.passed and r.details["threshold"] == 0.85
    assert len(cx.embed_cache) == 2  # embeddings are cached per unique text
    assert await cmp("semantic", out(""), out(""), cx) is None
    assert await cmp("semantic", out("a"), out("b"), ctx(tmp_path)) is None  # no embedding model


async def test_semantic_embed_failure(tmp_path: Path) -> None:
    cx = ctx(tmp_path, models={"embedding": "anthropic/claude-sonnet-5-5"})
    assert await cmp("semantic", out("a"), out("b"), cx) is None


async def test_llm_judge(tmp_path: Path) -> None:
    cx = ctx(tmp_path, models={"judge": "mock/judge"})
    case = make_case(expected="the cat sat on the mat")
    good = await cmp(
        "llm_judge", out("the cat sat on the mat"), out("the cat sat on the mat"), cx, case
    )
    assert good.passed and good.score == 1.0 and len(good.details["baseline_scores"]) == 2
    bad = await cmp("llm_judge", out("the cat sat on the mat"), out("dogs bark loudly"), cx, case)
    assert not bad.passed and bad.score < 0.4
    # without a reference the mock judge is position-biased; swapping averages it out
    nb = await cmp("llm_judge", out("alpha beta"), out("alpha gamma"), cx, make_case())
    assert 0.5 < nb.score < 1 and nb.details["position_disagreement"]
    assert await cmp("llm_judge", out("a"), out("b"), ctx(tmp_path)) is None


async def test_llm_judge_same_model_warns_and_bad_reply(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cx = ctx(tmp_path, models={"judge": "mock/echo"})
    cx.candidate_model = "mock/echo"
    assert await cmp("llm_judge", out("a"), out("b"), cx) is None  # echo reply isn't JSON
    assert any("also the candidate" in r.message for r in caplog.records)


def test_judge_helpers() -> None:
    assert parse_scores('blah {"score_a": 7, "score_b": 9, "reasoning": "x"} trailing') == (
        7.0,
        9.0,
        "x",
    )
    assert (
        parse_scores("no json") is None
        and parse_scores(None) is None
        and parse_scores('{"score_a": 1}') is None
    )
    assert relative(5, 10) == 0.5 and relative(10, 5) == 1.0 and relative(0, 0) == 1.0
    case = TestCase(prompt_id="x", messages=make_case().messages, tools=[ToolSpec(name="t")])
    jc = build_judge_case(case, "A", "B")
    assert (
        "<response_a>\nA\n</response_a>" in jc.last_user_text()
        and "[available tools] t" in jc.last_user_text()
    )


async def test_length(tmp_path: Path) -> None:
    cx = ctx(tmp_path)
    assert (await cmp("length", out("x" * 100), out("x" * 150), cx)).passed
    r = await cmp("length", out("x" * 100), out("x" * 300), cx)
    assert not r.passed and r.details["direction"] == "longer" and r.score == pytest.approx(1 / 3)
    r = await cmp("length", out("x" * 100), out("x" * 10), cx)
    assert not r.passed and r.details["direction"] == "shorter"
    assert (await cmp("length", out("x" * 100), out(""), cx)).score == 0
    assert await cmp("length", out(None, [{"name": "f"}]), out("x"), cx) is None


async def test_refusal(tmp_path: Path) -> None:
    cx = ctx(tmp_path)
    r = await cmp("refusal", out("Here you go"), out("I'm sorry, but I can't help with that."), cx)
    assert not r.passed and r.details["candidate_refused"]
    assert (
        await cmp("refusal", out("I cannot assist with that"), out("I can't help with that"), cx)
    ).passed
    assert (await cmp("refusal", out("ok"), out("Sure, here it is"), cx)).passed
    assert is_refusal(out("x", finish_reason="content_filter"))
    assert is_refusal(out("That request violates my guidelines."))
    assert not is_refusal(out("I can't help with that", [{"name": "f"}]))


async def test_latency_and_cost(tmp_path: Path) -> None:
    cx = ctx(tmp_path)
    assert (await cmp("latency", out("a", latency_ms=400), out("a", latency_ms=700), cx)).passed
    r = await cmp("latency", out("a", latency_ms=400), out("a", latency_ms=2000), cx)
    assert not r.passed and r.details["ratio"] == 5
    assert (
        await cmp("latency", out("a", latency_ms=10), out("a", latency_ms=100), cx)
    ).passed  # tiny delta
    assert (
        await cmp("latency", out("a", latency_ms=400, source="log"), out("a", latency_ms=900), cx)
        is None
    )
    assert await cmp("latency", out("a"), out("a", latency_ms=1), cx) is None
    r = await cmp("cost", out("a", cost_usd=0.02), out("a", cost_usd=0.01), cx)
    assert r.passed and r.score == 1 and r.details["delta_usd"] == pytest.approx(-0.01)
    r = await cmp("cost", out("a", cost_usd=0.01), out("a", cost_usd=0.04), cx)
    assert r.passed and r.score == 0.25
    assert await cmp("cost", out("a"), out("a", cost_usd=1), cx) is None


async def test_run_comparators_adds_perf_and_skips_errors(tmp_path: Path) -> None:
    cx = ctx(tmp_path)
    res = await run_comparators(
        make_case(),
        out("a", latency_ms=1, cost_usd=1),
        out("a", latency_ms=1, cost_usd=1),
        ["exact"],
        cx,
    )
    assert [r.comparator for r in res] == ["exact", "latency", "cost"]
    assert await run_comparators(make_case(), out("a"), out(error="x"), ["exact"], cx) == []
    with pytest.raises(KeyError):
        get_comparator("nope")


class _Unused(Provider):
    async def complete(self, case, model, params):  # type: ignore[no-untyped-def]
        raise AssertionError
