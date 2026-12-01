from __future__ import annotations

import asyncio
import time
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from shiftwise.config import Config, ProviderConfig
from shiftwise.core.budget import BudgetExceededError, BudgetTracker
from shiftwise.core.cache import ResponseCache
from shiftwise.core.models import ModelOutput, TestCase
from shiftwise.core.replay import ReplayEngine, TokenBucket, estimate_cost
from shiftwise.providers.base import (
    MissingAPIKeyError,
    Provider,
    ProviderError,
    ProviderRegistry,
    RetiredModelError,
)
from shiftwise.providers.pricing import (
    PricingTable,
    claude_version,
    geo_multiplier,
    tokenizer_factor,
)
from tests.conftest import make_case

PRICES = {"mock/gold": {"input": 2.0, "output": 10.0}, "mock/cheap": {"input": 1.0, "output": 1.0}}


# ------------------------------------------------------------------ pricing
def test_pricing_flat_tiers_schedule() -> None:
    pt = PricingTable()
    assert pt.cost("openai/gpt-5", 1_000_000, 1_000_000) == pytest.approx(11.25)
    assert pt.cost("openai/gpt-5", 1_000_000, 0, cached_input_tokens=1_000_000) == pytest.approx(
        0.125
    )
    # tiers
    assert pt.cost("anthropic/claude-haiku-5-5", 100_000, 0) == pytest.approx(0.01)
    assert pt.cost("anthropic/claude-haiku-5-5", 100_001, 0) == pytest.approx(100_001 * 0.5 / 1e6)
    # date schedule
    assert pt.rates("google/gemini-3.8-flash", on=date(2026, 12, 15)).input == 0.75  # type: ignore[union-attr]
    assert pt.rates("google/gemini-3.8-flash", on=date(2027, 2, 1)).input == 1.50  # type: ignore[union-attr]
    # unknown never guessed
    assert pt.cost("openai/made-up", 10, 10) is None
    assert pt.cost("openai/gpt-5", None, 10) is None
    assert pt.known("openai/gpt-5") and not pt.known("x/y")
    assert pt.last_verified is not None and "openai" in pt.sources


def test_pricing_overrides_and_edge_cases() -> None:
    pt = PricingTable(
        {
            "openai/gpt-5": {"input": 1.0, "output": 1.0},
            "x/sched": {"schedule": [{"from": "2030-01-01", "input": 1, "output": 1}]},
            "x/tiers": {"tiers": [{"max_input_tokens": 10, "input": 1, "output": 1}]},
        }
    )
    assert pt.cost("openai/gpt-5", 1_000_000, 0) == 1.0
    assert pt.rates("x/sched", on=date(2026, 1, 1)) is None
    assert pt.rates("x/tiers", input_tokens=50) is not None  # falls back to last tier


def test_claude_quirks() -> None:
    assert claude_version("anthropic/claude-opus-4-7") == (4, 7)
    assert claude_version("claude-opus-4-5-20251101") == (4, 5)
    assert claude_version("claude-opus-5") == (5, 0)
    assert claude_version("gpt-5") is None
    assert tokenizer_factor("anthropic/claude-opus-4-7") == 1.3
    assert tokenizer_factor("anthropic/claude-sonnet-5-5") == 1.3
    assert tokenizer_factor("anthropic/claude-haiku-4-5") == 1.0
    assert tokenizer_factor("openai/gpt-5") == 1.0
    assert geo_multiplier("anthropic/claude-sonnet-4-6", "us") == 1.1
    assert geo_multiplier("anthropic/claude-haiku-4-5", "us") == 1.0
    assert geo_multiplier("anthropic/claude-sonnet-4-6", None) == 1.0
    pt = PricingTable()
    base = pt.cost("anthropic/claude-sonnet-4-6", 1_000_000, 0)
    assert pt.cost(
        "anthropic/claude-sonnet-4-6", 1_000_000, 0, inference_geo="us"
    ) == pytest.approx(base * 1.1)  # type: ignore[operator]


# ------------------------------------------------------------------ budget / cache / limiter
def test_budget_tracker() -> None:
    b = BudgetTracker(1.0)
    b.add(0.5)
    b.add(None)
    assert b.unknown_cost_calls == 1 and b.remaining == 0.5
    with pytest.raises(BudgetExceededError):
        b.add(0.6)
    with pytest.raises(BudgetExceededError):
        b.check()
    assert BudgetTracker().remaining is None


def test_cache_roundtrip(tmp_path: Path) -> None:
    c = ResponseCache(tmp_path / "c.db")
    case = make_case()
    k0, k1 = ResponseCache.key("m", case, {}, 0), ResponseCache.key("m", case, {}, 1)
    assert k0 != k1 and k0 != ResponseCache.key("m", case, {"temperature": 0}, 0)
    c.put(k0, "m", ModelOutput(text="hi"))
    c.put(k1, "m", ModelOutput(error="boom"))  # errors are not cached
    got = c.get(k0)
    assert got and got.text == "hi" and got.source == "cache"
    assert c.get(k1) is None and c.count() == 1
    assert c.clear() == 1 and c.count() == 0


async def test_token_bucket_limits_rate() -> None:
    tb = TokenBucket(rate=20, capacity=1)
    t0 = time.monotonic()
    for _ in range(3):
        await tb.acquire()
    assert time.monotonic() - t0 >= 0.08


# ------------------------------------------------------------------ engine
def engine(
    tmp_path: Path,
    *,
    budget: float | None = None,
    cache: bool = True,
    providers: dict[str, Any] | None = None,
    timeout: float = 5,
) -> ReplayEngine:
    cfg = Config(
        base_dir=tmp_path, providers={"mock": ProviderConfig(type="mock", rate_limit_rps=1000)}
    )
    reg = ProviderRegistry(cfg)
    for name, p in (providers or {}).items():
        reg.register(name, p)
    return ReplayEngine(
        reg,
        PricingTable(PRICES),
        cache=ResponseCache(tmp_path / "cache.db") if cache else None,
        budget=BudgetTracker(budget),
        timeout_s=timeout,
    )


async def test_replay_baseline_and_candidates(tmp_path: Path) -> None:
    eng = engine(tmp_path)
    cases = [make_case(user="a", expected="A"), make_case(user="b", baseline="logged")]
    seen: list[str] = []
    res = await eng.replay(
        cases,
        "mock/gold",
        ["mock/gold+verbose", "mock/echo"],
        repeats=2,
        on_output=lambda r, m, o: seen.append(r),
    )
    assert res.baselines[cases[0].id].text == "A" and res.baselines[cases[0].id].cost_usd
    assert res.baselines[cases[1].id].source == "log" and res.baseline_from_logs == 1
    assert len(res.candidates["mock/gold+verbose"][cases[0].id]) == 2
    assert res.candidates["mock/echo"][cases[0].id][0].text == "a"
    assert any("taken from logs" in n for n in res.notes)
    assert seen.count("candidate") == 8


async def test_call_cache_and_costs(tmp_path: Path) -> None:
    eng = engine(tmp_path)
    case = make_case(expected="hello")
    a = await eng.call("mock/gold", case)
    b = await eng.call("mock/gold", case)
    assert a.source == "live" and b.source == "cache" and a.model == "mock/gold"
    assert a.cost_usd and eng.budget.spent_usd == pytest.approx(a.cost_usd)
    c = await eng.call("mock/gold", case, use_cache=False)
    assert c.source == "live"
    unpriced = await eng.call("mock/echo", case)
    assert unpriced.cost_usd is None and eng.budget.unknown_cost_calls == 1


async def test_budget_guard_aborts(tmp_path: Path) -> None:
    eng = engine(tmp_path, budget=0.0000001, cache=False)
    with pytest.raises(BudgetExceededError):
        await eng.call("mock/gold", make_case(expected="x" * 400))
    with pytest.raises(BudgetExceededError):
        await eng.call("mock/gold", make_case())


class Boom(Provider):
    def __init__(self, exc: BaseException | None = None, delay: float = 0):
        super().__init__("boom")
        self.exc, self.delay = exc, delay

    async def complete(self, case: TestCase, model: str, params: dict[str, Any]) -> ModelOutput:
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.exc:
            raise self.exc
        return ModelOutput(text="ok")


async def test_error_handling(tmp_path: Path) -> None:
    eng = engine(
        tmp_path,
        timeout=0.05,
        providers={
            "retired": Boom(RetiredModelError("gone")),
            "flaky": Boom(RuntimeError("500 upstream")),
            "slow": Boom(delay=1),
            "nokey": Boom(MissingAPIKeyError("X_KEY not set")),
            "perr": Boom(ProviderError("quota")),
            "fine": Boom(),
        },
    )
    case = make_case()
    r = await eng.call("retired/m", case)
    assert r.error == "gone" and r.raw == {"retired": True}
    assert "RuntimeError" in (await eng.call("flaky/m", case)).error  # type: ignore[operator]
    assert "timeout" in (await eng.call("slow/m", case)).error  # type: ignore[operator]
    assert (await eng.call("perr/m", case)).error == "quota"
    assert (await eng.call("fine/m", case)).latency_ms is not None
    with pytest.raises(MissingAPIKeyError):
        await eng.call("nokey/m", case)
    with pytest.raises(ProviderError, match="Unknown mock behaviour"):
        await eng.call("mock/nope", case)


async def test_retired_baseline_noted(tmp_path: Path) -> None:
    eng = engine(tmp_path, providers={"retired": Boom(RetiredModelError("gone"))})
    cases = [make_case(user="1"), make_case(user="2", baseline="from log")]
    res = await eng.replay(cases, "retired/old", ["mock/gold"])
    assert res.baseline_retired and res.baselines[cases[1].id].text == "from log"
    assert any("retired" in n for n in res.notes)
    res2 = await eng.replay([make_case(user="3")], None, ["mock/gold"])
    assert res2.baselines and next(iter(res2.baselines.values())).error


def test_estimate_cost() -> None:
    pt = PricingTable({**PRICES, "anthropic/claude-x-4-7": {"input": 1.0, "output": 1.0}})
    cases = [make_case(user="a" * 400, expected="b" * 40), make_case(user="c", baseline="d" * 80)]
    est = estimate_cost(
        cases, "mock/gold", ["mock/cheap"], pt, repeats=2, judge_model="mock/gold", use_judge=True
    )
    roles = {r.role: r for r in est.rows}
    assert roles["baseline"].calls == 1  # logged baseline is free
    assert roles["candidate"].calls == 4
    assert roles["judge"].calls == 4  # 2 cases x 2 orderings
    assert est.total_usd > 0 and est.unknown_models == []
    est2 = estimate_cost(cases, None, ["openai/unknown-model"], pt)
    assert est2.unknown_models == ["openai/unknown-model"] and est2.rows[0].cost_usd is None
    claude = estimate_cost(
        [make_case(user="x" * 4000, params={"max_tokens": 100})],
        None,
        ["anthropic/claude-sonnet-4-7"],
        PricingTable(),
    )
    assert claude.rows[0].tokenizer_factor == 1.3
    assert claude.rows[0].output_tokens == round(50 * 1.3)
