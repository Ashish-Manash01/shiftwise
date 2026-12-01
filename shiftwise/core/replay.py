"""Async replay engine: concurrency, per-provider rate limits, cache, budget, cost, estimate."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from typing import TYPE_CHECKING, Any

from shiftwise.core.budget import BudgetExceededError, BudgetTracker
from shiftwise.core.cache import ResponseCache
from shiftwise.core.models import ModelOutput, TestCase
from shiftwise.core.text import approx_tokens
from shiftwise.providers.base import (
    MissingAPIKeyError,
    ProviderError,
    ProviderRegistry,
    RetiredModelError,
    parse_model_string,
)
from shiftwise.providers.pricing import PricingTable, tokenizer_factor

if TYPE_CHECKING:
    pass

log = logging.getLogger("shiftwise.replay")

ProgressFn = Callable[[str, str, ModelOutput], None]  # (role, model, output)
DEFAULT_OUTPUT_TOKENS = 256
JUDGE_OVERHEAD_TOKENS = 350
JUDGE_OUTPUT_TOKENS = 120


class TokenBucket:
    """Async token-bucket rate limiter (``rate`` requests per second)."""

    def __init__(self, rate: float, capacity: float | None = None) -> None:
        self.rate = rate
        self.capacity = capacity if capacity is not None else max(1.0, rate)
        self.tokens = self.capacity
        self.updated = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        """Wait until one request may be sent."""
        async with self._lock:
            while True:
                now = time.monotonic()
                self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
                self.updated = now
                if self.tokens >= 1:
                    self.tokens -= 1
                    return
                await asyncio.sleep((1 - self.tokens) / self.rate)


@dataclass
class ReplayResult:
    """Outputs of a replay: one baseline and K candidate repeats per case and model."""

    baselines: dict[str, ModelOutput] = field(default_factory=dict)
    candidates: dict[str, dict[str, list[ModelOutput]]] = field(default_factory=dict)
    baseline_from_logs: int = 0
    baseline_retired: bool = False
    notes: list[str] = field(default_factory=list)


class ReplayEngine:
    """Runs model calls with caching, concurrency limits, rate limits and a budget guard."""

    def __init__(
        self,
        registry: ProviderRegistry,
        pricing: PricingTable,
        *,
        cache: ResponseCache | None = None,
        budget: BudgetTracker | None = None,
        concurrency: int = 8,
        timeout_s: float = 60.0,
        run_date: date | None = None,
    ) -> None:
        self.registry = registry
        self.pricing = pricing
        self.cache = cache
        self.budget = budget or BudgetTracker()
        self.timeout_s = timeout_s
        self.run_date = run_date or date.today()
        self._sem = asyncio.Semaphore(concurrency)
        self._buckets: dict[str, TokenBucket] = {}

    def _bucket(self, provider_name: str) -> TokenBucket | None:
        if provider_name not in self._buckets:
            cfg = self.registry.provider_config(provider_name)
            if cfg is None or not cfg.rate_limit_rps:
                return None
            self._buckets[provider_name] = TokenBucket(cfg.rate_limit_rps)
        return self._buckets[provider_name]

    def price(self, model: str, out: ModelOutput) -> float | None:
        """Cost of one output on ``model`` (None when unknown)."""
        pname = model.split("/", 1)[0]
        cfg = self.registry.provider_config(pname)
        return self.pricing.cost(
            model,
            out.input_tokens,
            out.output_tokens,
            cached_input_tokens=out.cached_input_tokens or 0,
            on=self.run_date,
            inference_geo=cfg.inference_geo if cfg else None,
        )

    async def call(
        self,
        model: str,
        case: TestCase,
        params: dict[str, Any] | None = None,
        *,
        repeat_idx: int = 0,
        use_cache: bool = True,
    ) -> ModelOutput:
        """Run one call. Provider failures become ``ModelOutput.error``; config errors raise."""
        params = dict(case.params if params is None else params)
        provider, name = self.registry.resolve(model)
        key = ResponseCache.key(model, case, params, repeat_idx)
        if use_cache and self.cache is not None:
            cached = self.cache.get(key)
            if cached is not None:
                return cached
        async with self._sem:
            self.budget.check()
            bucket = self._bucket(parse_model_string(model)[0])
            if bucket is not None:
                await bucket.acquire()
            t0 = time.perf_counter()
            try:
                out = await asyncio.wait_for(
                    provider.complete(case, name, params), timeout=self.timeout_s
                )
            except (MissingAPIKeyError, BudgetExceededError):
                raise
            except RetiredModelError as e:
                out = ModelOutput(error=str(e), raw={"retired": True})
            except TimeoutError:
                out = ModelOutput(error=f"timeout after {self.timeout_s:.0f}s")
            except ProviderError as e:
                if "Unknown" in str(e) or "Invalid model" in str(e):
                    raise
                out = ModelOutput(error=str(e))
            except Exception as e:
                out = ModelOutput(error=f"{type(e).__name__}: {e}")
            elapsed = (time.perf_counter() - t0) * 1000
        if out.latency_ms is None:
            out.latency_ms = round(elapsed, 1)
        out.model = model
        if out.error is None:
            out.cost_usd = self.price(model, out)
            self.budget.add(out.cost_usd)
            if use_cache and self.cache is not None:
                self.cache.put(key, model, out)
        return out

    async def replay(
        self,
        cases: list[TestCase],
        from_model: str | None,
        to_models: list[str],
        *,
        repeats: int = 1,
        use_cache: bool = True,
        on_output: ProgressFn | None = None,
    ) -> ReplayResult:
        """Produce baseline (from logs or ``from_model``) and candidate outputs for every case."""
        result = ReplayResult(candidates={m: {} for m in to_models})

        async def do_baseline(case: TestCase) -> None:
            if case.baseline_output is not None:
                out = case.baseline_output.model_copy()
                out.source = "log"
                if out.cost_usd is None and from_model:
                    out.cost_usd = self.price(from_model, out)
                result.baseline_from_logs += 1
            elif from_model:
                out = await self.call(from_model, case, use_cache=use_cache)
                if out.raw and out.raw.get("retired"):
                    result.baseline_retired = True
            else:
                out = ModelOutput(
                    error="no baseline: case has no logged output and no --from model"
                )
            result.baselines[case.id] = out
            if on_output:
                on_output("baseline", from_model or "log", out)

        async def do_candidate(
            case: TestCase, model: str, k: int
        ) -> tuple[str, str, int, ModelOutput]:
            out = await self.call(model, case, repeat_idx=k, use_cache=use_cache)
            if on_output:
                on_output("candidate", model, out)
            return case.id, model, k, out

        tasks: list[Any] = [do_baseline(c) for c in cases]
        tasks += [do_candidate(c, m, k) for c in cases for m in to_models for k in range(repeats)]
        gathered = await asyncio.gather(*tasks)
        for item in gathered:
            if item is None:
                continue
            case_id, model, k, out = item
            slots = result.candidates[model].setdefault(case_id, [])
            while len(slots) <= k:
                slots.append(ModelOutput(error="missing"))
            slots[k] = out
        if result.baseline_retired:
            result.notes.append(
                f"Baseline model {from_model} appears to be retired; only cases with logged "
                "baseline outputs can be compared."
            )
        if result.baseline_from_logs:
            result.notes.append(
                f"{result.baseline_from_logs} baseline output(s) were taken from logs."
            )
        return result


# --------------------------------------------------------------------------- estimate
@dataclass
class ModelEstimate:
    """Estimated usage and cost for one model."""

    model: str
    role: str
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = 0.0
    tokenizer_factor: float = 1.0


@dataclass
class Estimate:
    """Cost estimate for a planned run (no API calls)."""

    rows: list[ModelEstimate]
    unknown_models: list[str]

    @property
    def total_usd(self) -> float:
        return sum(r.cost_usd or 0.0 for r in self.rows)


def _case_input_tokens(case: TestCase) -> int:
    text = "\n".join(m.text() for m in case.messages)
    if case.tools:
        text += json.dumps([t.model_dump() for t in case.tools])
    return approx_tokens(text)


def _case_output_tokens(case: TestCase) -> int:
    bo = case.baseline_output
    if bo is not None and bo.output_tokens:
        return bo.output_tokens
    if bo is not None and (bo.text or bo.tool_calls):
        return approx_tokens((bo.text or "") + json.dumps(bo.tool_calls))
    if case.expected_output:
        return approx_tokens(case.expected_output)
    mt = case.params.get("max_tokens") or case.params.get("max_completion_tokens")
    return int(mt) // 2 if isinstance(mt, int) else DEFAULT_OUTPUT_TOKENS


def estimate_cost(
    cases: list[TestCase],
    from_model: str | None,
    to_models: list[str],
    pricing: PricingTable,
    *,
    repeats: int = 1,
    judge_model: str | None = None,
    use_judge: bool = False,
    on: date | None = None,
) -> Estimate:
    """Approximate token counts (~4 chars/token, or tiktoken) and cost before spending money.

    Anthropic models from 4.7 onward get a 1.3x token factor (their tokenizer produces ~30%
    more tokens for the same text). Baselines already present in logs cost nothing.
    """
    rows: list[ModelEstimate] = []
    unknown: list[str] = []

    def add(model: str, role: str, items: list[tuple[int, int]]) -> None:
        f = tokenizer_factor(model)
        row = ModelEstimate(model=model, role=role, tokenizer_factor=f)
        total: float | None = 0.0
        for inp, outp in items:
            i, o = round(inp * f), round(outp * f)
            row.calls += 1
            row.input_tokens += i
            row.output_tokens += o
            c = pricing.cost(model, i, o, on=on)
            if c is None:
                total = None
            elif total is not None:
                total += c
        row.cost_usd = total
        if total is None and model not in unknown:
            unknown.append(model)
        rows.append(row)

    io = [(_case_input_tokens(c), _case_output_tokens(c)) for c in cases]
    if from_model:
        need = [x for c, x in zip(cases, io, strict=True) if c.baseline_output is None]
        if need:
            add(from_model, "baseline", need)
    for m in to_models:
        add(m, "candidate", io * repeats)
    if use_judge and judge_model:
        judge_items = [
            (inp + 2 * outp + JUDGE_OVERHEAD_TOKENS, JUDGE_OUTPUT_TOKENS) for inp, outp in io
        ]
        add(judge_model, "judge", judge_items * 2 * len(to_models))  # x2: position swapping
    return Estimate(rows=rows, unknown_models=unknown)
