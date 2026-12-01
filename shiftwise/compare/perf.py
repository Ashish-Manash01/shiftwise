"""Latency and cost comparators (per case; aggregates live in the run summary)."""

from __future__ import annotations

from shiftwise.compare.base import Comparator, CompareContext
from shiftwise.core.models import ComparisonResult, ModelOutput, TestCase


class LatencyComparator(Comparator):
    """Fails when the candidate is much slower (ratio AND absolute delta both exceeded)."""

    name = "latency"

    async def compare(
        self, case: TestCase, baseline: ModelOutput, candidate: ModelOutput, ctx: CompareContext
    ) -> ComparisonResult | None:
        b, c = baseline.latency_ms, candidate.latency_ms
        if not b or c is None or baseline.source == "log":
            return None  # logged baselines rarely carry comparable latency
        ratio = c / b
        delta = c - b
        cfg = ctx.config.comparators
        failed = ratio > cfg.latency_max_ratio and delta > cfg.latency_min_delta_ms
        return self.result(
            min(1.0, 1 / ratio) if ratio > 0 else 1.0,
            not failed,
            baseline_ms=round(b, 1),
            candidate_ms=round(c, 1),
            ratio=round(ratio, 3),
        )


class CostComparator(Comparator):
    """Informational: per-case cost delta. Never fails on its own."""

    name = "cost"

    async def compare(
        self, case: TestCase, baseline: ModelOutput, candidate: ModelOutput, ctx: CompareContext
    ) -> ComparisonResult | None:
        b, c = baseline.cost_usd, candidate.cost_usd
        if b is None or c is None:
            return None
        score = 1.0 if c <= b or c == 0 else b / c
        return self.result(score, True, baseline_usd=b, candidate_usd=c, delta_usd=c - b)
