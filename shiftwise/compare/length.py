"""Output length ratio within bounds (default 0.5x - 2x)."""

from __future__ import annotations

from shiftwise.compare.base import Comparator, CompareContext
from shiftwise.core.models import ComparisonResult, ModelOutput, TestCase


class LengthComparator(Comparator):
    """Character-length ratio of candidate to baseline text."""

    name = "length"

    async def compare(
        self, case: TestCase, baseline: ModelOutput, candidate: ModelOutput, ctx: CompareContext
    ) -> ComparisonResult | None:
        b, c = len((baseline.text or "").strip()), len((candidate.text or "").strip())
        if b == 0:
            return None
        ratio = c / b
        lo, hi = ctx.config.comparators.length_min_ratio, ctx.config.comparators.length_max_ratio
        passed = lo <= ratio <= hi
        score = min(ratio, 1 / ratio) if ratio > 0 else 0.0
        direction = "longer" if ratio > 1 else "shorter" if ratio < 1 else "same"
        return self.result(
            score, passed, ratio=round(ratio, 3), direction=direction, bounds=[lo, hi]
        )
