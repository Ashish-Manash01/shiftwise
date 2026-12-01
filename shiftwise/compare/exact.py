"""Exact equality (useful for classification and other deterministic prompts)."""

from __future__ import annotations

from typing import Any

from shiftwise.compare.base import Comparator, CompareContext
from shiftwise.core.models import ComparisonResult, ModelOutput, TestCase


def _calls(calls: list[dict[str, Any]]) -> list[tuple[Any, Any]]:
    return [(t.get("name"), t.get("arguments")) for t in calls]


class ExactComparator(Comparator):
    """Text equal after trimming surrounding whitespace, and identical tool calls."""

    name = "exact"

    async def compare(
        self, case: TestCase, baseline: ModelOutput, candidate: ModelOutput, ctx: CompareContext
    ) -> ComparisonResult | None:
        b, c = (baseline.text or "").strip(), (candidate.text or "").strip()
        same_tools = _calls(baseline.tool_calls) == _calls(candidate.tool_calls)
        passed = b == c and same_tools
        return self.result(1.0 if passed else 0.0, passed, baseline=b[:200], candidate=c[:200])
