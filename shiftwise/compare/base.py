"""Comparator interface, shared context and the comparator registry."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from shiftwise.core.models import ComparisonResult, ModelOutput, TestCase

if TYPE_CHECKING:
    from shiftwise.config import Config
    from shiftwise.core.replay import ReplayEngine

log = logging.getLogger("shiftwise.compare")


@dataclass
class CompareContext:
    """Shared state for comparators: config, the engine for judge/embedding calls, caches."""

    config: Config
    engine: ReplayEngine | None = None
    candidate_model: str | None = None
    embed_cache: dict[str, list[float]] = field(default_factory=dict)
    warned: set[str] = field(default_factory=set)

    def warn_once(self, key: str, message: str) -> None:
        """Log ``message`` only the first time ``key`` is seen."""
        if key not in self.warned:
            self.warned.add(key)
            log.warning(message)


class Comparator(ABC):
    """Compares a candidate output against the baseline for one case."""

    name: str = ""

    @abstractmethod
    async def compare(
        self, case: TestCase, baseline: ModelOutput, candidate: ModelOutput, ctx: CompareContext
    ) -> ComparisonResult | None:
        """Return a result, or None when the comparator does not apply to this case."""

    def result(self, score: float, passed: bool, **details: object) -> ComparisonResult:
        """Build a ComparisonResult for this comparator (score clamped to 0..1)."""
        return ComparisonResult(
            comparator=self.name,
            score=max(0.0, min(1.0, float(score))),
            passed=passed,
            details=dict(details),
        )


def registry() -> dict[str, Comparator]:
    """All built-in comparators by name."""
    from shiftwise.compare.exact import ExactComparator
    from shiftwise.compare.json_cmp import (
        JsonSchemaComparator,
        JsonStructureComparator,
        JsonValidComparator,
    )
    from shiftwise.compare.length import LengthComparator
    from shiftwise.compare.llm_judge import LLMJudgeComparator
    from shiftwise.compare.perf import CostComparator, LatencyComparator
    from shiftwise.compare.refusal import RefusalComparator
    from shiftwise.compare.regex_cmp import RegexComparator
    from shiftwise.compare.semantic import SemanticComparator
    from shiftwise.compare.tool_calls import ToolCallsComparator

    comps: list[Comparator] = [
        ExactComparator(),
        JsonValidComparator(),
        JsonStructureComparator(),
        JsonSchemaComparator(),
        ToolCallsComparator(),
        RegexComparator(),
        SemanticComparator(),
        LLMJudgeComparator(),
        LengthComparator(),
        RefusalComparator(),
        LatencyComparator(),
        CostComparator(),
    ]
    return {c.name: c for c in comps}


_REGISTRY: dict[str, Comparator] | None = None


def get_comparator(name: str) -> Comparator:
    """Return the comparator registered under ``name``."""
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = registry()
    if name not in _REGISTRY:
        raise KeyError(f"unknown comparator '{name}'")
    return _REGISTRY[name]


async def run_comparators(
    case: TestCase,
    baseline: ModelOutput,
    candidate: ModelOutput,
    names: list[str],
    ctx: CompareContext,
) -> list[ComparisonResult]:
    """Run the named comparators (always adding latency + cost). Skips when either side errored."""
    if baseline.error or candidate.error:
        return []
    wanted = list(dict.fromkeys([*names, "latency", "cost"]))
    results: list[ComparisonResult] = []
    for name in wanted:
        res = await get_comparator(name).compare(case, baseline, candidate, ctx)
        if res is not None:
            results.append(res)
    return results
