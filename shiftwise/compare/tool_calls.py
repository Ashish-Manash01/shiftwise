"""Tool-call comparator: same tools, same order (configurable), equivalent arguments."""

from __future__ import annotations

from typing import Any

from shiftwise.compare.base import Comparator, CompareContext
from shiftwise.core.models import ComparisonResult, ModelOutput, TestCase


def _norm(value: Any) -> Any:
    """Normalize argument values: trim/lower strings, numbers as floats, recurse."""
    if isinstance(value, str):
        return value.strip().lower()
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, dict):
        return {k: _norm(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_norm(v) for v in value]
    return value


def arg_diff(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Keys missing/added/changed between two argument dicts (after normalization)."""
    na, nb = _norm(a), _norm(b)
    return {
        "missing": sorted(set(na) - set(nb)),
        "added": sorted(set(nb) - set(na)),
        "changed": sorted(k for k in set(na) & set(nb) if na[k] != nb[k]),
    }


class ToolCallsComparator(Comparator):
    """Compares the tool calls of the baseline and the candidate."""

    name = "tool_calls"

    async def compare(
        self, case: TestCase, baseline: ModelOutput, candidate: ModelOutput, ctx: CompareContext
    ) -> ComparisonResult | None:
        bcalls, ccalls = baseline.tool_calls, candidate.tool_calls
        if not bcalls and not ccalls:
            return None
        bnames = [c.get("name") for c in bcalls]
        cnames = [c.get("name") for c in ccalls]
        missing = [n for n in bnames if n not in cnames]
        extra = [n for n in cnames if n not in bnames]
        order_changed = [n for n in bnames if n in cnames] != [n for n in cnames if n in bnames]
        arg_diffs: dict[str, Any] = {}
        used: set[int] = set()
        matched = 0
        for bc in bcalls:
            idx = next(
                (
                    i
                    for i, cc in enumerate(ccalls)
                    if i not in used and cc.get("name") == bc.get("name")
                ),
                None,
            )
            if idx is None:
                continue
            used.add(idx)
            d = arg_diff(bc.get("arguments") or {}, ccalls[idx].get("arguments") or {})
            if any(d.values()):
                arg_diffs[str(bc.get("name"))] = d
            else:
                matched += 1
        order_fail = order_changed and ctx.config.comparators.tool_order_matters
        passed = not missing and not extra and not arg_diffs and not order_fail
        score = matched / max(len(bcalls), len(ccalls))
        return self.result(
            score,
            passed,
            missing=missing,
            extra=extra,
            order_changed=order_changed,
            arg_diffs=arg_diffs,
            missing_all=bool(bcalls) and not ccalls,
        )
