"""Map comparator failures to regression types, severities, a run summary and a verdict."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

from shiftwise.core.models import (
    ERROR,
    FORMAT_BROKEN,
    LATENCY_REGRESSION,
    LENGTH_DRIFT,
    NEW_REFUSAL,
    NONDETERMINISTIC,
    QUALITY_DROP,
    SCHEMA_VIOLATION,
    SEVERITY_ORDER,
    TOOL_CALL_CHANGED,
    TOOL_CALL_MISSING,
    CaseResult,
    ComparisonResult,
    ModelOutput,
    RunSummary,
    Severity,
    TestCase,
    Verdict,
)

SEVERITIES: tuple[Severity, ...] = ("none", "low", "medium", "high", "critical")
_DOWNGRADE: dict[Severity, Severity] = {
    "critical": "high",
    "high": "medium",
    "medium": "low",
    "low": "low",
    "none": "none",
}


def max_severity(items: Iterable[Severity]) -> Severity:
    """The most severe of ``items`` (``none`` when empty)."""
    best: Severity = "none"
    for s in items:
        if SEVERITY_ORDER[s] > SEVERITY_ORDER[best]:
            best = s
    return best


def _type_and_severity(c: ComparisonResult, critical: bool) -> tuple[str, Severity] | None:
    """Regression type and default severity for one failed comparison."""
    if c.passed:
        return None
    name = c.comparator
    if name == "json_valid":
        return FORMAT_BROKEN, "critical" if critical else "high"
    if name in ("json_structure", "json_schema"):
        return SCHEMA_VIOLATION, "critical" if critical else "high"
    if name == "tool_calls":
        if c.details.get("missing_all"):
            return TOOL_CALL_MISSING, "critical"
        return TOOL_CALL_CHANGED, "high"
    if name == "refusal":
        return NEW_REFUSAL, "high"
    if name == "llm_judge":
        return QUALITY_DROP, "high" if c.score < 0.4 else "medium"
    if name in ("semantic", "exact", "regex"):
        return QUALITY_DROP, "medium"
    if name == "length":
        return LENGTH_DRIFT, "low"
    if name == "latency":
        return LATENCY_REGRESSION, "low"
    return None


def classify(
    case: TestCase,
    baseline: ModelOutput,
    candidate: ModelOutput,
    comparisons: list[ComparisonResult],
    severity_overrides: Mapping[str, Severity] | None = None,
) -> tuple[list[str], Severity, dict[str, Any]]:
    """Classify one candidate output. Returns ``(regression_types, severity, notes)``.

    Severity rules: critical = errors, broken JSON/schema on ``critical``-tagged prompts,
    missing tool calls; high = schema violations, tool-call changes, new refusals, judge < 0.4;
    medium = quality drops; low = length/latency drift only. ``severity_overrides`` maps a
    regression type to a fixed severity.
    """
    overrides = severity_overrides or {}
    notes: dict[str, Any] = {}
    if candidate.error or baseline.error:
        sev = overrides.get(ERROR, "critical")
        notes["error_side"] = "candidate" if candidate.error else "baseline"
        return [ERROR], sev, notes

    critical = "critical" in case.tags
    found: dict[str, Severity] = {}
    for c in comparisons:
        ts = _type_and_severity(c, critical)
        if ts is None:
            continue
        rtype, sev = ts
        sev = overrides.get(rtype, sev)
        if SEVERITY_ORDER[sev] > SEVERITY_ORDER[found.get(rtype, "none")]:
            found[rtype] = sev

    # Appendix C.1: don't blame the model for variance caused by dropped sampling params.
    dropped = (candidate.raw or {}).get("dropped_params") or []
    if QUALITY_DROP in found and dropped and any(p in case.params for p in dropped):
        found[QUALITY_DROP] = _DOWNGRADE[found[QUALITY_DROP]]
        notes["sampling_params_dropped"] = dropped
    if (candidate.raw or {}).get("model_mismatch"):
        notes["model_mismatch"] = (candidate.raw or {}).get("model_version")
    return list(found), max_severity(found.values()), notes


def combine_repeats(
    per_repeat: list[tuple[list[str], Severity, list[ComparisonResult]]],
) -> tuple[list[str], Severity, list[ComparisonResult], list[bool]]:
    """Merge K repeat classifications into one.

    When some repeats pass and others fail, the case gets ``NONDETERMINISTIC`` plus the
    failing types; its severity is ``low`` if most repeats passed (likely noise), else the
    worst repeat's severity.
    """
    outcomes = [SEVERITY_ORDER[sev] <= SEVERITY_ORDER["low"] for _, sev, _ in per_repeat]
    if len(per_repeat) == 1 or all(outcomes) or not any(outcomes):
        worst = max(per_repeat, key=lambda r: SEVERITY_ORDER[r[1]])
        return worst[0], worst[1], worst[2], outcomes
    types: list[str] = []
    for t, _, _ in per_repeat:
        for x in t:
            if x not in types:
                types.append(x)
    types.append(NONDETERMINISTIC)
    worst = max(per_repeat, key=lambda r: SEVERITY_ORDER[r[1]])
    passing = sum(outcomes)
    sev: Severity = "low" if passing > len(outcomes) / 2 else worst[1]
    return types, sev, worst[2], outcomes


def percentile(values: list[float], pct: float) -> float:
    """Linear-interpolated percentile (``pct`` in 0..100). 0.0 for an empty list."""
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * pct / 100
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def decide_verdict(results: list[CaseResult], pass_rate: float, go_threshold: float) -> Verdict:
    """GO / GO_WITH_FIXES / NO_GO from case results.

    * GO: no critical/high regressions and pass rate >= threshold.
    * GO_WITH_FIXES: every critical/high regression was resolved by the auto-fixer, or only
      medium/low issues remain.
    * NO_GO: anything else.
    """
    serious = [r for r in results if SEVERITY_ORDER[r.severity] >= SEVERITY_ORDER["high"]]
    if not serious and pass_rate >= go_threshold:
        return "GO"
    if all(r.fixed for r in serious):
        return "GO_WITH_FIXES"
    return "NO_GO"


def summarize(
    run_id: str,
    from_model: str,
    to_model: str,
    results: list[CaseResult],
    *,
    go_threshold: float = 0.95,
    notes: list[str] | None = None,
    created_at: str | None = None,
) -> RunSummary:
    """Aggregate case results into a RunSummary with a verdict."""
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    pass_rate = passed / total if total else 0.0
    by_sev = Counter(r.severity for r in results)
    by_type: Counter[str] = Counter(t for r in results for t in r.regression_types)

    prompts: dict[str, list[CaseResult]] = defaultdict(list)
    for r in results:
        prompts[r.prompt_id].append(r)
    by_prompt: dict[str, dict[str, Any]] = {}
    for pid, rs in sorted(prompts.items()):
        p = sum(1 for r in rs if r.passed)
        by_prompt[pid] = {
            "total": len(rs),
            "passed": p,
            "pass_rate": p / len(rs),
            "worst_severity": max_severity(r.severity for r in rs),
            "regression_types": dict(Counter(t for r in rs for t in r.regression_types)),
            "fixed": any(r.fixed for r in rs),
            "cost_baseline_usd": sum(r.baseline.cost_usd or 0.0 for r in rs),
            "cost_candidate_usd": sum(r.candidate.cost_usd or 0.0 for r in rs),
        }

    cost_unknown: list[str] = []
    if any(r.baseline.cost_usd is None and not r.baseline.error for r in results):
        cost_unknown.append(from_model)
    if any(r.candidate.cost_usd is None and not r.candidate.error for r in results):
        cost_unknown.append(to_model)

    lat_b = [
        r.baseline.latency_ms
        for r in results
        if r.baseline.latency_ms is not None and r.baseline.source != "log"
    ]
    lat_c = [r.candidate.latency_ms for r in results if r.candidate.latency_ms is not None]
    return RunSummary(
        run_id=run_id,
        from_model=from_model,
        to_model=to_model,
        total_cases=total,
        pass_rate=pass_rate,
        by_severity={s: by_sev.get(s, 0) for s in SEVERITIES},
        by_regression_type=dict(by_type.most_common()),
        by_prompt=by_prompt,
        cost_baseline_usd=sum(r.baseline.cost_usd or 0.0 for r in results),
        cost_candidate_usd=sum(r.candidate.cost_usd or 0.0 for r in results),
        latency_p50_ms={"baseline": percentile(lat_b, 50), "candidate": percentile(lat_c, 50)},
        latency_p95_ms={"baseline": percentile(lat_b, 95), "candidate": percentile(lat_c, 95)},
        verdict=decide_verdict(results, pass_rate, go_threshold),
        cost_unknown=cost_unknown,
        baseline_from_logs=sum(1 for r in results if r.baseline.source == "log"),
        notes=list(notes or []),
        created_at=created_at,
    )
