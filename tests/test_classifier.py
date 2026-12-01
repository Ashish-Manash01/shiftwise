from __future__ import annotations

import pytest

from shiftwise.core.classifier import (
    classify,
    combine_repeats,
    decide_verdict,
    max_severity,
    percentile,
    summarize,
)
from shiftwise.core.models import CaseResult, ComparisonResult, ModelOutput
from tests.conftest import make_case


def fail(name: str, score: float = 0.0, **details: object) -> ComparisonResult:
    return ComparisonResult(comparator=name, score=score, passed=False, details=dict(details))


def ok(name: str) -> ComparisonResult:
    return ComparisonResult(comparator=name, score=1.0, passed=True)


OUT = ModelOutput(text="x")


@pytest.mark.parametrize(
    "comps, tags, types, sev",
    [
        ([ok("json_valid")], [], [], "none"),
        ([fail("json_valid")], [], ["FORMAT_BROKEN"], "high"),
        ([fail("json_valid")], ["critical"], ["FORMAT_BROKEN"], "critical"),
        ([fail("json_schema")], [], ["SCHEMA_VIOLATION"], "high"),
        ([fail("json_structure")], ["critical"], ["SCHEMA_VIOLATION"], "critical"),
        ([fail("tool_calls", missing_all=True)], [], ["TOOL_CALL_MISSING"], "critical"),
        ([fail("tool_calls", missing_all=False)], [], ["TOOL_CALL_CHANGED"], "high"),
        ([fail("refusal")], [], ["NEW_REFUSAL"], "high"),
        ([fail("llm_judge", 0.3)], [], ["QUALITY_DROP"], "high"),
        ([fail("llm_judge", 0.6)], [], ["QUALITY_DROP"], "medium"),
        ([fail("semantic", 0.7)], [], ["QUALITY_DROP"], "medium"),
        ([fail("exact")], [], ["QUALITY_DROP"], "medium"),
        ([fail("length")], [], ["LENGTH_DRIFT"], "low"),
        ([fail("latency")], [], ["LATENCY_REGRESSION"], "low"),
        (
            [fail("length"), fail("semantic"), fail("llm_judge", 0.2)],
            [],
            ["LENGTH_DRIFT", "QUALITY_DROP"],
            "high",
        ),
        ([fail("cost")], [], [], "none"),
    ],
)
def test_classify(
    comps: list[ComparisonResult], tags: list[str], types: list[str], sev: str
) -> None:
    got_types, got_sev, _ = classify(make_case(tags=tags), OUT, OUT, comps)
    assert got_types == types and got_sev == sev


def test_classify_errors_and_overrides() -> None:
    assert classify(make_case(), OUT, ModelOutput(error="boom"), [])[:2] == (["ERROR"], "critical")
    t, s, n = classify(make_case(), ModelOutput(error="retired"), OUT, [])
    assert t == ["ERROR"] and n["error_side"] == "baseline"
    t, s, _ = classify(make_case(), OUT, OUT, [fail("length")], {"LENGTH_DRIFT": "medium"})
    assert s == "medium"


def test_dropped_sampling_params_downgrade() -> None:
    cand = ModelOutput(
        text="x",
        raw={"dropped_params": ["temperature"], "model_mismatch": True, "model_version": "v2"},
    )
    _, s, n = classify(make_case(params={"temperature": 0}), OUT, cand, [fail("semantic")])
    assert (
        s == "low"
        and n["sampling_params_dropped"] == ["temperature"]
        and n["model_mismatch"] == "v2"
    )
    _, s2, _ = classify(make_case(), OUT, cand, [fail("semantic")])  # case didn't set temperature
    assert s2 == "medium"


def test_combine_repeats() -> None:
    p = ([], "none", [ok("x")])
    f = (["FORMAT_BROKEN"], "high", [fail("json_valid")])
    assert combine_repeats([p])[1] == "none"
    types, sev, _, outcomes = combine_repeats([p, p, f])
    assert (
        types == ["FORMAT_BROKEN", "NONDETERMINISTIC"]
        and sev == "low"
        and outcomes == [True, True, False]
    )
    types, sev, _, _ = combine_repeats([p, f, f])
    assert "NONDETERMINISTIC" in types and sev == "high"
    types, sev, _, outcomes = combine_repeats([f, f])
    assert types == ["FORMAT_BROKEN"] and outcomes == [False, False]


def test_helpers() -> None:
    assert max_severity([]) == "none" and max_severity(["low", "critical", "medium"]) == "critical"
    assert (
        percentile([], 50) == 0 and percentile([1, 2, 3, 4], 50) == 2.5 and percentile([5], 95) == 5
    )


def result(sev: str, prompt: str = "p", fixed: bool = False, **kw: object) -> CaseResult:
    return CaseResult(
        case_id=f"{prompt}{sev}{fixed}{kw}",
        prompt_id=prompt,
        baseline=kw.get("b", OUT),
        candidate=kw.get("c", OUT),
        severity=sev,
        fixed=fixed,
    )  # type: ignore[arg-type]


def test_verdict() -> None:
    assert decide_verdict([result("none")] * 20, 1.0, 0.95) == "GO"
    assert decide_verdict([result("none")] * 19 + [result("low")], 1.0, 0.95) == "GO"
    assert decide_verdict([result("none"), result("medium")], 0.5, 0.95) == "GO_WITH_FIXES"
    assert (
        decide_verdict([result("none"), result("high", fixed=True)], 0.5, 0.95) == "GO_WITH_FIXES"
    )
    assert decide_verdict([result("none"), result("critical")], 0.5, 0.95) == "NO_GO"


def test_summarize() -> None:
    b = ModelOutput(text="x", cost_usd=0.02, latency_ms=100)
    c = ModelOutput(text="x", cost_usd=0.01, latency_ms=300)
    rs = [
        CaseResult(case_id="1", prompt_id="a", baseline=b, candidate=c, severity="none"),
        CaseResult(
            case_id="2",
            prompt_id="a",
            baseline=b,
            candidate=c,
            severity="high",
            regression_types=["NEW_REFUSAL"],
        ),
        CaseResult(
            case_id="3",
            prompt_id="b",
            baseline=ModelOutput(text="y", source="log"),
            candidate=ModelOutput(text="y"),
            severity="low",
            regression_types=["LENGTH_DRIFT"],
        ),
    ]
    s = summarize("r1", "m/a", "m/b", rs, notes=["n"])
    assert s.total_cases == 3 and s.pass_rate == pytest.approx(2 / 3)
    assert s.by_severity == {"none": 1, "low": 1, "medium": 0, "high": 1, "critical": 0}
    assert s.by_regression_type == {"NEW_REFUSAL": 1, "LENGTH_DRIFT": 1}
    assert s.by_prompt["a"]["pass_rate"] == 0.5 and s.by_prompt["a"]["worst_severity"] == "high"
    assert s.cost_baseline_usd == pytest.approx(0.04) and s.cost_candidate_usd == pytest.approx(
        0.02
    )
    assert s.latency_p50_ms["baseline"] == 100 and s.latency_p50_ms["candidate"] == 300
    assert s.cost_unknown == ["m/a", "m/b"] and s.baseline_from_logs == 1
    assert s.verdict == "NO_GO" and s.notes == ["n"]
    assert summarize("r", "a", "b", []).pass_rate == 0
