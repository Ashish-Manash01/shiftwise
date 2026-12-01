from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from pathlib import Path

from shiftwise.core.classifier import summarize
from shiftwise.core.models import CaseResult, ComparisonResult, ModelOutput
from shiftwise.report import ReportData, failure_detail, report_dir, top_regressions, write_reports
from shiftwise.report.html import diff_lines, pareto_svg
from tests.conftest import make_case


def sample_data() -> ReportData:
    case = make_case(prompt_id="extract", user="<script>alert(1)</script>", expected='{"a": 1}')
    case2 = make_case(prompt_id="weather", user="weather?")
    b = ModelOutput(text='{"a": 1}', cost_usd=0.01, latency_ms=200)
    results = [
        CaseResult(
            case_id=case.id,
            prompt_id="extract",
            baseline=b,
            candidate=ModelOutput(text='Sure! {"a": 1}', cost_usd=0.005, latency_ms=150),
            comparisons=[
                ComparisonResult(comparator="json_valid", score=0, passed=False, details={})
            ],
            regression_types=["FORMAT_BROKEN"],
            severity="critical",
            tags=["critical"],
        ),
        CaseResult(
            case_id=case2.id,
            prompt_id="weather",
            baseline=ModelOutput(
                tool_calls=[{"name": "get_weather", "arguments": {"city": "Pune"}}]
            ),
            candidate=ModelOutput(error="HTTP 500"),
            regression_types=["ERROR"],
            severity="critical",
        ),
    ]
    summary = summarize("20261201-000000-abcdef", "mock/a", "mock/b", results, notes=["a note"])
    fixes = [
        {
            "prompt_id": "extract",
            "kind": "system",
            "source_path": None,
            "resolved": True,
            "improved": True,
            "diagnosis": "needs JSON instruction",
            "rationale": "added JSON-only line",
            "iterations": 1,
            "diff": "--- a\n+++ b\n@@ -1 +1,2 @@\n Extract.\n+Respond with valid JSON only.",
            "params": {"response_format": {"type": "json_object"}},
            "before": {"fix_pass_rate": 0.0, "holdout_pass_rate": 1.0},
            "after": {"fix_pass_rate": 1.0, "holdout_pass_rate": 1.0, "holdout_regressions": 0},
        }
    ]
    optimize = {
        "rows": [
            {
                "model": "mock/a",
                "quality": 1.0,
                "pass_rate": 1.0,
                "judge_mean": None,
                "cost_usd": 0.02,
                "cost_ratio": 1.0,
                "pareto": True,
                "is_baseline": True,
            },
            {
                "model": "mock/b",
                "quality": 0.9,
                "pass_rate": 0.9,
                "judge_mean": 0.8,
                "cost_usd": 0.005,
                "cost_ratio": 0.25,
                "pareto": True,
            },
            {
                "model": "mock/c",
                "quality": 0.5,
                "pass_rate": 0.5,
                "judge_mean": 0.4,
                "cost_usd": 0.01,
                "cost_ratio": 0.5,
                "pareto": False,
            },
        ],
        "per_prompt": [
            {
                "prompt_id": "extract",
                "recommended": "mock/b",
                "reason": "safe",
                "monthly_savings_usd": 12.5,
            }
        ],
        "monthly_savings_usd": 12.5,
    }
    return ReportData(summary, results, {case.id: case, case2.id: case2}, fixes, optimize)


class _Checker(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.stack: list[str] = []
        self.void = {
            "meta",
            "br",
            "img",
            "input",
            "hr",
            "link",
            "rect",
            "line",
            "circle",
            "polyline",
        }
        self.errors: list[str] = []

    def handle_starttag(self, tag, attrs):  # type: ignore[no-untyped-def]
        if tag not in self.void:
            self.stack.append(tag)

    def handle_startendtag(self, tag, attrs):  # type: ignore[no-untyped-def]
        pass

    def handle_endtag(self, tag):  # type: ignore[no-untyped-def]
        if tag in self.void:
            return
        if not self.stack or self.stack[-1] != tag:
            self.errors.append(f"unexpected </{tag}> (open: {self.stack[-3:]})")
        else:
            self.stack.pop()


def test_write_all_reports(tmp_path: Path) -> None:
    data = sample_data()
    paths = write_reports(tmp_path, data)
    assert set(paths) == {"html", "md", "json"}
    assert paths["html"].parent == report_dir(tmp_path, data.summary.run_id)

    html = paths["html"].read_text(encoding="utf-8")
    assert "NO GO" in html and "mock/a" in html and "FORMAT_BROKEN" in html
    assert (
        "&lt;script&gt;alert(1)&lt;/script&gt;" in html and "<script>alert(1)" not in html
    )  # escaped
    assert not re.search(r"(src|href)=[\"']https?://", html)  # self-contained, no CDN
    assert (
        "prefers-color-scheme: dark" in html
        and "<svg" in html
        and "Respond with valid JSON only." in html
    )
    assert "Per-prompt routing" in html and "a note" in html
    checker = _Checker()
    checker.feed(html)
    assert not checker.errors and checker.stack == []

    md = paths["md"].read_text(encoding="utf-8")
    assert md.startswith("<!-- shiftwise-report -->") and "🔴 NO GO" in md
    assert "Top regressions" in md and "Auto-fix" in md and "shiftwise apply" in md

    js = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert (
        js["summary"]["verdict"] == "NO_GO" and len(js["results"]) == 2 and js["optimize"]["rows"]
    )


def test_md_go_without_regressions(tmp_path: Path) -> None:
    out = ModelOutput(text="x")
    rs = [CaseResult(case_id="1", prompt_id="p", baseline=out, candidate=out)]
    data = ReportData(summarize("r", "a", "b", rs), rs, {})
    paths = write_reports(tmp_path, data, ("md", "html"))
    md = paths["md"].read_text(encoding="utf-8")
    assert "✅ GO" in md and "no regressions" in md and "Top regressions" not in md
    assert "No regressions detected" in paths["html"].read_text(encoding="utf-8")


def test_helpers() -> None:
    data = sample_data()
    top = top_regressions(data.results)
    assert [r.prompt_id for r in top] == ["extract", "weather"]
    assert failure_detail(data.results[1]).startswith("candidate error")
    assert diff_lines("--- a\n+x\n-y\n@@ h\n z") == [
        ("meta", "--- a"),
        ("add", "+x"),
        ("del", "-y"),
        ("hunk", "@@ h"),
        ("ctx", " z"),
    ]
    assert pareto_svg([]) == "" and "frontier" in pareto_svg(data.optimize["rows"])  # type: ignore[index]


def test_failure_detail_variants() -> None:
    def r(name: str, **d: object) -> CaseResult:
        out = ModelOutput(text="x")
        return CaseResult(
            case_id="1",
            prompt_id="p",
            baseline=out,
            candidate=out,
            severity="high",
            comparisons=[
                ComparisonResult(comparator=name, score=0.3, passed=False, details=dict(d))
            ],
        )

    assert "shape" in failure_detail(r("json_structure", removed=["root['a']"]))
    assert "schema" in failure_detail(r("json_schema", errors=["a: bad"]))
    assert "missing" in failure_detail(r("tool_calls", missing_all=True, missing=["f"]))
    assert "changed" in failure_detail(r("tool_calls"))
    assert "length" in failure_detail(r("length", ratio=3))
    assert "semantic" in failure_detail(r("semantic", similarity=0.5))
    assert "judge" in failure_detail(r("llm_judge"))
    assert "refusal" in failure_detail(r("refusal"))
    assert "regex failed" in failure_detail(r("regex"))
    base_err = CaseResult(
        case_id="1",
        prompt_id="p",
        baseline=ModelOutput(error="gone"),
        candidate=ModelOutput(text="x"),
    )
    assert failure_detail(base_err).startswith("baseline error")
