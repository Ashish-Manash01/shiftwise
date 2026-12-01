"""Auto-fix agent tests, end to end on MockProvider."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from shiftwise.agents.apply import ApplyError, plan_apply, safe_path, write_plan
from shiftwise.agents.fixer import (
    apply_revision,
    build_fixer_case,
    parse_fixer_reply,
    prompt_unit,
    run_fixer,
    unified_diff,
    valid_revision,
)
from shiftwise.config import Config, MockProfile, ProviderConfig
from shiftwise.core.classifier import summarize
from shiftwise.core.models import TestCase
from shiftwise.ingest.base import ingest
from shiftwise.pipeline import build_context, compare_all
from tests.conftest import FIXTURES, make_case

INVOICE_SYS = "Extract the invoice as JSON with keys number and total."


def invoice_cases(n: int = 6) -> list[TestCase]:
    return [
        make_case(
            prompt_id="extract",
            system=INVOICE_SYS,
            user=f"Invoice INV-{i} total {i * 10}",
            expected=json.dumps({"number": f"INV-{i}", "total": i * 10}),
            tags=["critical"],
        )
        for i in range(n)
    ]


def mixed_cases() -> list[TestCase]:
    """JSON cases (broken by the candidate) plus long text cases that pass before any fix."""
    text = "This is a fairly long helpful answer with plenty of words that must not be cut short."
    return invoice_cases(4) + [
        make_case(
            prompt_id="extract",
            system=INVOICE_SYS,
            user=f"Explain field {i}",
            expected=f"{text} ({i})",
        )
        for i in range(6)
    ]


def config(tmp_path: Path, **fix: Any) -> Config:
    return Config(
        base_dir=tmp_path,
        models={
            "from": "mock/gold",
            "to": "mock/cand",
            "fixer": "mock/fixer",
            "embedding": "mock/embed",
        },
        providers={
            "mock": ProviderConfig(
                type="mock", profiles={"cand": MockProfile(default=["gold", "break_json"])}
            )
        },
        comparators={"default": ["json_valid", "json_structure", "length", "semantic", "refusal"]},
        fix={"enabled": True, **fix},
    )


async def replay_and_compare(cfg: Config, cases: list[TestCase]):  # type: ignore[no-untyped-def]
    ctx = build_context(cfg, use_cache=False)
    res = await ctx.engine.replay(cases, cfg.models.from_, [cfg.models.to])  # type: ignore[list-item]
    results = await compare_all(
        ctx, cases, res.baselines, res.candidates[cfg.models.to], cfg.models.to
    )  # type: ignore[arg-type,index]
    return ctx, results


async def test_end_to_end_broken_json_gets_fixed(tmp_path: Path) -> None:
    cfg = config(tmp_path)
    cases = invoice_cases()
    ctx, results = await replay_and_compare(cfg, cases)
    assert all("FORMAT_BROKEN" in r.regression_types and r.severity == "critical" for r in results)
    assert summarize("r", "a", "b", results).verdict == "NO_GO"

    ctx.db.create_run("r1", "mock/gold", "mock/cand")
    fixes = await run_fixer(ctx, "r1", cases, results, "mock/cand")
    assert len(fixes) == 1
    f = fixes[0]
    assert f["resolved"] and f["improved"]
    assert f["after"]["fix_pass_rate"] == 1.0 and f["after"]["holdout_pass_rate"] == 1.0
    assert f["after"]["holdout_regressions"] == 0
    assert len(f["holdout_case_ids"]) == 2  # 30% of 6, seeded
    assert "valid JSON only" in f["revised"] and f["revised"].startswith(INVOICE_SYS)
    assert (
        f["diff"].startswith("--- extract (current)")
        and "+Respond with valid JSON only" in f["diff"]
    )
    assert f["params"] == {"response_format": {"type": "json_object"}}
    assert all(r.fixed for r in results)
    assert summarize("r", "a", "b", results).verdict == "GO_WITH_FIXES"
    fix_file = Path(f["fix_file"])
    assert fix_file.exists() and "```diff" in fix_file.read_text(encoding="utf-8")
    assert ctx.db.load_fixes("r1")[0]["prompt_id"] == "extract"


async def test_holdout_guard_rejects_overfitting(tmp_path: Path) -> None:
    cfg = config(tmp_path, holdout_ratio=0.5, max_iterations=1)
    cases = mixed_cases()
    ctx, results = await replay_and_compare(cfg, cases)
    assert sum(r.passed for r in results) == 6
    fixes = await run_fixer(ctx, "r", cases, results, "mock/cand")
    f = fixes[0]
    rejected = [a for a in f["attempts"] if a.get("rejected", "") and "holdout" in a["rejected"]]
    assert rejected, f["attempts"]  # the "at most 5 words" revision breaks passing holdout cases
    assert f["after"]["holdout_regressions"] == 0 and "at most 5 words" not in f["revised"]
    assert f["resolved"]


async def test_nothing_to_fix_and_no_fixer(tmp_path: Path) -> None:
    cfg = config(tmp_path)
    cfg.models.to = "mock/gold"
    cases = invoice_cases(2)
    ctx, results = await replay_and_compare(cfg, cases)
    assert await run_fixer(ctx, "r", cases, results, "mock/gold") == []
    cfg.models.fixer = None
    assert await run_fixer(ctx, "r", cases, results, "mock/gold") == []


async def test_unfixable_prompt_stops(tmp_path: Path) -> None:
    cfg = config(tmp_path, max_iterations=2)
    cfg.providers["mock"].profiles["cand"] = MockProfile(default=["gold", "error"])
    cases = invoice_cases(3)
    ctx, results = await replay_and_compare(cfg, cases)
    # ERROR-only prompts are not sent to the fixer (it can't fix provider errors).
    assert await run_fixer(ctx, "r", cases, results, "mock/cand") == []

    cfg.providers["mock"].profiles["cand"] = MockProfile(default=["gold", "refuse"])
    cfg.models.fixer = "mock/echo"  # replies with non-JSON -> no usable revisions
    ctx, results = await replay_and_compare(cfg, cases)
    fixes = await run_fixer(ctx, "r", cases, results, "mock/cand")
    assert not fixes[0]["improved"] and "no usable revisions" in fixes[0]["stopped"]
    assert not any(r.fixed for r in results)


async def test_budget_exhaustion_stops_gracefully(tmp_path: Path) -> None:
    cfg = config(tmp_path)
    cfg.pricing = {
        "mock/cand": {"input": 1000.0, "output": 1000.0},
        "mock/fixer": {"input": 0, "output": 0},
    }
    cases = invoice_cases(3)
    ctx, results = await replay_and_compare(cfg, cases)
    ctx.budget.max_usd = ctx.budget.spent_usd + 0.01
    fixes = await run_fixer(ctx, "r", cases, results, "mock/cand")
    assert "budget exhausted" in fixes[0]["stopped"]


def test_prompt_unit_variants(tmp_path: Path) -> None:
    unit = prompt_unit("extract", invoice_cases(2))
    assert (
        unit.kind == "system"
        and unit.text == INVOICE_SYS
        and not unit.is_template
        and unit.skipped == 0
    )
    mixed = [*invoice_cases(2), make_case(prompt_id="extract", system="other")]
    assert prompt_unit("extract", mixed).skipped == 1
    no_sys = prompt_unit("x", [make_case(system=None)])
    assert no_sys.kind == "system" and no_sys.text == ""

    cases = ingest(FIXTURES / "prompts")
    summ = [c for c in cases if c.prompt_id == "summarize"]
    u = prompt_unit("summarize", summ, None)
    assert (
        u.kind == "system"
        and u.is_template
        and "{{product}}" in u.text
        and u.source_path.endswith("summarize.system.txt")
    )  # type: ignore[union-attr]
    trans = [c for c in cases if c.prompt_id == "translate"]
    t = prompt_unit("translate", trans, "custom.txt")
    assert t.kind == "template" and t.source_path == "custom.txt"
    revised = apply_revision(
        trans[0], t, "Translate to French, formally: {{text}}", {"temperature": 0.5}
    )
    assert (
        revised.messages[0].content == "Translate to French, formally: hello"
        and revised.params["temperature"] == 0.5
    )
    assert revised.id == trans[0].id
    r2 = apply_revision(summ[0], u, "Support bot for {{product}}. Be brief.")
    assert r2.messages[0].content == "Support bot for Acme. Be brief."


def test_apply_revision_inserts_system() -> None:
    case = make_case(system=None)
    unit = prompt_unit("p1", [case])
    out = apply_revision(case, unit, "New system prompt")
    assert out.messages[0].role == "system" and out.messages[0].content == "New system prompt"
    assert case.messages[0].role == "user"  # original untouched


def test_reply_parsing_and_validation() -> None:
    assert parse_fixer_reply(None) == ("", [])
    assert parse_fixer_reply("nothing") == ("", [])
    assert parse_fixer_reply("{bad json}") == ("", [])
    d, revs = parse_fixer_reply(
        'x {"diagnosis": "d", "revisions": [{"prompt": "p"}, {"nope": 1}, 3]} y'
    )
    assert d == "d" and revs == [{"prompt": "p"}]
    assert valid_revision("a {{x}}", "") == "empty prompt"
    assert valid_revision("a {{x}}", "a {{x}} ") == "no change"
    assert "drops variable" in (valid_revision("a {{x}}", "b") or "")
    assert valid_revision("a {{x}}", "b {{ x }}") is None
    assert unified_diff("a", "a\nb", "p").splitlines()[-1] == "+b"


def test_build_fixer_case_contents() -> None:
    from shiftwise.core.models import CaseResult, ComparisonResult, ModelOutput

    case = make_case(system="Do {{x}}", user="hi")
    r = CaseResult(
        case_id=case.id,
        prompt_id="p1",
        baseline=ModelOutput(text="a" * 10),
        candidate=ModelOutput(text="a" * 50),
        comparisons=[
            ComparisonResult(
                comparator="length", score=0.2, passed=False, details={"direction": "longer"}
            )
        ],
        regression_types=["LENGTH_DRIFT"],
        severity="low",
    )
    unit = prompt_unit("p1", [case])
    fc = build_fixer_case(unit, "Do {{x}}", [(case, r)], [(case, r)], 2)
    user = fc.last_user_text()
    assert "<current_prompt>\nDo {{x}}\n</current_prompt>" in user
    assert '"length_direction": "longer"' in user and '"variables_to_preserve": ["x"]' in user
    assert "minimal" in (fc.system_prompt() or "").lower()


# ------------------------------------------------------------------ apply
def fix_record(
    tmp_path: Path, source: str | None, original: str = "Old prompt.", **kw: Any
) -> dict[str, Any]:
    return {
        "prompt_id": "p",
        "original": original,
        "revised": "New prompt.\nBe strict.",
        "source_path": source,
        "improved": True,
        "after": {"holdout_regressions": 0},
        "fix_file": "x.md",
        **kw,
    }


def test_plan_apply_whole_file(tmp_path: Path) -> None:
    f = tmp_path / "p.txt"
    f.write_text("Old prompt.\n")
    plan = plan_apply(tmp_path, fix_record(tmp_path, "p.txt"))
    assert plan.new_content == "New prompt.\nBe strict.\n"
    write_plan(plan)
    assert f.read_text() == "New prompt.\nBe strict.\n"


def test_plan_apply_embedded_in_code(tmp_path: Path) -> None:
    f = tmp_path / "app.py"
    f.write_text('SYSTEM = """Old prompt."""\nprint(1)\n')
    plan = plan_apply(tmp_path, fix_record(tmp_path, str(f)))
    assert plan.new_content == 'SYSTEM = """New prompt.\nBe strict."""\nprint(1)\n'


@pytest.mark.parametrize(
    "setup, kw, msg",
    [
        (None, {"improved": False}, "no improved"),
        (None, {"after": {"holdout_regressions": 2}}, "holdout"),
        (None, {}, "source file is unknown"),
        ("Something else", {}, "not found"),
        ("Old prompt. Old prompt.", {}, "appears 2 times"),
    ],
)
def test_plan_apply_refusals(
    tmp_path: Path, setup: str | None, kw: dict[str, Any], msg: str
) -> None:
    source = None
    if setup is not None:
        (tmp_path / "p.txt").write_text(setup)
        source = "p.txt"
    with pytest.raises(ApplyError, match=msg):
        plan_apply(tmp_path, fix_record(tmp_path, source, **kw))


def test_safe_path(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    (tmp_path / "outside.txt").write_text("x")
    with pytest.raises(ApplyError, match="outside the project"):
        safe_path(proj, "../outside.txt")
    with pytest.raises(ApplyError, match="does not exist"):
        safe_path(proj, "missing.txt")
