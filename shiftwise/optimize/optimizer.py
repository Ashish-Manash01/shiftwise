"""Cost-savings mode: rank candidate models by quality vs cost, recommend per-prompt routing."""

from __future__ import annotations

from collections import defaultdict
from statistics import mean
from typing import TYPE_CHECKING, Any

from shiftwise.core.classifier import percentile
from shiftwise.core.models import CaseResult, TestCase

if TYPE_CHECKING:
    from shiftwise.pipeline import Context


def model_row(model: str, results: list[CaseResult], baseline_cost: float | None) -> dict[str, Any]:
    """Quality and cost metrics for one candidate model.

    quality = pass rate, averaged with the mean LLM-judge score when the judge ran.
    """
    n = len(results) or 1
    pass_rate = sum(r.passed for r in results) / n
    judge = [c.score for r in results for c in r.comparisons if c.comparator == "llm_judge"]
    judge_mean = mean(judge) if judge else None
    quality = (pass_rate + judge_mean) / 2 if judge_mean is not None else pass_rate
    costs = [r.candidate.cost_usd for r in results if not r.candidate.error]
    cost = None if any(c is None for c in costs) else sum(c or 0.0 for c in costs)
    lat = [r.candidate.latency_ms for r in results if r.candidate.latency_ms is not None]
    return {
        "model": model,
        "quality": quality,
        "pass_rate": pass_rate,
        "judge_mean": judge_mean,
        "cost_usd": cost,
        "cost_ratio": (cost / baseline_cost) if cost is not None and baseline_cost else None,
        "latency_p50_ms": percentile(lat, 50),
        "errors": sum(1 for r in results if r.candidate.error),
        "pareto": False,
        "is_baseline": False,
    }


def mark_pareto(rows: list[dict[str, Any]]) -> None:
    """Flag rows on the quality-vs-cost Pareto frontier (rows with unknown cost are excluded)."""
    known = [r for r in rows if r["cost_usd"] is not None]
    for r in known:
        dominated = any(
            o is not r
            and o["cost_usd"] <= r["cost_usd"]
            and o["quality"] >= r["quality"]
            and (o["cost_usd"] < r["cost_usd"] or o["quality"] > r["quality"])
            for o in known
        )
        r["pareto"] = not dominated


def headline(row: dict[str, Any], baseline: str) -> str:
    """'Model B keeps 97% quality at 40% of the cost' style summary for one candidate."""
    q = f"{row['quality']:.0%} quality"
    if row["cost_ratio"] is None:
        return f"{row['model']} keeps {q} vs {baseline} (cost unknown)"
    return f"{row['model']} keeps {q} at {row['cost_ratio']:.0%} of the cost of {baseline}"


def per_prompt_recommendations(
    ctx: Context,
    baseline: str,
    cases: list[TestCase],
    results_by_model: dict[str, list[CaseResult]],
    baseline_costs: dict[str, float | None],
    min_pass_rate: float,
) -> tuple[list[dict[str, Any]], float | None]:
    """Cheapest safe model per prompt, plus projected monthly savings."""
    prompts = sorted({c.prompt_id for c in cases})
    by_prompt_case_count: dict[str, int] = defaultdict(int)
    for c in cases:
        by_prompt_case_count[c.prompt_id] += 1
    recs: list[dict[str, Any]] = []
    total_savings: float | None = None
    for pid in prompts:
        n = by_prompt_case_count[pid]
        base_cost = baseline_costs.get(pid)
        base_avg = base_cost / n if base_cost is not None else None
        options: list[tuple[str, float]] = []  # (model, pass rate) for every candidate
        priced: list[tuple[str, float, float]] = []  # (model, pass rate, avg cost) when cost known
        for model, results in results_by_model.items():
            rs = [r for r in results if r.prompt_id == pid]
            if not rs:
                continue
            pr = sum(r.passed for r in rs) / len(rs)
            options.append((model, pr))
            costs = [r.candidate.cost_usd for r in rs]
            if all(c is not None for c in costs):
                priced.append((model, pr, sum(c or 0.0 for c in costs) / len(rs)))
        cheaper = [
            o for o in priced if o[1] >= min_pass_rate and (base_avg is None or o[2] < base_avg)
        ]
        monthly_calls = ctx.cfg.prompt_config(pid).monthly_calls
        savings: float | None
        if cheaper:
            model, pr, avg = min(cheaper, key=lambda o: o[2])
            if base_avg:
                reason = f"safe on {model} (pass {pr:.0%}, {1 - avg / base_avg:.0%} cheaper)"
            else:
                reason = f"safe on {model} (pass {pr:.0%})"
            savings = (
                (base_avg - avg) * monthly_calls if monthly_calls and base_avg is not None else None
            )
        else:
            model, savings = baseline, (0.0 if monthly_calls else None)
            if options:
                best = max(options, key=lambda o: o[1])
                reason = f"keep on {baseline}: best candidate {best[0]} passes only {best[1]:.0%}"
            else:
                reason = f"keep on {baseline}: no candidate results"
        if savings is not None:
            total_savings = (total_savings or 0.0) + savings
        recs.append(
            {
                "prompt_id": pid,
                "recommended": model,
                "reason": reason,
                "monthly_calls": monthly_calls,
                "monthly_savings_usd": savings,
            }
        )
    return recs, total_savings


async def run_optimize(
    ctx: Context,
    run_id: str,
    cases: list[TestCase],
    baseline: str,
    candidates: list[str],
    *,
    repeats: int = 1,
    use_cache: bool = True,
    on_output: Any = None,
) -> tuple[dict[str, Any], dict[str, list[CaseResult]]]:
    """Replay every candidate, compare against the baseline and rank them."""
    from shiftwise.pipeline import compare_all, replay_and_store

    replay = await replay_and_store(
        ctx,
        run_id,
        cases,
        baseline,
        candidates,
        repeats=repeats,
        use_cache=use_cache,
        on_output=on_output,
    )
    results_by_model: dict[str, list[CaseResult]] = {}
    for model in candidates:
        results = await compare_all(ctx, cases, replay.baselines, replay.candidates[model], model)
        ctx.db.save_results(run_id, model, results)
        results_by_model[model] = results

    base_outs = [replay.baselines[c.id] for c in cases]
    base_costs = [o.cost_usd for o in base_outs if not o.error]
    baseline_cost = (
        None if any(c is None for c in base_costs) else sum(c or 0.0 for c in base_costs)
    )
    base_lat = [o.latency_ms for o in base_outs if o.latency_ms is not None and o.source != "log"]
    rows: list[dict[str, Any]] = [
        {
            "model": baseline,
            "quality": 1.0,
            "pass_rate": 1.0,
            "judge_mean": None,
            "cost_usd": baseline_cost,
            "cost_ratio": 1.0 if baseline_cost else None,
            "latency_p50_ms": percentile(base_lat, 50),
            "errors": sum(1 for o in base_outs if o.error),
            "pareto": False,
            "is_baseline": True,
        }
    ]
    rows += [model_row(m, results_by_model[m], baseline_cost) for m in candidates]
    mark_pareto(rows)
    rows.sort(
        key=lambda r: (-r["quality"], r["cost_usd"] if r["cost_usd"] is not None else float("inf"))
    )

    prompt_base_costs: dict[str, float | None] = {}
    for c in cases:
        cost = replay.baselines[c.id].cost_usd
        prev = prompt_base_costs.get(c.prompt_id, 0.0)
        prompt_base_costs[c.prompt_id] = None if cost is None or prev is None else prev + cost
    per_prompt, savings = per_prompt_recommendations(
        ctx,
        baseline,
        cases,
        results_by_model,
        prompt_base_costs,
        ctx.cfg.optimize.min_prompt_pass_rate,
    )
    cand_rows = [r for r in rows if not r["is_baseline"]]
    data = {
        "baseline": baseline,
        "candidates": candidates,
        "rows": rows,
        "per_prompt": per_prompt,
        "monthly_savings_usd": savings,
        "headlines": [headline(r, baseline) for r in cand_rows],
        "notes": replay.notes,
    }
    return data, results_by_model


def best_candidate(data: dict[str, Any]) -> str:
    """The highest-quality candidate (cheapest on ties)."""
    cands = [r for r in data["rows"] if not r["is_baseline"]]
    return str(cands[0]["model"])
