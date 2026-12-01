"""Orchestration shared by CLI commands: build context, load cases, replay, store."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from shiftwise.compare.base import CompareContext, run_comparators
from shiftwise.config import Config, ConfigError
from shiftwise.core.budget import BudgetTracker
from shiftwise.core.cache import ResponseCache
from shiftwise.core.classifier import classify, combine_repeats
from shiftwise.core.models import SEVERITY_ORDER, CaseResult, ModelOutput, TestCase
from shiftwise.core.replay import ProgressFn, ReplayEngine, ReplayResult
from shiftwise.ingest.base import ingest
from shiftwise.providers.base import ProviderRegistry
from shiftwise.providers.pricing import PricingTable
from shiftwise.storage.db import Database, workspace_dir

log = logging.getLogger("shiftwise.pipeline")


@dataclass
class Context:
    """Everything a command needs to talk to models and storage."""

    cfg: Config
    db: Database
    registry: ProviderRegistry
    pricing: PricingTable
    cache: ResponseCache | None
    budget: BudgetTracker
    engine: ReplayEngine


def build_context(
    cfg: Config, *, use_cache: bool | None = None, registry: ProviderRegistry | None = None
) -> Context:
    """Create the storage, providers, pricing, cache, budget and engine for a run."""
    base = cfg.base_dir
    ws = workspace_dir(base)
    db = Database(ws / "shiftwise.db")
    registry = registry or ProviderRegistry(cfg)
    pricing = PricingTable(cfg.pricing)
    cache_on = cfg.replay.cache if use_cache is None else use_cache
    cache = ResponseCache(ws / "cache.db") if cache_on else None
    budget = BudgetTracker(cfg.budget.max_budget_usd)
    engine = ReplayEngine(
        registry,
        pricing,
        cache=cache,
        budget=budget,
        concurrency=cfg.replay.concurrency,
        timeout_s=cfg.replay.timeout_s,
    )
    return Context(cfg, db, registry, pricing, cache, budget, engine)


def load_run_cases(
    cfg: Config, cases_path: Path | None = None, fmt: str | None = None, sample: int | None = None
) -> list[TestCase]:
    """Load cases from ``--cases`` or ``data.source`` in config."""
    if cases_path is not None:
        source = cases_path
    elif cfg.data.source:
        source = cfg.resolve_path(cfg.data.source)
    else:
        raise ConfigError(
            "No cases to run. Pass --cases <file> or set data.source in shiftwise.yaml."
        )
    return ingest(
        source,
        fmt or (cfg.data.format if cases_path is None else None),
        sample=sample if sample is not None else cfg.data.sample,
        seed=cfg.data.seed,
        stratify_by=cfg.data.stratify_by,
        do_dedup=cfg.data.dedup,
        config=cfg,
    )


async def replay_and_store(
    ctx: Context,
    run_id: str,
    cases: list[TestCase],
    from_model: str | None,
    to_models: list[str],
    *,
    repeats: int = 1,
    use_cache: bool = True,
    on_output: ProgressFn | None = None,
) -> ReplayResult:
    """Replay every case and persist cases and outputs under ``run_id``."""
    ctx.db.save_cases(run_id, cases)
    result = await ctx.engine.replay(
        cases, from_model, to_models, repeats=repeats, use_cache=use_cache, on_output=on_output
    )
    for case_id, out in result.baselines.items():
        ctx.db.save_output(run_id, case_id, "baseline", from_model or "log", out)
    for model, per_case in result.candidates.items():
        for case_id, outs in per_case.items():
            for k, out in enumerate(outs):
                ctx.db.save_output(run_id, case_id, "candidate", model, out, repeat_idx=k)
    return result


async def compare_case(
    case: TestCase,
    baseline: ModelOutput,
    candidates: list[ModelOutput],
    comp_ctx: CompareContext,
) -> CaseResult:
    """Compare every repeat of a candidate against the baseline and classify the case."""
    cfg = comp_ctx.config
    names = cfg.comparators_for(case.prompt_id)
    per_repeat = []
    notes: dict[str, Any] = {}
    for cand in candidates:
        comps = await run_comparators(case, baseline, cand, names, comp_ctx)
        types, sev, n = classify(case, baseline, cand, comps, cfg.verdict.severity_overrides)
        notes.update(n)
        per_repeat.append((types, sev, comps))
    types, sev, comps, outcomes = combine_repeats(per_repeat)
    worst = max(range(len(per_repeat)), key=lambda i: SEVERITY_ORDER[per_repeat[i][1]])
    return CaseResult(
        case_id=case.id,
        prompt_id=case.prompt_id,
        baseline=baseline,
        candidate=candidates[worst],
        comparisons=comps,
        regression_types=types,
        severity=sev,
        tags=list(case.tags),
        repeat_outcomes=outcomes if len(candidates) > 1 else [],
        notes=notes,
    )


async def compare_all(
    ctx: Context,
    cases: list[TestCase],
    baselines: dict[str, ModelOutput],
    candidates: dict[str, list[ModelOutput]],
    to_model: str,
    on_result: Callable[[CaseResult], None] | None = None,
) -> list[CaseResult]:
    """Compare and classify all cases for one candidate model (judge calls run concurrently)."""
    comp_ctx = CompareContext(config=ctx.cfg, engine=ctx.engine, candidate_model=to_model)

    async def one(case: TestCase) -> CaseResult:
        res = await compare_case(
            case,
            baselines[case.id],
            candidates.get(case.id) or [ModelOutput(error="missing output")],
            comp_ctx,
        )
        if on_result:
            on_result(res)
        return res

    return list(await asyncio.gather(*(one(c) for c in cases)))
