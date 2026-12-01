"""Deduplication, stratified sampling and fix/holdout splitting (all seeded)."""

from __future__ import annotations

import logging
import random
import re
from collections import defaultdict
from collections.abc import Sequence
from typing import TypeVar

from shiftwise.core.models import TestCase, stable_hash

log = logging.getLogger("shiftwise.sampling")
T = TypeVar("T")
_WS = re.compile(r"\s+")


def _norm(text: str) -> str:
    return _WS.sub(" ", text.strip().lower())


def dedup_key(case: TestCase) -> str:
    """Key under which near-identical cases collide (case/whitespace-insensitive)."""
    return stable_hash(
        {
            "p": case.prompt_id,
            "m": [(m.role, _norm(m.text())) for m in case.messages],
            "t": sorted(t.name for t in case.tools),
        }
    )


def dedup(cases: Sequence[TestCase]) -> list[TestCase]:
    """Drop near-identical cases, keeping the first occurrence."""
    seen: set[str] = set()
    out: list[TestCase] = []
    for c in cases:
        k = dedup_key(c)
        if k not in seen:
            seen.add(k)
            out.append(c)
    if len(out) < len(cases):
        log.info("dedup removed %d near-identical case(s)", len(cases) - len(out))
    return out


def _group_key(case: TestCase, stratify_by: str) -> str:
    if stratify_by == "prompt_id":
        return case.prompt_id
    val = case.metadata.get(stratify_by)
    return str(val) if val is not None else case.prompt_id


def stratified_sample(
    cases: Sequence[TestCase], n: int, seed: int = 42, stratify_by: str = "prompt_id"
) -> list[TestCase]:
    """Sample ``n`` cases so every group is represented, proportionally otherwise.

    If ``n`` is smaller than the number of groups, one case per group is still returned
    (so no prompt is silently dropped) and a warning is logged.
    """
    if n >= len(cases):
        return list(cases)
    groups: dict[str, list[TestCase]] = defaultdict(list)
    for c in cases:
        groups[_group_key(c, stratify_by)].append(c)
    rng = random.Random(seed)
    keys = sorted(groups)
    if n < len(keys):
        log.warning(
            "--sample %d is smaller than the %d prompt groups; taking one case per group.",
            n,
            len(keys),
        )
        return [rng.choice(groups[k]) for k in keys]

    # One per group, then distribute the rest proportionally (largest remainder).
    alloc = {k: 1 for k in keys}
    remaining = n - len(keys)
    spare = {k: len(groups[k]) - 1 for k in keys}
    total_spare = sum(spare.values())
    if remaining and total_spare:
        quotas = {k: remaining * spare[k] / total_spare for k in keys}
        for k in keys:
            alloc[k] += min(spare[k], int(quotas[k]))
        leftover = n - sum(alloc.values())
        for k in sorted(keys, key=lambda k: quotas[k] - int(quotas[k]), reverse=True):
            if leftover <= 0:
                break
            if alloc[k] < len(groups[k]):
                alloc[k] += 1
                leftover -= 1
    picked: set[int] = set()
    for k in keys:
        for c in rng.sample(groups[k], alloc[k]):
            picked.add(id(c))
    return [c for c in cases if id(c) in picked]


def split_holdout(items: Sequence[T], ratio: float, seed: int = 42) -> tuple[list[T], list[T]]:
    """Split into ``(main, holdout)`` with a fixed seed. Holdout gets ``round(len*ratio)`` items."""
    idx = list(range(len(items)))
    random.Random(seed).shuffle(idx)
    k = round(len(items) * ratio)
    hold = set(idx[:k])
    main = [x for i, x in enumerate(items) if i not in hold]
    holdout = [x for i, x in enumerate(items) if i in hold]
    return main, holdout
