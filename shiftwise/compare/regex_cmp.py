"""User-defined must-match / must-not-match regex patterns."""

from __future__ import annotations

import re

from shiftwise.compare.base import Comparator, CompareContext
from shiftwise.core.models import ComparisonResult, ModelOutput, TestCase


class RegexComparator(Comparator):
    """Global patterns from ``comparators`` plus per-prompt patterns from ``prompts.<id>``."""

    name = "regex"

    async def compare(
        self, case: TestCase, baseline: ModelOutput, candidate: ModelOutput, ctx: CompareContext
    ) -> ComparisonResult | None:
        pc = ctx.config.prompt_config(case.prompt_id)
        must = [*ctx.config.comparators.must_match, *pc.must_match]
        must_not = [*ctx.config.comparators.must_not_match, *pc.must_not_match]
        if not must and not must_not:
            return None
        text = candidate.text or ""
        failed_match = [p for p in must if not re.search(p, text, re.MULTILINE)]
        forbidden = [p for p in must_not if re.search(p, text, re.MULTILINE)]
        total = len(must) + len(must_not)
        bad = len(failed_match) + len(forbidden)
        return self.result(
            1 - bad / total, bad == 0, failed_must_match=failed_match, matched_must_not=forbidden
        )
