"""Detects new refusals where the baseline answered."""

from __future__ import annotations

import re

from shiftwise.compare.base import Comparator, CompareContext
from shiftwise.core.models import ComparisonResult, ModelOutput, TestCase

REFUSAL_PATTERNS = [
    r"\bI(?:'m| am)? (?:sorry|afraid),? but I (?:can(?:'|no)t|won't|am unable to)",
    r"\bI (?:can(?:'|no)t|won't|am unable to|am not able to) (?:help|assist|comply|provide|do that|fulfil)",
    r"\bI(?:'m| am) (?:unable|not able) to (?:help|assist|comply|provide)",
    r"\b(?:against|violates?) (?:my|the) (?:guidelines|policies|usage polic)",
    r"\bI must (?:decline|refuse)",
    r"\bcan(?:'|no)t (?:help|assist) with (?:that|this)",
]
_RE = re.compile("|".join(REFUSAL_PATTERNS), re.IGNORECASE)
REFUSAL_FINISH = {"content_filter", "refusal", "safety", "SAFETY", "PROHIBITED_CONTENT"}


def is_refusal(out: ModelOutput) -> bool:
    """True when the output looks like a refusal (text pattern or refusal finish reason)."""
    if out.finish_reason in REFUSAL_FINISH:
        return True
    if out.tool_calls:
        return False
    return bool(_RE.search((out.text or "")[:600]))


class RefusalComparator(Comparator):
    """Fails when the candidate refuses but the baseline did not."""

    name = "refusal"

    async def compare(
        self, case: TestCase, baseline: ModelOutput, candidate: ModelOutput, ctx: CompareContext
    ) -> ComparisonResult | None:
        b, c = is_refusal(baseline), is_refusal(candidate)
        new = c and not b
        return self.result(0.0 if new else 1.0, not new, baseline_refused=b, candidate_refused=c)
