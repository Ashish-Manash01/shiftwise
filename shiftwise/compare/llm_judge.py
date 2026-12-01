"""LLM-as-judge: pairwise comparison with position swapping to reduce bias."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from importlib import resources
from typing import Any

from shiftwise.compare.base import Comparator, CompareContext
from shiftwise.core.models import ComparisonResult, Message, ModelOutput, TestCase
from shiftwise.core.text import output_text_for_compare

_JSON_OBJ = re.compile(r"\{.*\}", re.DOTALL)


@lru_cache(maxsize=1)
def judge_system_prompt() -> str:
    """The versioned judge rubric from ``agents/prompts/judge.md``."""
    text = (
        resources.files("shiftwise.agents").joinpath("prompts/judge.md").read_text(encoding="utf-8")
    )
    return re.sub(r"<!--.*?-->\s*", "", text, flags=re.DOTALL).strip()


def render_task(case: TestCase) -> str:
    """Render the conversation the responses answer (excluding nothing; tools listed by name)."""
    lines = [f"[{m.role}] {m.text()}" for m in case.messages]
    if case.tools:
        lines.append("[available tools] " + ", ".join(t.name for t in case.tools))
    return "\n".join(lines)


def build_judge_case(case: TestCase, response_a: str, response_b: str) -> TestCase:
    """The TestCase sent to the judge model for one ordering."""
    parts = [f"<task>\n{render_task(case)}\n</task>"]
    if case.expected_output:
        parts.append(f"<reference>\n{case.expected_output}\n</reference>")
    parts.append(f"<response_a>\n{response_a}\n</response_a>")
    parts.append(f"<response_b>\n{response_b}\n</response_b>")
    return TestCase(
        prompt_id="__judge__",
        messages=[
            Message(role="system", content=judge_system_prompt()),
            Message(role="user", content="\n\n".join(parts)),
        ],
    )


def parse_scores(text: str | None) -> tuple[float, float, str] | None:
    """Extract ``(score_a, score_b, reasoning)`` from the judge reply."""
    if not text:
        return None
    m = _JSON_OBJ.search(text)
    if not m:
        return None
    try:
        data: dict[str, Any] = json.loads(m.group(0))
        return float(data["score_a"]), float(data["score_b"]), str(data.get("reasoning", ""))
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None


def relative(candidate: float, baseline: float) -> float:
    """Candidate quality relative to the baseline, capped at 1.0 ("as good or better")."""
    if baseline <= 0:
        return 1.0 if candidate >= baseline else 0.0
    return min(1.0, candidate / baseline)


class LLMJudgeComparator(Comparator):
    """Asks a judge model whether the candidate is as good as or better than the baseline."""

    name = "llm_judge"

    async def compare(
        self, case: TestCase, baseline: ModelOutput, candidate: ModelOutput, ctx: CompareContext
    ) -> ComparisonResult | None:
        judge = ctx.config.models.judge
        if not judge or ctx.engine is None:
            ctx.warn_once("no-judge", "llm_judge skipped: set models.judge in shiftwise.yaml.")
            return None
        if ctx.candidate_model and judge == ctx.candidate_model:
            ctx.warn_once(
                "judge-same",
                f"The judge model {judge} is also the candidate; it may favour its own outputs.",
            )
        b = output_text_for_compare(baseline.text, baseline.tool_calls)
        c = output_text_for_compare(candidate.text, candidate.tool_calls)
        params = {"temperature": ctx.config.judge_temperature}
        # Ordering 1: baseline = A, candidate = B. Ordering 2: swapped.
        out1 = await ctx.engine.call(judge, build_judge_case(case, b, c), params)
        out2 = await ctx.engine.call(judge, build_judge_case(case, c, b), params)
        s1, s2 = parse_scores(out1.text), parse_scores(out2.text)
        if s1 is None or s2 is None:
            err = out1.error or out2.error or "could not parse judge reply"
            ctx.warn_once("judge-parse", f"llm_judge skipped for some cases: {err}")
            return None
        r1 = relative(s1[1], s1[0])
        r2 = relative(s2[0], s2[1])
        score = (r1 + r2) / 2
        threshold = ctx.config.comparators.judge_threshold
        return self.result(
            score,
            score >= threshold,
            baseline_scores=[s1[0], s2[1]],
            candidate_scores=[s1[1], s2[0]],
            position_disagreement=abs(r1 - r2) > 0.3,
            reasoning=s1[2][:400],
            threshold=threshold,
        )
