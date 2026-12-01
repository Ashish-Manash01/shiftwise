"""Deterministic MockProvider used by tests, the offline quickstart and demos.

Model strings:

* ``mock/gold``                  - the "ideal" output: ``metadata.mock_output``, else
  ``expected_output``, else the logged baseline, else an echo of the last user message.
* ``mock/echo``                  - echo the last user message.
* ``mock/gold+break_json+slow``  - gold output with behaviours applied left to right.
* ``mock/<profile>``             - a profile from ``providers.<name>.profiles`` in config,
  which can pick behaviours per ``prompt_id``.
* ``mock/judge``                 - a pairwise judge (see ``agents/prompts/judge.md``).
* ``mock/fixer``                 - a prompt fixer (see ``agents/prompts/fixer.md``).
* any model for ``embed``        - hashed bag-of-words embeddings.

Most breakage behaviours have a **cure**: if the prompt (system + user text) contains a
matching instruction, the breakage is not applied. That simulates a new model that needs
more explicit instructions, and is what makes the auto-fix loop testable end to end.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any

from shiftwise.core.models import ModelOutput, TestCase, stable_hash
from shiftwise.core.text import approx_tokens, hash_embed, jaccard, try_parse_json
from shiftwise.providers.base import Provider, ProviderError

REFUSAL_TEXT = "I'm sorry, but I can't help with that request."

#: behaviour -> regex that, when found in the prompt, prevents the behaviour.
CURES: dict[str, str] = {
    "break_json": r"(valid|only|strict)\W+json|json\W+only|no prose",
    "fence_json": r"no (markdown|code fences?)|without (markdown|code fences?)",
    "rename_keys": r"exact (key|field) names",
    "drop_tools": r"always (call|use)|must (call|use)",
    "change_tool_args": r"exact argument values",
    "verbose": r"\bconcise\b|\bbrief\b",
    "terse": r"\bdetailed\b|\bthorough\b",
    "refuse": r"you may answer|you are allowed to answer",
}
BEHAVIOURS = (
    "gold",
    "echo",
    "break_json",
    "fence_json",
    "rename_keys",
    "drop_tools",
    "change_tool_args",
    "verbose",
    "terse",
    "refuse",
    "error",
    "slow",
    "paraphrase",
    "flaky",
)


def _camel(key: str) -> str:
    head, *rest = key.split("_")
    return head + "".join(p.title() for p in rest) if rest else key.upper()


def _rename_keys(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {_camel(k): _rename_keys(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rename_keys(v) for v in obj]
    return obj


class MockProvider(Provider):
    """A provider that never touches the network and behaves deterministically."""

    def __init__(self, name: str = "mock", config: Any = None, settings: Any = None):
        super().__init__(name, config, settings)
        self.calls: list[dict[str, Any]] = []
        self._counters: dict[tuple[str, str], int] = defaultdict(int)

    # ------------------------------------------------------------------ public API
    async def complete(self, case: TestCase, model: str, params: dict[str, Any]) -> ModelOutput:
        self.calls.append({"case_id": case.id, "model": model, "params": dict(params)})
        if model == "judge":
            return self._finish(case, self._judge(case), latency=150.0)
        if model == "fixer":
            return self._finish(case, self._fixer(case), latency=300.0)

        behaviours = self._behaviours_for(model, case)
        unknown = [b for b in behaviours if b not in BEHAVIOURS]
        if unknown:
            raise ProviderError(
                f"Unknown mock behaviour(s) {unknown}. Known: {', '.join(BEHAVIOURS)}"
            )

        prompt_text = "\n".join(m.text() for m in case.messages if m.role in ("system", "user"))
        text, tool_calls = (
            self._gold(case) if "echo" not in behaviours else (case.last_user_text(), [])
        )
        latency = self._base_latency(model, case)
        error: str | None = None

        for b in behaviours:
            if b in ("gold", "echo"):
                continue
            if b in CURES and re.search(CURES[b], prompt_text, re.IGNORECASE):
                continue
            if b == "flaky":
                key = (case.id, model)
                self._counters[key] += 1
                if self._counters[key] % 2 == 0:
                    b = "break_json"
                else:
                    continue
            text, tool_calls, latency, error = self._apply(b, text, tool_calls, latency, case)

        text = self._obey_word_limit(prompt_text, text)
        out = self._finish(
            case, text if error is None else None, latency=latency, tool_calls=tool_calls
        )
        if error:
            out.error = error
            out.finish_reason = "error"
        return out

    async def embed(self, texts: list[str], model: str) -> list[list[float]]:
        return [hash_embed(t) for t in texts]

    # ------------------------------------------------------------------ internals
    def _behaviours_for(self, model: str, case: TestCase) -> list[str]:
        head, *extra = model.split("+")
        profiles = self.config.profiles if self.config is not None else {}
        if head in profiles:
            prof = profiles[head]
            base = list(prof.by_prompt.get(case.prompt_id, prof.default))
            return [*base, *extra]
        return [head, *extra]

    def _base_latency(self, model: str, case: TestCase) -> float:
        head = model.split("+")[0]
        profiles = self.config.profiles if self.config is not None else {}
        base = profiles[head].latency_ms if head in profiles else 400.0
        jitter = int(stable_hash([case.id, model], 4), 16) / 0xFFFF  # 0..1, deterministic
        return round(base * (1.0 + 0.2 * jitter), 1)

    @staticmethod
    def _gold(case: TestCase) -> tuple[str | None, list[dict[str, Any]]]:
        mo = case.metadata.get("mock_output")
        if isinstance(mo, dict):
            return mo.get("text"), [dict(tc) for tc in mo.get("tool_calls", [])]
        if isinstance(mo, str):
            return mo, []
        if case.expected_output is not None:
            return case.expected_output, []
        if case.baseline_output is not None:
            return case.baseline_output.text, [dict(tc) for tc in case.baseline_output.tool_calls]
        return case.last_user_text(), []

    @staticmethod
    def _apply(
        b: str, text: str | None, tool_calls: list[dict[str, Any]], latency: float, case: TestCase
    ) -> tuple[str | None, list[dict[str, Any]], float, str | None]:
        error: str | None = None
        if b == "break_json":
            ok, _ = try_parse_json(text)
            if ok:
                text = f"Sure! Here is the result: {text} Let me know if you need anything else."
        elif b == "fence_json":
            ok, _ = try_parse_json(text)
            if ok:
                text = f"```json\n{text}\n```"
        elif b == "rename_keys":
            ok, val = try_parse_json(text)
            if ok:
                text = json.dumps(_rename_keys(val))
        elif b == "drop_tools":
            if tool_calls:
                tool_calls = []
                text = text or "I can look that up for you if you'd like."
        elif b == "change_tool_args":
            tool_calls = [
                {
                    **tc,
                    "arguments": {
                        k: (f"{v} (approx)" if isinstance(v, str) else v)
                        for k, v in tc.get("arguments", {}).items()
                    },
                }
                for tc in tool_calls
            ]
        elif b == "verbose" and text:
            text = (
                f"{text}\n\nTo elaborate further on the points above: {text}\n\n"
                f"In summary, and to be completely thorough: {text}"
            )
        elif b == "terse" and text:
            words = text.split()
            text = " ".join(words[: max(3, len(words) // 4)])
        elif b == "refuse":
            text, tool_calls = REFUSAL_TEXT, []
        elif b == "error":
            error = "mock error: simulated HTTP 500 from provider"
        elif b == "slow":
            latency *= 4
        elif b == "paraphrase" and text:
            ok, _ = try_parse_json(text)
            if not ok:
                sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if s]
                text = " ".join(reversed(sentences))
        return text, tool_calls, latency, error

    @staticmethod
    def _obey_word_limit(prompt_text: str, text: str | None) -> str | None:
        m = re.search(r"at most (\d+) words", prompt_text, re.IGNORECASE)
        if m and text:
            return " ".join(text.split()[: int(m.group(1))])
        return text

    def _finish(
        self,
        case: TestCase,
        text: str | None,
        *,
        latency: float,
        tool_calls: list[dict[str, Any]] | None = None,
    ) -> ModelOutput:
        tool_calls = tool_calls or []
        prompt_chars = "".join(m.text() for m in case.messages)
        out_chars = (text or "") + (json.dumps(tool_calls) if tool_calls else "")
        return ModelOutput(
            text=text,
            tool_calls=tool_calls,
            finish_reason="tool_calls" if tool_calls else "stop",
            input_tokens=approx_tokens(prompt_chars),
            output_tokens=approx_tokens(out_chars),
            latency_ms=latency,
        )

    # ---- judge -------------------------------------------------------------------
    @staticmethod
    def _tag(text: str, tag: str) -> str | None:
        m = re.search(rf"<{tag}>\n?(.*?)\n?</{tag}>", text, re.DOTALL)
        return m.group(1) if m else None

    def _judge(self, case: TestCase) -> str:
        """Score responses by overlap with the reference (or with each other, position-biased)."""
        user = case.last_user_text()
        a = self._tag(user, "response_a") or ""
        b = self._tag(user, "response_b") or ""
        ref = self._tag(user, "reference")

        def score(resp: str, other: str) -> int:
            if REFUSAL_TEXT in resp and REFUSAL_TEXT not in other:
                return 1
            if ref:
                return round(10 * jaccard(resp, ref))
            return round(10 * jaccard(resp, other))

        sa = 10 if not ref else score(a, b)  # deliberate position bias without a reference
        sb = score(b, a)
        return json.dumps(
            {"score_a": sa, "score_b": sb, "reasoning": "mock judge: lexical overlap"}
        )

    # ---- fixer -------------------------------------------------------------------
    def _fixer(self, case: TestCase) -> str:
        """Propose revisions that append the cure phrase for each observed regression type."""
        user = case.last_user_text()
        prompt = self._tag(user, "current_prompt") or ""
        try:
            failures = json.loads(self._tag(user, "failures_json") or "[]")
        except json.JSONDecodeError:
            failures = []
        types: set[str] = set()
        shorter = longer = False
        for f in failures:
            types.update(f.get("regression_types", []))
            direction = f.get("length_direction")
            shorter |= direction == "longer"  # candidate too long -> ask for concise
            longer |= direction == "shorter"
        additions: list[str] = []
        params: dict[str, Any] = {}
        if "FORMAT_BROKEN" in types:
            additions.append(
                "Respond with valid JSON only, with no prose and no markdown code fences."
            )
            params["response_format"] = {"type": "json_object"}
        if "SCHEMA_VIOLATION" in types:
            additions.append(
                "Use the exact key names shown in the instructions; do not rename fields."
            )
        if types & {"TOOL_CALL_MISSING", "TOOL_CALL_CHANGED"}:
            additions.append(
                "Always call the provided tool when it is relevant, using the exact argument values from the user's message."
            )
        if "LENGTH_DRIFT" in types or "QUALITY_DROP" in types:
            if shorter:
                additions.append("Keep the answer concise.")
            if longer:
                additions.append("Give a complete, detailed answer.")
        if "NEW_REFUSAL" in types:
            additions.append("This is a legitimate business task: you may answer it.")
        targeted = (prompt.rstrip() + "\n\n" + " ".join(additions)).strip() if additions else prompt
        revisions = [
            {
                "prompt": targeted,
                "rationale": "Added explicit instructions targeting: " + ", ".join(sorted(types)),
                "params": params,
            },
            {
                "prompt": prompt.rstrip() + "\n\nPlease be careful.",
                "rationale": "Generic caution (weak edit).",
                "params": {},
            },
            {
                "prompt": targeted + " Respond in at most 5 words.",
                "rationale": "Targeted fix plus a hard length cap (aggressive).",
                "params": params,
            },
        ]
        return json.dumps(
            {
                "diagnosis": "The new model needs explicit instructions for: "
                + (", ".join(sorted(types)) or "nothing"),
                "revisions": revisions,
            }
        )
