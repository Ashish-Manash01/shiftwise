"""PII redaction with stable placeholders (``<EMAIL_1>``) so comparisons still work.

Off by default; enabled with ``privacy.redact: true`` or ``--redact``. Values are never logged:
only per-type counts are reported.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from typing import Any

from shiftwise.core.models import Message, ModelOutput, TestCase

# Order matters: more specific patterns run first so they claim their matches.
BUILTIN_PATTERNS: list[tuple[str, str]] = [
    (
        "API_KEY",
        r"\b(?:sk-(?:ant-|proj-)?[A-Za-z0-9_\-]{16,}|AIza[0-9A-Za-z_\-]{35}|gh[pousr]_[A-Za-z0-9]{36,}"
        r"|xox[abprs]-[A-Za-z0-9\-]{10,}|AKIA[0-9A-Z]{16}|hf_[A-Za-z0-9]{30,})\b",
    ),
    ("EMAIL", r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
    ("CREDIT_CARD", r"\b(?:\d[ \-]?){12,18}\d\b"),
    (
        "IPV4",
        r"(?<![\w.])(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?![\w]|\.\d)",
    ),
    # Indian numbers: +91 / 0 prefix optional, 10 digits starting 6-9, optional space/dash split.
    ("PHONE", r"(?<![\w+])(?:\+91[\-\s]?|\b0)?[6-9]\d{4}[\-\s]?\d{5}\b"),
    # Other international (+CC ...) and North-American formats.
    ("PHONE", r"(?<![\w+])\+\d{1,3}[\s.\-]?\(?\d{1,4}\)?(?:[\s.\-]?\d{2,4}){2,4}\b"),
    ("PHONE", r"(?<!\w)\(?\b\d{3}\)?[\s.\-]\d{3}[\s.\-]\d{4}\b"),
]


def luhn_ok(digits: str) -> bool:
    """Luhn checksum, used to avoid redacting arbitrary long numbers as cards."""
    nums = [int(d) for d in digits if d.isdigit()]
    if not 13 <= len(nums) <= 19:
        return False
    total = 0
    for i, n in enumerate(reversed(nums)):
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


class Redactor:
    """Replaces sensitive values with stable, numbered placeholders across a whole run."""

    def __init__(self, custom_patterns: Iterable[Any] = ()) -> None:
        pats: list[tuple[str, re.Pattern[str]]] = []
        for p in custom_patterns:
            name = p.name if hasattr(p, "name") else p["name"]
            regex = p.regex if hasattr(p, "regex") else p["regex"]
            pats.append((re.sub(r"\W", "_", name).upper(), re.compile(regex)))
        pats += [(name, re.compile(rx)) for name, rx in BUILTIN_PATTERNS]
        self.patterns = pats
        self._map: dict[tuple[str, str], str] = {}
        self._counters: Counter[str] = Counter()
        self.counts: Counter[str] = Counter()

    def _placeholder(self, kind: str, value: str) -> str:
        key = (kind, value)
        if key not in self._map:
            self._counters[kind] += 1
            self._map[key] = f"<{kind}_{self._counters[kind]}>"
        return self._map[key]

    def redact_text(self, text: str) -> str:
        """Redact one string."""
        for kind, rx in self.patterns:

            def sub(m: re.Match[str], kind: str = kind) -> str:
                value = m.group(0)
                if kind == "CREDIT_CARD" and not luhn_ok(value):
                    return value
                self.counts[kind] += 1
                return self._placeholder(kind, value)

            text = rx.sub(sub, text)
        return text

    def redact_value(self, value: Any) -> Any:
        """Redact strings anywhere inside nested dicts/lists."""
        if isinstance(value, str):
            return self.redact_text(value)
        if isinstance(value, list):
            return [self.redact_value(v) for v in value]
        if isinstance(value, dict):
            return {k: self.redact_value(v) for k, v in value.items()}
        return value

    def _message(self, m: Message) -> Message:
        content = (
            self.redact_text(m.content)
            if isinstance(m.content, str)
            else self.redact_value(m.content)
        )
        return m.model_copy(
            update={"content": content, "tool_calls": self.redact_value(m.tool_calls)}
        )

    def _output(self, o: ModelOutput | None) -> ModelOutput | None:
        if o is None:
            return None
        return o.model_copy(
            update={
                "text": self.redact_text(o.text) if o.text else o.text,
                "tool_calls": self.redact_value(o.tool_calls),
                "raw": None,  # raw provider payloads may contain PII; drop them
            }
        )

    def redact_case(self, case: TestCase) -> TestCase:
        """Redact a test case: messages, tool args, expected and logged outputs, metadata."""
        return case.model_copy(
            update={
                "messages": [self._message(m) for m in case.messages],
                "expected_output": self.redact_text(case.expected_output)
                if case.expected_output
                else None,
                "baseline_output": self._output(case.baseline_output),
                "metadata": self.redact_value(case.metadata),
            }
        )

    def redact_cases(self, cases: list[TestCase]) -> list[TestCase]:
        """Redact every case (case ids are kept so runs stay traceable)."""
        return [self.redact_case(c) for c in cases]

    def summary(self) -> dict[str, int]:
        """Counts of redacted values per type. Never includes the values themselves."""
        return dict(self.counts)
