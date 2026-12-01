"""Langfuse and Helicone ingestors, plus the PII redactor."""

from __future__ import annotations

from pathlib import Path

import pytest

from shiftwise.config import CustomPattern
from shiftwise.core.models import Message, ModelOutput, TestCase
from shiftwise.ingest.base import IngestError, detect_format, ingest
from shiftwise.privacy.redactor import Redactor, luhn_ok
from tests.conftest import FIXTURES


def test_langfuse() -> None:
    path = FIXTURES / "langfuse_export.json"
    assert detect_format(path) == "langfuse"
    cases = ingest(path, "langfuse")
    assert [c.prompt_id for c in cases] == [
        "summarize_ticket",
        "classify_intent",
        "plain",
        "no-output",
    ]
    s = cases[0]
    assert s.params == {"temperature": 0.2, "max_tokens": 200}
    assert s.baseline_output and s.baseline_output.text == "Invoice downloads return a 500 error."
    assert s.baseline_output.input_tokens == 25 and s.baseline_output.latency_ms == 1250
    assert (
        s.baseline_output.model == "gpt-5"
        and s.metadata["traceId"] == "trace-1"
        and s.tags == ["prod"]
    )
    c = cases[1]
    assert c.tools[0].name == "lookup_order"
    assert c.baseline_output and c.baseline_output.tool_calls[0]["name"] == "lookup_order"
    assert c.baseline_output.input_tokens == 12
    p = cases[2]
    assert (
        p.messages[0].content == "Say hello"
        and p.baseline_output
        and p.baseline_output.text == "Hello!"
    )
    assert p.baseline_output.output_tokens == 2
    assert cases[3].baseline_output is None


def test_helicone() -> None:
    path = FIXTURES / "helicone_export.jsonl"
    assert detect_format(path) == "helicone"
    cases = ingest(path)
    assert [c.prompt_id for c in cases] == ["extract_contact", "greeter", "orphan"]
    a = cases[0]
    assert a.baseline_output and a.baseline_output.latency_ms == 812
    assert a.baseline_output.input_tokens == 20 and a.baseline_output.output_tokens == 6
    assert a.metadata["helicone_request_id"] == "req-1" and a.params == {"temperature": 0}
    b = cases[1]
    assert (
        b.baseline_output
        and b.baseline_output.text == "Hello"
        and b.baseline_output.input_tokens == 2
    )
    assert cases[2].baseline_output is None


def test_helicone_bad_record(tmp_path: Path) -> None:
    p = tmp_path / "h.jsonl"
    p.write_text('{"request_body": {"model": "x"}}\n')
    with pytest.raises(IngestError, match="request_body"):
        ingest(p, "helicone")


# ------------------------------------------------------------------ redactor
@pytest.mark.parametrize(
    "text, kind",
    [
        ("mail me at a.b-c+tag@mail.example.co.in today", "EMAIL"),
        ("call +91 98765 43210", "PHONE"),
        ("call +91-9876543210", "PHONE"),
        ("call 09876543210", "PHONE"),
        ("call 9876543210", "PHONE"),
        ("US (415) 555-0132", "PHONE"),
        ("UK +44 20 7946 0958", "PHONE"),
        ("card 4111-1111-1111-1111", "CREDIT_CARD"),
        ("key sk-ant-api03-abcdefghijklmnopqrstuv", "API_KEY"),
        ("google AIzaSyA1234567890abcdefghijklmnopqrstuv", "API_KEY"),
        ("aws AKIAIOSFODNN7EXAMPLE", "API_KEY"),
        ("server 192.168.1.20", "IPV4"),
    ],
)
def test_builtin_patterns(text: str, kind: str) -> None:
    r = Redactor()
    out = r.redact_text(text)
    assert f"<{kind}_1>" in out, out
    assert r.summary() == {kind: 1}


@pytest.mark.parametrize(
    "text", ["order 20261201 shipped", "version 1.2.3.4.5", "card 1234 5678 9012 3456", "999.1.1.1"]
)
def test_no_false_positives(text: str) -> None:
    r = Redactor()
    assert r.redact_text(text) == text and r.summary() == {}


def test_luhn() -> None:
    assert luhn_ok("4111111111111111") and not luhn_ok("4111111111111112") and not luhn_ok("123")


def test_stable_placeholders_and_custom() -> None:
    r = Redactor([CustomPattern(name="employee id", regex=r"EMP-\d{6}")])
    a = r.redact_text("EMP-123456 wrote to x@y.io and z@y.io")
    b = r.redact_text("x@y.io again, EMP-123456")
    assert a == "<EMPLOYEE_ID_1> wrote to <EMAIL_1> and <EMAIL_2>"
    assert b == "<EMAIL_1> again, <EMPLOYEE_ID_1>"
    assert r.summary() == {"EMPLOYEE_ID": 2, "EMAIL": 3}


def test_redact_case_everywhere() -> None:
    r = Redactor([{"name": "emp", "regex": r"EMP-\d+"}])
    case = TestCase(
        prompt_id="p",
        messages=[
            Message(role="system", content="Agent EMP-1"),
            Message(role="user", content=[{"type": "text", "text": "I'm ann@example.com"}]),
            Message(
                role="assistant",
                content="",
                tool_calls=[{"name": "f", "arguments": {"email": "ann@example.com"}}],
            ),
        ],
        expected_output="Hi ann@example.com",
        baseline_output=ModelOutput(
            text="Hello ann@example.com",
            tool_calls=[{"name": "f", "arguments": {"to": "ann@example.com"}}],
            raw={"secret": "ann@example.com"},
        ),
        metadata={"variables": {"who": "ann@example.com"}},
    )
    red = r.redact_case(case)
    dumped = red.model_dump_json()
    assert "ann@example.com" not in dumped and "EMP-1" not in dumped
    assert red.id == case.id and red.messages[1].content == [
        {"type": "text", "text": "I'm <EMAIL_1>"}
    ]
    assert red.baseline_output and red.baseline_output.raw is None
    assert red.metadata["variables"]["who"] == "<EMAIL_1>"
    assert r.redact_cases([]) == []
