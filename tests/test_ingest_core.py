from __future__ import annotations

import json
from pathlib import Path

import pytest

from shiftwise.config import Config
from shiftwise.core.sampling import dedup, split_holdout, stratified_sample
from shiftwise.ingest.base import (
    IngestError,
    detect_format,
    ingest,
    read_json_records,
    write_jsonl,
)
from shiftwise.ingest.jsonl import load_jsonl
from shiftwise.ingest.prompts_dir import render, template_vars
from tests.conftest import FIXTURES, make_case


def test_openai_chat_ingest() -> None:
    cases = ingest(FIXTURES / "openai_chat.jsonl", do_dedup=False)
    assert detect_format(FIXTURES / "openai_chat.jsonl") == "openai_chat"
    assert len(cases) == 4
    c0 = cases[0]
    assert c0.prompt_id == "extract_contact"
    assert c0.params == {"temperature": 0, "max_tokens": 200}
    assert c0.baseline_output and c0.baseline_output.source == "log"
    assert c0.baseline_output.input_tokens == 30 and c0.baseline_output.model == "gpt-5-2025-08-07"
    # flat shape, developer role, tools and tool turns
    c2 = cases[2]
    assert c2.messages[0].role == "system"
    assert c2.messages[2].tool_calls[0] == {
        "id": "c1",
        "name": "get_weather",
        "arguments": {"city": "Pune"},
    }
    assert c2.messages[3].role == "tool" and c2.messages[3].tool_call_id == "c1"
    assert c2.tools[0].name == "get_weather"
    assert c2.prompt_id.startswith("sys-")
    assert c2.baseline_output and c2.baseline_output.model == "gpt-5"
    # choices at top level, user as prompt id, unparseable args kept raw
    c3 = cases[3]
    assert c3.prompt_id == "greeter"
    assert c3.baseline_output and c3.baseline_output.tool_calls[0]["arguments"] == {
        "_raw": "not json"
    }


def test_dedup_removes_near_identical() -> None:
    cases = ingest(FIXTURES / "openai_chat.jsonl")
    assert len(cases) == 3  # case 2 differs from case 1 only by case/whitespace


def test_csv_ingest() -> None:
    cases = ingest(FIXTURES / "cases.csv")
    assert len(cases) == 3  # blank-user row skipped
    assert cases[0].tags == ["critical", "demo"] and cases[0].expected_output == "positive"
    assert cases[1].baseline_output and cases[1].baseline_output.text == "negative"
    assert cases[2].prompt_id == "default" and cases[2].system_prompt() is None


def test_csv_missing_column(tmp_path: Path) -> None:
    p = tmp_path / "x.csv"
    p.write_text("prompt_id,question\na,b\n")
    with pytest.raises(IngestError, match="missing required"):
        ingest(p)


def test_prompts_dir() -> None:
    cases = ingest(FIXTURES / "prompts")
    by = {c.prompt_id: c for c in cases if c.prompt_id == "translate"}
    summ = [c for c in cases if c.prompt_id == "summarize"]
    assert len(summ) == 2
    assert summ[0].messages[0].content == "You are a support assistant for Acme.\n"
    assert summ[0].messages[1].content == "Summarize this ticket: Login broken (priority high)\n"
    assert summ[0].expected_output == "Login is broken."
    assert summ[1].tags == ["perf"]
    assert summ[0].metadata["variables"]["ticket"] == "Login broken"
    assert "system_template_path" in summ[0].metadata
    assert by["translate"].params == {"temperature": 0}


def test_prompts_dir_errors(tmp_path: Path) -> None:
    with pytest.raises(IngestError, match=r"cases.yaml"):
        ingest(tmp_path, "prompts_dir")
    (tmp_path / "cases.yaml").write_text("a:\n  - {x: 1}\n")
    with pytest.raises(IngestError, match="no template"):
        ingest(tmp_path)
    (tmp_path / "a.txt").write_text("{{y}}")
    with pytest.raises(IngestError, match="has no value"):
        ingest(tmp_path)
    (tmp_path / "cases.yaml").write_text("a:\n  - 3\n")
    with pytest.raises(IngestError, match="mapping"):
        ingest(tmp_path)
    (tmp_path / "cases.yaml").write_text("- 1\n")
    with pytest.raises(IngestError, match="top level"):
        ingest(tmp_path)


def test_template_helpers() -> None:
    assert template_vars("{{a}} {{ b }} {{a}}") == ["a", "b"]
    assert render("Hi {{ name }}", {"name": "Ann"}) == "Hi Ann"


def test_jsonl_roundtrip_and_baseline_string(tmp_path: Path) -> None:
    p = tmp_path / "c.jsonl"
    p.write_text(
        json.dumps(
            {
                "prompt_id": "a",
                "messages": [{"role": "user", "content": "x"}],
                "baseline_output": "y",
            }
        )
        + "\n"
        + json.dumps(
            {"messages": [{"role": "user", "content": "z"}], "baseline_output": {"text": "w"}}
        )
        + "\n"
    )
    cases = load_jsonl(p)
    assert cases[0].baseline_output and cases[0].baseline_output.source == "log"
    assert cases[1].baseline_output and cases[1].baseline_output.text == "w"
    out = tmp_path / "sub" / "out.jsonl"
    write_jsonl(cases, out)
    again = load_jsonl(out)
    assert [c.id for c in again] == [c.id for c in cases]


def test_jsonl_invalid(tmp_path: Path) -> None:
    p = tmp_path / "c.jsonl"
    p.write_text('{"prompt_id": "a"}\n')
    with pytest.raises(IngestError, match="not a valid test case"):
        ingest(p, "jsonl")
    p.write_text('{"a": 1}\n{bad\n')
    with pytest.raises(IngestError, match="invalid JSON"):
        read_json_records(p)


def test_read_json_variants(tmp_path: Path) -> None:
    p = tmp_path / "a.json"
    p.write_text('[{"a": 1}, 5]')
    assert read_json_records(p) == [{"a": 1}]
    p.write_text('{"data": [{"b": 2}]}')
    assert read_json_records(p) == [{"b": 2}]
    p.write_text('{"c": 3}')
    assert read_json_records(p) == [{"c": 3}]
    p.write_text("")
    assert read_json_records(p) == []
    assert detect_format(p) == "jsonl"


def test_ingest_errors(tmp_path: Path) -> None:
    with pytest.raises(IngestError, match="not found"):
        ingest(tmp_path / "missing.jsonl")
    with pytest.raises(IngestError, match="directory"):
        ingest(tmp_path, "jsonl")
    p = tmp_path / "a.jsonl"
    p.write_text('{"x": 1}\n')
    with pytest.raises(IngestError, match="Unknown format"):
        ingest(p, "nope")
    with pytest.raises(IngestError, match="no 'messages'"):
        ingest(p, "openai_chat")


def test_apply_config_tags_and_schema(tmp_path: Path) -> None:
    cfg = Config(
        base_dir=tmp_path,
        prompts={"sentiment": {"tags": ["critical"], "expected_schema": {"type": "string"}}},
    )
    cases = ingest(FIXTURES / "cases.csv", config=cfg)
    assert cases[0].tags.count("critical") == 1
    assert cases[1].tags == ["critical"] and cases[1].expected_schema == {"type": "string"}


def test_stratified_sample_covers_every_prompt() -> None:
    cases = [make_case(prompt_id="a", user=str(i)) for i in range(20)]
    cases += [make_case(prompt_id="b", user=str(i)) for i in range(5)]
    cases += [make_case(prompt_id="c", user="only")]
    s = stratified_sample(cases, 10, seed=1)
    assert len(s) == 10
    assert {c.prompt_id for c in s} == {"a", "b", "c"}
    assert [c.id for c in s] == [
        c.id for c in stratified_sample(cases, 10, seed=1)
    ]  # deterministic
    assert len(stratified_sample(cases, 2)) == 3  # one per group even if n is smaller
    assert len(stratified_sample(cases, 100)) == len(cases)
    meta = [make_case(user=str(i), metadata={"team": "x" if i % 2 else "y"}) for i in range(10)]
    assert {c.metadata["team"] for c in stratified_sample(meta, 2, stratify_by="team")} == {
        "x",
        "y",
    }


def test_split_holdout_deterministic() -> None:
    main, hold = split_holdout(list(range(10)), 0.3, seed=42)
    assert len(hold) == 3 and len(main) == 7 and set(main) | set(hold) == set(range(10))
    assert split_holdout(list(range(10)), 0.3, seed=42) == (main, hold)
    assert split_holdout([1], 0.3) == ([1], [])


def test_dedup_keeps_order() -> None:
    a, b = make_case(user="Hello  World"), make_case(user="hello world")
    c = make_case(user="other")
    assert dedup([a, b, c]) == [a, c]
