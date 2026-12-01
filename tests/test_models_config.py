from __future__ import annotations

import socket
from pathlib import Path

import httpx
import pytest

from shiftwise.config import Config, ConfigError, load_config
from shiftwise.core.models import CaseResult, Message, ModelOutput, TestCase, stable_hash
from tests.conftest import NetworkBlockedError, make_case


def test_case_id_is_stable_and_input_sensitive() -> None:
    a = make_case(user="hi")
    b = make_case(user="hi")
    c = make_case(user="hello there")
    assert a.id == b.id
    assert a.id != c.id
    assert len(a.id) == 16


def test_explicit_id_kept() -> None:
    tc = TestCase(id="abc", messages=[Message(role="user", content="x")])
    assert tc.id == "abc"


def test_message_text_multimodal() -> None:
    m = Message(
        role="user",
        content=[
            {"type": "text", "text": "a"},
            {"type": "image_url", "url": "x"},
            {"type": "text", "text": "b"},
        ],
    )
    assert m.text() == "a\nb"


def test_system_and_user_helpers() -> None:
    tc = make_case(system="sys", user="u")
    assert tc.system_prompt() == "sys"
    assert tc.last_user_text() == "u"
    assert make_case(system=None).system_prompt() is None


def test_case_result_passed() -> None:
    out = ModelOutput(text="x")
    r = CaseResult(case_id="1", prompt_id="p", baseline=out, candidate=out, severity="low")
    assert r.passed
    r.severity = "medium"
    assert not r.passed


def test_stable_hash_order_independent() -> None:
    assert stable_hash({"a": 1, "b": 2}) == stable_hash({"b": 2, "a": 1})


def test_load_config_full_example(tmp_path: Path) -> None:
    (tmp_path / "schemas").mkdir()
    (tmp_path / "schemas" / "invoice.json").write_text('{"type": "object"}')
    src = Path(__file__).parent.parent / "examples" / "shiftwise.yaml"
    cfg_path = tmp_path / "shiftwise.yaml"
    cfg_path.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    cfg = load_config(cfg_path)
    assert cfg.models.from_ == "openai/gpt-5"
    assert cfg.models.to == "openai/gpt-6.1-sol"
    assert cfg.providers["local"].type == "openai_compatible"
    assert cfg.comparators_for("extract_invoice") == ["json_schema", "tool_calls"]
    assert "llm_judge" in cfg.comparators_for("unknown_prompt")
    assert cfg.schema_for("extract_invoice") == {"type": "object"}
    assert cfg.schema_for("summarize_ticket") is None
    assert cfg.base_dir == tmp_path.resolve()


def test_load_config_missing_defaults(project: Path) -> None:
    cfg = load_config()
    assert isinstance(cfg, Config)
    with pytest.raises(ConfigError, match="not found"):
        load_config(project / "nope.yaml")
    with pytest.raises(ConfigError):
        load_config(required=True)


@pytest.mark.parametrize(
    "body, msg",
    [
        ("version: 2\n", "version"),
        ("comparators:\n  default: [nope]\n", "unknown comparator"),
        ("bogus_key: 1\n", "bogus_key"),
        ("- a\n- b\n", "mapping"),
        ("models: [\n", "parse"),
        ("prompts:\n  x:\n    comparators: [zzz]\n", "unknown comparator"),
    ],
)
def test_load_config_invalid(tmp_path: Path, body: str, msg: str) -> None:
    p = tmp_path / "c.yaml"
    p.write_text(body)
    with pytest.raises(ConfigError, match=msg):
        load_config(p)


def test_schema_file_errors(tmp_path: Path) -> None:
    cfg = Config(
        base_dir=tmp_path,
        prompts={"a": {"expected_schema": "missing.json"}, "b": {"expected_schema": "bad.json"}},
    )
    (tmp_path / "bad.json").write_text("{nope")
    with pytest.raises(ConfigError, match="not found"):
        cfg.schema_for("a")
    with pytest.raises(ConfigError, match="not valid JSON"):
        cfg.schema_for("b")


def test_network_is_blocked() -> None:
    with pytest.raises(NetworkBlockedError):
        httpx.get("https://example.com")
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(NetworkBlockedError):
            s.connect(("93.184.216.34", 443))
    finally:
        s.close()
