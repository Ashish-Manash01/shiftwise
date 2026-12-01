from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from typer.testing import CliRunner

from shiftwise.cli import app
from shiftwise.scan.scanner import (
    build_index,
    fetch_openai_shutdowns,
    is_floating_alias,
    iter_files,
    known_regex,
    level_for,
    load_deprecations,
    scan,
    should_fail,
)

TODAY = date(2026, 12, 1)
runner = CliRunner()


def write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def test_bundled_table_matches_spec() -> None:
    entries = load_deprecations()
    index = build_index(entries)
    assert (
        index["gpt-5"].shutdown == date(2026, 12, 11)
        and index["gpt-5"].replacement == "openai/gpt-6.1-sol"
    )
    assert index["claude-sonnet-4-5"].shutdown == date(2026, 11, 30)
    assert index["gemini-2.5-flash-image"].replacement is None
    assert "reasoning.mode" in (index["o3-pro"].note or "")
    assert len(entries) == 28


def test_known_regex_boundaries() -> None:
    rx = known_regex(["gpt-5", "gpt-5-mini", "gpt-4", "gpt-4.1"])

    def found(s: str) -> list[str]:
        return [m.group(1) for m in rx.finditer(s)]

    assert found('model="gpt-5"') == ["gpt-5"]
    assert found("openai/gpt-5-mini") == ["gpt-5-mini"]
    assert found("gpt-5.1 and gpt-4o and gpt-4.1-mini") == []
    assert found("models/gpt-4 'gpt-4.1'") == ["gpt-4", "gpt-4.1"]


def test_levels() -> None:
    assert level_for(date(2026, 11, 30), TODAY, 30) == ("ERROR", -1)
    assert level_for(date(2026, 12, 11), TODAY, 30) == ("WARN", 10)
    assert level_for(date(2027, 4, 1), TODAY, 30)[0] == "INFO"


def test_floating_aliases() -> None:
    dated = {"gpt-4o", "gpt-5"}
    assert is_floating_alias("gemini-2.5-flash-latest", dated)
    assert is_floating_alias("claude-haiku-4-5", dated)
    assert is_floating_alias("gpt-4o", dated)
    assert not is_floating_alias("gpt-4o-2024-08-06", dated)
    assert not is_floating_alias("claude-sonnet-4-6", dated)  # dateless ids from 4.6 are pinned
    assert not is_floating_alias("gpt-6.1-sol", dated)


def test_scan_project(tmp_path: Path) -> None:
    write(
        tmp_path,
        "app/main.py",
        'A = "gpt-5"\nB = "claude-sonnet-4-5-20250929"\nC = "claude-haiku-4-5"\n',
    )
    write(tmp_path, "web/client.ts", 'const m = "openai/gpt-5.1"; const n = "gpt-4o";\n')
    write(
        tmp_path,
        "cfg/models.yaml",
        "judge: anthropic/claude-3-7-sonnet-20250219\nnew: gpt-6.1-sol\n",
    )
    write(tmp_path, ".env.example", "MODEL=gemini-2.5-pro\n")
    write(tmp_path, "node_modules/x/index.js", '"gpt-5"\n')  # skipped
    write(tmp_path, "notes.txt", "gpt-5\n")  # not a scanned extension
    findings = scan(tmp_path, today=TODAY)
    by_model = {f.model: f for f in findings}
    assert set(by_model) == {
        "gpt-5",
        "claude-sonnet-4-5-20250929",
        "claude-haiku-4-5",
        "gpt-5.1",
        "gpt-4o",
        "claude-3-7-sonnet-20250219",
        "gemini-2.5-pro",
    }
    assert by_model["claude-sonnet-4-5-20250929"].level == "ERROR"
    assert by_model["claude-3-7-sonnet-20250219"].level == "ERROR"
    assert by_model["gpt-5"].level == "WARN" and by_model["gpt-5"].days_remaining == 10
    assert by_model["gemini-2.5-pro"].level == "WARN" and "routed" in (
        by_model["gemini-2.5-pro"].note or ""
    )
    assert by_model["gpt-5.1"].level == "INFO"
    assert by_model["gpt-4o"].kind == "floating_alias"
    assert by_model["claude-haiku-4-5"].kind == "floating_alias"
    assert "unpinned" in (by_model["gpt-5"].note or "")  # deprecation + alias note merged
    assert findings[0].level == "ERROR" and should_fail(findings)
    paths = {f.path.replace("\\", "/") for f in findings}
    assert "app/main.py" in paths and ".env.example" in paths


def test_scan_window_and_aliases_only(tmp_path: Path) -> None:
    write(tmp_path, "a.py", 'm = "gpt-5.1"\nn = "gpt-4o"\n')
    findings = scan(tmp_path, today=TODAY, fail_within_days=30)
    assert not should_fail(findings)  # INFO + alias only
    assert should_fail(scan(tmp_path, today=TODAY, fail_within_days=200))
    assert scan(tmp_path / "a.py", today=TODAY)  # single file


def test_live_overrides(tmp_path: Path) -> None:
    write(tmp_path, "a.py", 'm = "gpt-6-sol"\nk = "gpt-5"\n')
    findings = scan(
        tmp_path,
        today=TODAY,
        overrides={"gpt-6-sol": date(2026, 12, 20), "gpt-5": date(2027, 6, 1)},
    )
    by = {f.model: f for f in findings}
    assert by["gpt-6-sol"].level == "WARN" and "OpenAI API" in (by["gpt-6-sol"].note or "")
    assert by["gpt-5"].level == "INFO"  # live data wins over the bundled table


def test_fetch_openai_shutdowns_parses_formats() -> None:
    models = [
        NS(id="gpt-5", shutdown_date="2026-12-11"),
        NS(id="o3", shutdown_date=1796947200),  # unix timestamp
        NS(id="gpt-6.1-sol", shutdown_date=None),
        NS(id="weird", shutdown_date="soon"),
        NS(id="extra", model_extra={"shutdown_date": "2027-01-14"}),
    ]
    client = NS(models=NS(list=lambda: models))
    got = fetch_openai_shutdowns(client)
    assert got["gpt-5"] == date(2026, 12, 11) and got["extra"] == date(2027, 1, 14)
    assert "o3" in got and "gpt-6.1-sol" not in got and "weird" not in got


def test_iter_files_skips(tmp_path: Path) -> None:
    write(tmp_path, ".venv/lib/x.py", "")
    write(tmp_path, "pkg.egg-info/x.json", "")
    write(tmp_path, "src/x.go", "")
    assert [p.name for p in iter_files(tmp_path)] == ["x.go"]


def test_scan_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write(tmp_path, "a.py", 'm = "claude-3-5-haiku-20241022"\n')
    r = runner.invoke(app, ["scan", str(tmp_path)])
    assert r.exit_code == 1 and "RETIRED" in r.output
    r = runner.invoke(app, ["scan", str(tmp_path), "--output", "json"])
    data = json.loads(r.output)
    assert (
        r.exit_code == 1
        and data["fail"]
        and data["findings"][0]["level"] == "ERROR"
        and data["last_verified"]
    )
    clean = tmp_path / "clean"
    write(clean, "b.py", "x = 1\n")
    r = runner.invoke(app, ["scan", str(clean)])
    assert r.exit_code == 0 and "No known" in r.output
    r = runner.invoke(app, ["scan", str(tmp_path / "missing")])
    assert r.exit_code == 2
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    r = runner.invoke(app, ["scan", str(tmp_path), "--live"])
    assert r.exit_code == 2 and "OPENAI_API_KEY" in r.output


def test_scan_live_failure_falls_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write(tmp_path, "a.py", 'm = "gpt-5"\n')

    def boom() -> dict[str, date]:
        raise RuntimeError("network down")

    monkeypatch.setattr("shiftwise.scan.scanner.fetch_openai_shutdowns", boom)
    r = runner.invoke(app, ["scan", str(tmp_path), "--live"])
    assert "using the bundled table" in r.output
