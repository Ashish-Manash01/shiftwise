"""Single self-contained HTML report (inline CSS/JS/SVG, no CDN)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from html import escape
from typing import TYPE_CHECKING, Any

from jinja2 import Environment, PackageLoader, select_autoescape

from shiftwise import __version__
from shiftwise.core.models import SEVERITY_ORDER, CaseResult, ModelOutput, TestCase

if TYPE_CHECKING:
    from shiftwise.report import ReportData

_env: Environment | None = None


def _environment() -> Environment:
    global _env
    if _env is None:
        _env = Environment(
            loader=PackageLoader("shiftwise", "report/templates"),
            autoescape=select_autoescape(["html", "j2"]),
            trim_blocks=True,
            lstrip_blocks=True,
        )
        _env.filters["money"] = lambda v: (
            "n/a" if v is None else (f"${v:,.4f}" if v < 1 else f"${v:,.2f}")
        )
        _env.filters["pct"] = lambda v: "n/a" if v is None else f"{v:+.0%}"
        _env.filters["tojson_pretty"] = lambda v: json.dumps(
            v, indent=2, default=str, ensure_ascii=False
        )
    return _env


def output_view(out: ModelOutput) -> dict[str, Any]:
    """Display-friendly view of one model output."""
    return {
        "text": out.text or "",
        "tool_calls": [
            f"{tc.get('name')}({json.dumps(tc.get('arguments', {}), ensure_ascii=False)})"
            for tc in out.tool_calls
        ],
        "error": out.error,
        "latency": out.latency_ms,
        "cost": out.cost_usd,
        "tokens": f"{out.input_tokens or '?'} in / {out.output_tokens or '?'} out",
        "source": out.source,
    }


def case_view(r: CaseResult, case: TestCase | None) -> dict[str, Any]:
    """Display-friendly view of one case result."""
    from shiftwise.report import failure_detail

    system = case.system_prompt() if case else None
    user = case.last_user_text() if case else ""
    return {
        "id": r.case_id,
        "severity": r.severity,
        "passed": r.passed,
        "types": r.regression_types,
        "detail": failure_detail(r) if not r.passed or r.regression_types else "",
        "system": system,
        "user": user,
        "expected": case.expected_output if case else None,
        "baseline": output_view(r.baseline),
        "candidate": output_view(r.candidate),
        "comparisons": [
            {"name": c.comparator, "score": c.score, "passed": c.passed, "details": c.details}
            for c in r.comparisons
        ],
        "repeats": r.repeat_outcomes,
        "fixed": r.fixed,
        "notes": r.notes,
    }


def diff_lines(diff: str) -> list[tuple[str, str]]:
    """Classify unified-diff lines for colouring: add / del / hunk / ctx."""
    out = []
    for line in diff.splitlines():
        if line.startswith(("+++", "---")):
            kind = "meta"
        elif line.startswith("+"):
            kind = "add"
        elif line.startswith("-"):
            kind = "del"
        elif line.startswith("@@"):
            kind = "hunk"
        else:
            kind = "ctx"
        out.append((kind, line))
    return out


def pareto_svg(rows: list[dict[str, Any]], width: int = 640, height: int = 360) -> str:
    """Quality-vs-cost scatter with the Pareto frontier, as an inline SVG string."""
    pts = [r for r in rows if r.get("cost_usd") is not None]
    if not pts:
        return ""
    pad_l, pad_r, pad_t, pad_b = 64, 24, 20, 48
    max_cost = max(r["cost_usd"] for r in pts) or 1.0
    w, h = width - pad_l - pad_r, height - pad_t - pad_b

    def x(c: float) -> float:
        return pad_l + (c / (max_cost * 1.08)) * w

    def y(q: float) -> float:
        return pad_t + (1 - q) * h

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Quality versus cost" class="chart">',
        f'<rect x="{pad_l}" y="{pad_t}" width="{w}" height="{h}" class="plot"/>',
    ]
    for q in (0, 0.25, 0.5, 0.75, 1.0):
        parts.append(
            f'<line x1="{pad_l}" x2="{pad_l + w}" y1="{y(q):.1f}" y2="{y(q):.1f}" class="grid"/>'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{y(q) + 4:.1f}" class="tick" text-anchor="end">{q:.0%}</text>'
        )
    for i in range(5):
        c = max_cost * 1.08 * i / 4
        parts.append(
            f'<text x="{x(c):.1f}" y="{pad_t + h + 18}" class="tick" text-anchor="middle">${c:,.3f}</text>'
        )
    parts.append(
        f'<text x="{pad_l + w / 2}" y="{height - 6}" class="axis" text-anchor="middle">Total cost (this run)</text>'
    )
    parts.append(
        f'<text x="14" y="{pad_t + h / 2}" class="axis" text-anchor="middle" transform="rotate(-90 14 {pad_t + h / 2})">Quality</text>'
    )
    frontier = sorted((r for r in pts if r.get("pareto")), key=lambda r: r["cost_usd"])
    if len(frontier) > 1:
        path = " ".join(f"{x(r['cost_usd']):.1f},{y(r['quality']):.1f}" for r in frontier)
        parts.append(f'<polyline points="{path}" class="frontier"/>')
    for r in pts:
        cls = "pt baseline" if r.get("is_baseline") else ("pt pareto" if r.get("pareto") else "pt")
        cx, cy = x(r["cost_usd"]), y(r["quality"])
        label = escape(str(r["model"]))
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6" class="{cls}"><title>{label}: quality {r["quality"]:.0%}, ${r["cost_usd"]:.4f}</title></circle>'
        )
        anchor = "end" if cx > pad_l + w * 0.75 else "start"
        dx = -10 if anchor == "end" else 10
        parts.append(
            f'<text x="{cx + dx:.1f}" y="{cy - 8:.1f}" class="label" text-anchor="{anchor}">{label}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def render_html(data: ReportData) -> str:
    """Render the HTML report."""
    from shiftwise.report import pct_delta

    s = data.summary
    groups: dict[str, list[CaseResult]] = {}
    for r in data.results:
        groups.setdefault(r.prompt_id, []).append(r)
    prompts = []
    for pid, info in s.by_prompt.items():
        rs = sorted(groups.get(pid, []), key=lambda r: -SEVERITY_ORDER[r.severity])
        prompts.append(
            {
                "id": pid,
                **info,
                "cost_delta": pct_delta(
                    info.get("cost_candidate_usd", 0.0), info.get("cost_baseline_usd", 0.0)
                ),
                "cases": [case_view(r, data.cases.get(r.case_id)) for r in rs],
                "sev_rank": SEVERITY_ORDER[info["worst_severity"]],
            }
        )
    fixes = [{**f, "diff_lines": diff_lines(f.get("diff", ""))} for f in data.fixes]
    optimize = None
    if data.optimize:
        optimize = {**data.optimize, "svg": pareto_svg(data.optimize.get("rows", []))}
    template = _environment().get_template("report.html.j2")
    return template.render(
        s=s,
        prompts=prompts,
        fixes=fixes,
        optimize=optimize,
        cost_delta=pct_delta(s.cost_candidate_usd, s.cost_baseline_usd),
        p50_delta=pct_delta(
            s.latency_p50_ms.get("candidate", 0), s.latency_p50_ms.get("baseline", 0)
        ),
        p95_delta=pct_delta(
            s.latency_p95_ms.get("candidate", 0), s.latency_p95_ms.get("baseline", 0)
        ),
        max_type=max(s.by_regression_type.values(), default=1),
        generated=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        version=__version__,
    )
