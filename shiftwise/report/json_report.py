"""Full machine-readable results."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from shiftwise import __version__

if TYPE_CHECKING:
    from shiftwise.report import ReportData


def report_dict(data: ReportData) -> dict[str, Any]:
    """The JSON report as a dict."""
    return {
        "shiftwise_version": __version__,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "summary": data.summary.model_dump(),
        "results": [r.model_dump() for r in data.results],
        "fixes": data.fixes,
        "optimize": data.optimize,
    }


def render_json(data: ReportData) -> str:
    """Render the JSON report."""
    return json.dumps(report_dict(data), indent=2, default=str, ensure_ascii=False)
