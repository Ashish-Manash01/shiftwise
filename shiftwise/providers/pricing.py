"""Model pricing: flat prices, prompt-size tiers and date-based schedules.

Prices are USD per 1M tokens. Unknown models return ``None``: never guess a cost.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from importlib import resources
from typing import Any

import yaml

log = logging.getLogger("shiftwise.pricing")

_CLAUDE_VER = re.compile(r"claude-(?:opus|sonnet|haiku|fable)-(\d+)(?:-(\d{1,2}))?(?!\d)")


@dataclass(frozen=True)
class Rates:
    """Concrete per-1M-token prices for one call."""

    input: float
    output: float
    cached_input: float | None = None


def claude_version(model: str) -> tuple[int, int] | None:
    """Parse ``(major, minor)`` from a Claude model id like ``claude-opus-4-7``."""
    m = _CLAUDE_VER.search(model)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2) or 0)


def tokenizer_factor(model: str) -> float:
    """Approximate token inflation vs. a ~4 chars/token estimate.

    Claude models from 4.7 onward produce about 30% more tokens for the same text.
    """
    if model.startswith("anthropic/") or "claude" in model:
        v = claude_version(model)
        if v and v >= (4, 7):
            return 1.3
    return 1.0


def geo_multiplier(model: str, inference_geo: str | None) -> float:
    """US-only inference on Claude 4.6+ costs 1.1x."""
    if inference_geo and inference_geo.lower() == "us":
        v = claude_version(model)
        if v and v >= (4, 6):
            return 1.1
    return 1.0


def _as_date(v: Any) -> date | None:
    if v is None or isinstance(v, date):
        return v
    return date.fromisoformat(str(v))


@lru_cache(maxsize=1)
def _bundled() -> dict[str, Any]:
    text = resources.files("shiftwise.data").joinpath("pricing.yaml").read_text(encoding="utf-8")
    data: dict[str, Any] = yaml.safe_load(text)
    return data


class PricingTable:
    """Bundled price table merged with per-model overrides from config."""

    def __init__(self, overrides: dict[str, dict[str, Any]] | None = None):
        bundled = _bundled()
        self.last_verified = bundled.get("last_verified")
        self.sources: dict[str, str] = bundled.get("sources", {})
        self.models: dict[str, dict[str, Any]] = dict(bundled.get("models", {}))
        self.models.update(overrides or {})
        self._warned: set[str] = set()

    def known(self, model: str) -> bool:
        """True when a price entry exists for ``model``."""
        return model in self.models

    def rates(self, model: str, input_tokens: int = 0, on: date | None = None) -> Rates | None:
        """Return the rates in effect for a call, or None if the model is unknown."""
        entry = self.models.get(model)
        if entry is None:
            if model not in self._warned:
                self._warned.add(model)
                log.warning("No price for %s: cost will be reported as unknown.", model)
            return None
        on = on or date.today()
        if "schedule" in entry:
            entry = self._pick_schedule(entry["schedule"], on)
            if entry is None:
                return None
        if "tiers" in entry:
            entry = self._pick_tier(entry["tiers"], input_tokens)
        return Rates(
            input=float(entry["input"]),
            output=float(entry["output"]),
            cached_input=float(entry["cached_input"])
            if entry.get("cached_input") is not None
            else None,
        )

    @staticmethod
    def _pick_schedule(schedule: list[dict[str, Any]], on: date) -> dict[str, Any] | None:
        for item in schedule:
            start, until = _as_date(item.get("from")), _as_date(item.get("until"))
            if (start is None or on >= start) and (until is None or on <= until):
                return item
        return None

    @staticmethod
    def _pick_tier(tiers: list[dict[str, Any]], input_tokens: int) -> dict[str, Any]:
        for tier in tiers:
            cap = tier.get("max_input_tokens")
            if cap is None or input_tokens <= cap:
                return tier
        return tiers[-1]

    def cost(
        self,
        model: str,
        input_tokens: int | None,
        output_tokens: int | None,
        cached_input_tokens: int = 0,
        on: date | None = None,
        inference_geo: str | None = None,
    ) -> float | None:
        """Cost in USD for one call, or None if the model or token counts are unknown."""
        if input_tokens is None or output_tokens is None:
            return None
        r = self.rates(model, input_tokens, on)
        if r is None:
            return None
        cached = min(cached_input_tokens, input_tokens)
        cached_rate = r.cached_input if r.cached_input is not None else r.input
        usd = (
            (input_tokens - cached) * r.input + cached * cached_rate + output_tokens * r.output
        ) / 1e6
        return usd * geo_multiplier(model, inference_geo)
