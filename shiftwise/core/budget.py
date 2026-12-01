"""Hard spend cap shared by replay, judge and fixer calls."""

from __future__ import annotations


class BudgetExceededError(Exception):
    """Actual spend went over ``max_budget_usd``. Maps to exit code 3."""


class BudgetTracker:
    """Tracks actual spend and aborts once it exceeds the cap.

    With concurrency, calls already in flight when the cap is hit may finish, so the final
    spend can overshoot by at most ``concurrency`` calls.
    """

    def __init__(self, max_usd: float | None = None) -> None:
        self.max_usd = max_usd
        self.spent_usd = 0.0
        self.unknown_cost_calls = 0

    @property
    def exceeded(self) -> bool:
        return self.max_usd is not None and self.spent_usd > self.max_usd

    def check(self) -> None:
        """Raise if the budget is already exhausted (call before spending)."""
        if self.max_usd is not None and self.spent_usd >= self.max_usd:
            raise BudgetExceededError(
                f"Budget of ${self.max_usd:.2f} exhausted (spent ${self.spent_usd:.4f}). "
                "Raise budget.max_budget_usd or use --sample to replay fewer cases."
            )

    def add(self, usd: float | None) -> None:
        """Record spend for one call; raise if the cap is now exceeded."""
        if usd is None:
            self.unknown_cost_calls += 1
            return
        self.spent_usd += usd
        if self.exceeded:
            raise BudgetExceededError(
                f"Budget of ${self.max_usd:.2f} exceeded (spent ${self.spent_usd:.4f}). Aborting."
            )

    @property
    def remaining(self) -> float | None:
        """Budget left, or None when there is no cap."""
        return None if self.max_usd is None else max(0.0, self.max_usd - self.spent_usd)
