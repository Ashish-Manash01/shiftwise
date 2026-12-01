"""Core data models shared by every Shiftwise component."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Role = Literal["system", "user", "assistant", "tool"]
Severity = Literal["none", "low", "medium", "high", "critical"]
Verdict = Literal["GO", "GO_WITH_FIXES", "NO_GO"]

SEVERITY_ORDER: dict[str, int] = {"none": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}

# Regression types (Section 6.6).
FORMAT_BROKEN = "FORMAT_BROKEN"
SCHEMA_VIOLATION = "SCHEMA_VIOLATION"
TOOL_CALL_CHANGED = "TOOL_CALL_CHANGED"
TOOL_CALL_MISSING = "TOOL_CALL_MISSING"
QUALITY_DROP = "QUALITY_DROP"
NEW_REFUSAL = "NEW_REFUSAL"
LENGTH_DRIFT = "LENGTH_DRIFT"
LATENCY_REGRESSION = "LATENCY_REGRESSION"
ERROR = "ERROR"
NONDETERMINISTIC = "NONDETERMINISTIC"

REGRESSION_TYPES: tuple[str, ...] = (
    FORMAT_BROKEN,
    SCHEMA_VIOLATION,
    TOOL_CALL_CHANGED,
    TOOL_CALL_MISSING,
    QUALITY_DROP,
    NEW_REFUSAL,
    LENGTH_DRIFT,
    LATENCY_REGRESSION,
    ERROR,
    NONDETERMINISTIC,
)


def stable_hash(obj: Any, length: int = 16) -> str:
    """Return a short, deterministic sha256 hex digest of a JSON-serialisable object."""
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


class Message(BaseModel):
    """One chat message in provider-neutral form."""

    role: Role
    content: str | list[dict[str, Any]]
    name: str | None = None
    tool_call_id: str | None = None
    # Tool calls made by an assistant turn in the conversation history (normalized form).
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)

    def text(self) -> str:
        """Return the text content of the message (text parts joined for multimodal content)."""
        if isinstance(self.content, str):
            return self.content
        parts = [str(p.get("text", "")) for p in self.content if p.get("type", "text") == "text"]
        return "\n".join(parts)


class ToolSpec(BaseModel):
    """A tool/function the model may call. ``parameters`` is a JSON schema."""

    name: str
    description: str | None = None
    parameters: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})


class ModelOutput(BaseModel):
    """The normalized result of one model call.

    ``tool_calls`` entries are normalized to ``{"id": str | None, "name": str, "arguments": dict}``.
    """

    text: str | None = None
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    finish_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_input_tokens: int | None = None
    latency_ms: float | None = None
    cost_usd: float | None = None
    raw: dict[str, Any] | None = None
    error: str | None = None
    model: str | None = None
    source: Literal["live", "cache", "log"] = "live"

    @property
    def ok(self) -> bool:
        """True when the call produced an output without error."""
        return self.error is None


class TestCase(BaseModel):
    """One replayable unit of LLM traffic."""

    __test__ = False  # keep pytest from collecting this class
    model_config = ConfigDict(extra="ignore")

    id: str = ""
    prompt_id: str = "default"
    messages: list[Message]
    tools: list[ToolSpec] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)
    expected_output: str | None = None
    expected_schema: dict[str, Any] | None = None
    baseline_output: ModelOutput | None = None
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        if not self.id:
            self.id = self.compute_id()

    def compute_id(self) -> str:
        """Stable hash of prompt_id + inputs (messages, tools, params)."""
        return stable_hash(
            {
                "prompt_id": self.prompt_id,
                "messages": [m.model_dump(exclude_defaults=True) for m in self.messages],
                "tools": [t.model_dump() for t in self.tools],
                "params": self.params,
            }
        )

    def system_prompt(self) -> str | None:
        """Return the text of the first system message, if any."""
        for m in self.messages:
            if m.role == "system":
                return m.text()
        return None

    def last_user_text(self) -> str:
        """Return the text of the last user message (empty string if none)."""
        for m in reversed(self.messages):
            if m.role == "user":
                return m.text()
        return ""


class ComparisonResult(BaseModel):
    """Output of one comparator on one case. ``score`` is 0.0 (bad) .. 1.0 (equivalent)."""

    comparator: str
    score: float
    passed: bool
    details: dict[str, Any] = Field(default_factory=dict)


class CaseResult(BaseModel):
    """Comparison + classification result for one case."""

    case_id: str
    prompt_id: str
    baseline: ModelOutput
    candidate: ModelOutput
    comparisons: list[ComparisonResult] = Field(default_factory=list)
    regression_types: list[str] = Field(default_factory=list)
    severity: Severity = "none"
    tags: list[str] = Field(default_factory=list)
    repeat_outcomes: list[bool] = Field(default_factory=list)
    fixed: bool = False
    notes: dict[str, Any] = Field(default_factory=dict)

    @property
    def passed(self) -> bool:
        """A case passes when it has no regressions above ``low`` severity."""
        return SEVERITY_ORDER[self.severity] <= SEVERITY_ORDER["low"]


class RunSummary(BaseModel):
    """Aggregate statistics and verdict for a run."""

    run_id: str
    from_model: str
    to_model: str
    total_cases: int
    pass_rate: float
    by_severity: dict[str, int]
    by_regression_type: dict[str, int]
    by_prompt: dict[str, dict[str, Any]]
    cost_baseline_usd: float
    cost_candidate_usd: float
    latency_p50_ms: dict[str, float]
    latency_p95_ms: dict[str, float]
    verdict: Verdict
    cost_unknown: list[str] = Field(default_factory=list)
    baseline_from_logs: int = 0
    notes: list[str] = Field(default_factory=list)
    created_at: str | None = None
