"""JSON comparators: validity, structure (keys/types/nesting) and JSON-schema validation."""

from __future__ import annotations

from typing import Any

import jsonschema
from deepdiff import DeepDiff

from shiftwise.compare.base import Comparator, CompareContext
from shiftwise.core.models import ComparisonResult, ModelOutput, TestCase
from shiftwise.core.text import try_parse_json


def _baseline_json(baseline: ModelOutput) -> tuple[bool, bool, Any]:
    """Returns ``(is_json, was_fenced, value)`` for the baseline."""
    ok, val = try_parse_json(baseline.text)
    if ok:
        return True, False, val
    ok, val = try_parse_json(baseline.text, allow_fence=True)
    return ok, ok, val


class JsonValidComparator(Comparator):
    """The candidate parses as JSON whenever the baseline did."""

    name = "json_valid"

    async def compare(
        self, case: TestCase, baseline: ModelOutput, candidate: ModelOutput, ctx: CompareContext
    ) -> ComparisonResult | None:
        is_json, fenced, _ = _baseline_json(baseline)
        if not is_json:
            return None
        ok, _ = try_parse_json(candidate.text, allow_fence=fenced)
        snippet = (candidate.text or "")[:120]
        return self.result(
            1.0 if ok else 0.0, ok, candidate_snippet=snippet, baseline_fenced=fenced
        )


def skeleton(value: Any) -> Any:
    """Replace values with their JSON type names, keeping keys and nesting."""
    if isinstance(value, dict):
        return {k: skeleton(v) for k, v in value.items()}
    if isinstance(value, list):
        if not value:
            return []
        # Merge element skeletons so list order/length doesn't matter, only element shape.
        shapes = {repr(skeleton(v)): skeleton(v) for v in value}
        return [shapes[k] for k in sorted(shapes)]
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if value is None:
        return "null"
    return "string"


def _count_paths(value: Any) -> int:
    if isinstance(value, dict):
        return sum(1 + _count_paths(v) for v in value.values()) or 1
    if isinstance(value, list):
        return sum(_count_paths(v) for v in value) or 1
    return 1


class JsonStructureComparator(Comparator):
    """Same keys, types and nesting as the baseline; reports added/removed/changed paths."""

    name = "json_structure"

    async def compare(
        self, case: TestCase, baseline: ModelOutput, candidate: ModelOutput, ctx: CompareContext
    ) -> ComparisonResult | None:
        is_json, _, bval = _baseline_json(baseline)
        if not is_json:
            return None
        ok, cval = try_parse_json(candidate.text, allow_fence=True)
        if not ok:
            return None  # json_valid reports unparseable output
        bs, cs = skeleton(bval), skeleton(cval)
        # skeleton() already normalizes list order; always descend so nested changes are reported.
        diff = DeepDiff(bs, cs, verbose_level=1, threshold_to_diff_deeper=0)
        added = sorted(
            str(p)
            for k in ("dictionary_item_added", "iterable_item_added")
            for p in diff.get(k, [])
        )
        removed = sorted(
            str(p)
            for k in ("dictionary_item_removed", "iterable_item_removed")
            for p in diff.get(k, [])
        )
        changed = sorted(
            str(p) for k in ("values_changed", "type_changes") for p in diff.get(k, {})
        )
        n = len(added) + len(removed) + len(changed)
        score = 1.0 - n / max(_count_paths(bs), 1)
        return self.result(score, n == 0, added=added, removed=removed, changed=changed)


class JsonSchemaComparator(Comparator):
    """The candidate validates against ``expected_schema``."""

    name = "json_schema"

    async def compare(
        self, case: TestCase, baseline: ModelOutput, candidate: ModelOutput, ctx: CompareContext
    ) -> ComparisonResult | None:
        schema = case.expected_schema
        if schema is None:
            schema = ctx.config.schema_for(case.prompt_id)
        if schema is None:
            return None
        ok, val = try_parse_json(candidate.text, allow_fence=True)
        if not ok:
            if "json_valid" in ctx.config.comparators_for(case.prompt_id):
                return None  # json_valid already reports unparseable output
            return self.result(0.0, False, errors=["output is not valid JSON"])
        validator = jsonschema.validators.validator_for(schema)(schema)
        errors = [
            f"{'/'.join(str(p) for p in e.absolute_path) or '<root>'}: {e.message}"
            for e in validator.iter_errors(val)
        ]
        return self.result(1.0 - min(len(errors), 10) / 10, not errors, errors=errors[:10])
