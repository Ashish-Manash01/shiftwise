"""Small text helpers shared across modules (no third-party dependencies)."""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

_WORD_RE = re.compile(r"[a-z0-9]+")
_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n(.*?)\n\s*```\s*$", re.DOTALL | re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    """Lower-case alphanumeric word tokens."""
    return _WORD_RE.findall(text.lower())


def jaccard(a: str, b: str) -> float:
    """Jaccard similarity of the word sets of two strings (1.0 when both are empty)."""
    sa, sb = set(tokenize(a)), set(tokenize(b))
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def hash_embed(text: str, dim: int = 256) -> list[float]:
    """Deterministic hashed bag-of-words embedding (unit-normalised)."""
    vec = [0.0] * dim
    for tok in tokenize(text):
        h = int.from_bytes(hashlib.md5(tok.encode()).digest()[:4], "little")
        vec[h % dim] += 1.0 if (h >> 31) & 1 == 0 else -1.0
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm else vec


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity of two vectors (0.0 if either is all zeros)."""
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def approx_tokens(text: str) -> int:
    """Approximate token count: tiktoken if installed, otherwise ~4 characters per token."""
    try:
        import tiktoken

        enc = tiktoken.get_encoding("o200k_base")
        return len(enc.encode(text))
    except Exception:
        return max(1, math.ceil(len(text) / 4)) if text else 0


def try_parse_json(text: str | None, *, allow_fence: bool = False) -> tuple[bool, Any]:
    """Try to parse ``text`` as JSON. Returns ``(ok, value)``.

    With ``allow_fence``, a single surrounding markdown code fence is stripped first.
    """
    if text is None:
        return False, None
    s = text.strip()
    if allow_fence:
        m = _FENCE_RE.match(s)
        if m:
            s = m.group(1)
    if not s or s[0] not in "{[":
        return False, None
    try:
        return True, json.loads(s)
    except (json.JSONDecodeError, ValueError):
        return False, None


def output_text_for_compare(text: str | None, tool_calls: list[dict[str, Any]]) -> str:
    """A single string representation of an output (text + tool calls) for similarity checks."""
    parts = [text or ""]
    for tc in tool_calls:
        parts.append(f"{tc.get('name')}({json.dumps(tc.get('arguments', {}), sort_keys=True)})")
    return "\n".join(p for p in parts if p)
