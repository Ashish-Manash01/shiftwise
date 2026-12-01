"""Semantic similarity via embeddings (cosine >= threshold)."""

from __future__ import annotations

from shiftwise.compare.base import Comparator, CompareContext
from shiftwise.core.models import ComparisonResult, ModelOutput, TestCase
from shiftwise.core.text import cosine, output_text_for_compare


class SemanticComparator(Comparator):
    """Embedding cosine similarity between baseline and candidate (default threshold 0.85)."""

    name = "semantic"

    async def _embed(self, texts: list[str], ctx: CompareContext) -> list[list[float]] | None:
        model = ctx.config.models.embedding
        if not model or ctx.engine is None:
            ctx.warn_once(
                "no-embed", "semantic comparator skipped: set models.embedding in shiftwise.yaml."
            )
            return None
        todo = [t for t in texts if t not in ctx.embed_cache]
        if todo:
            try:
                provider, name = ctx.engine.registry.resolve(model)
                vectors = await provider.embed(todo, name)
            except Exception as e:
                ctx.warn_once(
                    "embed-fail", f"semantic comparator skipped: embedding with {model} failed: {e}"
                )
                return None
            ctx.embed_cache.update(zip(todo, vectors, strict=True))
        return [ctx.embed_cache[t] for t in texts]

    async def compare(
        self, case: TestCase, baseline: ModelOutput, candidate: ModelOutput, ctx: CompareContext
    ) -> ComparisonResult | None:
        b = output_text_for_compare(baseline.text, baseline.tool_calls)
        c = output_text_for_compare(candidate.text, candidate.tool_calls)
        if not b.strip() and not c.strip():
            return None
        vecs = await self._embed([b, c], ctx)
        if vecs is None:
            return None
        sim = cosine(vecs[0], vecs[1])
        threshold = ctx.config.comparators.semantic_threshold
        return self.result(sim, sim >= threshold, similarity=round(sim, 4), threshold=threshold)
