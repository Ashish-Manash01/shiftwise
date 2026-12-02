"""Optional local embeddings via ``sentence-transformers`` (the ``shiftwise[local]`` extra)."""

from __future__ import annotations

from typing import Any

from shiftwise.core.models import ModelOutput, TestCase
from shiftwise.providers.base import Provider, ProviderError


class LocalEmbeddingProvider(Provider):
    """Embedding-only provider, addressed as ``local/<sentence-transformers model>``."""

    def __init__(self, name: str = "local", config: Any = None, settings: Any = None):
        super().__init__(name, config, settings)
        self._models: dict[str, Any] = {}

    async def complete(self, case: TestCase, model: str, params: dict[str, Any]) -> ModelOutput:
        raise ProviderError("local/ models are embedding-only; they cannot generate completions.")

    async def embed(self, texts: list[str], model: str) -> list[list[float]]:
        if model not in self._models:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise ProviderError(
                    "Local embeddings need the optional extra: pip install "
                    "'shiftwise[local] @ git+https://github.com/Ashish-Manash01/shiftwise'"
                ) from e
            self._models[model] = SentenceTransformer(model)
        vectors = self._models[model].encode(texts)
        return [list(map(float, v)) for v in vectors]
