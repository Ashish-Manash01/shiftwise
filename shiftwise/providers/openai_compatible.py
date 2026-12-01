"""Any OpenAI-compatible endpoint (Ollama, vLLM, Azure, OpenRouter, ...) via ``base_url``."""

from __future__ import annotations

import os
from typing import Any

from shiftwise.providers.base import ProviderError
from shiftwise.providers.openai_provider import OpenAIProvider


class OpenAICompatibleProvider(OpenAIProvider):
    """Chat Completions against a custom ``base_url``. The API key is optional (local servers)."""

    use_max_completion_tokens = False

    @property
    def client(self) -> Any:
        if self._client is None:
            from openai import AsyncOpenAI

            if not self.config or not self.config.base_url:
                raise ProviderError(
                    f"Provider '{self.name}' is openai_compatible but has no base_url. "
                    "Set providers.<name>.base_url in shiftwise.yaml."
                )
            env = self.config.api_key_env
            key = os.environ.get(env, "") if env else ""
            self._client = AsyncOpenAI(
                api_key=key or "not-needed", base_url=self.config.base_url, max_retries=0
            )
        return self._client

    def api_for(self, model: str) -> str:
        return "chat"
