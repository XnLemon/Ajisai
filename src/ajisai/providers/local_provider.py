"""Pluggable local LLM (OpenAI-compatible endpoint) and local Embedding (e.g. BGE-M3) providers."""

from __future__ import annotations

import asyncio
from typing import Any

from ajisai.providers.openai_provider import OpenAILLMProvider


class LocalLLMProvider(OpenAILLMProvider):
    """Local LLM adapter targeting Ollama / vLLM / llama.cpp OpenAI-compatible endpoints."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434/v1",
        model: str = "qwen2.5:14b",
        api_key: str = "local",
        default_temperature: float = 0.2,
        timeout: float = 120.0,
    ) -> None:
        super().__init__(
            api_key=api_key,
            base_url=base_url,
            model=model,
            default_temperature=default_temperature,
            timeout=timeout,
        )


class LocalEmbeddingProvider:
    """Local SentenceTransformers embedding provider (e.g. `BAAI/bge-m3`).

    Requires optional dependency group: `uv sync --extra local`.
    """

    def __init__(self, *, model_name: str = "BAAI/bge-m3", device: str | None = None) -> None:
        self._model_name = model_name
        self._device = device
        self._model: Any = None

    @property
    def model_name(self) -> str:
        return self._model_name

    def _load_model(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "Local embedding provider requires the optional `local` extra. "
                    "Install it with: uv sync --extra local"
                ) from exc
            kwargs: dict[str, Any] = {}
            if self._device:
                kwargs["device"] = self._device
            self._model = SentenceTransformer(self._model_name, **kwargs)
        return self._model

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        def _encode() -> list[list[float]]:
            model = self._load_model()
            vectors = model.encode(texts, normalize_embeddings=True)
            return [vec.tolist() for vec in vectors]

        return await asyncio.to_thread(_encode)
