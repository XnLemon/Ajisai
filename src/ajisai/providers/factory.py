"""Provider factories driven by Settings."""

from __future__ import annotations

from ajisai.config import Settings
from ajisai.providers.base import EmbeddingProvider, LLMProvider
from ajisai.providers.local_provider import LocalEmbeddingProvider, LocalLLMProvider
from ajisai.providers.openai_provider import OpenAIEmbeddingProvider, OpenAILLMProvider


def create_llm_provider(settings: Settings) -> LLMProvider:
    """Instantiate configured LLM provider (`openai` default or `local`)."""
    if settings.llm_provider == "local":
        return LocalLLMProvider(
            base_url=settings.local_llm_base_url,
            model=settings.local_llm_model,
            api_key=settings.local_llm_api_key,
            default_temperature=settings.llm_temperature,
            timeout=settings.llm_timeout_seconds,
        )
    return OpenAILLMProvider(
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        model=settings.llm_model,
        default_temperature=settings.llm_temperature,
        timeout=settings.llm_timeout_seconds,
    )


def create_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Instantiate configured Embedding provider (`openai` default or `local`)."""
    if settings.embedding_provider == "local":
        return LocalEmbeddingProvider(model_name=settings.local_embedding_model)
    return OpenAIEmbeddingProvider(
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        model=settings.embedding_model,
    )
