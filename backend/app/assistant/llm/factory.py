"""Provider factory reading environment variables cleanly."""

import os

from app.assistant.llm.base import EmbeddingProvider, LLMConfigurationError, LLMProvider
from app.assistant.llm.gemini_provider import (
    DEFAULT_GEMINI_CHAT_MODEL,
    DEFAULT_GEMINI_EMBEDDING_DIM,
    DEFAULT_GEMINI_EMBEDDING_MODEL,
    GeminiEmbeddingProvider,
    GeminiLLMProvider,
)
from app.assistant.llm.openai_compatible_provider import (
    DEFAULT_OPENAI_BASE_URL,
    DEFAULT_OPENAI_CHAT_MODEL,
    DEFAULT_OPENAI_EMBEDDING_DIM,
    DEFAULT_OPENAI_EMBEDDING_MODEL,
    OpenAICompatibleEmbeddingProvider,
    OpenAICompatibleLLMProvider,
)


def get_llm_provider() -> LLMProvider:
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    if provider == "gemini":
        return GeminiLLMProvider(
            api_key=os.getenv("GEMINI_API_KEY") or os.getenv("LLM_API_KEY"),
            model_name=os.getenv("LLM_MODEL", DEFAULT_GEMINI_CHAT_MODEL),
        )
    if provider in ("openai", "openai_compatible"):
        return OpenAICompatibleLLMProvider(
            api_key=os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY"),
            model_name=os.getenv("LLM_MODEL", DEFAULT_OPENAI_CHAT_MODEL),
            base_url=os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL),
        )
    raise LLMConfigurationError(f"Unsupported LLM_PROVIDER: {provider}")


def get_embedding_provider() -> EmbeddingProvider:
    provider = os.getenv("EMBEDDING_PROVIDER", os.getenv("LLM_PROVIDER", "gemini")).strip().lower()
    if provider == "gemini":
        return GeminiEmbeddingProvider(
            api_key=os.getenv("GEMINI_API_KEY") or os.getenv("LLM_API_KEY"),
            model_name=os.getenv("EMBEDDING_MODEL", DEFAULT_GEMINI_EMBEDDING_MODEL),
            dimensions=int(os.getenv("EMBEDDING_DIM", str(DEFAULT_GEMINI_EMBEDDING_DIM))),
        )
    if provider in ("openai", "openai_compatible"):
        return OpenAICompatibleEmbeddingProvider(
            api_key=os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY"),
            model_name=os.getenv("EMBEDDING_MODEL", DEFAULT_OPENAI_EMBEDDING_MODEL),
            dimensions=int(os.getenv("EMBEDDING_DIM", str(DEFAULT_OPENAI_EMBEDDING_DIM))),
            base_url=os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL),
        )
    raise LLMConfigurationError(f"Unsupported EMBEDDING_PROVIDER: {provider}")
