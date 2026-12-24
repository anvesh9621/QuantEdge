"""Provider-agnostic LLM and embedding interfaces."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Iterator, List, Optional


class LLMProviderError(RuntimeError):
    """Raised when the upstream LLM/embedding provider fails at runtime."""


class LLMConfigurationError(LLMProviderError):
    """Raised when required provider configuration (such as an API key) is missing."""


@dataclass(frozen=True)
class LLMMessage:
    role: str  # "user" | "assistant"
    content: str


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model_name: str
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None


@dataclass(frozen=True)
class LLMStreamChunk:
    text: str = ""
    done: bool = False
    model_name: Optional[str] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None


@dataclass(frozen=True)
class ProviderHealth:
    provider: str
    model: str
    embedding_model: str
    configured: bool
    status: str  # "configured" | "unconfigured"
    detail: Optional[str] = None
    extra: dict = field(default_factory=dict)


class LLMProvider(ABC):
    """Abstract chat completion provider supporting sync and streaming text generation."""

    provider_name: str
    model_name: str

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True when required credentials are present."""

    @abstractmethod
    def generate(
        self,
        *,
        system_prompt: str,
        messages: List[LLMMessage],
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
    ) -> LLMResponse:
        """Generate a single complete assistant reply."""

    @abstractmethod
    def stream(
        self,
        *,
        system_prompt: str,
        messages: List[LLMMessage],
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
    ) -> Iterator[LLMStreamChunk]:
        """Yield incremental text deltas followed by a final done=True chunk."""


class EmbeddingProvider(ABC):
    """Abstract text embedding provider for Phase 2+ RAG pipelines."""

    provider_name: str
    model_name: str
    dimensions: int

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True when required credentials are present."""

    @abstractmethod
    def embed_texts(self, texts: List[str], *, task_type: str = "RETRIEVAL_DOCUMENT") -> List[List[float]]:
        """Generate normalized embedding vectors for a batch of texts."""

    def embed_query(self, query: str) -> List[float]:
        """Generate an embedding vector for a search query."""
        vectors = self.embed_texts([query], task_type="RETRIEVAL_QUERY")
        if not vectors:
            raise LLMProviderError("Embedding provider returned no vector for query.")
        return vectors[0]
