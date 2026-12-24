"""Google Gemini LLM & embedding adapters via the official google-genai SDK."""

import math
import time
from typing import Callable, Iterator, List, Optional, TypeVar

from google import genai
from google.genai import types

from app.assistant.llm.base import (
    EmbeddingProvider,
    LLMConfigurationError,
    LLMMessage,
    LLMProvider,
    LLMProviderError,
    LLMResponse,
    LLMStepResult,
    LLMStreamChunk,
    ToolCallRequest,
    ToolSpec,
    ToolTurn,
)

DEFAULT_GEMINI_CHAT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_GEMINI_EMBEDDING_DIM = 768
_NATIVE_EMBEDDING_DIM = 3072
_T = TypeVar("_T")


def _call_with_transient_retry(fn: Callable[[], _T]) -> _T:
    delays = (0.8, 2.0)
    for attempt in range(len(delays) + 1):
        try:
            return fn()
        except Exception as exc:
            msg = str(exc)
            transient = any(tok in msg for tok in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED"))
            if transient and attempt < len(delays):
                time.sleep(delays[attempt])
                continue
            raise


def _l2_normalize(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 0.0:
        return vec
    return [v / norm for v in vec]


def _build_contents(messages: List[LLMMessage]) -> List[types.Content]:
    contents: List[types.Content] = []
    for msg in messages:
        role = "model" if msg.role == "assistant" else "user"
        contents.append(
            types.Content(
                role=role,
                parts=[types.Part.from_text(text=msg.content)],
            )
        )
    return contents


def _build_gemini_tool_contents(
    messages: List[LLMMessage], tool_turns: List[ToolTurn]
) -> List[types.Content]:
    contents = _build_contents(messages)
    for turn in tool_turns:
        if turn.assistant_opaque is not None:
            contents.append(turn.assistant_opaque)
        else:
            fc_parts = [
                types.Part.from_function_call(name=tc.name, args=dict(tc.arguments))
                for tc in turn.tool_calls
            ]
            if fc_parts:
                contents.append(types.Content(role="model", parts=fc_parts))

        resp_parts = []
        for tr in turn.tool_results:
            kwargs = {"name": tr.name, "response": tr.response}
            if tr.call_id:
                kwargs["id"] = tr.call_id
            resp_parts.append(types.Part.from_function_response(**kwargs))
        if resp_parts:
            contents.append(types.Content(role="user", parts=resp_parts))
    return contents


def _build_gemini_tools(tools: List[ToolSpec]) -> Optional[List[types.Tool]]:
    if not tools:
        return None
    decls = [
        types.FunctionDeclaration(
            name=t.name,
            description=t.description,
            parameters_json_schema=t.parameters_json_schema,
        )
        for t in tools
    ]
    return [types.Tool(function_declarations=decls)]


class GeminiLLMProvider(LLMProvider):
    provider_name = "gemini"

    def __init__(
        self,
        *,
        api_key: Optional[str],
        model_name: str = DEFAULT_GEMINI_CHAT_MODEL,
        timeout_seconds: float = 30.0,
    ) -> None:
        self._api_key = (api_key or "").strip()
        self.model_name = (model_name or DEFAULT_GEMINI_CHAT_MODEL).strip()
        self._timeout_seconds = timeout_seconds
        self._client: Optional[genai.Client] = None

    def is_configured(self) -> bool:
        return bool(self._api_key)

    def _get_client(self) -> genai.Client:
        if not self._api_key:
            raise LLMConfigurationError(
                "GEMINI_API_KEY is not configured. Add it to your environment variables to enable Ask QuantEdge."
            )
        if self._client is None:
            self._client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(timeout=int(self._timeout_seconds * 1000)),
            )
        return self._client

    def generate(
        self,
        *,
        system_prompt: str,
        messages: List[LLMMessage],
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
    ) -> LLMResponse:
        client = self._get_client()
        try:
            response = _call_with_transient_retry(
                lambda: client.models.generate_content(
                    model=self.model_name,
                    contents=_build_contents(messages),
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=temperature,
                        max_output_tokens=max_output_tokens,
                    ),
                )
            )
        except Exception as exc:
            raise LLMProviderError(f"Gemini request failed: {exc}") from exc

        text = (response.text or "").strip()
        if not text:
            raise LLMProviderError("Gemini returned an empty response.")

        usage = getattr(response, "usage_metadata", None)
        return LLMResponse(
            text=text,
            model_name=self.model_name,
            prompt_tokens=getattr(usage, "prompt_token_count", None),
            completion_tokens=getattr(usage, "candidates_token_count", None),
        )

    def stream(
        self,
        *,
        system_prompt: str,
        messages: List[LLMMessage],
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
    ) -> Iterator[LLMStreamChunk]:
        client = self._get_client()
        prompt_tokens = None
        completion_tokens = None
        emitted_any = False

        try:
            stream_iter = client.models.generate_content_stream(
                model=self.model_name,
                contents=_build_contents(messages),
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                ),
            )
            for chunk in stream_iter:
                usage = getattr(chunk, "usage_metadata", None)
                if usage is not None:
                    prompt_tokens = getattr(usage, "prompt_token_count", prompt_tokens)
                    completion_tokens = getattr(usage, "candidates_token_count", completion_tokens)
                chunk_text = getattr(chunk, "text", None) or ""
                if chunk_text:
                    emitted_any = True
                    yield LLMStreamChunk(text=chunk_text, done=False, model_name=self.model_name)
        except Exception as exc:
            raise LLMProviderError(f"Gemini stream failed: {exc}") from exc

        if not emitted_any:
            raise LLMProviderError("Gemini stream completed without producing any text.")

        yield LLMStreamChunk(
            text="",
            done=True,
            model_name=self.model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def step_with_tools(
        self,
        *,
        system_prompt: str,
        messages: List[LLMMessage],
        tools: List[ToolSpec],
        tool_turns: List[ToolTurn],
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
    ) -> LLMStepResult:
        client = self._get_client()
        gemini_tools = _build_gemini_tools(tools)
        contents = _build_gemini_tool_contents(messages, tool_turns)
        try:
            response = _call_with_transient_retry(
                lambda: client.models.generate_content(
                    model=self.model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        tools=gemini_tools,
                        temperature=temperature,
                        max_output_tokens=max_output_tokens,
                    ),
                )
            )
        except Exception as exc:
            raise LLMProviderError(f"Gemini tool step failed: {exc}") from exc

        usage = getattr(response, "usage_metadata", None)
        p_toks = getattr(usage, "prompt_token_count", None)
        c_toks = getattr(usage, "candidates_token_count", None)

        raw_calls = getattr(response, "function_calls", None) or []
        parsed_calls = [
            ToolCallRequest(
                id=getattr(fc, "id", None),
                name=fc.name,
                arguments=dict(fc.args) if fc.args else {},
            )
            for fc in raw_calls
        ]
        cand_content = (
            response.candidates[0].content
            if getattr(response, "candidates", None)
            else None
        )
        text = ""
        if not parsed_calls:
            text = (getattr(response, "text", None) or "").strip()

        return LLMStepResult(
            text=text,
            tool_calls=parsed_calls,
            assistant_opaque=cand_content,
            model_name=self.model_name,
            prompt_tokens=p_toks,
            completion_tokens=c_toks,
        )

    def stream_after_tools(
        self,
        *,
        system_prompt: str,
        messages: List[LLMMessage],
        tools: List[ToolSpec],
        tool_turns: List[ToolTurn],
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
    ) -> Iterator[LLMStreamChunk]:
        client = self._get_client()
        gemini_tools = _build_gemini_tools(tools)
        contents = _build_gemini_tool_contents(messages, tool_turns)
        prompt_tokens = None
        completion_tokens = None
        emitted_any = False

        try:
            stream_iter = client.models.generate_content_stream(
                model=self.model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    tools=gemini_tools,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                ),
            )
            for chunk in stream_iter:
                usage = getattr(chunk, "usage_metadata", None)
                if usage is not None:
                    prompt_tokens = getattr(usage, "prompt_token_count", prompt_tokens)
                    completion_tokens = getattr(usage, "candidates_token_count", completion_tokens)
                chunk_text = getattr(chunk, "text", None) or ""
                if chunk_text:
                    emitted_any = True
                    yield LLMStreamChunk(text=chunk_text, done=False, model_name=self.model_name)
        except Exception as exc:
            raise LLMProviderError(f"Gemini stream failed: {exc}") from exc

        if not emitted_any:
            raise LLMProviderError("Gemini stream completed without producing any text.")

        yield LLMStreamChunk(
            text="",
            done=True,
            model_name=self.model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )


class GeminiEmbeddingProvider(EmbeddingProvider):
    provider_name = "gemini"

    def __init__(
        self,
        *,
        api_key: Optional[str],
        model_name: str = DEFAULT_GEMINI_EMBEDDING_MODEL,
        dimensions: int = DEFAULT_GEMINI_EMBEDDING_DIM,
        timeout_seconds: float = 30.0,
    ) -> None:
        self._api_key = (api_key or "").strip()
        self.model_name = (model_name or DEFAULT_GEMINI_EMBEDDING_MODEL).strip()
        self.dimensions = int(dimensions)
        self._timeout_seconds = timeout_seconds
        self._client: Optional[genai.Client] = None

    def is_configured(self) -> bool:
        return bool(self._api_key)

    def _get_client(self) -> genai.Client:
        if not self._api_key:
            raise LLMConfigurationError(
                "GEMINI_API_KEY is not configured. Add it to generate embeddings."
            )
        if self._client is None:
            self._client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(timeout=int(self._timeout_seconds * 1000)),
            )
        return self._client

    def embed_texts(self, texts: List[str], *, task_type: str = "RETRIEVAL_DOCUMENT") -> List[List[float]]:
        if not texts:
            return []
        client = self._get_client()
        try:
            result = client.models.embed_content(
                model=self.model_name,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=self.dimensions,
                ),
            )
        except Exception as exc:
            raise LLMProviderError(f"Gemini embedding request failed: {exc}") from exc

        embeddings = getattr(result, "embeddings", None) or []
        vectors: List[List[float]] = []
        for emb in embeddings:
            vals = [float(v) for v in (getattr(emb, "values", None) or [])]
            # Per gemini-embedding-001 MRL docs, manually L2-normalize when truncated < 3072 dims
            if self.dimensions < _NATIVE_EMBEDDING_DIM:
                vals = _l2_normalize(vals)
            vectors.append(vals)
        return vectors
