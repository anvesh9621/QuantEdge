"""OpenAI / OpenAI-compatible HTTP adapter for future provider switching."""

import json
from typing import Iterator, List, Optional

import httpx2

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

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OPENAI_CHAT_MODEL = "gpt-4o-mini"
DEFAULT_OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_OPENAI_EMBEDDING_DIM = 1536


class OpenAICompatibleLLMProvider(LLMProvider):
    provider_name = "openai"

    def __init__(
        self,
        *,
        api_key: Optional[str],
        model_name: str = DEFAULT_OPENAI_CHAT_MODEL,
        base_url: str = DEFAULT_OPENAI_BASE_URL,
        timeout_seconds: float = 30.0,
    ) -> None:
        self._api_key = (api_key or "").strip()
        self.model_name = (model_name or DEFAULT_OPENAI_CHAT_MODEL).strip()
        self._base_url = (base_url or DEFAULT_OPENAI_BASE_URL).rstrip("/")
        self._timeout_seconds = timeout_seconds

    def is_configured(self) -> bool:
        return bool(self._api_key)

    def _headers(self) -> dict:
        if not self._api_key:
            raise LLMConfigurationError("OPENAI_API_KEY is not configured.")
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def _payload(
        self,
        *,
        system_prompt: str,
        messages: List[LLMMessage],
        temperature: float,
        max_output_tokens: int,
        stream: bool,
    ) -> dict:
        chat_messages = [{"role": "system", "content": system_prompt}]
        for m in messages:
            chat_messages.append({"role": m.role, "content": m.content})
        return {
            "model": self.model_name,
            "messages": chat_messages,
            "temperature": temperature,
            "max_tokens": max_output_tokens,
            "stream": stream,
        }

    def generate(
        self,
        *,
        system_prompt: str,
        messages: List[LLMMessage],
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
    ) -> LLMResponse:
        try:
            with httpx2.Client(timeout=self._timeout_seconds) as client:
                r = client.post(
                    f"{self._base_url}/chat/completions",
                    headers=self._headers(),
                    json=self._payload(
                        system_prompt=system_prompt,
                        messages=messages,
                        temperature=temperature,
                        max_output_tokens=max_output_tokens,
                        stream=False,
                    ),
                )
                r.raise_for_status()
                data = r.json()
        except LLMConfigurationError:
            raise
        except Exception as exc:
            raise LLMProviderError(f"OpenAI-compatible request failed: {exc}") from exc

        choices = data.get("choices") or []
        text = ((choices[0].get("message") or {}).get("content") or "").strip() if choices else ""
        if not text:
            raise LLMProviderError("OpenAI-compatible provider returned an empty response.")
        usage = data.get("usage") or {}
        return LLMResponse(
            text=text,
            model_name=self.model_name,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )

    def stream(
        self,
        *,
        system_prompt: str,
        messages: List[LLMMessage],
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
    ) -> Iterator[LLMStreamChunk]:
        emitted = False
        try:
            with httpx2.Client(timeout=self._timeout_seconds) as client:
                with client.stream(
                    "POST",
                    f"{self._base_url}/chat/completions",
                    headers=self._headers(),
                    json=self._payload(
                        system_prompt=system_prompt,
                        messages=messages,
                        temperature=temperature,
                        max_output_tokens=max_output_tokens,
                        stream=True,
                    ),
                ) as resp:
                    resp.raise_for_status()
                    for raw_line in resp.iter_lines():
                        if not raw_line or not raw_line.startswith("data:"):
                            continue
                        payload = raw_line[5:].strip()
                        if payload == "[DONE]":
                            break
                        chunk = json.loads(payload)
                        delta = ((chunk.get("choices") or [{}])[0].get("delta") or {}).get("content") or ""
                        if delta:
                            emitted = True
                            yield LLMStreamChunk(text=delta, done=False, model_name=self.model_name)
        except LLMConfigurationError:
            raise
        except Exception as exc:
            raise LLMProviderError(f"OpenAI-compatible stream failed: {exc}") from exc

        if not emitted:
            raise LLMProviderError("OpenAI-compatible stream produced no text.")
        yield LLMStreamChunk(text="", done=True, model_name=self.model_name)

    def _build_openai_tool_messages(
        self, system_prompt: str, messages: List[LLMMessage], tool_turns: List[ToolTurn]
    ) -> list[dict]:
        chat_messages: list[dict] = [{"role": "system", "content": system_prompt}]
        for m in messages:
            chat_messages.append({"role": m.role, "content": m.content})
        for turn in tool_turns:
            chat_messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": tc.id or f"call_{i}",
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments),
                            },
                        }
                        for i, tc in enumerate(turn.tool_calls)
                    ],
                }
            )
            for i, tr in enumerate(turn.tool_results):
                chat_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tr.call_id or f"call_{i}",
                        "content": json.dumps(tr.response),
                    }
                )
        return chat_messages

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
        payload: dict = {
            "model": self.model_name,
            "messages": self._build_openai_tool_messages(system_prompt, messages, tool_turns),
            "temperature": temperature,
            "max_tokens": max_output_tokens,
            "stream": False,
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters_json_schema,
                    },
                }
                for t in tools
            ]
        try:
            with httpx2.Client(timeout=self._timeout_seconds) as client:
                r = client.post(
                    f"{self._base_url}/chat/completions",
                    headers=self._headers(),
                    json=payload,
                )
                r.raise_for_status()
                data = r.json()
        except LLMConfigurationError:
            raise
        except Exception as exc:
            raise LLMProviderError(f"OpenAI-compatible tool step failed: {exc}") from exc

        msg = (data.get("choices") or [{}])[0].get("message") or {}
        usage = data.get("usage") or {}
        raw_tcs = msg.get("tool_calls") or []
        parsed_calls = []
        for tc in raw_tcs:
            fn = tc.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            parsed_calls.append(
                ToolCallRequest(id=tc.get("id"), name=fn.get("name", ""), arguments=args)
            )
        return LLMStepResult(
            text=(msg.get("content") or "").strip() if not parsed_calls else "",
            tool_calls=parsed_calls,
            assistant_opaque=None,
            model_name=self.model_name,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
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
        payload: dict = {
            "model": self.model_name,
            "messages": self._build_openai_tool_messages(system_prompt, messages, tool_turns),
            "temperature": temperature,
            "max_tokens": max_output_tokens,
            "stream": True,
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters_json_schema,
                    },
                }
                for t in tools
            ]
        emitted = False
        try:
            with httpx2.Client(timeout=self._timeout_seconds) as client:
                with client.stream(
                    "POST",
                    f"{self._base_url}/chat/completions",
                    headers=self._headers(),
                    json=payload,
                ) as resp:
                    resp.raise_for_status()
                    for raw_line in resp.iter_lines():
                        if not raw_line or not raw_line.startswith("data:"):
                            continue
                        raw = raw_line[5:].strip()
                        if raw == "[DONE]":
                            break
                        chunk = json.loads(raw)
                        delta = ((chunk.get("choices") or [{}])[0].get("delta") or {}).get("content") or ""
                        if delta:
                            emitted = True
                            yield LLMStreamChunk(text=delta, done=False, model_name=self.model_name)
        except LLMConfigurationError:
            raise
        except Exception as exc:
            raise LLMProviderError(f"OpenAI-compatible stream failed: {exc}") from exc

        if not emitted:
            raise LLMProviderError("OpenAI-compatible stream produced no text.")
        yield LLMStreamChunk(text="", done=True, model_name=self.model_name)


class OpenAICompatibleEmbeddingProvider(EmbeddingProvider):
    provider_name = "openai"

    def __init__(
        self,
        *,
        api_key: Optional[str],
        model_name: str = DEFAULT_OPENAI_EMBEDDING_MODEL,
        dimensions: int = DEFAULT_OPENAI_EMBEDDING_DIM,
        base_url: str = DEFAULT_OPENAI_BASE_URL,
        timeout_seconds: float = 30.0,
    ) -> None:
        self._api_key = (api_key or "").strip()
        self.model_name = (model_name or DEFAULT_OPENAI_EMBEDDING_MODEL).strip()
        self.dimensions = int(dimensions)
        self._base_url = (base_url or DEFAULT_OPENAI_BASE_URL).rstrip("/")
        self._timeout_seconds = timeout_seconds

    def is_configured(self) -> bool:
        return bool(self._api_key)

    def embed_texts(self, texts: List[str], *, task_type: str = "RETRIEVAL_DOCUMENT") -> List[List[float]]:
        del task_type
        if not texts:
            return []
        if not self._api_key:
            raise LLMConfigurationError("OPENAI_API_KEY is not configured.")
        try:
            with httpx2.Client(timeout=self._timeout_seconds) as client:
                r = client.post(
                    f"{self._base_url}/embeddings",
                    headers={
                        "Authorization": f"Bearer {self._api_key}",
                        "Content-Type": "application/json",
                    },
                    json={"model": self.model_name, "input": texts},
                )
                r.raise_for_status()
                data = r.json()
        except Exception as exc:
            raise LLMProviderError(f"OpenAI embedding request failed: {exc}") from exc
        items = sorted(data.get("data") or [], key=lambda x: x.get("index", 0))
        return [[float(v) for v in item.get("embedding", [])] for item in items]
