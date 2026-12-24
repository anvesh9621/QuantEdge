"""Phase 1 tests: Assistant foundation, Alembic migrations, provider abstraction, ownership, and streaming."""

import sys
from pathlib import Path
from typing import Iterator, List

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import sessionmaker

BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.assistant.llm.base import (  # noqa: E402
    EmbeddingProvider,
    LLMConfigurationError,
    LLMMessage,
    LLMProvider,
    LLMProviderError,
    LLMResponse,
    LLMStreamChunk,
)
from app.assistant.llm.factory import get_embedding_provider, get_llm_provider  # noqa: E402
from app.assistant.llm.gemini_provider import _l2_normalize  # noqa: E402
from app.database.db import Base, get_db  # noqa: E402
from app.database.models import AssistantConversation, AssistantMessage  # noqa: E402
from app.main import app  # noqa: E402
from app.ml.train import FEATURES  # noqa: E402


class MockLLMProvider(LLMProvider):
    provider_name = "mock"
    model_name = "mock-gemini"

    def __init__(self, *, configured: bool = True, fail_error: Exception | None = None) -> None:
        self._configured = configured
        self._fail_error = fail_error
        self.calls: list[dict] = []

    def is_configured(self) -> bool:
        return self._configured

    def generate(
        self,
        *,
        system_prompt: str,
        messages: List[LLMMessage],
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
    ) -> LLMResponse:
        self.calls.append({"system_prompt": system_prompt, "messages": list(messages)})
        if not self._configured:
            raise LLMConfigurationError("GEMINI_API_KEY missing")
        if self._fail_error is not None:
            raise self._fail_error
        return LLMResponse(
            text="RSI measures recent price momentum on a 0 to 100 scale.",
            model_name=self.model_name,
            prompt_tokens=12,
            completion_tokens=15,
        )

    def stream(
        self,
        *,
        system_prompt: str,
        messages: List[LLMMessage],
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
    ) -> Iterator[LLMStreamChunk]:
        self.calls.append({"system_prompt": system_prompt, "messages": list(messages)})
        if not self._configured:
            raise LLMConfigurationError("GEMINI_API_KEY missing")
        if self._fail_error is not None:
            raise self._fail_error
        yield LLMStreamChunk(text="NIFTY 50 ", done=False, model_name=self.model_name)
        yield LLMStreamChunk(text="tracks 50 large Indian equities.", done=False, model_name=self.model_name)
        yield LLMStreamChunk(text="", done=True, model_name=self.model_name, prompt_tokens=10, completion_tokens=11)


class MockEmbeddingProvider(EmbeddingProvider):
    provider_name = "mock"
    model_name = "mock-emb"
    dimensions = 8

    def is_configured(self) -> bool:
        return False

    def embed_texts(self, texts: List[str], *, task_type: str = "RETRIEVAL_DOCUMENT") -> List[List[float]]:
        del task_type
        return [[0.0] * self.dimensions for _ in texts]


@pytest.fixture()
def isolated_client(tmp_path):
    db_path = tmp_path / "assistant_phase1.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    mock_provider = MockLLMProvider()
    mock_emb = MockEmbeddingProvider()
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_llm_provider] = lambda: mock_provider
    app.dependency_overrides[get_embedding_provider] = lambda: mock_emb

    with TestClient(app) as client:
        yield client, mock_provider, TestingSession

    app.dependency_overrides.clear()
    engine.dispose()


def test_alembic_upgrade_and_downgrade(tmp_path):
    db_file = tmp_path / "alembic_test.db"
    cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_DIR / "alembic"))
    cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_file}")

    command.upgrade(cfg, "head")
    eng = create_engine(f"sqlite:///{db_file}")
    tables = set(inspect(eng).get_table_names())
    assert {
        "assistant_conversations",
        "assistant_messages",
        "assistant_feedback",
        "assistant_alembic_version",
    }.issubset(tables)

    command.downgrade(cfg, "base")
    tables_after = set(inspect(eng).get_table_names())
    assert "assistant_conversations" not in tables_after
    assert "assistant_messages" not in tables_after
    assert "assistant_feedback" not in tables_after

    command.upgrade(cfg, "head")
    eng.dispose()


def test_provider_factory_and_normalization(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    llm = get_llm_provider()
    emb = get_embedding_provider()
    assert llm.provider_name == "gemini"
    assert llm.model_name == "gemini-3.5-flash-lite"
    assert emb.model_name == "gemini-embedding-001"
    assert emb.dimensions == 768

    normed = _l2_normalize([3.0, 4.0])
    assert pytest.approx(normed[0], rel=1e-5) == 0.6
    assert pytest.approx(normed[1], rel=1e-5) == 0.8

    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    llm_oai = get_llm_provider()
    assert llm_oai.provider_name == "openai"


def test_existing_ml_features_preserved():
    assert FEATURES == ["SMA_20", "RSI_14", "daily_return", "volatility_20"]


def test_assistant_health_states(isolated_client):
    client, provider, _ = isolated_client
    r_ok = client.get("/api/assistant/health")
    assert r_ok.status_code == 200
    assert r_ok.json()["status"] == "configured"

    provider._configured = False
    r_missing = client.get("/api/assistant/health")
    assert r_missing.status_code == 200
    assert r_missing.json()["status"] == "unconfigured"


def test_chat_json_and_streaming_persists_history(isolated_client):
    client, provider, SessionCls = isolated_client
    headers = {"X-Assistant-Session": "session_user_alpha_1"}

    # Non-streaming JSON mode
    r_json = client.post(
        "/api/assistant/chat",
        headers=headers,
        json={
            "message": "What is RSI?",
            "stream": False,
            "context": {"page": "stock_detail", "selected_symbol": "reliance"},
        },
    )
    assert r_json.status_code == 200
    body = r_json.json()
    conv_id = body["conversation_id"]
    assert body["message"]["role"] == "assistant"
    assert "RSI" in body["message"]["content"]
    assert "not investment advice" in body["disclaimer"].lower()

    # Follow-up in SSE streaming mode
    with client.stream(
        "POST",
        "/api/assistant/chat",
        headers=headers,
        json={
            "conversation_id": conv_id,
            "message": "And what is NIFTY 50?",
            "stream": True,
            "context": {"page": "stock_detail", "selected_symbol": "TCS"},
        },
    ) as resp:
        assert resp.status_code == 200
        raw_lines = [line for line in resp.iter_lines() if line]

    events = [line for line in raw_lines if line.startswith("event:")]
    assert "event: message_start" in events
    assert "event: content_delta" in events
    assert "event: message_complete" in events

    # Verify multi-turn messages persisted in DB and fed into second call
    assert len(provider.calls) == 2
    assert len(provider.calls[1]["messages"]) == 3  # user1, asst1, user2
    with SessionCls() as db:
        conv = db.query(AssistantConversation).filter_by(id=conv_id).first()
        assert conv is not None
        assert conv.selected_symbol == "TCS"
        msgs = db.query(AssistantMessage).filter_by(conversation_id=conv_id).all()
        assert len(msgs) == 4


def test_cross_session_isolation_and_feedback(isolated_client):
    client, _, _ = isolated_client
    h_a = {"X-Assistant-Session": "session_owner_A"}
    h_b = {"X-Assistant-Session": "session_other_B"}

    r = client.post(
        "/api/assistant/chat",
        headers=h_a,
        json={"message": "Explain market cap", "stream": False},
    )
    assert r.status_code == 200
    conv_id = r.json()["conversation_id"]
    msg_id = r.json()["message"]["id"]

    # Owner A sees conversation and submits feedback
    assert len(client.get("/api/assistant/conversations", headers=h_a).json()) == 1
    assert client.get(f"/api/assistant/conversations/{conv_id}", headers=h_a).status_code == 200
    fb_ok = client.post(
        "/api/assistant/feedback",
        headers=h_a,
        json={"message_id": msg_id, "rating": "helpful"},
    )
    assert fb_ok.status_code == 200

    # User B cannot read, stream into, delete, or submit feedback on User A's data
    assert client.get("/api/assistant/conversations", headers=h_b).json() == []
    assert client.get(f"/api/assistant/conversations/{conv_id}", headers=h_b).status_code == 404
    assert (
        client.post(
            "/api/assistant/chat",
            headers=h_b,
            json={"conversation_id": conv_id, "message": "Hijack", "stream": True},
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/api/assistant/feedback",
            headers=h_b,
            json={"message_id": msg_id, "rating": "not_helpful"},
        ).status_code
        == 404
    )
    assert client.delete(f"/api/assistant/conversations/{conv_id}", headers=h_b).status_code == 404

    # Owner A deletes cleanly
    assert client.delete(f"/api/assistant/conversations/{conv_id}", headers=h_a).status_code == 200
    assert client.get(f"/api/assistant/conversations/{conv_id}", headers=h_a).status_code == 404


def test_error_handling_and_input_validation(isolated_client):
    client, provider, _ = isolated_client
    headers = {"X-Assistant-Session": "session_err_test"}

    # Invalid session token
    assert client.get("/api/assistant/conversations", headers={"X-Assistant-Session": "bad!"}).status_code == 400
    # Empty message
    assert client.post("/api/assistant/chat", headers=headers, json={"message": "   ", "stream": False}).status_code == 422

    # Unconfigured API key -> honest 503 (JSON) and event: error (SSE)
    provider._configured = False
    assert client.post("/api/assistant/chat", headers=headers, json={"message": "Hi", "stream": False}).status_code == 503

    with client.stream("POST", "/api/assistant/chat", headers=headers, json={"message": "Hi", "stream": True}) as resp:
        text = "".join(resp.iter_text())
    assert "event: error" in text
    assert '"unconfigured"' in text

    # Provider outage -> honest 502
    provider._configured = True
    provider._fail_error = LLMProviderError("upstream timeout")
    assert client.post("/api/assistant/chat", headers=headers, json={"message": "Hi", "stream": False}).status_code == 502


def test_existing_quantedge_endpoints_intact(isolated_client):
    client, _, _ = isolated_client
    assert client.get("/health").status_code == 200
    assert client.get("/api/stocks").status_code == 200
