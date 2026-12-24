"""Phase 2 tests: RAG chunking, portable hybrid retriever, versioning, isolation, citations, and admin auth."""

import math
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
    LLMMessage,
    LLMProvider,
    LLMResponse,
    LLMStreamChunk,
)
from app.assistant.llm.factory import get_embedding_provider, get_llm_provider  # noqa: E402
from app.assistant.rag.chunking import chunk_markdown  # noqa: E402
from app.assistant.rag.ingestion import ingest_document, seed_default_knowledge  # noqa: E402
from app.assistant.rag.retriever import HybridKnowledgeRetriever  # noqa: E402
from app.assistant.rag.vector_store import (  # noqa: E402
    HybridVectorStore,
    PgVectorHybridStore,
    PortableHybridStore,
)
from app.database.db import Base, get_db  # noqa: E402
from app.database.models import AssistantDocument  # noqa: E402
from app.main import app  # noqa: E402


class DeterministicEmbeddingProvider(EmbeddingProvider):
    """Keyword-topic deterministic embedding model for repeatable semantic + hybrid tests."""

    provider_name = "mock-emb"
    model_name = "mock-embedding-001"
    dimensions = 8

    _TOPICS = (
        ("rsi", "relative strength index", "overbought", "oversold"),
        ("sma", "ema", "moving average", "crossover"),
        ("macd", "convergence", "divergence", "histogram"),
        ("confidence", "buy", "sell", "hold", "quantedge", "signal", "score"),
        ("nifty", "nse", "bse", "index", "exchange"),
        ("p/e", "pe ratio", "market cap", "dividend", "valuation"),
        ("volatility", "atr", "bollinger", "risk", "stop-loss"),
        ("private_secret", "internal_alpha_note", "restricted"),
    )

    def is_configured(self) -> bool:
        return True

    def embed_texts(self, texts: List[str], *, task_type: str = "RETRIEVAL_DOCUMENT") -> List[List[float]]:
        del task_type
        vectors: List[List[float]] = []
        for text in texts:
            low = text.lower()
            raw = [
                float(sum(1 for kw in group if kw in low))
                for group in self._TOPICS
            ]
            # Orthogonal residual dimension for out-of-domain queries
            raw.append(1.0 if sum(raw) == 0.0 else 0.0)
            norm = math.sqrt(sum(v * v for v in raw)) or 1.0
            vectors.append([v / norm for v in raw])
        return vectors


class MockRAGLLMProvider(LLMProvider):
    provider_name = "mock"
    model_name = "mock-gemini"

    def __init__(self) -> None:
        self.last_system_prompt = ""

    def is_configured(self) -> bool:
        return True

    def generate(
        self,
        *,
        system_prompt: str,
        messages: List[LLMMessage],
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
    ) -> LLMResponse:
        del messages, temperature, max_output_tokens
        self.last_system_prompt = system_prompt
        return LLMResponse(
            text="Grounded explanation based on retrieved documentation.",
            model_name=self.model_name,
        )

    def stream(
        self,
        *,
        system_prompt: str,
        messages: List[LLMMessage],
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
    ) -> Iterator[LLMStreamChunk]:
        del messages, temperature, max_output_tokens
        self.last_system_prompt = system_prompt
        yield LLMStreamChunk(text="Grounded ", done=False, model_name=self.model_name)
        yield LLMStreamChunk(text="answer.", done=False, model_name=self.model_name)
        yield LLMStreamChunk(text="", done=True, model_name=self.model_name)


@pytest.fixture()
def rag_env(tmp_path):
    db_path = tmp_path / "assistant_phase2.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    mock_llm = MockRAGLLMProvider()
    mock_emb = DeterministicEmbeddingProvider()
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_llm_provider] = lambda: mock_llm
    app.dependency_overrides[get_embedding_provider] = lambda: mock_emb

    with TestClient(app) as client:
        yield client, TestingSession, mock_llm, mock_emb

    app.dependency_overrides.clear()
    engine.dispose()


def test_alembic_rag_migration_tables(tmp_path):
    db_file = tmp_path / "rag_alembic.db"
    cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_DIR / "alembic"))
    cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_file}")

    command.upgrade(cfg, "head")
    eng = create_engine(f"sqlite:///{db_file}")
    tables = set(inspect(eng).get_table_names())
    assert {"assistant_documents", "assistant_document_chunks"}.issubset(tables)

    command.downgrade(cfg, "20261224_01")
    tables_mid = set(inspect(eng).get_table_names())
    assert "assistant_documents" not in tables_mid
    assert "assistant_conversations" in tables_mid

    command.upgrade(cfg, "head")
    eng.dispose()


def test_chunk_markdown_preserves_headings_and_splits_oversized_sections():
    long_paras = "\n\n".join([f"Paragraph {i}: " + ("word " * 180) for i in range(6)])
    md = f"# Top Guide\n\n## Short Section\nRSI is momentum.\n\n## Long Section\n{long_paras}"
    chunks = chunk_markdown(md, target_tokens=550, max_tokens=800, overlap_tokens=80)
    assert len(chunks) >= 2
    assert any(c.section_heading == "Short Section" for c in chunks)
    assert any(c.section_heading == "Long Section" for c in chunks)


def test_vector_store_interfaces_identical():
    assert issubclass(PgVectorHybridStore, HybridVectorStore)
    assert issubclass(PortableHybridStore, HybridVectorStore)


def test_seed_idempotency_versioning_and_retrieval(rag_env):
    _, SessionCls, _, mock_emb = rag_env
    retriever = HybridKnowledgeRetriever()

    with SessionCls() as db:
        first = seed_default_knowledge(db, embedding_provider=mock_emb)
        assert all(item["status"] == "ingested" for item in first["documents"])

        second = seed_default_knowledge(db, embedding_provider=mock_emb)
        assert all(item["status"] == "unchanged" for item in second["documents"])

        res_rsi = retriever.retrieve(db, query="What is RSI?", embedding_provider=mock_emb)
        assert not res_rsi.low_confidence
        assert any("RSI" in c.content for c in res_rsi.chunks)

        res_ma = retriever.retrieve(db, query="Explain moving averages SMA EMA", embedding_provider=mock_emb)
        assert not res_ma.low_confidence
        assert any("Moving Average" in c.content or "SMA" in c.content for c in res_ma.chunks)

        res_conf = retriever.retrieve(
            db, query="What does confidence score mean in QuantEdge?", embedding_provider=mock_emb
        )
        assert not res_conf.low_confidence
        assert any("heuristic" in c.content.lower() for c in res_conf.chunks)

        res_irrelevant = retriever.retrieve(
            db, query="aerospace rocket engine propellant mixture", embedding_provider=mock_emb
        )
        assert res_irrelevant.low_confidence
        assert res_irrelevant.chunks == []


def test_outdated_version_superseded_and_private_doc_isolation(rag_env):
    _, SessionCls, _, mock_emb = rag_env
    retriever = HybridKnowledgeRetriever()

    with SessionCls() as db:
        v1 = ingest_document(
            db,
            slug="custom_policy",
            title="Custom Policy",
            content="## Policy\nOLD_DEPRECATED_RULE_XYZ applies here.",
            source_name="Internal Test",
            category="platform_help",
            embedding_provider=mock_emb,
        )
        assert v1["version"] == 1

        v2 = ingest_document(
            db,
            slug="custom_policy",
            title="Custom Policy",
            content="## Policy\nNEW_ACTIVE_RULE_ABC replaces everything.",
            source_name="Internal Test",
            category="platform_help",
            embedding_provider=mock_emb,
        )
        assert v2["version"] == 2

        res = retriever.retrieve(db, query="OLD_DEPRECATED_RULE_XYZ", embedding_provider=mock_emb)
        assert all("OLD_DEPRECATED_RULE_XYZ" not in c.content for c in res.chunks)

        # Private document belonging to session_A must NEVER leak to session_B
        ingest_document(
            db,
            slug="secret_alpha_user_a",
            title="User A Private Note",
            content="## Secret\nprivate_secret internal_alpha_note restricted alpha formula.",
            source_name="Private",
            category="technical_analysis",
            access_scope="private",
            owner_session_id="session_A",
            embedding_provider=mock_emb,
        )

        res_b = retriever.retrieve(
            db,
            query="private_secret internal_alpha_note restricted",
            embedding_provider=mock_emb,
            session_id="session_B",
        )
        assert all("internal_alpha_note" not in c.content for c in res_b.chunks)

        res_a = retriever.retrieve(
            db,
            query="private_secret internal_alpha_note restricted",
            embedding_provider=mock_emb,
            session_id="session_A",
        )
        assert any("internal_alpha_note" in c.content for c in res_a.chunks)


def test_chat_emits_real_citations_and_admin_endpoints_require_key(rag_env, monkeypatch):
    client, SessionCls, mock_llm, mock_emb = rag_env

    # Admin routes fail-closed when ASSISTANT_ADMIN_KEY is unset
    monkeypatch.delenv("ASSISTANT_ADMIN_KEY", raising=False)
    assert client.get("/api/assistant/knowledge/documents", headers={"X-Admin-Key": "anything"}).status_code == 503

    monkeypatch.setenv("ASSISTANT_ADMIN_KEY", "super-secret-admin-key")
    assert client.get("/api/assistant/knowledge/documents", headers={"X-Admin-Key": "wrong"}).status_code == 403

    seed_resp = client.post(
        "/api/assistant/knowledge/seed",
        headers={"X-Admin-Key": "super-secret-admin-key"},
    )
    assert seed_resp.status_code == 200

    list_resp = client.get(
        "/api/assistant/knowledge/documents",
        headers={"X-Admin-Key": "super-secret-admin-key"},
    )
    assert list_resp.status_code == 200
    docs = list_resp.json()
    assert len(docs) == 4
    valid_doc_ids = {d["id"] for d in docs}

    # JSON chat includes grounded citations resolving to stored assistant_documents
    r_chat = client.post(
        "/api/assistant/chat",
        headers={"X-Assistant-Session": "session_rag_chat_1"},
        json={"message": "What is RSI and overbought threshold?", "stream": False},
    )
    assert r_chat.status_code == 200
    data = r_chat.json()
    assert len(data["sources"]) >= 1
    assert all(src["document_id"] in valid_doc_ids for src in data["sources"])
    assert "<retrieved_reference_material>" in mock_llm.last_system_prompt

    # Streaming chat emits populated sources event
    with client.stream(
        "POST",
        "/api/assistant/chat",
        headers={"X-Assistant-Session": "session_rag_chat_1"},
        json={"message": "Explain QuantEdge BUY SELL HOLD signal", "stream": True},
    ) as resp:
        assert resp.status_code == 200
        raw_stream = "".join(resp.iter_text())
    assert "event: sources" in raw_stream
    assert "QuantEdge Platform" in raw_stream

    # Delete a document and confirm health/list reflects active docs
    target_id = docs[0]["id"]
    assert (
        client.delete(
            f"/api/assistant/knowledge/documents/{target_id}",
            headers={"X-Admin-Key": "super-secret-admin-key"},
        ).status_code
        == 200
    )
    with SessionCls() as db:
        row = db.query(AssistantDocument).filter_by(id=target_id).first()
        assert row.status == "deleted"
