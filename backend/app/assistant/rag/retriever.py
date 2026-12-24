"""Hybrid knowledge retriever with confidence gating and citation formatting."""

from dataclasses import dataclass
from typing import List, Optional
from sqlalchemy.orm import Session

from app.assistant.llm.base import EmbeddingProvider
from app.assistant.rag.vector_store import get_vector_store

MIN_HYBRID_SCORE_SEMANTIC = 0.45
MIN_VECTOR_SCORE_NO_LEXICAL = 0.56
MIN_HYBRID_SCORE_LEXICAL = 0.20


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    document_id: str
    title: str
    source_name: str
    source_url: Optional[str]
    category: str
    section_heading: Optional[str]
    content: str
    score: float
    vector_score: float
    lexical_score: float
    version: int


@dataclass(frozen=True)
class RetrievalResult:
    chunks: List[RetrievedChunk]
    backend_used: str
    low_confidence: bool
    used_embeddings: bool


class HybridKnowledgeRetriever:
    def retrieve(
        self,
        db: Session,
        *,
        query: str,
        embedding_provider: Optional[EmbeddingProvider] = None,
        category: Optional[str] = None,
        language: str = "en",
        session_id: Optional[str] = None,
        top_k: int = 4,
    ) -> RetrievalResult:
        query_vec: Optional[List[float]] = None
        used_embeddings = False

        if embedding_provider is not None and embedding_provider.is_configured():
            try:
                query_vec = embedding_provider.embed_query(query)
                used_embeddings = bool(query_vec)
            except Exception:
                query_vec = None
                used_embeddings = False

        store = get_vector_store(db)
        candidates = store.search(
            db,
            query=query,
            query_embedding=query_vec,
            category=category,
            language=language,
            session_id=session_id,
            top_k=top_k,
        )

        threshold = MIN_HYBRID_SCORE_SEMANTIC if used_embeddings else MIN_HYBRID_SCORE_LEXICAL
        filtered = [
            c
            for c in candidates
            if c.hybrid_score >= threshold
            and (
                not used_embeddings
                or c.lexical_score > 0.0
                or c.vector_score >= MIN_VECTOR_SCORE_NO_LEXICAL
            )
        ]

        results = [
            RetrievedChunk(
                chunk_id=c.chunk.id,
                document_id=c.document.id,
                title=c.document.title,
                source_name=c.document.source_name,
                source_url=c.document.source_url,
                category=c.document.category,
                section_heading=c.chunk.section_heading,
                content=c.chunk.content,
                score=round(c.hybrid_score, 4),
                vector_score=round(c.vector_score, 4),
                lexical_score=round(c.lexical_score, 4),
                version=c.document.version,
            )
            for c in filtered
        ]

        return RetrievalResult(
            chunks=results,
            backend_used=store.backend_name,
            low_confidence=len(results) == 0,
            used_embeddings=used_embeddings,
        )
