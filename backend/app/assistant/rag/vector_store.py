"""Portable PostgreSQL hybrid vector + full-text storage (pgvector when available, JSONB+NumPy+FTS fallback)."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
import re
from typing import Dict, List, Optional

import numpy as np
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.database.models import AssistantDocument, AssistantDocumentChunk

_TOKEN_RE = re.compile(r"[a-z0-9_./-]+")
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "how", "why", "when",
    "where", "which", "who", "do", "does", "did", "can", "could", "should",
    "would", "in", "on", "at", "to", "for", "of", "and", "or", "with", "about",
    "explain", "tell", "me", "please", "between", "vs",
}
_PGVECTOR_CACHE: Dict[str, bool] = {}


@dataclass(frozen=True)
class StoredCandidate:
    chunk: AssistantDocumentChunk
    document: AssistantDocument
    vector_score: float
    lexical_score: float
    hybrid_score: float


def _tokenize_keywords(q: str) -> List[str]:
    tokens = _TOKEN_RE.findall(q.lower())
    filtered = [t for t in tokens if len(t) > 1 and t not in _STOPWORDS]
    return filtered or tokens


def _lexical_overlap_score(query_tokens: List[str], *, title: str, heading: str, content: str) -> float:
    if not query_tokens:
        return 0.0
    hay_content = content.lower()
    hay_title = f"{title} {heading}".lower()
    content_hits = sum(1 for tok in query_tokens if tok in hay_content)
    title_hits = sum(1 for tok in query_tokens if tok in hay_title)
    base = content_hits / len(query_tokens)
    title_boost = 0.25 * (title_hits / len(query_tokens))
    return min(1.0, base + title_boost)


def _cosine_similarity_batch(vectors: List[List[float]], query_vec: List[float]) -> List[float]:
    if not vectors or not query_vec:
        return [0.0] * len(vectors)
    q = np.asarray(query_vec, dtype=np.float32)
    q_norm = float(np.linalg.norm(q))
    if q_norm <= 0.0:
        return [0.0] * len(vectors)
    q = q / q_norm

    scores: List[float] = []
    for vec in vectors:
        if not vec or len(vec) != len(query_vec):
            scores.append(0.0)
            continue
        v = np.asarray(vec, dtype=np.float32)
        v_norm = float(np.linalg.norm(v))
        if v_norm <= 0.0:
            scores.append(0.0)
            continue
        sim = float(np.dot(v / v_norm, q))
        scores.append(max(0.0, min(1.0, sim)))
    return scores


class HybridVectorStore(ABC):
    """Identical retrieval/storage contract across pgvector and portable JSONB/NumPy+FTS."""

    backend_name: str

    @abstractmethod
    def prepare_chunk_vectors(self, db: Session, chunks: List[AssistantDocumentChunk], dimensions: int) -> None:
        """Persist any backend-specific vector representation after chunk rows are flushed."""

    @abstractmethod
    def search(
        self,
        db: Session,
        *,
        query: str,
        query_embedding: Optional[List[float]],
        category: Optional[str] = None,
        language: str = "en",
        session_id: Optional[str] = None,
        top_k: int = 4,
    ) -> List[StoredCandidate]:
        """Return candidate chunks ranked by hybrid semantic + lexical relevance."""


class PgVectorHybridStore(HybridVectorStore):
    """Native PostgreSQL pgvector (<=> cosine distance) + tsvector FTS implementation."""

    backend_name = "pgvector_hybrid"

    def prepare_chunk_vectors(self, db: Session, chunks: List[AssistantDocumentChunk], dimensions: int) -> None:
        if not chunks:
            return
        dim = int(dimensions)
        db.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        db.execute(
            text(
                f"ALTER TABLE assistant_document_chunks "
                f"ADD COLUMN IF NOT EXISTS embedding_vector vector({dim})"
            )
        )
        for ch in chunks:
            if not ch.embedding_json:
                continue
            vec_literal = "[" + ",".join(f"{float(x):.8f}" for x in ch.embedding_json) + "]"
            db.execute(
                text(
                    "UPDATE assistant_document_chunks "
                    "SET embedding_vector = CAST(:vec AS vector) "
                    "WHERE id = :cid"
                ),
                {"vec": vec_literal, "cid": ch.id},
            )

    def search(
        self,
        db: Session,
        *,
        query: str,
        query_embedding: Optional[List[float]],
        category: Optional[str] = None,
        language: str = "en",
        session_id: Optional[str] = None,
        top_k: int = 4,
    ) -> List[StoredCandidate]:
        col_exists = db.execute(
            text(
                "SELECT 1 FROM information_schema.columns "
                "WHERE table_name = 'assistant_document_chunks' AND column_name = 'embedding_vector'"
            )
        ).first()
        if not col_exists or not query_embedding:
            return PortableHybridStore().search(
                db,
                query=query,
                query_embedding=query_embedding,
                category=category,
                language=language,
                session_id=session_id,
                top_k=top_k,
            )

        vec_literal = "[" + ",".join(f"{float(x):.8f}" for x in query_embedding) + "]"
        filters = [
            "d.status = 'active'",
            "d.language = :language",
            "(d.access_scope = 'public' OR (:session_id IS NOT NULL AND d.owner_session_id = :session_id))",
        ]
        params: dict = {
            "q": query,
            "qvec": vec_literal,
            "language": language,
            "session_id": session_id,
            "limit": max(top_k * 3, 12),
        }
        if category:
            filters.append("d.category = :category")
            params["category"] = category

        where_sql = " AND ".join(filters)
        sql = text(
            f"""
            SELECT c.id,
                   CASE WHEN c.embedding_vector IS NOT NULL
                        THEN GREATEST(0.0, 1.0 - (c.embedding_vector <=> CAST(:qvec AS vector)))
                        ELSE 0.0 END AS vec_score,
                   ts_rank_cd(to_tsvector('english', c.content), plainto_tsquery('english', :q)) AS fts_score
            FROM assistant_document_chunks c
            JOIN assistant_documents d ON d.id = c.document_id
            WHERE {where_sql}
            ORDER BY (0.72 * CASE WHEN c.embedding_vector IS NOT NULL
                                   THEN GREATEST(0.0, 1.0 - (c.embedding_vector <=> CAST(:qvec AS vector)))
                                   ELSE 0.0 END
                      + 0.28 * LEAST(1.0, ts_rank_cd(to_tsvector('english', c.content), plainto_tsquery('english', :q)))) DESC
            LIMIT :limit
            """
        )
        rows = db.execute(sql, params).fetchall()
        if not rows:
            return []

        ids = [r[0] for r in rows]
        vec_map = {r[0]: float(r[1] or 0.0) for r in rows}
        fts_map = {r[0]: float(r[2] or 0.0) for r in rows}
        chunks = (
            db.query(AssistantDocumentChunk, AssistantDocument)
            .join(AssistantDocument, AssistantDocumentChunk.document_id == AssistantDocument.id)
            .filter(AssistantDocumentChunk.id.in_(ids))
            .all()
        )
        q_tokens = _tokenize_keywords(query)
        candidates: List[StoredCandidate] = []
        for ch, doc in chunks:
            v_score = vec_map.get(ch.id, 0.0)
            fts_norm = min(1.0, math.sqrt(max(0.0, fts_map.get(ch.id, 0.0))))
            tok_score = _lexical_overlap_score(
                q_tokens,
                title=doc.title or "",
                heading=ch.section_heading or "",
                content=ch.content,
            )
            lex = min(1.0, 0.5 * fts_norm + 0.5 * tok_score)
            hybrid = 0.72 * v_score + 0.28 * lex
            candidates.append(
                StoredCandidate(
                    chunk=ch,
                    document=doc,
                    vector_score=v_score,
                    lexical_score=lex,
                    hybrid_score=hybrid,
                )
            )
        candidates.sort(key=lambda c: c.hybrid_score, reverse=True)
        return candidates[:top_k]


class PortableHybridStore(HybridVectorStore):
    """Portable JSONB/JSON + NumPy cosine similarity + PostgreSQL FTS / SQLite lexical fallback."""

    backend_name = "portable_numpy_fts_hybrid"

    def prepare_chunk_vectors(self, db: Session, chunks: List[AssistantDocumentChunk], dimensions: int) -> None:
        del db, chunks, dimensions  # Already persisted on AssistantDocumentChunk.embedding_json

    def search(
        self,
        db: Session,
        *,
        query: str,
        query_embedding: Optional[List[float]],
        category: Optional[str] = None,
        language: str = "en",
        session_id: Optional[str] = None,
        top_k: int = 4,
    ) -> List[StoredCandidate]:
        base_q = (
            db.query(AssistantDocumentChunk, AssistantDocument)
            .join(AssistantDocument, AssistantDocumentChunk.document_id == AssistantDocument.id)
            .filter(
                AssistantDocument.status == "active",
                AssistantDocument.language == language,
            )
        )
        if session_id:
            base_q = base_q.filter(
                (AssistantDocument.access_scope == "public")
                | (AssistantDocument.owner_session_id == session_id)
            )
        else:
            base_q = base_q.filter(AssistantDocument.access_scope == "public")

        if category:
            base_q = base_q.filter(AssistantDocument.category == category)

        pairs = base_q.all()
        if not pairs:
            return []

        fts_scores: Dict[str, float] = {}
        if db.bind is not None and db.bind.dialect.name == "postgresql":
            chunk_ids = [ch.id for ch, _ in pairs]
            if chunk_ids:
                fts_rows = db.execute(
                    text(
                        "SELECT id, ts_rank_cd(to_tsvector('english', content), plainto_tsquery('english', :q)) "
                        "FROM assistant_document_chunks WHERE id = ANY(:ids)"
                    ),
                    {"q": query, "ids": chunk_ids},
                ).fetchall()
                fts_scores = {r[0]: float(r[1] or 0.0) for r in fts_rows}

        vec_scores = (
            _cosine_similarity_batch([ch.embedding_json or [] for ch, _ in pairs], query_embedding)
            if query_embedding
            else [0.0] * len(pairs)
        )
        q_tokens = _tokenize_keywords(query)

        candidates: List[StoredCandidate] = []
        for idx, (ch, doc) in enumerate(pairs):
            v_score = vec_scores[idx]
            tok_score = _lexical_overlap_score(
                q_tokens,
                title=doc.title or "",
                heading=ch.section_heading or "",
                content=ch.content,
            )
            if fts_scores:
                fts_norm = min(1.0, math.sqrt(max(0.0, fts_scores.get(ch.id, 0.0))))
                lex = min(1.0, 0.5 * fts_norm + 0.5 * tok_score)
            else:
                lex = tok_score

            hybrid = (0.72 * v_score + 0.28 * lex) if query_embedding else lex
            candidates.append(
                StoredCandidate(
                    chunk=ch,
                    document=doc,
                    vector_score=v_score,
                    lexical_score=lex,
                    hybrid_score=hybrid,
                )
            )

        candidates.sort(key=lambda c: c.hybrid_score, reverse=True)
        return candidates[:top_k]


def detect_pgvector_support(db: Session) -> bool:
    """Return True if connected DB is PostgreSQL with usable pgvector extension."""
    if db.bind is None or db.bind.dialect.name != "postgresql":
        return False
    cache_key = str(db.bind.url)
    if cache_key in _PGVECTOR_CACHE:
        return _PGVECTOR_CACHE[cache_key]

    supported = False
    try:
        avail = db.execute(
            text("SELECT 1 FROM pg_available_extensions WHERE name = 'vector'")
        ).first()
        if avail is not None:
            installed = db.execute(
                text("SELECT 1 FROM pg_extension WHERE extname = 'vector'")
            ).first()
            if installed is not None:
                supported = True
            else:
                try:
                    db.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
                    db.commit()
                    supported = True
                except Exception:
                    db.rollback()
                    supported = False
    except Exception:
        supported = False

    _PGVECTOR_CACHE[cache_key] = supported
    return supported


def get_vector_store(db: Session, *, force_portable: bool = False) -> HybridVectorStore:
    if not force_portable and detect_pgvector_support(db):
        return PgVectorHybridStore()
    return PortableHybridStore()
