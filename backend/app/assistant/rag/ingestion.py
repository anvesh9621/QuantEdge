"""Idempotent, version-controlled RAG document ingestion pipeline."""

from datetime import datetime
import hashlib
from pathlib import Path
from typing import Dict, List, Optional
from sqlalchemy.orm import Session

from app.assistant.llm.base import EmbeddingProvider
from app.assistant.rag.chunking import chunk_markdown
from app.assistant.rag.vector_store import get_vector_store
from app.database.models import AssistantDocument, AssistantDocumentChunk

KNOWLEDGE_DIR = Path(__file__).resolve().parents[1] / "knowledge"

DEFAULT_KNOWLEDGE_CATALOG: List[dict] = [
    {
        "filename": "01_quantedge_platform_guide.md",
        "slug": "quantedge_platform_guide",
        "title": "QuantEdge Platform & Prediction Pipeline Guide",
        "source_name": "QuantEdge Official Platform Documentation",
        "source_type": "internal_documentation",
        "category": "platform_help",
        "topics": ["QuantEdge", "Random Forest", "BUY/SELL/HOLD", "confidence", "risk"],
    },
    {
        "filename": "02_indian_market_basics.md",
        "slug": "indian_market_basics",
        "title": "Indian Stock Market Basics (NSE, BSE & NIFTY 50)",
        "source_name": "QuantEdge Financial Knowledge Base",
        "source_type": "financial_education",
        "category": "market_basics",
        "topics": ["NIFTY 50", "NSE", "BSE", "market hours", "investing", "trading"],
    },
    {
        "filename": "03_technical_indicators_guide.md",
        "slug": "technical_indicators_guide",
        "title": "Understanding Technical Indicators (RSI, SMA, MACD, ATR)",
        "source_name": "QuantEdge Financial Knowledge Base",
        "source_type": "financial_education",
        "category": "technical_analysis",
        "topics": ["RSI", "SMA", "EMA", "MACD", "Bollinger Bands", "ATR", "volatility"],
    },
    {
        "filename": "04_fundamental_ratios_and_risk.md",
        "slug": "fundamental_ratios_and_risk",
        "title": "Fundamental Ratios & Equity Risk Management",
        "source_name": "QuantEdge Financial Knowledge Base",
        "source_type": "financial_education",
        "category": "fundamental_analysis",
        "topics": ["market cap", "P/E ratio", "dividend yield", "52-week high/low", "stop-loss", "diversification"],
    },
]


def _sha256(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def ingest_document(
    db: Session,
    *,
    slug: str,
    title: str,
    content: str,
    source_name: str,
    category: str,
    source_type: str = "internal_documentation",
    source_url: Optional[str] = None,
    language: str = "en",
    access_scope: str = "public",
    owner_session_id: Optional[str] = None,
    topics: Optional[List[str]] = None,
    published_at: Optional[datetime] = None,
    embedding_provider: Optional[EmbeddingProvider] = None,
    force_reindex: bool = False,
) -> dict:
    """
    Ingest or update a document cleanly.
    - Returns status='unchanged' when active document has identical content_hash.
    - Supersedes prior active versions when content changes.
    """
    cleaned_content = content.strip()
    content_hash = _sha256(cleaned_content)

    active_docs = (
        db.query(AssistantDocument)
        .filter(AssistantDocument.slug == slug, AssistantDocument.status == "active")
        .all()
    )

    if not force_reindex and len(active_docs) == 1 and active_docs[0].content_hash == content_hash:
        return {
            "status": "unchanged",
            "document_id": active_docs[0].id,
            "slug": slug,
            "version": active_docs[0].version,
            "chunks": len(active_docs[0].chunks),
        }

    max_version = (
        db.query(AssistantDocument)
        .filter(AssistantDocument.slug == slug)
        .count()
    )
    next_version = max([d.version for d in active_docs], default=0) + 1
    if next_version <= max_version:
        next_version = max_version + 1

    for old in active_docs:
        old.status = "superseded"
        old.updated_at = datetime.utcnow()

    now = datetime.utcnow()
    doc = AssistantDocument(
        slug=slug,
        title=title.strip(),
        source_name=source_name.strip(),
        source_url=source_url,
        source_type=source_type,
        category=category,
        language=language,
        access_scope=access_scope,
        owner_session_id=owner_session_id,
        version=next_version,
        content_hash=content_hash,
        status="active",
        published_at=published_at,
        created_at=now,
        updated_at=now,
    )
    db.add(doc)
    db.flush()

    text_chunks = chunk_markdown(cleaned_content)
    embeddings: List[Optional[List[float]]] = [None] * len(text_chunks)
    emb_model: Optional[str] = None
    emb_dim: Optional[int] = None

    if embedding_provider is not None and embedding_provider.is_configured() and text_chunks:
        vectors = embedding_provider.embed_texts(
            [c.content for c in text_chunks],
            task_type="RETRIEVAL_DOCUMENT",
        )
        emb_model = embedding_provider.model_name
        emb_dim = embedding_provider.dimensions
        for idx, vec in enumerate(vectors):
            if idx < len(embeddings):
                embeddings[idx] = vec

    chunk_rows: List[AssistantDocumentChunk] = []
    for idx, tc in enumerate(text_chunks):
        vec = embeddings[idx]
        chunk_row = AssistantDocumentChunk(
            document_id=doc.id,
            chunk_index=tc.chunk_index,
            section_heading=tc.section_heading,
            content=tc.content,
            token_estimate=tc.token_estimate,
            embedding_json=vec,
            embedding_model=emb_model if vec else None,
            embedding_dim=len(vec) if vec else None,
            chunk_metadata={
                "document_id": doc.id,
                "title": doc.title,
                "source_name": doc.source_name,
                "source_url": doc.source_url,
                "source_type": doc.source_type,
                "category": doc.category,
                "topic": topics or [],
                "language": doc.language,
                "published_at": published_at.isoformat() + "Z" if published_at else None,
                "updated_at": now.isoformat() + "Z",
                "version": doc.version,
                "access_scope": doc.access_scope,
                "content_hash": doc.content_hash,
                "section_heading": tc.section_heading,
            },
            created_at=now,
        )
        db.add(chunk_row)
        chunk_rows.append(chunk_row)

    db.flush()
    if emb_dim and any(c.embedding_json for c in chunk_rows):
        store = get_vector_store(db)
        store.prepare_chunk_vectors(db, chunk_rows, emb_dim)

    db.commit()
    db.refresh(doc)
    return {
        "status": "ingested",
        "document_id": doc.id,
        "slug": doc.slug,
        "version": doc.version,
        "chunks": len(chunk_rows),
        "embedded": bool(emb_dim),
    }


def seed_default_knowledge(
    db: Session,
    *,
    embedding_provider: Optional[EmbeddingProvider] = None,
    force_reindex: bool = False,
) -> Dict[str, object]:
    results = []
    for entry in DEFAULT_KNOWLEDGE_CATALOG:
        path = KNOWLEDGE_DIR / entry["filename"]
        if not path.exists():
            results.append({"slug": entry["slug"], "status": "missing_file"})
            continue
        text = path.read_text(encoding="utf-8")
        res = ingest_document(
            db,
            slug=entry["slug"],
            title=entry["title"],
            content=text,
            source_name=entry["source_name"],
            source_type=entry["source_type"],
            category=entry["category"],
            topics=entry["topics"],
            embedding_provider=embedding_provider,
            force_reindex=force_reindex,
        )
        results.append(res)
    return {"documents": results}
