"""Admin-protected knowledge base ingestion & management endpoints."""

import hmac
import os
from typing import List
from fastapi import APIRouter, Depends, Header, HTTPException
from sqlalchemy.orm import Session

from app.assistant.llm import EmbeddingProvider, get_embedding_provider
from app.assistant.rag.ingestion import ingest_document, seed_default_knowledge
from app.database.db import get_db
from app.database.models import AssistantDocument, AssistantDocumentChunk
from app.schemas.assistant import KnowledgeDocumentIn, KnowledgeDocumentOut

router = APIRouter()
_DISALLOWED_ADMIN_DEFAULTS = {"", "change_me_for_admin_endpoints"}


def require_admin_key(x_admin_key: str = Header(..., alias="X-Admin-Key")) -> str:
    expected = (os.getenv("ASSISTANT_ADMIN_KEY") or "").strip()
    if expected in _DISALLOWED_ADMIN_DEFAULTS:
        raise HTTPException(
            status_code=503,
            detail="ASSISTANT_ADMIN_KEY is not configured; knowledge admin endpoints are disabled.",
        )
    if not hmac.compare_digest(x_admin_key.strip(), expected):
        raise HTTPException(status_code=403, detail="Invalid admin key.")
    return expected


@router.get("/documents", response_model=List[KnowledgeDocumentOut])
def list_knowledge_documents(
    _admin: str = Depends(require_admin_key),
    db: Session = Depends(get_db),
):
    docs = (
        db.query(AssistantDocument)
        .filter(AssistantDocument.status != "deleted")
        .order_by(AssistantDocument.slug.asc(), AssistantDocument.version.desc())
        .all()
    )
    results = []
    for doc in docs:
        chunk_count = (
            db.query(AssistantDocumentChunk)
            .filter(AssistantDocumentChunk.document_id == doc.id)
            .count()
        )
        out = KnowledgeDocumentOut.model_validate(doc)
        out.chunk_count = chunk_count
        results.append(out)
    return results


@router.post("/documents")
def upload_knowledge_document(
    payload: KnowledgeDocumentIn,
    _admin: str = Depends(require_admin_key),
    db: Session = Depends(get_db),
    emb: EmbeddingProvider = Depends(get_embedding_provider),
):
    return ingest_document(
        db,
        slug=payload.slug,
        title=payload.title,
        content=payload.content,
        source_name=payload.source_name,
        source_url=payload.source_url,
        source_type=payload.source_type,
        category=payload.category,
        language=payload.language,
        access_scope=payload.access_scope,
        topics=payload.topics,
        embedding_provider=emb,
    )


@router.post("/documents/{doc_id}/reindex")
def reindex_knowledge_document(
    doc_id: str,
    _admin: str = Depends(require_admin_key),
    db: Session = Depends(get_db),
    emb: EmbeddingProvider = Depends(get_embedding_provider),
):
    doc = db.query(AssistantDocument).filter(AssistantDocument.id == doc_id).first()
    if not doc or doc.status == "deleted":
        raise HTTPException(status_code=404, detail="Document not found.")

    chunks = (
        db.query(AssistantDocumentChunk)
        .filter(AssistantDocumentChunk.document_id == doc.id)
        .order_by(AssistantDocumentChunk.chunk_index.asc())
        .all()
    )
    full_text = "\n\n".join(c.content for c in chunks)
    return ingest_document(
        db,
        slug=doc.slug,
        title=doc.title,
        content=full_text,
        source_name=doc.source_name,
        source_url=doc.source_url,
        source_type=doc.source_type,
        category=doc.category,
        language=doc.language,
        access_scope=doc.access_scope,
        owner_session_id=doc.owner_session_id,
        embedding_provider=emb,
        force_reindex=True,
    )


@router.delete("/documents/{doc_id}")
def delete_knowledge_document(
    doc_id: str,
    _admin: str = Depends(require_admin_key),
    db: Session = Depends(get_db),
):
    doc = db.query(AssistantDocument).filter(AssistantDocument.id == doc_id).first()
    if not doc or doc.status == "deleted":
        raise HTTPException(status_code=404, detail="Document not found.")
    doc.status = "deleted"
    db.commit()
    return {"status": "deleted", "document_id": doc_id}


@router.post("/seed")
def seed_builtin_knowledge(
    force_reindex: bool = False,
    _admin: str = Depends(require_admin_key),
    db: Session = Depends(get_db),
    emb: EmbeddingProvider = Depends(get_embedding_provider),
):
    return seed_default_knowledge(db, embedding_provider=emb, force_reindex=force_reindex)
