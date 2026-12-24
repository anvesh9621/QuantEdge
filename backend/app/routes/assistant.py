"""FastAPI routes for Ask QuantEdge (Phase 1 — Foundation)."""

from collections import deque
import os
import re
import time
from typing import Deque, Dict, List
from fastapi import APIRouter, Depends, Header, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.assistant.llm import (
    EmbeddingProvider,
    LLMConfigurationError,
    LLMProvider,
    LLMProviderError,
    get_embedding_provider,
    get_llm_provider,
)
from app.assistant.rag.vector_store import get_vector_store
from app.assistant.services.conversation_service import (
    ASSISTANT_DISCLAIMER,
    ConversationNotFoundError,
    MessageNotFoundError,
    PHASE_LABEL,
    _prepare_turn,
    create_feedback,
    delete_conversation,
    generate_chat_reply,
    get_owned_conversation,
    list_conversations,
    stream_chat_reply,
)
from app.assistant.services.policy_validator import redact_secrets
from app.assistant.tools.registry import ToolRegistry, get_default_tool_registry
from app.database.db import get_db
from app.database.models import AssistantDocument
from app.schemas.assistant import (
    AnswerSection,
    AssistantHealthResponse,
    ChatRequest,
    ChatResponse,
    ConversationDetail,
    ConversationSummary,
    FeedbackRequest,
    FeedbackResponse,
    KeyFact,
    MessageOut,
    SourceCitation,
    ToolTrace,
)

router = APIRouter()
_SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
_SESSION_RATE_BUCKETS: Dict[str, Deque[float]] = {}
_RATE_WINDOW_SECONDS = 60.0


def enforce_chat_rate_limit(session_id: str) -> None:
    limit_raw = os.getenv("ASSISTANT_RATE_LIMIT_PER_MIN", "30").strip()
    try:
        limit = int(limit_raw)
    except ValueError:
        limit = 30
    if limit <= 0:
        return
    now = time.monotonic()
    bucket = _SESSION_RATE_BUCKETS.setdefault(session_id, deque())
    while bucket and (now - bucket[0]) > _RATE_WINDOW_SECONDS:
        bucket.popleft()
    if len(bucket) >= limit:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded ({limit} requests/min per session). Please wait a moment and retry.",
        )
    bucket.append(now)


def require_session_id(
    x_assistant_session: str = Header(..., alias="X-Assistant-Session"),
) -> str:
    cleaned = x_assistant_session.strip()
    if not _SESSION_RE.match(cleaned):
        raise HTTPException(
            status_code=400,
            detail="Invalid X-Assistant-Session header; must be 8-64 URL-safe characters.",
        )
    return cleaned


@router.get("/health", response_model=AssistantHealthResponse)
def assistant_health(
    db: Session = Depends(get_db),
    llm: LLMProvider = Depends(get_llm_provider),
    emb: EmbeddingProvider = Depends(get_embedding_provider),
    tool_registry: ToolRegistry = Depends(get_default_tool_registry),
):
    configured = llm.is_configured()
    detail = None if configured else "GEMINI_API_KEY (or configured provider API key) is missing."
    store = get_vector_store(db)
    doc_count = db.query(AssistantDocument).filter(AssistantDocument.status == "active").count()
    return AssistantHealthResponse(
        status="configured" if configured else "unconfigured",
        provider=llm.provider_name,
        model=llm.model_name,
        embedding_provider=emb.provider_name,
        embedding_model=emb.model_name,
        phase=PHASE_LABEL,
        retrieval_backend=store.backend_name,
        knowledge_documents=doc_count,
        registered_tools=[t.name for t in tool_registry.list_specs()],
        detail=detail,
    )


@router.post("/chat")
def assistant_chat(
    request: ChatRequest,
    session_id: str = Depends(require_session_id),
    db: Session = Depends(get_db),
    llm: LLMProvider = Depends(get_llm_provider),
    emb: EmbeddingProvider = Depends(get_embedding_provider),
    tool_registry: ToolRegistry = Depends(get_default_tool_registry),
):
    enforce_chat_rate_limit(session_id)
    if request.stream:
        try:
            prepared = _prepare_turn(db, request, session_id)
        except ConversationNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return StreamingResponse(
            stream_chat_reply(
                db,
                request=request,
                session_id=session_id,
                llm_provider=llm,
                embedding_provider=emb,
                tool_registry=tool_registry,
                prepared=prepared,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    try:
        conv, assistant_msg = generate_chat_reply(
            db,
            request=request,
            session_id=session_id,
            llm_provider=llm,
            embedding_provider=emb,
            tool_registry=tool_registry,
        )
    except ConversationNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=503, detail=redact_secrets(str(exc))) from exc
    except LLMProviderError as exc:
        raise HTTPException(status_code=502, detail=redact_secrets(str(exc))) from exc

    sources = [SourceCitation.model_validate(s) for s in (assistant_msg.sources or [])]
    sc = assistant_msg.structured_content or {}
    traces = [ToolTrace.model_validate(t) for t in (sc.get("tool_traces") or [])]
    facts = [KeyFact.model_validate(f) for f in (sc.get("key_facts") or [])]
    sections = [AnswerSection.model_validate(sec) for sec in (sc.get("sections") or [])]
    warnings = list(sc.get("warnings") or [])
    return ChatResponse(
        conversation_id=conv.id,
        message=MessageOut.model_validate(assistant_msg),
        intent=sc.get("intent"),
        sections=sections,
        sources=sources,
        tool_traces=traces,
        key_facts=facts,
        analysis_steps=list(sc.get("analysis_steps") or []),
        comparison_rows=list(sc.get("comparison_rows") or []),
        follow_up_prompts=list(sc.get("follow_up_prompts") or []),
        warnings=warnings,
        disclaimer=ASSISTANT_DISCLAIMER,
    )


@router.get("/conversations", response_model=List[ConversationSummary])
def get_conversations(
    session_id: str = Depends(require_session_id),
    db: Session = Depends(get_db),
):
    return list_conversations(db, session_id=session_id)


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail)
def get_conversation_detail(
    conversation_id: str,
    session_id: str = Depends(require_session_id),
    db: Session = Depends(get_db),
):
    try:
        conv = get_owned_conversation(db, conversation_id, session_id)
    except ConversationNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return conv


@router.delete("/conversations/{conversation_id}")
def remove_conversation(
    conversation_id: str,
    session_id: str = Depends(require_session_id),
    db: Session = Depends(get_db),
):
    try:
        delete_conversation(db, conversation_id, session_id)
    except ConversationNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"status": "deleted", "conversation_id": conversation_id}


@router.post("/feedback", response_model=FeedbackResponse)
def submit_feedback(
    payload: FeedbackRequest,
    session_id: str = Depends(require_session_id),
    db: Session = Depends(get_db),
):
    try:
        return create_feedback(
            db,
            message_id=payload.message_id,
            session_id=session_id,
            rating=payload.rating,
            comment=payload.comment,
        )
    except MessageNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
