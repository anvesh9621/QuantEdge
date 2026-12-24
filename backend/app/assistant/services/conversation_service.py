"""Conversation persistence, ownership enforcement, and Phase 1 LLM orchestration."""

import json
import logging
from datetime import datetime
from typing import Iterator, List, Optional, Tuple
from sqlalchemy.orm import Session

from app.assistant.llm.base import (
    LLMConfigurationError,
    LLMMessage,
    LLMProvider,
    LLMProviderError,
)
from app.assistant.prompts import PROMPT_VERSION, load_system_prompt
from app.database.models import (
    AssistantConversation,
    AssistantFeedback,
    AssistantMessage,
)
from app.schemas.assistant import AssistantContext, ChatRequest

logger = logging.getLogger(__name__)

MAX_HISTORY_MESSAGES = 16
PHASE1_DISCLAIMER = "Educational information; not investment advice or a guaranteed outcome."
PHASE1_WARNINGS = [
    "Phase 1 foundation mode: live stock prices, chart analytics, ML predictions, and RAG documents connect in Phases 2-3."
]


class ConversationNotFoundError(LookupError):
    """Raised when a conversation does not exist or is not owned by the caller."""


class MessageNotFoundError(LookupError):
    """Raised when a message does not exist or is not owned by the caller."""


def _make_title(text: str) -> str:
    collapsed = " ".join(text.strip().split())
    return collapsed[:77] + "..." if len(collapsed) > 80 else collapsed


def _format_sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _build_system_prompt_with_context(context: AssistantContext) -> str:
    base = load_system_prompt()
    ctx_parts = [f"page={context.page}"]
    if context.selected_symbol:
        ctx_parts.append(f"selected_symbol={context.selected_symbol}")
    if context.chart_range:
        ctx_parts.append(f"chart_range={context.chart_range}")
    if context.chart_type:
        ctx_parts.append(f"chart_type={context.chart_type}")
    return (
        f"{base}\n\n"
        f"CURRENT UI CONTEXT (unverified browser state; do NOT claim live values from this):\n"
        f"{', '.join(ctx_parts)}"
    )


def get_owned_conversation(
    db: Session, conversation_id: str, session_id: str
) -> AssistantConversation:
    conv = (
        db.query(AssistantConversation)
        .filter(
            AssistantConversation.id == conversation_id,
            AssistantConversation.session_id == session_id,
        )
        .first()
    )
    if conv is None:
        raise ConversationNotFoundError("Conversation not found.")
    return conv


def list_conversations(
    db: Session, session_id: str, limit: int = 30
) -> List[AssistantConversation]:
    return (
        db.query(AssistantConversation)
        .filter(AssistantConversation.session_id == session_id)
        .order_by(AssistantConversation.updated_at.desc())
        .limit(limit)
        .all()
    )


def delete_conversation(db: Session, conversation_id: str, session_id: str) -> None:
    conv = get_owned_conversation(db, conversation_id, session_id)
    db.delete(conv)
    db.commit()


def create_feedback(
    db: Session,
    *,
    message_id: str,
    session_id: str,
    rating: str,
    comment: Optional[str] = None,
) -> AssistantFeedback:
    msg = (
        db.query(AssistantMessage)
        .join(
            AssistantConversation,
            AssistantMessage.conversation_id == AssistantConversation.id,
        )
        .filter(
            AssistantMessage.id == message_id,
            AssistantConversation.session_id == session_id,
        )
        .first()
    )
    if msg is None:
        raise MessageNotFoundError("Message not found.")

    fb = AssistantFeedback(
        message_id=msg.id,
        session_id=session_id,
        rating=rating,
        comment=comment.strip() if comment else None,
    )
    db.add(fb)
    db.commit()
    db.refresh(fb)
    return fb


def _prepare_turn(
    db: Session, request: ChatRequest, session_id: str
) -> Tuple[AssistantConversation, List[LLMMessage]]:
    if request.conversation_id:
        conv = get_owned_conversation(db, request.conversation_id, session_id)
        if request.context.selected_symbol:
            conv.selected_symbol = request.context.selected_symbol
    else:
        conv = AssistantConversation(
            session_id=session_id,
            title=_make_title(request.message),
            selected_symbol=request.context.selected_symbol,
        )
        db.add(conv)
        db.flush()

    user_msg = AssistantMessage(
        conversation_id=conv.id,
        role="user",
        content=request.message,
        prompt_version=PROMPT_VERSION,
    )
    db.add(user_msg)
    conv.updated_at = datetime.utcnow()
    db.commit()
    db.refresh(conv)

    recent_rows = (
        db.query(AssistantMessage)
        .filter(
            AssistantMessage.conversation_id == conv.id,
            AssistantMessage.role.in_(["user", "assistant"]),
        )
        .order_by(AssistantMessage.created_at.desc())
        .limit(MAX_HISTORY_MESSAGES)
        .all()
    )
    recent_rows.reverse()
    llm_messages = [LLMMessage(role=m.role, content=m.content) for m in recent_rows]
    return conv, llm_messages


def generate_chat_reply(
    db: Session,
    *,
    request: ChatRequest,
    session_id: str,
    llm_provider: LLMProvider,
) -> Tuple[AssistantConversation, AssistantMessage]:
    conv, llm_messages = _prepare_turn(db, request, session_id)
    system_prompt = _build_system_prompt_with_context(request.context)

    response = llm_provider.generate(
        system_prompt=system_prompt,
        messages=llm_messages,
    )

    assistant_msg = AssistantMessage(
        conversation_id=conv.id,
        role="assistant",
        content=response.text,
        structured_content={
            "warnings": PHASE1_WARNINGS,
            "disclaimer": PHASE1_DISCLAIMER,
        },
        sources=[],
        tool_metadata={
            "phase": "phase1_foundation",
            "provider": llm_provider.provider_name,
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
        },
        model_name=response.model_name,
        prompt_version=PROMPT_VERSION,
    )
    db.add(assistant_msg)
    conv.updated_at = datetime.utcnow()
    db.commit()
    db.refresh(assistant_msg)
    return conv, assistant_msg


def stream_chat_reply(
    db: Session,
    *,
    request: ChatRequest,
    session_id: str,
    llm_provider: LLMProvider,
    prepared: Optional[Tuple[AssistantConversation, List[LLMMessage]]] = None,
) -> Iterator[str]:
    conv, llm_messages = prepared if prepared is not None else _prepare_turn(db, request, session_id)
    system_prompt = _build_system_prompt_with_context(request.context)

    yield _format_sse(
        "message_start",
        {
            "conversation_id": conv.id,
            "selected_symbol": conv.selected_symbol,
            "phase": "phase1_foundation",
        },
    )

    parts: List[str] = []
    prompt_tokens = None
    completion_tokens = None
    model_name = llm_provider.model_name

    try:
        for chunk in llm_provider.stream(
            system_prompt=system_prompt,
            messages=llm_messages,
        ):
            if chunk.text:
                parts.append(chunk.text)
                yield _format_sse("content_delta", {"text": chunk.text})
            if chunk.done:
                model_name = chunk.model_name or model_name
                prompt_tokens = chunk.prompt_tokens
                completion_tokens = chunk.completion_tokens
    except LLMConfigurationError as exc:
        yield _format_sse("error", {"code": "unconfigured", "message": str(exc), "retryable": False})
        return
    except LLMProviderError as exc:
        logger.warning("Assistant stream provider failure: %s", exc)
        yield _format_sse("error", {"code": "provider_error", "message": str(exc), "retryable": True})
        return
    except Exception as exc:
        logger.exception("Unexpected error during assistant stream")
        yield _format_sse("error", {"code": "internal_error", "message": str(exc), "retryable": True})
        return

    full_text = "".join(parts).strip()
    if not full_text:
        yield _format_sse(
            "error",
            {"code": "empty_response", "message": "Model returned no output.", "retryable": True},
        )
        return

    assistant_msg = AssistantMessage(
        conversation_id=conv.id,
        role="assistant",
        content=full_text,
        structured_content={
            "warnings": PHASE1_WARNINGS,
            "disclaimer": PHASE1_DISCLAIMER,
        },
        sources=[],
        tool_metadata={
            "phase": "phase1_foundation",
            "provider": llm_provider.provider_name,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        },
        model_name=model_name,
        prompt_version=PROMPT_VERSION,
    )
    db.add(assistant_msg)
    conv.updated_at = datetime.utcnow()
    db.commit()
    db.refresh(assistant_msg)

    yield _format_sse("sources", {"items": []})
    yield _format_sse(
        "message_complete",
        {
            "conversation_id": conv.id,
            "message_id": assistant_msg.id,
            "model_name": model_name,
            "prompt_version": PROMPT_VERSION,
            "warnings": PHASE1_WARNINGS,
            "disclaimer": PHASE1_DISCLAIMER,
        },
    )
