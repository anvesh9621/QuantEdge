"""Conversation persistence, ownership enforcement, and Phase 3 hybrid RAG + tool orchestration."""

import json
import logging
from datetime import datetime
from typing import Any, Dict, Iterator, List, Optional, Tuple
import uuid
from sqlalchemy.orm import Session

from app.assistant.llm.base import (
    EmbeddingProvider,
    LLMConfigurationError,
    LLMMessage,
    LLMProvider,
    LLMProviderError,
    ToolExecutionRecord,
    ToolTurn,
)
from app.assistant.prompts import PROMPT_VERSION, load_system_prompt
from app.assistant.rag.retriever import HybridKnowledgeRetriever, RetrievalResult
from app.assistant.tools.registry import ToolRegistry, get_default_tool_registry
from app.database.models import (
    AssistantConversation,
    AssistantFeedback,
    AssistantMessage,
)
from app.schemas.assistant import AssistantContext, ChatRequest

logger = logging.getLogger(__name__)

MAX_HISTORY_MESSAGES = 16
MAX_TOOL_ROUNDS = 4
MAX_TOTAL_TOOL_CALLS = 10
PHASE_LABEL = "phase3_tools"
ASSISTANT_DISCLAIMER = "Educational information; not investment advice or a guaranteed outcome."
BASE_WARNINGS: List[str] = []
_retriever = HybridKnowledgeRetriever()


class ConversationNotFoundError(LookupError):
    """Raised when a conversation does not exist or is not owned by the caller."""


class MessageNotFoundError(LookupError):
    """Raised when a message does not exist or is not owned by the caller."""


def _make_title(text: str) -> str:
    collapsed = " ".join(text.strip().split())
    return collapsed[:77] + "..." if len(collapsed) > 80 else collapsed


def _format_sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _build_system_prompt_with_context(
    context: AssistantContext, retrieval: Optional[RetrievalResult] = None
) -> str:
    base = load_system_prompt()
    ctx_parts = [f"page={context.page}"]
    if context.selected_symbol:
        ctx_parts.append(f"selected_symbol={context.selected_symbol}")
    if context.chart_range:
        ctx_parts.append(f"chart_range={context.chart_range}")
    if context.chart_type:
        ctx_parts.append(f"chart_type={context.chart_type}")

    prompt = (
        f"{base}\n\n"
        f"CURRENT UI CONTEXT (unverified browser state; do NOT claim live values from this):\n"
        f"{', '.join(ctx_parts)}"
    )

    if retrieval and retrieval.chunks:
        evidence_blocks = []
        for idx, ch in enumerate(retrieval.chunks, start=1):
            heading = ch.section_heading or "Overview"
            evidence_blocks.append(
                f"[Source {idx} | doc_id={ch.document_id} | title={ch.title} | section={heading} | v{ch.version}]\n"
                f"{ch.content}"
            )
        prompt += (
            "\n\n<retrieved_reference_material>\n"
            + "\n\n---\n\n".join(evidence_blocks)
            + "\n</retrieved_reference_material>"
        )
    else:
        prompt += (
            "\n\n<retrieved_reference_material>\n"
            "No high-confidence knowledge-base chunks matched this query. "
            "If the user asks about QuantEdge-specific internal formulas or private platform details not shown here, state the limitation clearly.\n"
            "</retrieved_reference_material>"
        )
    return prompt


def _deduplicate_citations(retrieval: Optional[RetrievalResult]) -> List[dict]:
    if not retrieval or not retrieval.chunks:
        return []
    seen = set()
    citations: List[dict] = []
    for ch in retrieval.chunks:
        key = (ch.document_id, ch.section_heading)
        if key in seen:
            continue
        seen.add(key)
        citations.append(
            {
                "title": ch.title,
                "url": ch.source_url,
                "document_id": ch.document_id,
                "section_heading": ch.section_heading,
                "score": ch.score,
            }
        )
    return citations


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


def _extract_tool_trace_and_facts(
    tool_name: str,
    arguments: Dict[str, Any],
    result: Dict[str, Any],
) -> Tuple[dict, List[dict], List[str]]:
    data = result.get("data") or {}
    ok = bool(result.get("ok"))
    err = (result.get("error") or {}).get("message") if not ok else None

    ts = data.get("data_timestamp") or data.get("generated_at") or data.get("retrieved_at")
    stale_flag: Optional[bool] = None
    if "is_stale" in data:
        stale_flag = bool(data["is_stale"])
    elif "any_stale" in data:
        stale_flag = bool(data["any_stale"])

    trace = {
        "tool_name": tool_name,
        "arguments": arguments,
        "ok": ok,
        "duration_ms": float(result.get("duration_ms") or 0.0),
        "data_timestamp": ts,
        "is_stale": stale_flag,
        "error": err,
    }

    facts: List[dict] = []
    warnings: List[str] = []
    if not ok:
        if err:
            warnings.append(f"{tool_name}: {err}")
        return trace, facts, warnings

    for w in data.get("warnings") or []:
        if w not in warnings:
            warnings.append(w)
    if stale_flag and data.get("stale_reason"):
        warnings.append(f"{data.get('symbol', tool_name)}: {data['stale_reason']}")

    sym = data.get("symbol")
    if tool_name == "get_stock_snapshot" and data.get("current_price") is not None:
        chg = data.get("daily_change_percent")
        val = f"₹{data['current_price']:.2f}" + (f" ({chg:+.2f}%)" if chg is not None else "")
        facts.append(
            {
                "symbol": sym,
                "label": f"{sym} Price ({data.get('market_status', 'unknown')})",
                "value": val,
                "timestamp": ts,
                "is_stale": bool(stale_flag),
                "source_tool": tool_name,
            }
        )
    elif tool_name == "get_prediction" and data.get("available") and data.get("decision"):
        pred_p = data.get("predicted_price")
        pred_pct = data.get("predicted_return_pct")
        conf = data.get("confidence_score")
        val = f"{data['decision']}"
        if pred_p is not None and pred_pct is not None:
            val += f" · Target ₹{pred_p:.2f} ({pred_pct:+.2f}%)"
        if conf is not None:
            val += f" · Score {conf * 100:.1f}%"
        facts.append(
            {
                "symbol": sym,
                "label": f"{sym} QuantEdge Signal",
                "value": val,
                "timestamp": ts,
                "is_stale": bool(stale_flag),
                "source_tool": tool_name,
            }
        )
    elif tool_name == "get_technical_indicators" and data.get("rsi_14") is not None:
        facts.append(
            {
                "symbol": sym,
                "label": f"{sym} Indicators",
                "value": f"RSI {data['rsi_14']:.1f} ({data.get('rsi_label')}) · SMA20 ₹{data.get('sma_20', 0):.2f}",
                "timestamp": ts,
                "is_stale": bool(stale_flag),
                "source_tool": tool_name,
            }
        )
    elif tool_name == "compare_stocks":
        for entry in data.get("stocks") or []:
            esym = entry.get("symbol")
            price = entry.get("current_price")
            ret = entry.get("period_return_pct")
            dec = entry.get("decision")
            parts = []
            if price is not None:
                parts.append(f"₹{price:.2f}")
            if ret is not None:
                parts.append(f"{ret:+.2f}% ({data.get('range')})")
            if dec:
                parts.append(dec)
            if parts:
                facts.append(
                    {
                        "symbol": esym,
                        "label": f"{esym} Compare",
                        "value": " · ".join(parts),
                        "timestamp": ts,
                        "is_stale": bool(entry.get("is_stale")),
                        "source_tool": tool_name,
                    }
                )
    return trace, facts, warnings


def _run_tool_loop(
    db: Session,
    *,
    llm_provider: LLMProvider,
    system_prompt: str,
    llm_messages: List[LLMMessage],
    tool_registry: ToolRegistry,
    request_id: str,
) -> Tuple[str, List[ToolTurn], List[dict], List[dict], List[str], Optional[int], Optional[int], str]:
    specs = tool_registry.list_specs()
    tool_turns: List[ToolTurn] = []
    traces: List[dict] = []
    facts: List[dict] = []
    warnings: List[str] = list(BASE_WARNINGS)
    total_calls = 0
    prompt_tokens = 0
    completion_tokens = 0
    model_name = llm_provider.model_name
    final_text = ""

    for _ in range(MAX_TOOL_ROUNDS):
        step = llm_provider.step_with_tools(
            system_prompt=system_prompt,
            messages=llm_messages,
            tools=specs,
            tool_turns=tool_turns,
        )
        model_name = step.model_name or model_name
        if step.prompt_tokens:
            prompt_tokens += step.prompt_tokens
        if step.completion_tokens:
            completion_tokens += step.completion_tokens

        if not step.tool_calls:
            final_text = step.text
            break

        records: List[ToolExecutionRecord] = []
        executed_calls = []
        for tc in step.tool_calls:
            if total_calls >= MAX_TOTAL_TOOL_CALLS:
                res = {
                    "ok": False,
                    "tool_name": tc.name,
                    "duration_ms": 0.0,
                    "error": {"code": "tool_limit", "message": "Per-request tool call cap reached."},
                }
            else:
                total_calls += 1
                res = tool_registry.execute(tc.name, tc.arguments, db, request_id=request_id)

            trace, new_facts, new_warnings = _extract_tool_trace_and_facts(tc.name, tc.arguments, res)
            traces.append(trace)
            facts.extend(new_facts)
            for w in new_warnings:
                if w not in warnings:
                    warnings.append(w)

            executed_calls.append(tc)
            records.append(ToolExecutionRecord(call_id=tc.id, name=tc.name, response=res))

        tool_turns.append(
            ToolTurn(
                assistant_opaque=step.assistant_opaque,
                tool_calls=executed_calls,
                tool_results=records,
            )
        )

    return (
        final_text,
        tool_turns,
        traces,
        facts,
        warnings,
        prompt_tokens or None,
        completion_tokens or None,
        model_name,
    )


def generate_chat_reply(
    db: Session,
    *,
    request: ChatRequest,
    session_id: str,
    llm_provider: LLMProvider,
    embedding_provider: Optional[EmbeddingProvider] = None,
    tool_registry: Optional[ToolRegistry] = None,
) -> Tuple[AssistantConversation, AssistantMessage]:
    conv, llm_messages = _prepare_turn(db, request, session_id)
    registry = tool_registry or get_default_tool_registry()
    request_id = uuid.uuid4().hex[:12]

    retrieval = _retriever.retrieve(
        db,
        query=request.message,
        embedding_provider=embedding_provider,
        session_id=session_id,
        top_k=4,
    )
    citations = _deduplicate_citations(retrieval)
    system_prompt = _build_system_prompt_with_context(request.context, retrieval)

    final_text, _, traces, facts, warnings, p_toks, c_toks, model_name = _run_tool_loop(
        db,
        llm_provider=llm_provider,
        system_prompt=system_prompt,
        llm_messages=llm_messages,
        tool_registry=registry,
        request_id=request_id,
    )

    if not final_text:
        raise LLMProviderError("Model exhausted tool rounds without producing a final response.")

    assistant_msg = AssistantMessage(
        conversation_id=conv.id,
        role="assistant",
        content=final_text,
        structured_content={
            "key_facts": facts,
            "tool_traces": traces,
            "warnings": warnings,
            "disclaimer": ASSISTANT_DISCLAIMER,
        },
        sources=citations,
        tool_metadata={
            "request_id": request_id,
            "phase": PHASE_LABEL,
            "provider": llm_provider.provider_name,
            "retrieval_backend": retrieval.backend_used,
            "used_embeddings": retrieval.used_embeddings,
            "low_confidence_rag": retrieval.low_confidence,
            "chunk_ids": [c.chunk_id for c in retrieval.chunks],
            "tools_invoked": [t["tool_name"] for t in traces],
            "prompt_tokens": p_toks,
            "completion_tokens": c_toks,
        },
        model_name=model_name,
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
    embedding_provider: Optional[EmbeddingProvider] = None,
    tool_registry: Optional[ToolRegistry] = None,
    prepared: Optional[Tuple[AssistantConversation, List[LLMMessage]]] = None,
) -> Iterator[str]:
    conv, llm_messages = prepared if prepared is not None else _prepare_turn(db, request, session_id)
    registry = tool_registry or get_default_tool_registry()
    request_id = uuid.uuid4().hex[:12]

    retrieval = _retriever.retrieve(
        db,
        query=request.message,
        embedding_provider=embedding_provider,
        session_id=session_id,
        top_k=4,
    )
    citations = _deduplicate_citations(retrieval)
    system_prompt = _build_system_prompt_with_context(request.context, retrieval)

    yield _format_sse(
        "message_start",
        {
            "conversation_id": conv.id,
            "selected_symbol": conv.selected_symbol,
            "phase": PHASE_LABEL,
            "retrieval_backend": retrieval.backend_used,
            "request_id": request_id,
        },
    )

    parts: List[str] = []
    prompt_tokens = None
    completion_tokens = None
    model_name = llm_provider.model_name
    traces: List[dict] = []
    facts: List[dict] = []
    warnings: List[str] = list(BASE_WARNINGS)

    try:
        supports_native_tools = type(llm_provider).step_with_tools is not LLMProvider.step_with_tools
        if not supports_native_tools:
            for chunk in llm_provider.stream(system_prompt=system_prompt, messages=llm_messages):
                if chunk.text:
                    parts.append(chunk.text)
                    yield _format_sse("content_delta", {"text": chunk.text})
                if chunk.done:
                    model_name = chunk.model_name or model_name
                    prompt_tokens = chunk.prompt_tokens
                    completion_tokens = chunk.completion_tokens
        else:
            # Resolve up to MAX_TOOL_ROUNDS - 1 tool turns, then stream final grounded synthesis
            specs = registry.list_specs()
            tool_turns: List[ToolTurn] = []
            total_calls = 0
            direct_text = ""

            for round_idx in range(MAX_TOOL_ROUNDS):
                # On a follow-up round right after tools returned data, stream final synthesis directly
                if round_idx > 0 and tool_turns:
                    break
                step = llm_provider.step_with_tools(
                    system_prompt=system_prompt,
                    messages=llm_messages,
                    tools=specs,
                    tool_turns=tool_turns,
                )
                model_name = step.model_name or model_name
                prompt_tokens = (prompt_tokens or 0) + (step.prompt_tokens or 0)
                completion_tokens = (completion_tokens or 0) + (step.completion_tokens or 0)

                if not step.tool_calls:
                    direct_text = step.text
                    break

                records: List[ToolExecutionRecord] = []
                executed_calls = []
                for tc in step.tool_calls:
                    if total_calls >= MAX_TOTAL_TOOL_CALLS:
                        res = {
                            "ok": False,
                            "tool_name": tc.name,
                            "duration_ms": 0.0,
                            "error": {"code": "tool_limit", "message": "Per-request tool call cap reached."},
                        }
                    else:
                        total_calls += 1
                        res = registry.execute(tc.name, tc.arguments, db, request_id=request_id)
                    trace, new_facts, new_warnings = _extract_tool_trace_and_facts(tc.name, tc.arguments, res)
                    traces.append(trace)
                    facts.extend(new_facts)
                    for w in new_warnings:
                        if w not in warnings:
                            warnings.append(w)
                    executed_calls.append(tc)
                    records.append(ToolExecutionRecord(call_id=tc.id, name=tc.name, response=res))

                tool_turns.append(
                    ToolTurn(
                        assistant_opaque=step.assistant_opaque,
                        tool_calls=executed_calls,
                        tool_results=records,
                    )
                )

            if traces or facts:
                yield _format_sse("tool_calls", {"items": traces, "key_facts": facts})

            if direct_text:
                parts.append(direct_text)
                yield _format_sse("content_delta", {"text": direct_text})
            else:
                for chunk in llm_provider.stream_after_tools(
                    system_prompt=system_prompt,
                    messages=llm_messages,
                    tools=specs,
                    tool_turns=tool_turns,
                ):
                    if chunk.text:
                        parts.append(chunk.text)
                        yield _format_sse("content_delta", {"text": chunk.text})
                    if chunk.done:
                        model_name = chunk.model_name or model_name
                        if chunk.prompt_tokens:
                            prompt_tokens = (prompt_tokens or 0) + chunk.prompt_tokens
                        if chunk.completion_tokens:
                            completion_tokens = (completion_tokens or 0) + chunk.completion_tokens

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
            "key_facts": facts,
            "tool_traces": traces,
            "warnings": warnings,
            "disclaimer": ASSISTANT_DISCLAIMER,
        },
        sources=citations,
        tool_metadata={
            "request_id": request_id,
            "phase": PHASE_LABEL,
            "provider": llm_provider.provider_name,
            "retrieval_backend": retrieval.backend_used,
            "used_embeddings": retrieval.used_embeddings,
            "low_confidence_rag": retrieval.low_confidence,
            "chunk_ids": [c.chunk_id for c in retrieval.chunks],
            "tools_invoked": [t["tool_name"] for t in traces],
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

    yield _format_sse("sources", {"items": citations})
    yield _format_sse(
        "message_complete",
        {
            "conversation_id": conv.id,
            "message_id": assistant_msg.id,
            "model_name": model_name,
            "prompt_version": PROMPT_VERSION,
            "key_facts": facts,
            "tool_traces": traces,
            "warnings": warnings,
            "disclaimer": ASSISTANT_DISCLAIMER,
        },
    )
