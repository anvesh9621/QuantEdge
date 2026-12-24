"""Conversation persistence, ownership enforcement, and Phase 4 intelligent hybrid orchestration."""

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import time as pytime
from typing import Any, Dict, Iterator, List, Optional, Tuple
import uuid
from sqlalchemy.orm import Session, sessionmaker

from app.assistant.intent_router import (
    ConversationMemory,
    QueryPlan,
    build_query_plan,
)
from app.assistant.llm.base import (
    EmbeddingProvider,
    LLMConfigurationError,
    LLMMessage,
    LLMProvider,
    LLMProviderError,
    ToolExecutionRecord,
    ToolSpec,
    ToolTurn,
)
from app.assistant.prompts import PROMPT_VERSION
from app.assistant.rag.retriever import HybridKnowledgeRetriever, RetrievalResult
from app.assistant.services.evidence_builder import (
    assemble_evidence_package,
    build_follow_up_prompts,
    build_orchestrated_system_prompt,
    format_readable_step,
)
from app.assistant.services.policy_validator import redact_secrets, validate_financial_policy
from app.assistant.tools import market_tools
from app.assistant.tools.registry import ToolRegistry, get_default_tool_registry
from app.database.models import (
    AssistantConversation,
    AssistantFeedback,
    AssistantMessage,
)
from app.schemas.assistant import ChatRequest

logger = logging.getLogger(__name__)
_ORCHESTRATION_EXECUTOR = ThreadPoolExecutor(max_workers=6, thread_name_prefix="aq_orch")

MAX_HISTORY_MESSAGES = 16
MAX_TOOL_ROUNDS = 4
MAX_TOTAL_TOOL_CALLS = 10
PHASE_LABEL = "phase4_orchestrated"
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
        elif request.context.page != "stock_detail":
            conv.selected_symbol = None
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


def _load_conversation_memory(db: Session, conv: AssistantConversation) -> ConversationMemory:
    last_assistant = (
        db.query(AssistantMessage)
        .filter(
            AssistantMessage.conversation_id == conv.id,
            AssistantMessage.role == "assistant",
        )
        .order_by(AssistantMessage.created_at.desc())
        .first()
    )
    if last_assistant and isinstance(last_assistant.tool_metadata, dict):
        state = last_assistant.tool_metadata.get("conversation_state")
        if isinstance(state, dict):
            return ConversationMemory(
                active_symbols=list(state.get("active_symbols") or []),
                active_timeframe=state.get("active_timeframe"),
                last_intent=state.get("last_intent"),
                last_ui_symbol=state.get("last_ui_symbol") or conv.selected_symbol,
            )
    return ConversationMemory(
        active_symbols=[conv.selected_symbol] if conv.selected_symbol else [],
        last_ui_symbol=conv.selected_symbol,
    )


def _next_conversation_state(
    prev: ConversationMemory,
    plan: QueryPlan,
    ui_symbol: Optional[str],
) -> dict:
    active_symbols = plan.symbols if plan.symbols else prev.active_symbols
    active_tf = plan.timeframe if plan.timeframe else prev.active_timeframe
    return {
        "active_symbols": active_symbols,
        "active_timeframe": active_tf,
        "last_intent": plan.intent,
        "last_ui_symbol": ui_symbol or prev.last_ui_symbol,
    }


def _select_rag_evidence(
    db: Session,
    *,
    plan: QueryPlan,
    query: str,
    embedding_provider: Optional[EmbeddingProvider],
    session_id: str,
) -> Tuple[Optional[RetrievalResult], float]:
    if not plan.needs_rag or plan.rag_top_k <= 0:
        return None, 0.0
    t0 = pytime.perf_counter()
    res = _retriever.retrieve(
        db,
        query=query,
        embedding_provider=embedding_provider,
        category=plan.rag_category,
        session_id=session_id,
        top_k=plan.rag_top_k,
    )
    # Soft fallback to unfiltered search if category filter yielded zero hits
    if res.low_confidence and plan.rag_category is not None:
        res = _retriever.retrieve(
            db,
            query=query,
            embedding_provider=embedding_provider,
            category=None,
            session_id=session_id,
            top_k=plan.rag_top_k,
        )
    return res, round((pytime.perf_counter() - t0) * 1000.0, 2)


def _filter_tool_specs(registry: ToolRegistry, plan: QueryPlan) -> List[ToolSpec]:
    if not plan.needs_tools:
        return []
    specs = registry.list_specs()
    if not plan.allowed_tools:
        return specs
    allow = set(plan.allowed_tools)
    return [s for s in specs if s.name in allow]


def _extract_comparison_rows(result: Dict[str, Any]) -> List[dict]:
    if not result.get("ok"):
        return []
    stocks = (result.get("data") or {}).get("stocks")
    if not isinstance(stocks, list):
        return []
    return list(stocks)


def _can_use_worker_sessions(db: Session) -> bool:
    try:
        bind = db.get_bind()
        if bind is None:
            return False
        url = getattr(bind, "url", None)
        if url and getattr(url, "drivername", "").startswith("sqlite") and url.database in (None, "", ":memory:"):
            return False
        return True
    except Exception:
        return False


def _gather_rag_and_prefetch_parallel(
    db: Session,
    *,
    plan: QueryPlan,
    query: str,
    embedding_provider: Optional[EmbeddingProvider],
    session_id: str,
) -> Tuple[Optional[RetrievalResult], float]:
    """Run RAG retrieval concurrently with cold external cache warming when applicable."""
    should_warm_fundamentals = (
        plan.needs_rag
        and plan.needs_tools
        and bool(plan.symbols)
        and any(t in plan.allowed_tools for t in ("get_key_statistics", "compare_stocks", "get_stock_snapshot"))
    )
    if not should_warm_fundamentals or not _can_use_worker_sessions(db):
        return _select_rag_evidence(
            db,
            plan=plan,
            query=query,
            embedding_provider=embedding_provider,
            session_id=session_id,
        )

    worker_maker = sessionmaker(autocommit=False, autoflush=False, bind=db.get_bind())

    def _run_rag_worker() -> Tuple[Optional[RetrievalResult], float]:
        with worker_maker() as worker_db:
            return _select_rag_evidence(
                worker_db,
                plan=plan,
                query=query,
                embedding_provider=embedding_provider,
                session_id=session_id,
            )

    def _warm_fundamentals_worker() -> None:
        for sym in plan.symbols[:2]:
            try:
                market_tools.get_fundamentals(sym)
            except Exception:
                pass

    rag_future = _ORCHESTRATION_EXECUTOR.submit(_run_rag_worker)
    warm_future = _ORCHESTRATION_EXECUTOR.submit(_warm_fundamentals_worker)
    rag_result = rag_future.result()
    try:
        warm_future.result(timeout=0.05)
    except Exception:
        # Non-fatal cache warm-up; tool execution will fetch synchronously if still warm-pending.
        pass
    return rag_result


def _execute_tool_batch_parallel(
    db: Session,
    *,
    registry: ToolRegistry,
    tool_calls: List[Any],
    request_id: str,
    call_cache: Dict[Tuple[str, str], dict],
    total_calls_start: int,
) -> Tuple[
    List[ToolExecutionRecord],
    List[dict],
    List[dict],
    List[str],
    List[dict],
    List[str],
    List[dict],
    int,
    int,
    float,
]:
    """Execute unique uncached tool calls in parallel threads while deduplicating duplicates."""
    t_batch = pytime.perf_counter()
    pending_slots: Dict[int, Tuple[Tuple[str, str], Any]] = {}
    planned_outcomes: Dict[int, Tuple[dict, bool]] = {}
    seen_in_batch: Dict[Tuple[str, str], int] = {}
    next_call_count = total_calls_start
    cache_hits = 0

    for idx, tc in enumerate(tool_calls):
        key = (tc.name, json.dumps(tc.arguments or {}, sort_keys=True))
        if key in call_cache:
            planned_outcomes[idx] = (call_cache[key], True)
            cache_hits += 1
        elif key in seen_in_batch:
            # Deferred: reuse outcome from the first identical call in this same batch
            planned_outcomes[idx] = ({"__deferred_from__": seen_in_batch[key]}, True)
            cache_hits += 1
        elif next_call_count >= MAX_TOTAL_TOOL_CALLS:
            planned_outcomes[idx] = (
                {
                    "ok": False,
                    "tool_name": tc.name,
                    "duration_ms": 0.0,
                    "error": {"code": "tool_limit", "message": "Per-request tool call cap reached."},
                },
                False,
            )
        else:
            seen_in_batch[key] = idx
            pending_slots[idx] = (key, tc)
            next_call_count += 1

    if len(pending_slots) >= 2 and _can_use_worker_sessions(db):
        worker_maker = sessionmaker(autocommit=False, autoflush=False, bind=db.get_bind())

        def _exec_in_worker(tool_name: str, arguments: Dict[str, Any]) -> dict:
            with worker_maker() as worker_db:
                return registry.execute(tool_name, arguments, worker_db, request_id=request_id)

        futures = {
            idx: _ORCHESTRATION_EXECUTOR.submit(_exec_in_worker, tc.name, tc.arguments)
            for idx, (_, tc) in pending_slots.items()
        }
        for idx, fut in futures.items():
            key, _ = pending_slots[idx]
            res = fut.result()
            call_cache[key] = res
            planned_outcomes[idx] = (res, False)
    else:
        for idx, (key, tc) in pending_slots.items():
            res = registry.execute(tc.name, tc.arguments, db, request_id=request_id)
            call_cache[key] = res
            planned_outcomes[idx] = (res, False)

    records: List[ToolExecutionRecord] = []
    traces: List[dict] = []
    facts: List[dict] = []
    steps: List[str] = []
    comparison_rows: List[dict] = []
    new_warnings: List[str] = []
    tool_records: List[dict] = []

    for idx, tc in enumerate(tool_calls):
        res, from_cache = planned_outcomes[idx]
        if isinstance(res, dict) and "__deferred_from__" in res:
            res = planned_outcomes[res["__deferred_from__"]][0]

        trace, entry_facts, entry_warnings = _extract_tool_trace_and_facts(tc.name, tc.arguments, res)
        if not from_cache:
            traces.append(trace)
            facts.extend(entry_facts)
            steps.append(format_readable_step(tc.name, tc.arguments, cached=False))
            tool_records.append({"tool_name": tc.name, "arguments": tc.arguments, "response": res})
            if tc.name == "compare_stocks":
                comparison_rows = _extract_comparison_rows(res)
        for w in entry_warnings:
            if w not in new_warnings:
                new_warnings.append(w)

        records.append(ToolExecutionRecord(call_id=tc.id, name=tc.name, response=res))

    batch_ms = (pytime.perf_counter() - t_batch) * 1000.0
    return (
        records,
        traces,
        facts,
        steps,
        comparison_rows,
        new_warnings,
        tool_records,
        cache_hits,
        next_call_count,
        batch_ms,
    )


def _run_tool_loop(
    db: Session,
    *,
    llm_provider: LLMProvider,
    system_prompt: str,
    llm_messages: List[LLMMessage],
    tool_registry: ToolRegistry,
    specs: List[ToolSpec],
    request_id: str,
) -> Tuple[
    str,
    List[ToolTurn],
    List[dict],
    List[dict],
    List[str],
    List[dict],
    List[str],
    List[dict],
    int,
    Optional[int],
    Optional[int],
    str,
    float,
]:
    tool_turns: List[ToolTurn] = []
    traces: List[dict] = []
    facts: List[dict] = []
    steps: List[str] = []
    comparison_rows: List[dict] = []
    warnings: List[str] = list(BASE_WARNINGS)
    tool_records: List[dict] = []
    call_cache: Dict[Tuple[str, str], dict] = {}
    cache_hits = 0
    total_calls = 0
    prompt_tokens = 0
    completion_tokens = 0
    model_name = llm_provider.model_name
    final_text = ""
    tools_ms = 0.0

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

        (
            records,
            batch_traces,
            batch_facts,
            batch_steps,
            batch_cmp,
            batch_warnings,
            batch_records,
            batch_hits,
            total_calls,
            batch_ms,
        ) = _execute_tool_batch_parallel(
            db,
            registry=tool_registry,
            tool_calls=step.tool_calls,
            request_id=request_id,
            call_cache=call_cache,
            total_calls_start=total_calls,
        )
        tools_ms += batch_ms
        cache_hits += batch_hits
        traces.extend(batch_traces)
        facts.extend(batch_facts)
        steps.extend(batch_steps)
        if batch_cmp:
            comparison_rows = batch_cmp
        tool_records.extend(batch_records)
        for w in batch_warnings:
            if w not in warnings:
                warnings.append(w)

        tool_turns.append(
            ToolTurn(
                assistant_opaque=step.assistant_opaque,
                tool_calls=list(step.tool_calls),
                tool_results=records,
            )
        )

    return (
        final_text,
        tool_turns,
        traces,
        facts,
        steps,
        comparison_rows,
        warnings,
        tool_records,
        cache_hits,
        prompt_tokens or None,
        completion_tokens or None,
        model_name,
        round(tools_ms, 2),
    )


def _log_turn_metrics(
    *,
    request_id: str,
    session_id: str,
    intent: str,
    tools: List[str],
    rag_skipped: bool,
    policy_passed: bool,
    rag_ms: float,
    tools_ms: float,
    llm_ms: float,
    total_ms: float,
    prompt_tokens: Optional[int],
    completion_tokens: Optional[int],
) -> None:
    sess_prefix = session_id[:6] if session_id else "anon"
    logger.info(
        "assistant_turn request_id=%s session=%s.. intent=%s rag_skipped=%s policy_passed=%s "
        "rag_ms=%.2f tools_ms=%.2f llm_ms=%.2f total_ms=%.2f prompt_tokens=%s completion_tokens=%s tools=%s",
        request_id,
        sess_prefix,
        intent,
        rag_skipped,
        policy_passed,
        rag_ms,
        tools_ms,
        llm_ms,
        total_ms,
        prompt_tokens,
        completion_tokens,
        tools,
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
    t_total = pytime.perf_counter()
    conv, llm_messages = _prepare_turn(db, request, session_id)
    memory = _load_conversation_memory(db, conv)
    plan = build_query_plan(
        db,
        message=request.message,
        ui_selected_symbol=request.context.selected_symbol,
        ui_chart_range=request.context.chart_range,
        memory=memory,
    )
    registry = tool_registry or get_default_tool_registry()
    request_id = uuid.uuid4().hex[:12]

    retrieval, rag_ms = _gather_rag_and_prefetch_parallel(
        db,
        plan=plan,
        query=request.message,
        embedding_provider=embedding_provider,
        session_id=session_id,
    )
    citations = _deduplicate_citations(retrieval)
    specs = _filter_tool_specs(registry, plan)
    system_prompt = build_orchestrated_system_prompt(
        context=request.context, plan=plan, retrieval=retrieval
    )

    t_llm_and_tools = pytime.perf_counter()
    (
        final_text,
        _,
        traces,
        facts,
        steps,
        comparison_rows,
        warnings,
        tool_records,
        cache_hits,
        p_toks,
        c_toks,
        model_name,
        tools_ms,
    ) = _run_tool_loop(
        db,
        llm_provider=llm_provider,
        system_prompt=system_prompt,
        llm_messages=llm_messages,
        tool_registry=registry,
        specs=specs,
        request_id=request_id,
    )
    llm_ms = round(max(0.0, (pytime.perf_counter() - t_llm_and_tools) * 1000.0 - tools_ms), 2)

    if not final_text:
        raise LLMProviderError("Model exhausted tool rounds without producing a final response.")

    if citations:
        steps.append(f"Consulted {len(citations)} QuantEdge knowledge source(s)")

    evidence_pkg = assemble_evidence_package(
        question=request.message,
        plan=plan,
        context=request.context,
        retrieval=retrieval,
        citations=citations,
        tool_records=tool_records,
        warnings=warnings,
    )
    policy_res = validate_financial_policy(final_text, evidence_pkg)
    validated_text = policy_res.sanitized_text
    sections_payload = [s.model_dump() for s in policy_res.sections]
    for pw in policy_res.warnings:
        if pw not in warnings:
            warnings.append(pw)

    follow_ups = build_follow_up_prompts(plan)
    total_ms = round((pytime.perf_counter() - t_total) * 1000.0, 2)
    next_state = _next_conversation_state(memory, plan, request.context.selected_symbol)

    assistant_msg = AssistantMessage(
        conversation_id=conv.id,
        role="assistant",
        content=validated_text,
        structured_content={
            "intent": plan.intent,
            "analyzed_symbols": plan.symbols,
            "timeframe": plan.timeframe,
            "sections": sections_payload,
            "key_facts": facts,
            "tool_traces": traces,
            "analysis_steps": steps,
            "comparison_rows": comparison_rows,
            "follow_up_prompts": follow_ups,
            "warnings": warnings,
            "disclaimer": ASSISTANT_DISCLAIMER,
        },
        sources=citations,
        tool_metadata={
            "request_id": request_id,
            "phase": PHASE_LABEL,
            "intent": plan.intent,
            "uses_followup": plan.uses_conversation_followup,
            "rag_skipped": not plan.needs_rag,
            "provider": llm_provider.provider_name,
            "retrieval_backend": retrieval.backend_used if retrieval else "skipped",
            "used_embeddings": retrieval.used_embeddings if retrieval else False,
            "low_confidence_rag": retrieval.low_confidence if retrieval else False,
            "chunk_ids": [c.chunk_id for c in retrieval.chunks] if retrieval else [],
            "tools_invoked": [t["tool_name"] for t in traces],
            "cache_hits": cache_hits,
            "policy_validation": {
                "passed": policy_res.passed,
                "violations": policy_res.violations,
                "flagged_ungrounded_numbers": policy_res.flagged_ungrounded_numbers,
            },
            "latency_ms": {"rag_ms": rag_ms, "tools_ms": tools_ms, "llm_ms": llm_ms, "total_ms": total_ms},
            "prompt_tokens": p_toks,
            "completion_tokens": c_toks,
            "conversation_state": next_state,
        },
        model_name=model_name,
        prompt_version=PROMPT_VERSION,
    )
    db.add(assistant_msg)
    conv.updated_at = datetime.utcnow()
    db.commit()
    db.refresh(assistant_msg)
    _log_turn_metrics(
        request_id=request_id,
        session_id=session_id,
        intent=plan.intent,
        tools=[t["tool_name"] for t in traces],
        rag_skipped=not plan.needs_rag,
        policy_passed=policy_res.passed,
        rag_ms=rag_ms,
        tools_ms=tools_ms,
        llm_ms=llm_ms,
        total_ms=total_ms,
        prompt_tokens=p_toks,
        completion_tokens=c_toks,
    )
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
    t_total = pytime.perf_counter()
    conv, llm_messages = prepared if prepared is not None else _prepare_turn(db, request, session_id)
    memory = _load_conversation_memory(db, conv)
    plan = build_query_plan(
        db,
        message=request.message,
        ui_selected_symbol=request.context.selected_symbol,
        ui_chart_range=request.context.chart_range,
        memory=memory,
    )
    registry = tool_registry or get_default_tool_registry()
    request_id = uuid.uuid4().hex[:12]

    retrieval, rag_ms = _gather_rag_and_prefetch_parallel(
        db,
        plan=plan,
        query=request.message,
        embedding_provider=embedding_provider,
        session_id=session_id,
    )
    citations = _deduplicate_citations(retrieval)
    specs = _filter_tool_specs(registry, plan)
    system_prompt = build_orchestrated_system_prompt(
        context=request.context, plan=plan, retrieval=retrieval
    )

    yield _format_sse(
        "message_start",
        {
            "conversation_id": conv.id,
            "selected_symbol": conv.selected_symbol,
            "phase": PHASE_LABEL,
            "intent": plan.intent,
            "symbols": plan.symbols,
            "timeframe": plan.timeframe,
            "retrieval_backend": retrieval.backend_used if retrieval else "skipped",
            "request_id": request_id,
        },
    )

    parts: List[str] = []
    prompt_tokens = None
    completion_tokens = None
    model_name = llm_provider.model_name
    traces: List[dict] = []
    facts: List[dict] = []
    steps: List[str] = []
    comparison_rows: List[dict] = []
    warnings: List[str] = list(BASE_WARNINGS)
    tool_records: List[dict] = []
    call_cache: Dict[Tuple[str, str], dict] = {}
    cache_hits = 0
    tools_ms = 0.0
    t_llm_and_tools = pytime.perf_counter()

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
            tool_turns: List[ToolTurn] = []
            total_calls = 0
            direct_text = ""

            for round_idx in range(MAX_TOOL_ROUNDS):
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

                (
                    records,
                    batch_traces,
                    batch_facts,
                    batch_steps,
                    batch_cmp,
                    batch_warnings,
                    batch_records,
                    batch_hits,
                    total_calls,
                    batch_ms,
                ) = _execute_tool_batch_parallel(
                    db,
                    registry=registry,
                    tool_calls=step.tool_calls,
                    request_id=request_id,
                    call_cache=call_cache,
                    total_calls_start=total_calls,
                )
                tools_ms += batch_ms
                cache_hits += batch_hits
                traces.extend(batch_traces)
                facts.extend(batch_facts)
                steps.extend(batch_steps)
                if batch_cmp:
                    comparison_rows = batch_cmp
                tool_records.extend(batch_records)
                for w in batch_warnings:
                    if w not in warnings:
                        warnings.append(w)

                tool_turns.append(
                    ToolTurn(
                        assistant_opaque=step.assistant_opaque,
                        tool_calls=list(step.tool_calls),
                        tool_results=records,
                    )
                )

            if citations:
                steps.append(f"Consulted {len(citations)} QuantEdge knowledge source(s)")

            if traces or facts or steps or comparison_rows:
                yield _format_sse(
                    "tool_calls",
                    {
                        "items": traces,
                        "key_facts": facts,
                        "analysis_steps": steps,
                        "comparison_rows": comparison_rows,
                    },
                )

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
        yield _format_sse("error", {"code": "unconfigured", "message": redact_secrets(str(exc)), "retryable": False})
        return
    except LLMProviderError as exc:
        safe_msg = redact_secrets(str(exc))
        logger.warning("Assistant stream provider failure: %s", safe_msg)
        yield _format_sse("error", {"code": "provider_error", "message": safe_msg, "retryable": True})
        return
    except Exception as exc:
        safe_msg = redact_secrets(str(exc))
        logger.exception("Unexpected error during assistant stream: %s", safe_msg)
        yield _format_sse("error", {"code": "internal_error", "message": safe_msg, "retryable": True})
        return

    full_text = "".join(parts).strip()
    if not full_text:
        yield _format_sse(
            "error",
            {"code": "empty_response", "message": "Model returned no output.", "retryable": True},
        )
        return

    evidence_pkg = assemble_evidence_package(
        question=request.message,
        plan=plan,
        context=request.context,
        retrieval=retrieval,
        citations=citations,
        tool_records=tool_records,
        warnings=warnings,
    )
    policy_res = validate_financial_policy(full_text, evidence_pkg)
    validated_text = policy_res.sanitized_text
    sections_payload = [s.model_dump() for s in policy_res.sections]
    for pw in policy_res.warnings:
        if pw not in warnings:
            warnings.append(pw)

    llm_ms = round(max(0.0, (pytime.perf_counter() - t_llm_and_tools) * 1000.0 - tools_ms), 2)
    total_ms = round((pytime.perf_counter() - t_total) * 1000.0, 2)
    follow_ups = build_follow_up_prompts(plan)
    next_state = _next_conversation_state(memory, plan, request.context.selected_symbol)

    assistant_msg = AssistantMessage(
        conversation_id=conv.id,
        role="assistant",
        content=validated_text,
        structured_content={
            "intent": plan.intent,
            "analyzed_symbols": plan.symbols,
            "timeframe": plan.timeframe,
            "sections": sections_payload,
            "key_facts": facts,
            "tool_traces": traces,
            "analysis_steps": steps,
            "comparison_rows": comparison_rows,
            "follow_up_prompts": follow_ups,
            "warnings": warnings,
            "disclaimer": ASSISTANT_DISCLAIMER,
        },
        sources=citations,
        tool_metadata={
            "request_id": request_id,
            "phase": PHASE_LABEL,
            "intent": plan.intent,
            "uses_followup": plan.uses_conversation_followup,
            "rag_skipped": not plan.needs_rag,
            "provider": llm_provider.provider_name,
            "retrieval_backend": retrieval.backend_used if retrieval else "skipped",
            "used_embeddings": retrieval.used_embeddings if retrieval else False,
            "low_confidence_rag": retrieval.low_confidence if retrieval else False,
            "chunk_ids": [c.chunk_id for c in retrieval.chunks] if retrieval else [],
            "tools_invoked": [t["tool_name"] for t in traces],
            "cache_hits": cache_hits,
            "policy_validation": {
                "passed": policy_res.passed,
                "violations": policy_res.violations,
                "flagged_ungrounded_numbers": policy_res.flagged_ungrounded_numbers,
            },
            "latency_ms": {
                "rag_ms": rag_ms,
                "tools_ms": round(tools_ms, 2),
                "llm_ms": llm_ms,
                "total_ms": total_ms,
            },
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "conversation_state": next_state,
        },
        model_name=model_name,
        prompt_version=PROMPT_VERSION,
    )
    db.add(assistant_msg)
    conv.updated_at = datetime.utcnow()
    db.commit()
    db.refresh(assistant_msg)
    _log_turn_metrics(
        request_id=request_id,
        session_id=session_id,
        intent=plan.intent,
        tools=[t["tool_name"] for t in traces],
        rag_skipped=not plan.needs_rag,
        policy_passed=policy_res.passed,
        rag_ms=rag_ms,
        tools_ms=round(tools_ms, 2),
        llm_ms=llm_ms,
        total_ms=total_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )

    yield _format_sse("sources", {"items": citations})
    yield _format_sse(
        "message_complete",
        {
            "conversation_id": conv.id,
            "message_id": assistant_msg.id,
            "intent": plan.intent,
            "model_name": model_name,
            "prompt_version": PROMPT_VERSION,
            "sanitized_content": validated_text if validated_text != full_text else None,
            "sections": sections_payload,
            "key_facts": facts,
            "tool_traces": traces,
            "analysis_steps": steps,
            "comparison_rows": comparison_rows,
            "follow_up_prompts": follow_ups,
            "warnings": warnings,
            "disclaimer": ASSISTANT_DISCLAIMER,
        },
    )
