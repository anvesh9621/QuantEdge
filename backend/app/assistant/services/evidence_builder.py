"""Evidence Package assembly, injection-safe delimiter escaping, and analysis step formatting."""

from datetime import datetime, timezone
import re
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from app.assistant.intent_router import IntentCategory, QueryPlan
from app.assistant.prompts import load_system_prompt
from app.assistant.rag.retriever import RetrievalResult
from app.schemas.assistant import AssistantContext

_READABLE_TOOL_LABELS = {
    "list_supported_stocks": "Checked supported NIFTY 50 symbols",
    "get_stock_snapshot": "Checked latest price snapshot",
    "get_stock_chart_summary": "Analyzed chart timeframe summary",
    "get_technical_indicators": "Calculated technical indicators",
    "get_prediction": "Retrieved QuantEdge ML prediction",
    "get_key_statistics": "Fetched key valuation statistics",
    "compare_stocks": "Compared selected stocks side by side",
}

_BOUNDARY_TAG_RE = re.compile(
    r"</?(?:retrieved_reference_material|system|instructions|developer|assistant)[^>]*>",
    re.IGNORECASE,
)


class EvidencePackage(BaseModel):
    """Unified, validated container of all verified tool outputs and RAG sources for a turn."""

    question: str
    intent: IntentCategory
    selected_context: Dict[str, Any] = Field(default_factory=dict)
    market_data: Dict[str, Any] = Field(default_factory=dict)
    prediction_data: Dict[str, Any] = Field(default_factory=dict)
    indicator_data: Dict[str, Any] = Field(default_factory=dict)
    chart_data: Dict[str, Any] = Field(default_factory=dict)
    comparison_data: Dict[str, Any] = Field(default_factory=dict)
    statistics_data: Dict[str, Any] = Field(default_factory=dict)
    platform_definitions: List[str] = Field(default_factory=list)
    rag_snippets: List[str] = Field(default_factory=list)
    rag_sources: List[Dict[str, Any]] = Field(default_factory=list)
    tool_results: List[Dict[str, Any]] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    request_timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    )


def sanitize_untrusted_text(text: str) -> str:
    """Neutralize delimiter-breakout XML tags inside untrusted retrieved documents."""
    return _BOUNDARY_TAG_RE.sub("[filtered-tag]", text or "")


def format_readable_step(tool_name: str, args: Dict[str, Any], cached: bool = False) -> str:
    base = _READABLE_TOOL_LABELS.get(tool_name, tool_name)
    sym = args.get("symbol")
    syms = args.get("symbols")
    tf = args.get("range")
    suffix = ""
    if sym:
        suffix = f" ({sym.upper()}" + (f" · {tf}" if tf else "") + ")"
    elif syms:
        suffix = f" ({', '.join(s.upper() for s in syms)}" + (f" · {tf}" if tf else "") + ")"
    return f"{base}{suffix}" + (" [cached]" if cached else "")


def assemble_evidence_package(
    *,
    question: str,
    plan: QueryPlan,
    context: AssistantContext,
    retrieval: Optional[RetrievalResult],
    citations: List[Dict[str, Any]],
    tool_records: List[Dict[str, Any]],
    warnings: List[str],
) -> EvidencePackage:
    market_data: Dict[str, Any] = {}
    prediction_data: Dict[str, Any] = {}
    indicator_data: Dict[str, Any] = {}
    chart_data: Dict[str, Any] = {}
    comparison_data: Dict[str, Any] = {}
    statistics_data: Dict[str, Any] = {}
    platform_defs: List[str] = []
    rag_snippets: List[str] = []

    if retrieval and retrieval.chunks:
        for ch in retrieval.chunks:
            safe_snippet = sanitize_untrusted_text(ch.content[:800])
            rag_snippets.append(safe_snippet)
            if ch.category == "platform_help":
                platform_defs.append(sanitize_untrusted_text(ch.content[:400]))

    for item in tool_records:
        name = item.get("tool_name")
        res = item.get("response") or {}
        if not res.get("ok"):
            continue
        data = res.get("data") or {}
        if name == "get_stock_snapshot":
            market_data[str(data.get("symbol") or "snapshot")] = data
        elif name == "get_prediction":
            prediction_data[str(data.get("symbol") or "prediction")] = data
        elif name == "get_technical_indicators":
            indicator_data[str(data.get("symbol") or "indicators")] = data
        elif name == "get_stock_chart_summary":
            chart_data[str(data.get("symbol") or "chart")] = data
        elif name == "compare_stocks":
            comparison_data = data
        elif name == "get_key_statistics":
            statistics_data[str(data.get("symbol") or "stats")] = data

    return EvidencePackage(
        question=question,
        intent=plan.intent,
        selected_context={
            "page": context.page,
            "selected_symbol": context.selected_symbol,
            "resolved_symbols": list(plan.symbols),
            "timeframe": plan.timeframe,
        },
        market_data=market_data,
        prediction_data=prediction_data,
        indicator_data=indicator_data,
        chart_data=chart_data,
        comparison_data=comparison_data,
        statistics_data=statistics_data,
        platform_definitions=platform_defs,
        rag_snippets=rag_snippets,
        rag_sources=list(citations),
        tool_results=list(tool_records),
        warnings=list(warnings),
    )


def build_orchestrated_system_prompt(
    *,
    context: AssistantContext,
    plan: QueryPlan,
    retrieval: Optional[RetrievalResult],
) -> str:
    base = load_system_prompt()
    ctx_parts = [f"page={context.page}", f"detected_intent={plan.intent}"]
    if plan.symbols:
        ctx_parts.append(f"resolved_symbols={','.join(plan.symbols)}")
    elif context.selected_symbol:
        ctx_parts.append(f"ui_selected_symbol={context.selected_symbol}")
    if plan.timeframe:
        ctx_parts.append(f"resolved_timeframe={plan.timeframe}")

    prompt = (
        f"{base}\n\n"
        f"CURRENT ORCHESTRATION CONTEXT:\n"
        f"{', '.join(ctx_parts)}"
    )

    if retrieval and retrieval.chunks:
        evidence_blocks = []
        for idx, ch in enumerate(retrieval.chunks, start=1):
            heading = sanitize_untrusted_text(ch.section_heading or "Overview")
            title = sanitize_untrusted_text(ch.title)
            safe_content = sanitize_untrusted_text(ch.content)
            evidence_blocks.append(
                f"[Source {idx} | doc_id={ch.document_id} | title={title} | section={heading} | v{ch.version}]\n"
                f"{safe_content}"
            )
        prompt += (
            "\n\n<retrieved_reference_material>\n"
            + "\n\n---\n\n".join(evidence_blocks)
            + "\n</retrieved_reference_material>"
        )
    elif plan.needs_rag:
        prompt += (
            "\n\n<retrieved_reference_material>\n"
            "No high-confidence knowledge-base chunks matched this query. "
            "If asked about QuantEdge internal rules not in evidence, state the limitation clearly.\n"
            "</retrieved_reference_material>"
        )
    return prompt


def build_follow_up_prompts(plan: QueryPlan) -> List[str]:
    if len(plan.symbols) >= 2:
        s1, s2 = plan.symbols[0], plan.symbols[1]
        next_tf = "6M" if plan.timeframe != "6M" else "1Y"
        return [
            f"Compare {s1} and {s2} over {next_tf}.",
            f"What are the key risks for {s1} vs {s2}?",
        ]
    if len(plan.symbols) == 1:
        sym = plan.symbols[0]
        other = "TCS" if sym != "TCS" else "INFY"
        if plan.intent == "indicator_explanation":
            return [
                f"Explain {sym}'s current QuantEdge prediction.",
                f"Compare {sym} and {other} over 1Y.",
            ]
        return [
            f"What about {sym}'s RSI and volatility?",
            f"Compare {sym} with {other} over 6M.",
        ]
    return [
        "Explain how QuantEdge calculates BUY, SELL, or HOLD.",
        "What is the difference between RSI and SMA?",
    ]
