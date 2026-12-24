"""Evidence assembly, user-friendly analysis step labels, comparison formatting, and follow-up prompts."""

from typing import Any, Dict, List, Optional

from app.assistant.intent_router import QueryPlan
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
