"""Intelligent query understanding, symbol/timeframe resolution, and conversation follow-up state."""

from dataclasses import dataclass, field
import re
from typing import Dict, List, Literal, Optional

from sqlalchemy.orm import Session

from app.assistant.tools.validators import DEAD_TICKERS, get_active_tickers

IntentCategory = Literal[
    "general_education",
    "technical_analysis_concept",
    "fundamental_concept",
    "platform_help",
    "stock_snapshot",
    "stock_analysis",
    "prediction_explanation",
    "indicator_explanation",
    "chart_analysis",
    "stock_comparison",
    "historical_performance",
    "multi_stock_analysis",
    "hybrid_education_and_data",
    "unsupported_or_unclear",
]

ChartTimeframe = Literal["LIVE", "1M", "6M", "1Y", "5Y", "MAX"]

# Lightweight common aliases -> canonical NSE ticker (only unambiguous names)
_COMPANY_ALIASES: Dict[str, str] = {
    "reliance": "RELIANCE",
    "tata consultancy": "TCS",
    "infosys": "INFY",
    "tata motors": "TATAMOTORS",
    "hdfc bank": "HDFCBANK",
    "icici bank": "ICICIBANK",
    "state bank": "SBIN",
    "bharti airtel": "BHARTIARTL",
    "airtel": "BHARTIARTL",
    "bajaj finance": "BAJFINANCE",
    "hindustan unilever": "HINDUNILVR",
    "asian paints": "ASIANPAINT",
    "wipro": "WIPRO",
    "maruti": "MARUTI",
    "sun pharma": "SUNPHARMA",
    "titan": "TITAN",
    "itc": "ITC",
}

_PRONOUN_SINGLE_RE = re.compile(r"\b(it|its|this stock|this company|that stock|current stock|the stock)\b", re.I)
_PRONOUN_PLURAL_RE = re.compile(r"\b(them|both|these stocks|those stocks|the two|either)\b", re.I)
_TIMEFRAME_PATTERNS: List[tuple[re.Pattern[str], ChartTimeframe]] = [
    (re.compile(r"\b(live|intraday|today'?s?\s+session|minute)\b", re.I), "LIVE"),
    (re.compile(r"\b(1m|1\s*month|one\s+month|last\s+month|30\s*days?)\b", re.I), "1M"),
    (re.compile(r"\b(6m|6\s*months?|six\s+months?|half\s+year)\b", re.I), "6M"),
    (re.compile(r"\b(1y|1\s*year|one\s+year|12\s*months?|annual|yearly)\b", re.I), "1Y"),
    (re.compile(r"\b(5y|5\s*years?|five\s+years?)\b", re.I), "5Y"),
    (re.compile(r"\b(max|all\s+time|full\s+history)\b", re.I), "MAX"),
]


@dataclass
class ConversationMemory:
    active_symbols: List[str] = field(default_factory=list)
    active_timeframe: Optional[ChartTimeframe] = None
    last_intent: Optional[str] = None
    last_ui_symbol: Optional[str] = None


@dataclass(frozen=True)
class QueryPlan:
    intent: IntentCategory
    symbols: List[str]
    timeframe: Optional[ChartTimeframe]
    needs_rag: bool
    rag_category: Optional[str]
    rag_top_k: int
    needs_tools: bool
    allowed_tools: List[str]
    uses_conversation_followup: bool
    unresolved_symbols: List[str] = field(default_factory=list)


def extract_timeframe(message: str) -> Optional[ChartTimeframe]:
    for pattern, tf in _TIMEFRAME_PATTERNS:
        if pattern.search(message):
            return tf
    return None


def extract_mentioned_symbols(
    db: Session, message: str
) -> tuple[List[str], List[str]]:
    """Return (valid_supported_symbols, dead_or_unknown_ticker_mentions)."""
    active = set(get_active_tickers(db))
    found: List[str] = []
    unsupported: List[str] = []
    low = message.lower()

    for alias, ticker in _COMPANY_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", low) and ticker in active and ticker not in found:
            found.append(ticker)

    # Match ticker symbols (case-insensitive for known active tickers; uppercase-like for unknown ones)
    for token in re.findall(r"\b[A-Za-z][A-Za-z0-9-]{1,14}\b", message):
        up = token.upper().replace(".NS", "")
        if up in DEAD_TICKERS and up not in unsupported:
            unsupported.append(up)
        elif up in active and up not in found:
            # Guard short English words like IT/ON/MM unless uppercase in user text
            if len(up) <= 2 and token != token.upper():
                continue
            found.append(up)

    return found, unsupported


def build_query_plan(
    db: Session,
    *,
    message: str,
    ui_selected_symbol: Optional[str],
    ui_chart_range: Optional[str],
    memory: ConversationMemory,
) -> QueryPlan:
    low = message.lower().strip()
    mentioned, unsupported = extract_mentioned_symbols(db, message)
    explicit_tf = extract_timeframe(message)

    ui_sym = ui_selected_symbol.strip().upper() if ui_selected_symbol else None
    ui_changed = bool(ui_sym and memory.last_ui_symbol and ui_sym != memory.last_ui_symbol)

    has_single_ref = bool(_PRONOUN_SINGLE_RE.search(message))
    has_plural_ref = bool(_PRONOUN_PLURAL_RE.search(message))
    is_short_followup = bool(
        re.match(r"^(what about|how about|and what|and its|compare it|compare with|vs\.?)\b", low)
    )

    symbols = list(mentioned)
    used_followup = False

    if has_plural_ref and not ui_changed and len(memory.active_symbols) >= 2:
        for s in memory.active_symbols:
            if s not in symbols:
                symbols.append(s)
        used_followup = True
    elif has_single_ref or is_short_followup:
        # Resolve "it"/"its"/"this stock": explicit sidebar switch always overrides stale stock memory
        if ui_changed and ui_sym:
            anchor = ui_sym
        elif memory.active_symbols and not ui_changed:
            anchor = memory.active_symbols[0]
        else:
            anchor = ui_sym

        # Timeframe-only follow-up after a multi-stock comparison keeps active comparison symbols unless UI switched
        if (
            not mentioned
            and explicit_tf is not None
            and not ui_changed
            and len(memory.active_symbols) >= 2
            and not has_single_ref
        ):
            symbols = list(memory.active_symbols)
            used_followup = True
        elif anchor and anchor not in symbols:
            symbols.insert(0, anchor)
            used_followup = True
        elif not symbols and not ui_changed and len(memory.active_symbols) >= 2 and explicit_tf is not None:
            symbols = list(memory.active_symbols)
            used_followup = True

    # Classify domain signals cleanly
    asks_platform = any(
        k in low for k in ("quantedge", "confidence", "signal logic", "how does the model", "feature", "training")
    )
    asks_prediction = any(
        k in low for k in ("predict", "forecast", "target", "buy", "sell", "hold", "signal", "should i")
    )
    asks_indicators = any(
        k in low for k in ("rsi", "sma", "moving average", "volatility", "daily return", "indicator", "technical", "macd", "ema", "bollinger", "atr")
    )
    asks_fundamentals = any(
        k in low for k in ("market cap", "p/e", "pe ratio", "dividend", "fundamental", "52-week", "52 week", "52w", "volume", "statistics", "stats")
    )
    asks_chart_or_hist = explicit_tf is not None or any(
        k in low for k in ("chart", "history", "historical", "performance", "return", "trend", "last month", "last year", "six months")
    )
    asks_snapshot = any(
        k in low for k in ("price", "trading at", "live", "quote", "high", "low", "open", "close", "worth", "current")
    )
    asks_compare = len(symbols) >= 2 or any(
        k in low for k in ("compare", "comparison", "versus", " vs ", "better", "stronger")
    )
    asks_full_analysis = any(
        k in low for k in ("analyze", "analyse", "analysis", "overview", "summary", "happening with", "review")
    )
    asks_supported_list = any(
        k in low for k in ("supported stocks", "which stocks", "available stocks", "list of stocks", "tickers")
    )
    asks_concept = bool(
        re.search(r"^(what is|what are|what does|explain|define|how does|difference between)\b", low)
        or "useful for" in low
    )

    # Resolve timeframe cleanly
    resolved_tf: Optional[ChartTimeframe] = explicit_tf
    if resolved_tf is None and used_followup and memory.active_timeframe:
        resolved_tf = memory.active_timeframe
    if resolved_tf is None and ui_chart_range in ("LIVE", "1M", "6M", "1Y", "5Y", "MAX"):
        resolved_tf = ui_chart_range  # type: ignore[assignment]

    # Unsupported symbol explicitly mentioned with no valid symbols
    if unsupported and not symbols:
        return QueryPlan(
            intent="unsupported_or_unclear",
            symbols=unsupported,
            timeframe=resolved_tf,
            needs_rag=False,
            rag_category=None,
            rag_top_k=0,
            needs_tools=True,
            allowed_tools=["list_supported_stocks", "get_stock_snapshot"],
            uses_conversation_followup=used_followup,
            unresolved_symbols=unsupported,
        )

    if asks_supported_list and not symbols:
        return QueryPlan(
            intent="platform_help",
            symbols=[],
            timeframe=None,
            needs_rag=False,
            rag_category=None,
            rag_top_k=0,
            needs_tools=True,
            allowed_tools=["list_supported_stocks"],
            uses_conversation_followup=False,
        )

    # Explicit multi-stock or comparison
    if len(symbols) >= 2 or (asks_compare and len(symbols) >= 2):
        complex_multi = asks_full_analysis or (asks_prediction and asks_indicators)
        tools = (
            ["compare_stocks", "get_stock_chart_summary", "get_technical_indicators", "get_prediction", "get_key_statistics"]
            if complex_multi
            else ["compare_stocks"]
        )
        return QueryPlan(
            intent="multi_stock_analysis" if complex_multi else "stock_comparison",
            symbols=symbols[:5],
            timeframe=resolved_tf or "1Y",
            needs_rag=asks_prediction or asks_platform or asks_concept,
            rag_category="platform_help" if (asks_prediction or asks_platform) else None,
            rag_top_k=2,
            needs_tools=True,
            allowed_tools=tools,
            uses_conversation_followup=used_followup,
        )

    # Pure educational / concept / platform help (NO stock referenced)
    if not symbols and not (asks_full_analysis or asks_snapshot or asks_prediction):
        if asks_platform:
            return QueryPlan(
                intent="platform_help",
                symbols=[],
                timeframe=None,
                needs_rag=True,
                rag_category="platform_help",
                rag_top_k=3,
                needs_tools=False,
                allowed_tools=[],
                uses_conversation_followup=False,
            )
        if asks_indicators:
            return QueryPlan(
                intent="technical_analysis_concept",
                symbols=[],
                timeframe=None,
                needs_rag=True,
                rag_category="technical_analysis",
                rag_top_k=2,
                needs_tools=False,
                allowed_tools=[],
                uses_conversation_followup=False,
            )
        if asks_fundamentals:
            return QueryPlan(
                intent="fundamental_concept",
                symbols=[],
                timeframe=None,
                needs_rag=True,
                rag_category="fundamental_analysis",
                rag_top_k=2,
                needs_tools=False,
                allowed_tools=[],
                uses_conversation_followup=False,
            )
        return QueryPlan(
            intent="general_education",
            symbols=[],
            timeframe=None,
            needs_rag=True,
            rag_category=None,
            rag_top_k=2,
            needs_tools=False,
            allowed_tools=[],
            uses_conversation_followup=False,
        )

    # Single-stock (or UI-implicit stock) live / analytical queries
    if not symbols and ui_sym:
        symbols = [ui_sym]
        used_followup = True

    # Hybrid: asks conceptual question AND live stock data (e.g. "Is RSI useful for overbought, and what is RELIANCE's current RSI?")
    is_hybrid = (
        asks_concept
        and bool(symbols)
        and (asks_indicators or asks_fundamentals or (asks_platform and not asks_prediction))
    )
    if is_hybrid:
        tools: List[str] = []
        if asks_indicators:
            tools.append("get_technical_indicators")
        if asks_fundamentals:
            tools.append("get_key_statistics")
        if asks_prediction or asks_platform:
            tools.append("get_prediction")
        if asks_snapshot or not tools:
            tools.append("get_stock_snapshot")
        return QueryPlan(
            intent="hybrid_education_and_data",
            symbols=symbols,
            timeframe=resolved_tf,
            needs_rag=True,
            rag_category="technical_analysis" if asks_indicators else ("fundamental_analysis" if asks_fundamentals else "platform_help"),
            rag_top_k=2,
            needs_tools=True,
            allowed_tools=tools,
            uses_conversation_followup=used_followup,
        )

    # Full stock analysis ("Analyze RELIANCE" / "Should I buy RELIANCE?")
    if asks_full_analysis or (asks_prediction and (asks_indicators or asks_fundamentals or asks_chart_or_hist)):
        return QueryPlan(
            intent="stock_analysis",
            symbols=symbols,
            timeframe=resolved_tf or "1Y",
            needs_rag=asks_prediction or asks_platform,
            rag_category="platform_help" if (asks_prediction or asks_platform) else None,
            rag_top_k=2,
            needs_tools=True,
            allowed_tools=[
                "get_stock_snapshot",
                "get_prediction",
                "get_technical_indicators",
                "get_key_statistics",
                "get_stock_chart_summary",
            ],
            uses_conversation_followup=used_followup,
        )

    # Prediction explanation
    if asks_prediction:
        return QueryPlan(
            intent="prediction_explanation",
            symbols=symbols,
            timeframe=resolved_tf,
            needs_rag=True,
            rag_category="platform_help",
            rag_top_k=2,
            needs_tools=True,
            allowed_tools=["get_prediction", "get_stock_snapshot", "get_technical_indicators"],
            uses_conversation_followup=used_followup,
        )

    # Technical indicator explanation for a stock ("What about its RSI?")
    if asks_indicators:
        return QueryPlan(
            intent="indicator_explanation",
            symbols=symbols,
            timeframe=resolved_tf,
            needs_rag=False,
            rag_category=None,
            rag_top_k=0,
            needs_tools=True,
            allowed_tools=["get_technical_indicators"],
            uses_conversation_followup=used_followup,
        )

    # Fundamentals / statistics for a stock
    if asks_fundamentals:
        return QueryPlan(
            intent="fundamental_concept",
            symbols=symbols,
            timeframe=resolved_tf,
            needs_rag=False,
            rag_category=None,
            rag_top_k=0,
            needs_tools=True,
            allowed_tools=["get_key_statistics", "get_stock_snapshot"],
            uses_conversation_followup=used_followup,
        )

    # Chart / historical performance
    if asks_chart_or_hist:
        intent: IntentCategory = (
            "historical_performance"
            if any(k in low for k in ("performance", "perform", "return", "historical"))
            else "chart_analysis"
        )
        return QueryPlan(
            intent=intent,
            symbols=symbols,
            timeframe=resolved_tf or "1Y",
            needs_rag=False,
            rag_category=None,
            rag_top_k=0,
            needs_tools=True,
            allowed_tools=["get_stock_chart_summary", "get_stock_snapshot"],
            uses_conversation_followup=used_followup,
        )

    # Snapshot price lookup ("What is the current price of RELIANCE?")
    if asks_snapshot:
        return QueryPlan(
            intent="stock_snapshot",
            symbols=symbols,
            timeframe=resolved_tf,
            needs_rag=False,
            rag_category=None,
            rag_top_k=0,
            needs_tools=True,
            allowed_tools=["get_stock_snapshot"],
            uses_conversation_followup=used_followup,
        )

    # Fallback when stock is referenced vaguely
    return QueryPlan(
        intent="stock_analysis",
        symbols=symbols,
        timeframe=resolved_tf or "1Y",
        needs_rag=False,
        rag_category=None,
        rag_top_k=0,
        needs_tools=True,
        allowed_tools=["get_stock_snapshot", "get_prediction", "get_technical_indicators"],
        uses_conversation_followup=used_followup,
    )
