"""Strict Pydantic input and output schemas for QuantEdge backend assistant tools."""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


class EmptyToolInput(BaseModel):
    pass


class SymbolInput(BaseModel):
    symbol: str = Field(min_length=1, max_length=24, description="NSE stock ticker symbol such as RELIANCE or TCS.")

    @field_validator("symbol")
    @classmethod
    def clean_symbol(cls, v: str) -> str:
        cleaned = v.strip().upper().replace(".NS", "")
        if not cleaned:
            raise ValueError("Ticker symbol cannot be empty.")
        return cleaned


class ChartSummaryInput(SymbolInput):
    range: Literal["LIVE", "1M", "6M", "1Y", "5Y", "MAX"] = Field(
        default="1Y",
        description="Chart timeframe to summarize: LIVE, 1M, 6M, 1Y, 5Y, or MAX.",
    )


class CompareStocksInput(BaseModel):
    symbols: List[str] = Field(
        min_length=2,
        max_length=5,
        description="List of 2 to 5 supported NSE ticker symbols to compare.",
    )
    range: Literal["1M", "6M", "1Y", "5Y", "MAX"] = Field(
        default="1Y",
        description="Aligned historical comparison timeframe.",
    )

    @field_validator("symbols")
    @classmethod
    def normalize_symbols(cls, v: List[str]) -> List[str]:
        out: List[str] = []
        seen = set()
        for item in v:
            sym = item.strip().upper().replace(".NS", "")
            if sym and sym not in seen:
                seen.add(sym)
                out.append(sym)
        if len(out) < 2:
            raise ValueError("Provide at least 2 distinct ticker symbols to compare.")
        return out


class SupportedStocksOutput(BaseModel):
    exchange: str = "NSE"
    count: int
    tickers: List[str]
    excluded_dead_tickers: List[str]
    yahoo_symbol_remaps: Dict[str, str]
    data_timestamp: str
    is_stale: bool = False


class StockSnapshotOutput(BaseModel):
    symbol: str
    yahoo_symbol: str
    exchange: str = "NSE"
    currency: str = "INR"
    current_price: Optional[float] = None
    daily_change: Optional[float] = None
    daily_change_percent: Optional[float] = None
    day_open: Optional[float] = None
    day_high: Optional[float] = None
    day_low: Optional[float] = None
    previous_close: Optional[float] = None
    volume: Optional[float] = None
    is_market_open: bool
    market_status: Literal["open", "closed"]
    data_source: str
    latest_bar_date: Optional[str] = None
    data_timestamp: str
    is_stale: bool
    stale_reason: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)


class StockChartSummaryOutput(BaseModel):
    symbol: str
    range: str
    currency: str = "INR"
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    bar_count: int
    start_price: Optional[float] = None
    end_price: Optional[float] = None
    period_return_pct: Optional[float] = None
    period_high: Optional[float] = None
    period_low: Optional[float] = None
    avg_volume: Optional[float] = None
    trend_direction: Literal["upward", "downward", "sideways", "unavailable"]
    data_source: str
    data_timestamp: str
    is_stale: bool
    stale_reason: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)


class TechnicalIndicatorsOutput(BaseModel):
    symbol: str
    currency: str = "INR"
    as_of_date: Optional[str] = None
    latest_close: Optional[float] = None
    rsi_14: Optional[float] = None
    rsi_label: Optional[str] = None
    sma_20: Optional[float] = None
    price_vs_sma_20_pct: Optional[float] = None
    daily_return_pct: Optional[float] = None
    volatility_20_pct: Optional[float] = None
    implemented_indicators: List[str]
    unimplemented_indicators: List[str]
    data_timestamp: str
    is_stale: bool
    stale_reason: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)


class PredictionToolOutput(BaseModel):
    symbol: str
    available: bool
    currency: str = "INR"
    decision: Optional[Literal["BUY", "SELL", "HOLD"]] = None
    forecast_horizon: str = "next_trading_day"
    reference_price: Optional[float] = None
    predicted_price: Optional[float] = None
    predicted_return_pct: Optional[float] = None
    classifier_up_probability: Optional[float] = None
    confidence_score: Optional[float] = None
    confidence_definition: str
    risk_level: Optional[str] = None
    market_sentiment: Optional[str] = None
    reasons: List[str] = Field(default_factory=list)
    features_used: List[str] = Field(default_factory=list)
    model_type: str = "rf_classifier_and_regressor"
    data_cutoff_date: Optional[str] = None
    model_updated_at: Optional[str] = None
    generated_at: str
    is_stale: bool
    stale_reason: Optional[str] = None
    error: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)


class KeyStatisticsOutput(BaseModel):
    symbol: str
    currency: str = "INR"
    market_cap_inr: Optional[float] = None
    pe_ratio: Optional[float] = None
    dividend_yield_pct: Optional[float] = None
    volume_today: Optional[float] = None
    volume_avg_10d: Optional[float] = None
    fifty_day_avg_inr: Optional[float] = None
    week52_high_inr: Optional[float] = None
    week52_low_inr: Optional[float] = None
    pct_from_52w_high: Optional[float] = None
    pct_from_52w_low: Optional[float] = None
    missing_fields: List[str] = Field(default_factory=list)
    sources: List[str] = Field(default_factory=list)
    retrieved_at: str
    is_stale: bool
    stale_reason: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)


class ComparedStockEntry(BaseModel):
    symbol: str
    current_price: Optional[float] = None
    period_return_pct: Optional[float] = None
    decision: Optional[str] = None
    predicted_price: Optional[float] = None
    predicted_return_pct: Optional[float] = None
    confidence_score: Optional[float] = None
    risk_level: Optional[str] = None
    rsi_14: Optional[float] = None
    sma_20: Optional[float] = None
    volatility_20_pct: Optional[float] = None
    market_cap_inr: Optional[float] = None
    pe_ratio: Optional[float] = None
    dividend_yield_pct: Optional[float] = None
    latest_bar_date: Optional[str] = None
    is_stale: bool = False
    missing_fields: List[str] = Field(default_factory=list)
    error: Optional[str] = None


class StockComparisonOutput(BaseModel):
    range: str
    currency: str = "INR"
    aligned_start_date: Optional[str] = None
    aligned_end_date: Optional[str] = None
    units: Dict[str, str] = Field(
        default_factory=lambda: {
            "price": "INR",
            "period_return": "percent",
            "market_cap": "INR",
            "confidence_score": "ratio_0_to_1",
            "volatility_20_pct": "percent",
            "dividend_yield_pct": "percent",
        }
    )
    stocks: List[ComparedStockEntry]
    comparable_fields: List[str]
    confidence_definition: str
    retrieved_at: str
    any_stale: bool
    warnings: List[str] = Field(default_factory=list)


class ToolExecutionError(Exception):
    """Structured domain error returned cleanly from an allowlisted tool."""

    def __init__(self, code: str, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}
