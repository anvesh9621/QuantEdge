"""Strict allowlisted tool registry with Pydantic validation and timeout control."""

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
import logging
import time
from typing import Any, Callable, Dict, List, Type

from pydantic import BaseModel, ValidationError
from sqlalchemy.orm import Session

from app.assistant.llm.base import ToolSpec
from app.assistant.tools.market_tools import (
    compare_stocks_tool,
    get_key_statistics_tool,
    get_prediction_tool,
    get_stock_chart_summary_tool,
    get_stock_snapshot_tool,
    get_technical_indicators_tool,
    list_supported_stocks_tool,
)
from app.assistant.tools.schemas import (
    ChartSummaryInput,
    CompareStocksInput,
    EmptyToolInput,
    KeyStatisticsOutput,
    PredictionToolOutput,
    StockChartSummaryOutput,
    StockComparisonOutput,
    StockSnapshotOutput,
    SupportedStocksOutput,
    SymbolInput,
    TechnicalIndicatorsOutput,
    ToolExecutionError,
)

logger = logging.getLogger(__name__)
_TOOL_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="aq_tool")


@dataclass(frozen=True)
class RegisteredTool:
    name: str
    description: str
    input_model: Type[BaseModel]
    output_model: Type[BaseModel]
    handler: Callable[[Session, Any], BaseModel]
    timeout_seconds: float = 10.0


class ToolRegistry:
    def __init__(self, tools: List[RegisteredTool]) -> None:
        self._tools: Dict[str, RegisteredTool] = {t.name: t for t in tools}

    def list_specs(self) -> List[ToolSpec]:
        return [
            ToolSpec(
                name=t.name,
                description=t.description,
                parameters_json_schema=t.input_model.model_json_schema(),
            )
            for t in self._tools.values()
        ]

    def has_tool(self, name: str) -> bool:
        return name in self._tools

    def execute(self, name: str, raw_args: Dict[str, Any], db: Session, *, request_id: str) -> dict:
        if name not in self._tools:
            return {
                "ok": False,
                "error": {"code": "unknown_tool", "message": f"Tool '{name}' is not allowlisted."},
                "tool_name": name,
                "duration_ms": 0.0,
            }

        tool = self._tools[name]
        started = time.perf_counter()
        try:
            validated_in = tool.input_model.model_validate(raw_args or {})
        except ValidationError as exc:
            duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
            logger.info("request_id=%s tool=%s status=validation_error duration_ms=%.2f", request_id, name, duration_ms)
            return {
                "ok": False,
                "error": {"code": "validation_error", "message": str(exc)},
                "tool_name": name,
                "duration_ms": duration_ms,
            }

        try:
            # Execute handler with strict wall-clock timeout
            future = _TOOL_EXECUTOR.submit(tool.handler, db, validated_in)
            result_model = future.result(timeout=tool.timeout_seconds)
            validated_out = tool.output_model.model_validate(result_model)
            duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
            payload = validated_out.model_dump()
            logger.info("request_id=%s tool=%s status=ok duration_ms=%.2f", request_id, name, duration_ms)
            return {
                "ok": True,
                "tool_name": name,
                "duration_ms": duration_ms,
                "data": payload,
            }
        except FuturesTimeoutError:
            duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
            logger.warning("request_id=%s tool=%s status=timeout duration_ms=%.2f", request_id, name, duration_ms)
            return {
                "ok": False,
                "tool_name": name,
                "duration_ms": duration_ms,
                "error": {"code": "timeout", "message": f"Tool '{name}' timed out after {tool.timeout_seconds}s."},
            }
        except ToolExecutionError as exc:
            duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
            logger.info("request_id=%s tool=%s status=%s duration_ms=%.2f", request_id, name, exc.code, duration_ms)
            return {
                "ok": False,
                "tool_name": name,
                "duration_ms": duration_ms,
                "error": {"code": exc.code, "message": exc.message, "details": exc.details},
            }
        except Exception as exc:
            duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
            logger.warning("request_id=%s tool=%s status=error duration_ms=%.2f err=%s", request_id, name, duration_ms, exc)
            return {
                "ok": False,
                "tool_name": name,
                "duration_ms": duration_ms,
                "error": {"code": "tool_error", "message": str(exc)},
            }


def get_default_tool_registry() -> ToolRegistry:
    return ToolRegistry(
        [
            RegisteredTool(
                name="list_supported_stocks",
                description="List all supported active NSE NIFTY 50 ticker symbols on QuantEdge and excluded delisted tickers.",
                input_model=EmptyToolInput,
                output_model=SupportedStocksOutput,
                handler=list_supported_stocks_tool,
                timeout_seconds=8.0,
            ),
            RegisteredTool(
                name="get_stock_snapshot",
                description="Get latest price, daily change, high/low/open/previous close, volume, market open/closed status, timestamp, and stale-data flag for a supported NSE ticker.",
                input_model=SymbolInput,
                output_model=StockSnapshotOutput,
                handler=get_stock_snapshot_tool,
                timeout_seconds=10.0,
            ),
            RegisteredTool(
                name="get_stock_chart_summary",
                description="Summarize historical or LIVE intraday chart performance (date range, start/end price, return %, high, low, trend direction, timestamp) for a supported NSE ticker.",
                input_model=ChartSummaryInput,
                output_model=StockChartSummaryOutput,
                handler=get_stock_chart_summary_tool,
                timeout_seconds=10.0,
            ),
            RegisteredTool(
                name="get_technical_indicators",
                description="Get QuantEdge's actually calculated technical indicators (RSI_14, SMA_20, daily_return, volatility_20) and note unsupported indicators (MACD, EMA, Bollinger Bands, ATR).",
                input_model=SymbolInput,
                output_model=TechnicalIndicatorsOutput,
                handler=get_technical_indicators_tool,
                timeout_seconds=10.0,
            ),
            RegisteredTool(
                name="get_prediction",
                description="Get the official QuantEdge Random Forest next-trading-day BUY/SELL/HOLD decision, target price, return %, classifier probability, heuristic confidence score, risk level, sentiment, and reasons.",
                input_model=SymbolInput,
                output_model=PredictionToolOutput,
                handler=get_prediction_tool,
                timeout_seconds=12.0,
            ),
            RegisteredTool(
                name="get_key_statistics",
                description="Get fundamental statistics (Market Cap in INR, P/E ratio, Dividend Yield %, volume, 50-day avg, 52-week high/low) and explicit missing fields for a supported NSE ticker.",
                input_model=SymbolInput,
                output_model=KeyStatisticsOutput,
                handler=get_key_statistics_tool,
                timeout_seconds=12.0,
            ),
            RegisteredTool(
                name="compare_stocks",
                description="Compare 2 to 5 supported NSE tickers side by side on price performance, QuantEdge predictions, technical indicators, fundamentals, and missing/stale fields.",
                input_model=CompareStocksInput,
                output_model=StockComparisonOutput,
                handler=compare_stocks_tool,
                timeout_seconds=18.0,
            ),
        ]
    )
