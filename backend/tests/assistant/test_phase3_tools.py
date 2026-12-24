"""Phase 3 tests: QuantEdge backend tools, allowlist, staleness, RAG+tool orchestration, and comparisons."""

from datetime import datetime, timedelta, timezone
import sys
import time as pytime
from pathlib import Path
from typing import Iterator, List

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.assistant.llm.base import (  # noqa: E402
    EmbeddingProvider,
    LLMMessage,
    LLMProvider,
    LLMProviderError,
    LLMResponse,
    LLMStepResult,
    LLMStreamChunk,
    ToolCallRequest,
    ToolSpec,
    ToolTurn,
)
from app.assistant.llm.factory import get_embedding_provider, get_llm_provider  # noqa: E402
from app.assistant.rag.ingestion import seed_default_knowledge  # noqa: E402
from app.assistant.tools import market_tools  # noqa: E402
from app.assistant.tools.registry import RegisteredTool, ToolRegistry, get_default_tool_registry  # noqa: E402
from app.assistant.tools.schemas import EmptyToolInput, StockSnapshotOutput  # noqa: E402
from app.database.db import Base, get_db  # noqa: E402
from app.database.models import StockData, TrainedModel  # noqa: E402
from app.main import app  # noqa: E402
from app.services.data_service import _latest_expected_trading_date  # noqa: E402
from app.ws_manager import manager  # noqa: E402


class ZeroEmbProvider(EmbeddingProvider):
    provider_name = "mock-emb"
    model_name = "mock-emb"
    dimensions = 4

    def is_configured(self) -> bool:
        return False

    def embed_texts(self, texts: List[str], *, task_type: str = "RETRIEVAL_DOCUMENT") -> List[List[float]]:
        del task_type
        return [[0.0] * 4 for _ in texts]


class MockToolOrchestratorLLM(LLMProvider):
    provider_name = "mock-gemini"
    model_name = "gemini-3.5-flash-lite"

    def __init__(self, script_steps: List[LLMStepResult] | None = None, fail_error: Exception | None = None) -> None:
        self._steps = list(script_steps or [])
        self._fail_error = fail_error
        self.observed_tool_turns: List[List[ToolTurn]] = []
        self.observed_system_prompts: List[str] = []

    def is_configured(self) -> bool:
        return True

    def generate(
        self,
        *,
        system_prompt: str,
        messages: List[LLMMessage],
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
    ) -> LLMResponse:
        del system_prompt, messages, temperature, max_output_tokens
        return LLMResponse(text="fallback", model_name=self.model_name)

    def stream(
        self,
        *,
        system_prompt: str,
        messages: List[LLMMessage],
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
    ) -> Iterator[LLMStreamChunk]:
        del system_prompt, messages, temperature, max_output_tokens
        yield LLMStreamChunk(text="stream", done=True, model_name=self.model_name)

    def step_with_tools(
        self,
        *,
        system_prompt: str,
        messages: List[LLMMessage],
        tools: List[ToolSpec],
        tool_turns: List[ToolTurn],
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
    ) -> LLMStepResult:
        del messages, tools, temperature, max_output_tokens
        self.observed_system_prompts.append(system_prompt)
        self.observed_tool_turns.append(list(tool_turns))
        if self._fail_error is not None:
            raise self._fail_error
        if self._steps:
            return self._steps.pop(0)
        return LLMStepResult(
            text="Default synthesized tool answer.",
            tool_calls=[],
            assistant_opaque=None,
            model_name=self.model_name,
            prompt_tokens=20,
            completion_tokens=15,
        )

    def stream_after_tools(
        self,
        *,
        system_prompt: str,
        messages: List[LLMMessage],
        tools: List[ToolSpec],
        tool_turns: List[ToolTurn],
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
    ) -> Iterator[LLMStreamChunk]:
        del system_prompt, messages, tools, temperature, max_output_tokens
        self.observed_tool_turns.append(list(tool_turns))
        if self._fail_error is not None:
            raise self._fail_error
        yield LLMStreamChunk(text="Streamed tool ", done=False, model_name=self.model_name)
        yield LLMStreamChunk(text="analysis complete.", done=False, model_name=self.model_name)
        yield LLMStreamChunk(text="", done=True, model_name=self.model_name, prompt_tokens=10, completion_tokens=8)


def _seed_sample_bars(db, ticker: str, days: int = 35, *, end_date=None, base_price: float = 1200.0):
    end_d = end_date or _latest_expected_trading_date()
    start_d = end_d - timedelta(days=days + 15)
    cur = start_d
    price = base_price
    added = 0
    while cur <= end_d:
        if cur.weekday() < 5:
            price += 2.5 if added % 3 != 0 else -1.5
            db.add(
                StockData(
                    ticker=ticker,
                    date=datetime(cur.year, cur.month, cur.day),
                    open=price - 1.0,
                    high=price + 3.0,
                    low=price - 3.0,
                    close=price,
                    volume=1_500_000.0,
                )
            )
            added += 1
        cur += timedelta(days=1)
    db.commit()


@pytest.fixture()
def phase3_env(tmp_path, monkeypatch):
    market_tools._SNAPSHOT_CACHE.clear()
    db_path = tmp_path / "phase3.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    with TestingSession() as db:
        _seed_sample_bars(db, "RELIANCE", days=45, base_price=1200.0)
        _seed_sample_bars(db, "TCS", days=45, base_price=2400.0)
        # Dead ticker should exist in DB to test exclusion
        _seed_sample_bars(db, "HDFC", days=10, base_price=2500.0)
        # Stale ticker 30 days behind
        _seed_sample_bars(
            db,
            "INFY",
            days=30,
            end_date=_latest_expected_trading_date() - timedelta(days=20),
            base_price=1400.0,
        )
        db.add(
            TrainedModel(
                ticker="RELIANCE",
                model_type="rf",
                classifier_blob=b"stub",
                regressor_blob=b"stub",
            )
        )
        db.commit()
        seed_default_knowledge(db, embedding_provider=ZeroEmbProvider())

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    def fake_make_prediction(ticker_symbol: str, model_type: str = "rf"):
        del model_type
        if ticker_symbol == "RELIANCE":
            return {
                "stock": "RELIANCE",
                "decision": "HOLD",
                "confidence": 0.59,
                "risk": "LOW",
                "current_price": 1225.6,
                "predicted_price": 1230.0,
                "predicted_return_pct": 0.36,
                "signal_strength_up": 0.52,
                "market_sentiment": "NEUTRAL",
                "reason": ["Regressor expects sideways movement to ₹1230.00 (+0.36%)."],
                "date": _latest_expected_trading_date().isoformat(),
                "features": {"rsi": 49.5, "rsi_label": "NEUTRAL", "sma": 1220.0, "volatility": 1.1},
                "week52": {"high": 1350.0, "low": 1100.0, "pct_from_high": -9.21, "pct_from_low": 11.42},
            }
        return {"error": f"Models for {ticker_symbol} not found. Please train first.", "decision": "HOLD", "current_price": 0}

    def fake_fundamentals(ticker_symbol: str):
        if ticker_symbol == "RELIANCE":
            return {
                "market_cap": 16_600_000_000_000.0,
                "volume_today": 5_000_000.0,
                "volume_avg": 8_000_000.0,
                "fifty_day_avg": 1240.0,
                "current_price": 1227.5,
                "previous_close": 1225.0,
                "pe_ratio": 20.4,
                "dividend_yield": 0.49,
            }
        return {}

    def fake_intraday(ticker_symbol: str):
        if ticker_symbol == "RELIANCE":
            return [
                {"time": 1798083900, "open": 1220.0, "high": 1225.0, "low": 1218.0, "close": 1222.0},
                {"time": 1798083960, "open": 1222.0, "high": 1228.0, "low": 1221.0, "close": 1227.5},
            ]
        return []

    monkeypatch.setattr(market_tools, "make_prediction", fake_make_prediction)
    monkeypatch.setattr(market_tools, "get_fundamentals", fake_fundamentals)
    monkeypatch.setattr(market_tools, "get_stock_intraday", fake_intraday)

    yield TestingSession, override_get_db
    app.dependency_overrides.clear()
    market_tools._SNAPSHOT_CACHE.clear()
    manager.last_ticks.clear()
    engine.dispose()


def test_every_registered_tool_and_validation(phase3_env, monkeypatch):
    TestingSession, _ = phase3_env
    registry = get_default_tool_registry()
    assert len(registry.list_specs()) == 7

    with TestingSession() as db:
        # 1. list_supported_stocks excludes dead HDFC
        r_list = registry.execute("list_supported_stocks", {}, db, request_id="t1")
        assert r_list["ok"] is True
        assert "RELIANCE" in r_list["data"]["tickers"]
        assert "HDFC" not in r_list["data"]["tickers"]

        # 2. Unsupported & dead symbols return structured error
        r_dead = registry.execute("get_stock_snapshot", {"symbol": "HDFC"}, db, request_id="t2")
        assert r_dead["ok"] is False and r_dead["error"]["code"] == "unsupported_symbol"
        r_bad = registry.execute("get_stock_snapshot", {"symbol": "NOTREAL"}, db, request_id="t3")
        assert r_bad["ok"] is False and r_bad["error"]["code"] == "unsupported_symbol"

        # 3. Disallowed / arbitrary tool rejected
        r_unknown = registry.execute("execute_sql", {"sql": "SELECT 1"}, db, request_id="t4")
        assert r_unknown["ok"] is False and r_unknown["error"]["code"] == "unknown_tool"

        # 4. Snapshot uses live WS tick when market open & tick fresh
        monkeypatch.setattr(market_tools, "is_nse_market_open", lambda: True)
        manager.last_ticks["RELIANCE"] = {
            "id": "RELIANCE.NS",
            "price": 1229.9,
            "time": int(datetime.now(timezone.utc).timestamp() * 1000),
            "is_stale": False,
            "previousClose": 1225.0,
            "dayVolume": 4_200_000,
        }
        r_snap = registry.execute("get_stock_snapshot", {"symbol": "reliance"}, db, request_id="t5")
        assert r_snap["ok"] is True
        assert r_snap["data"]["data_source"] == "websocket_live"
        assert r_snap["data"]["current_price"] == 1229.9
        assert r_snap["data"]["is_stale"] is False

        # 5. Stale stock triggers is_stale=True
        monkeypatch.setattr(market_tools, "is_nse_market_open", lambda: False)
        r_stale = registry.execute("get_stock_snapshot", {"symbol": "INFY"}, db, request_id="t6")
        assert r_stale["ok"] is True
        assert r_stale["data"]["is_stale"] is True
        assert r_stale["data"]["stale_reason"] is not None

        # 6. Chart summaries (1M and LIVE)
        r_1m = registry.execute("get_stock_chart_summary", {"symbol": "RELIANCE", "range": "1M"}, db, request_id="t7")
        assert r_1m["ok"] is True and r_1m["data"]["bar_count"] > 10
        r_live = registry.execute("get_stock_chart_summary", {"symbol": "RELIANCE", "range": "LIVE"}, db, request_id="t8")
        assert r_live["ok"] is True and r_live["data"]["bar_count"] == 2
        assert registry.execute("get_stock_chart_summary", {"symbol": "RELIANCE", "range": "BAD"}, db, request_id="t9")["ok"] is False

        # 7. Technical indicators return ONLY calculated ones & explicitly list unimplemented
        r_ind = registry.execute("get_technical_indicators", {"symbol": "RELIANCE"}, db, request_id="t10")
        assert r_ind["ok"] is True
        assert r_ind["data"]["rsi_14"] is not None
        assert r_ind["data"]["sma_20"] is not None
        assert "MACD" in r_ind["data"]["unimplemented_indicators"]

        # 8. Prediction returns real model output & explicit confidence definition; missing model fails honestly
        r_pred = registry.execute("get_prediction", {"symbol": "RELIANCE"}, db, request_id="t11")
        assert r_pred["ok"] is True and r_pred["data"]["available"] is True
        assert "not a statistically calibrated probability of profit" in r_pred["data"]["confidence_definition"].lower()

        r_pred_missing = registry.execute("get_prediction", {"symbol": "TCS"}, db, request_id="t12")
        assert r_pred_missing["ok"] is True and r_pred_missing["data"]["available"] is False

        # 9. Key statistics marks missing fundamentals explicitly as null
        r_stats_ok = registry.execute("get_key_statistics", {"symbol": "RELIANCE"}, db, request_id="t13")
        assert r_stats_ok["ok"] is True and r_stats_ok["data"]["pe_ratio"] == 20.4
        assert r_stats_ok["data"]["missing_fields"] == []

        r_stats_missing = registry.execute("get_key_statistics", {"symbol": "TCS"}, db, request_id="t14")
        assert r_stats_missing["ok"] is True
        assert "pe_ratio" in r_stats_missing["data"]["missing_fields"]
        assert r_stats_missing["data"]["pe_ratio"] is None

        # 10. Stock comparison handles available + missing fields honestly
        r_cmp = registry.execute("compare_stocks", {"symbols": ["RELIANCE", "TCS"], "range": "1M"}, db, request_id="t15")
        assert r_cmp["ok"] is True
        by_sym = {s["symbol"]: s for s in r_cmp["data"]["stocks"]}
        assert by_sym["RELIANCE"]["decision"] == "HOLD"
        assert "prediction" in by_sym["TCS"]["missing_fields"]


def test_tool_timeout_protection(phase3_env):
    TestingSession, _ = phase3_env

    def slow_handler(db, inp):
        del db, inp
        pytime.sleep(0.4)
        return StockSnapshotOutput(
            symbol="RELIANCE",
            yahoo_symbol="RELIANCE.NS",
            is_market_open=False,
            market_status="closed",
            data_source="slow",
            data_timestamp="2026-12-24T00:00:00Z",
            is_stale=False,
        )

    fast_timeout_registry = ToolRegistry(
        [
            RegisteredTool(
                name="slow_tool",
                description="Slow test tool",
                input_model=EmptyToolInput,
                output_model=StockSnapshotOutput,
                handler=slow_handler,
                timeout_seconds=0.05,
            )
        ]
    )
    with TestingSession() as db:
        res = fast_timeout_registry.execute("slow_tool", {}, db, request_id="timeout_test")
    assert res["ok"] is False
    assert res["error"]["code"] == "timeout"


def test_hybrid_rag_plus_multi_tool_chat_json_and_streaming(phase3_env):
    _, override_get_db = phase3_env
    mock_llm = MockToolOrchestratorLLM(
        script_steps=[
            LLMStepResult(
                text="",
                tool_calls=[
                    ToolCallRequest(id="c1", name="get_stock_snapshot", arguments={"symbol": "RELIANCE"}),
                    ToolCallRequest(id="c2", name="get_prediction", arguments={"symbol": "RELIANCE"}),
                    ToolCallRequest(id="c3", name="get_technical_indicators", arguments={"symbol": "RELIANCE"}),
                ],
                assistant_opaque=None,
                model_name="gemini-3.5-flash-lite",
                prompt_tokens=30,
                completion_tokens=10,
            ),
            LLMStepResult(
                text="RELIANCE shows HOLD with heuristic confidence 59% and RSI near neutral.",
                tool_calls=[],
                assistant_opaque=None,
                model_name="gemini-3.5-flash-lite",
                prompt_tokens=80,
                completion_tokens=25,
            ),
        ]
    )

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_llm_provider] = lambda: mock_llm
    app.dependency_overrides[get_embedding_provider] = lambda: ZeroEmbProvider()

    with TestClient(app) as client:
        # Verify /api/assistant/health exposes current phase & registered tools
        h = client.get("/api/assistant/health")
        assert h.status_code == 200
        assert h.json()["phase"] == "phase4_orchestrated"
        assert "compare_stocks" in h.json()["registered_tools"]

        # JSON mode: combines RAG + 3 live tools
        r_json = client.post(
            "/api/assistant/chat",
            headers={"X-Assistant-Session": "phase3_session_1"},
            json={
                "message": "Should I consider buying RELIANCE based on its current QuantEdge prediction and confidence?",
                "stream": False,
                "context": {"page": "stock_detail", "selected_symbol": "RELIANCE", "chart_range": "1Y"},
            },
        )
        assert r_json.status_code == 200
        body = r_json.json()
        assert len(body["tool_traces"]) == 3
        assert {t["tool_name"] for t in body["tool_traces"]} == {
            "get_stock_snapshot",
            "get_prediction",
            "get_technical_indicators",
        }
        assert len(body["key_facts"]) >= 3
        assert len(body["sources"]) >= 1
        assert "<retrieved_reference_material>" in mock_llm.observed_system_prompts[0]

        # Session isolation check
        conv_id = body["conversation_id"]
        assert client.get(f"/api/assistant/conversations/{conv_id}", headers={"X-Assistant-Session": "phase3_other_user"}).status_code == 404

        # SSE Streaming mode with tool call -> tool_calls + content_delta + sources + message_complete
        mock_llm._steps = [
            LLMStepResult(
                text="",
                tool_calls=[
                    ToolCallRequest(id="c4", name="compare_stocks", arguments={"symbols": ["RELIANCE", "TCS"], "range": "1Y"}),
                ],
                assistant_opaque=None,
                model_name="gemini-3.5-flash-lite",
            )
        ]
        with client.stream(
            "POST",
            "/api/assistant/chat",
            headers={"X-Assistant-Session": "phase3_session_1"},
            json={"conversation_id": conv_id, "message": "Compare RELIANCE and TCS", "stream": True},
        ) as resp:
            assert resp.status_code == 200
            stream_text = "".join(resp.iter_text())
        assert "event: tool_calls" in stream_text
        assert "event: content_delta" in stream_text
        assert "event: sources" in stream_text
        assert "event: message_complete" in stream_text

        # LLM provider error fails honestly (502), never fabricating a prediction
        mock_llm._fail_error = LLMProviderError("Gemini timeout")
        r_err = client.post(
            "/api/assistant/chat",
            headers={"X-Assistant-Session": "phase3_session_1"},
            json={"message": "Analyze RELIANCE", "stream": False},
        )
        assert r_err.status_code == 502
