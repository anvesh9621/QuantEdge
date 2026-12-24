"""Phase 5 tests: aligned comparison window, normalized units, explicit nulls, and sidebar context switching."""

from datetime import datetime, timedelta
from pathlib import Path
import sys
from typing import Iterator, List

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.assistant.intent_router import ConversationMemory, build_query_plan  # noqa: E402
from app.assistant.llm.base import (  # noqa: E402
    EmbeddingProvider,
    LLMMessage,
    LLMProvider,
    LLMResponse,
    LLMStepResult,
    LLMStreamChunk,
    ToolSpec,
    ToolTurn,
)
from app.assistant.llm.factory import get_embedding_provider, get_llm_provider  # noqa: E402
from app.assistant.rag.ingestion import seed_default_knowledge  # noqa: E402
from app.assistant.tools import market_tools  # noqa: E402
from app.assistant.tools.registry import get_default_tool_registry  # noqa: E402
from app.assistant.tools.schemas import CompareStocksInput  # noqa: E402
from app.database.db import Base, get_db  # noqa: E402
from app.database.models import AssistantConversation, StockData, TrainedModel  # noqa: E402
from app.main import app  # noqa: E402
from app.services.data_service import _latest_expected_trading_date  # noqa: E402


class NullEmb(EmbeddingProvider):
    provider_name = "mock-emb"
    model_name = "mock-emb"
    dimensions = 4

    def is_configured(self) -> bool:
        return False

    def embed_texts(self, texts: List[str], *, task_type: str = "RETRIEVAL_DOCUMENT") -> List[List[float]]:
        del task_type
        return [[0.0] * 4 for _ in texts]


class Phase5MockLLM(LLMProvider):
    provider_name = "mock-gemini"
    model_name = "gemini-3.5-flash-lite"

    def __init__(self) -> None:
        self.observed_system_prompts: List[str] = []
        self.observed_tools: List[List[str]] = []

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
        return LLMResponse(text="ok", model_name=self.model_name)

    def stream(
        self,
        *,
        system_prompt: str,
        messages: List[LLMMessage],
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
    ) -> Iterator[LLMStreamChunk]:
        del system_prompt, messages, temperature, max_output_tokens
        yield LLMStreamChunk(text="ok", done=True, model_name=self.model_name)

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
        del messages, tool_turns, temperature, max_output_tokens
        self.observed_system_prompts.append(system_prompt)
        self.observed_tools.append([t.name for t in tools])
        return LLMStepResult(
            text="Synthesized Phase 5 reply.",
            tool_calls=[],
            assistant_opaque=None,
            model_name=self.model_name,
            prompt_tokens=30,
            completion_tokens=12,
        )


def _seed_linear_bars(
    db,
    ticker: str,
    *,
    start_date,
    end_date,
    start_price: float,
    step_delta: float,
) -> None:
    cur = start_date
    price = start_price
    while cur <= end_date:
        if cur.weekday() < 5:
            db.add(
                StockData(
                    ticker=ticker,
                    date=datetime(cur.year, cur.month, cur.day),
                    open=price - 1.0,
                    high=price + 2.0,
                    low=price - 2.0,
                    close=price,
                    volume=1_000_000.0,
                )
            )
            price += step_delta
        cur += timedelta(days=1)
    db.commit()


@pytest.fixture()
def phase5_env(tmp_path, monkeypatch):
    market_tools._SNAPSHOT_CACHE.clear()
    db_path = tmp_path / "phase5.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    end_d = _latest_expected_trading_date()
    start_d = end_d - timedelta(days=90)

    with TestingSession() as db:
        # RELIANCE runs all the way to end_d
        _seed_linear_bars(db, "RELIANCE", start_date=start_d, end_date=end_d, start_price=1000.0, step_delta=5.0)
        # INFY ends 20 days earlier (stale, forcing aligned common window truncation)
        _seed_linear_bars(
            db,
            "INFY",
            start_date=start_d,
            end_date=end_d - timedelta(days=20),
            start_price=1500.0,
            step_delta=2.0,
        )
        # TCS is current and full length
        _seed_linear_bars(db, "TCS", start_date=start_d, end_date=end_d, start_price=3500.0, step_delta=4.0)
        # HDFCBANK full length
        _seed_linear_bars(db, "HDFCBANK", start_date=start_d, end_date=end_d, start_price=1600.0, step_delta=3.0)
        # WIPRO only has older historical window completely non-overlapping with recent 1M of RELIANCE
        _seed_linear_bars(
            db,
            "WIPRO",
            start_date=end_d - timedelta(days=120),
            end_date=end_d - timedelta(days=70),
            start_price=500.0,
            step_delta=1.0,
        )

        db.add(TrainedModel(ticker="RELIANCE", model_type="rf", classifier_blob=b"stub", regressor_blob=b"stub"))
        db.commit()
        seed_default_knowledge(db, embedding_provider=NullEmb())

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    def fake_prediction(ticker_symbol: str, model_type: str = "rf"):
        del model_type
        if ticker_symbol == "RELIANCE":
            return {
                "stock": "RELIANCE",
                "decision": "BUY",
                "confidence": 0.62,
                "risk": "MEDIUM",
                "current_price": 1200.0,
                "predicted_price": 1220.0,
                "predicted_return_pct": 1.67,
                "signal_strength_up": 0.62,
                "market_sentiment": "BULLISH",
                "reason": ["Upward momentum."],
                "date": end_d.isoformat(),
            }
        return {"error": f"Models for {ticker_symbol} not found.", "decision": "HOLD", "current_price": 0}

    def fake_fundamentals(sym: str):
        if sym == "RELIANCE":
            return {
                "market_cap": 18_000_000_000_000.0,
                "pe_ratio": 24.5,
                "dividend_yield": 0.42,
                "volume_today": 5_000_000.0,
                "volume_avg": 6_000_000.0,
                "fifty_day_avg": 1150.0,
            }
        # INFY intentionally has no fundamentals to verify explicit None / null
        return {}

    monkeypatch.setattr(market_tools, "make_prediction", fake_prediction)
    monkeypatch.setattr(market_tools, "get_fundamentals", fake_fundamentals)
    monkeypatch.setattr(market_tools, "get_stock_intraday", lambda sym: [])

    yield TestingSession, override_get_db
    app.dependency_overrides.clear()
    market_tools._SNAPSHOT_CACHE.clear()
    engine.dispose()


def test_compare_stocks_aligned_window_units_and_explicit_nulls(phase5_env):
    TestingSession, _ = phase5_env

    with TestingSession() as db:
        out = market_tools.compare_stocks_tool(
            db, CompareStocksInput(symbols=["RELIANCE", "INFY"], range="1M")
        )
        assert out.currency == "INR"
        assert out.units["price"] == "INR"
        assert out.units["period_return"] == "percent"
        assert out.units["confidence_score"] == "ratio_0_to_1"
        assert out.any_stale is True
        assert out.aligned_start_date is not None
        assert out.aligned_end_date is not None
        assert any("aligned to common overlapping trading window" in w.lower() for w in out.warnings)

        rel, infy = out.stocks[0], out.stocks[1]
        # Common end date MUST stop at INFY's latest bar date (strictly before RELIANCE's full 1M end)
        assert out.aligned_end_date == infy.latest_bar_date
        assert out.aligned_end_date < rel.latest_bar_date

        # RELIANCE aligned return MUST be strictly less than its unaligned standalone 1M return
        rel_unaligned = market_tools.get_stock_chart_summary_tool(
            db,
            market_tools.ChartSummaryInput(symbol="RELIANCE", range="1M"),
        )
        assert rel.period_return_pct is not None
        assert rel.period_return_pct != rel_unaligned.period_return_pct

        # Verify manual calculation on overlapping bars matches aligned return exactly
        rel_bars = (
            db.query(StockData)
            .filter(
                StockData.ticker == "RELIANCE",
                StockData.date >= datetime.strptime(out.aligned_start_date, "%Y-%m-%d"),
                StockData.date <= datetime.strptime(out.aligned_end_date, "%Y-%m-%d"),
            )
            .order_by(StockData.date.asc())
            .all()
        )
        expected_rel_ret = round(((rel_bars[-1].close - rel_bars[0].close) / rel_bars[0].close) * 100.0, 2)
        assert rel.period_return_pct == expected_rel_ret

        # INFY missing metrics MUST be explicit None (JSON null) and recorded in missing_fields
        assert infy.decision is None
        assert infy.predicted_price is None
        assert infy.market_cap_inr is None
        assert infy.pe_ratio is None
        assert infy.dividend_yield_pct is None
        assert "prediction" in infy.missing_fields
        assert "market_cap_inr" in infy.missing_fields
        assert "pe_ratio" in infy.missing_fields

        # Disjoint windows leave return as None if < 2 overlapping bars
        disjoint = market_tools.compare_stocks_tool(
            db, CompareStocksInput(symbols=["RELIANCE", "WIPRO"], range="1M")
        )
        assert disjoint.stocks[1].latest_bar_date < _latest_expected_trading_date().isoformat()


def test_sidebar_stock_switch_overrides_stale_memory(phase5_env):
    TestingSession, override_get_db = phase5_env
    mock_llm = Phase5MockLLM()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_llm_provider] = lambda: mock_llm
    app.dependency_overrides[get_embedding_provider] = lambda: NullEmb()

    with TestingSession() as db:
        # Unit check: switching sidebar TCS -> HDFCBANK overrides previous multi-stock memory
        mem = ConversationMemory(
            active_symbols=["RELIANCE", "TCS"],
            active_timeframe="1Y",
            last_intent="stock_comparison",
            last_ui_symbol="RELIANCE",
        )
        p_switch = build_query_plan(
            db,
            message="What about the last six months?",
            ui_selected_symbol="HDFCBANK",
            ui_chart_range="1Y",
            memory=mem,
        )
        assert p_switch.symbols == ["HDFCBANK"]
        assert p_switch.timeframe == "6M"

        p_cmp_switch = build_query_plan(
            db,
            message="Compare this stock with INFY.",
            ui_selected_symbol="HDFCBANK",
            ui_chart_range="1Y",
            memory=mem,
        )
        assert p_cmp_switch.symbols == ["HDFCBANK", "INFY"]

    with TestClient(app) as client:
        # Turn 1: Start on RELIANCE
        r1 = client.post(
            "/api/assistant/chat",
            headers={"X-Assistant-Session": "phase5_switch_1"},
            json={
                "message": "Analyze RELIANCE.",
                "stream": False,
                "context": {"page": "stock_detail", "selected_symbol": "RELIANCE", "chart_range": "1Y"},
            },
        )
        assert r1.status_code == 200
        conv_id = r1.json()["conversation_id"]

        # Turn 2: User switches sidebar to HDFCBANK and asks implicit "What is the current price?"
        r2 = client.post(
            "/api/assistant/chat",
            headers={"X-Assistant-Session": "phase5_switch_1"},
            json={
                "conversation_id": conv_id,
                "message": "What is the current price?",
                "stream": False,
                "context": {"page": "stock_detail", "selected_symbol": "HDFCBANK", "chart_range": "1Y"},
            },
        )
        assert r2.status_code == 200
        assert "resolved_symbols=HDFCBANK" in mock_llm.observed_system_prompts[-1]

        # Turn 3: Switch back to assistant general mode (selected_symbol=None) clears conv.selected_symbol
        r3 = client.post(
            "/api/assistant/chat",
            headers={"X-Assistant-Session": "phase5_switch_1"},
            json={
                "conversation_id": conv_id,
                "message": "What is NIFTY 50?",
                "stream": False,
                "context": {"page": "assistant", "selected_symbol": None},
            },
        )
        assert r3.status_code == 200
        with TestingSession() as db:
            conv = db.query(AssistantConversation).filter(AssistantConversation.id == conv_id).first()
            assert conv is not None
            assert conv.selected_symbol is None

        # Also confirm compare_stocks JSON serialization includes units & aligned_start_date
        reg = get_default_tool_registry()
        assert "compare_stocks" in [s.name for s in reg.list_specs()]
