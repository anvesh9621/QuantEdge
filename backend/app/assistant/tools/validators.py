"""Symbol validation, IST market-hours checks, and staleness helpers."""

from datetime import date, datetime, timezone
from typing import List, Optional, Tuple
from zoneinfo import ZoneInfo

from sqlalchemy.orm import Session

from app.assistant.tools.schemas import ToolExecutionError
from app.database.models import StockData
from app.services.data_service import _latest_expected_trading_date

IST = ZoneInfo("Asia/Kolkata")
DEAD_TICKERS = {"HDFC", "HDFC.NS", "MM", "MM.NS"}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def is_nse_market_open(now_utc: Optional[datetime] = None) -> bool:
    """Matches frontend/Dashboard.jsx NSE market-hours logic (Mon-Fri 09:15-15:30 IST)."""
    ref = now_utc or datetime.now(timezone.utc)
    now_ist = ref.astimezone(IST)
    if now_ist.weekday() >= 5:
        return False
    hm = now_ist.hour * 60 + now_ist.minute
    return (9 * 60 + 15) <= hm < (15 * 60 + 30)


def get_active_tickers(db: Session) -> List[str]:
    rows = db.query(StockData.ticker).distinct().all()
    tickers = [
        r[0]
        for r in rows
        if r[0].upper() not in DEAD_TICKERS and r[0].upper().replace(".NS", "") not in DEAD_TICKERS
    ]
    return sorted(tickers)


def validate_supported_symbol(db: Session, symbol: str) -> str:
    cleaned = symbol.strip().upper().replace(".NS", "")
    active = get_active_tickers(db)
    if cleaned in DEAD_TICKERS:
        raise ToolExecutionError(
            "unsupported_symbol",
            f"Ticker '{cleaned}' is excluded as a retired/merged symbol on QuantEdge.",
            {"excluded": sorted(DEAD_TICKERS), "sample_supported": active[:10]},
        )
    if cleaned not in active:
        raise ToolExecutionError(
            "unsupported_symbol",
            f"Ticker '{cleaned}' is not in QuantEdge's supported NIFTY 50 database.",
            {"supported_count": len(active), "sample_supported": active[:10]},
        )
    return cleaned


def compute_bar_staleness(latest_bar_date: Optional[date]) -> Tuple[bool, Optional[str]]:
    if latest_bar_date is None:
        return True, "No historical price bars exist in database."
    expected = _latest_expected_trading_date()
    # Count weekday gaps between latest_bar_date and latest expected session
    gap_days = (expected - latest_bar_date).days
    if gap_days > 3:
        return (
            True,
            f"Latest stored daily bar is {latest_bar_date.isoformat()}, which is behind expected trading date {expected.isoformat()}.",
        )
    return False, None
