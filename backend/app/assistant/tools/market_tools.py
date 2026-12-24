"""Provider-independent allowlisted QuantEdge backend tools reusing existing services."""

from datetime import datetime, timedelta, timezone
from time import time
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from sqlalchemy.orm import Session

from app.assistant.tools.schemas import (
    ChartSummaryInput,
    ComparedStockEntry,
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
)
from app.assistant.tools.validators import (
    DEAD_TICKERS,
    IST,
    compute_bar_staleness,
    get_active_tickers,
    is_nse_market_open,
    utc_now_iso,
    validate_supported_symbol,
)
from app.database.models import StockData, TrainedModel
from app.ml.features import calculate_features
from app.ml.predict import _classify_rsi, make_prediction
from app.ml.train import FEATURES
from app.routes.api import get_fundamentals, get_stock_intraday
from app.services.data_service import YAHOO_TICKER_MAP, to_yf_symbol
from app.ws_manager import manager

_SNAPSHOT_CACHE: Dict[str, Tuple[float, dict]] = {}
_SNAPSHOT_CACHE_TTL_OPEN = 10.0
_SNAPSHOT_CACHE_TTL_CLOSED = 120.0


def _load_stock_df_from_db(db: Session, symbol: str) -> pd.DataFrame:
    rows = (
        db.query(
            StockData.date,
            StockData.open,
            StockData.high,
            StockData.low,
            StockData.close,
            StockData.volume,
        )
        .filter(StockData.ticker == symbol)
        .order_by(StockData.date.asc())
        .all()
    )
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    return df.drop_duplicates(subset=["date"]).sort_values(by="date").reset_index(drop=True)


def _clean_opt_float(val) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if pd.isna(f) or f == 0.0:
        return None
    return round(f, 4)


def list_supported_stocks_tool(db: Session, _inp: EmptyToolInput) -> SupportedStocksOutput:
    tickers = get_active_tickers(db)
    return SupportedStocksOutput(
        count=len(tickers),
        tickers=tickers,
        excluded_dead_tickers=sorted({t.replace(".NS", "") for t in DEAD_TICKERS}),
        yahoo_symbol_remaps=dict(YAHOO_TICKER_MAP),
        data_timestamp=utc_now_iso(),
        is_stale=False,
    )


def get_stock_snapshot_tool(db: Session, inp: SymbolInput) -> StockSnapshotOutput:
    symbol = validate_supported_symbol(db, inp.symbol)
    market_open = is_nse_market_open()
    ttl = _SNAPSHOT_CACHE_TTL_OPEN if market_open else _SNAPSHOT_CACHE_TTL_CLOSED

    cached = _SNAPSHOT_CACHE.get(symbol)
    if cached and (time() - cached[0]) < ttl:
        return StockSnapshotOutput(**cached[1])

    warnings: List[str] = []
    yf_sym = to_yf_symbol(symbol)

    latest_rows = (
        db.query(StockData)
        .filter(StockData.ticker == symbol)
        .order_by(StockData.date.desc())
        .limit(2)
        .all()
    )
    latest_bar = latest_rows[0] if latest_rows else None
    prev_bar = latest_rows[1] if len(latest_rows) > 1 else None
    latest_bar_date = latest_bar.date.date() if latest_bar else None
    is_stale, stale_reason = compute_bar_staleness(latest_bar_date)

    ws_tick = manager.last_ticks.get(symbol)
    ws_ts_dt: Optional[datetime] = None
    ws_fresh = False
    if ws_tick and ws_tick.get("price"):
        try:
            ws_ts_dt = datetime.fromtimestamp(float(ws_tick["time"]) / 1000.0, tz=timezone.utc)
            ws_fresh = (datetime.now(timezone.utc) - ws_ts_dt).total_seconds() < 300
        except Exception:
            ws_ts_dt = None

    if market_open and ws_tick and ws_tick.get("price") and not ws_tick.get("is_stale") and ws_fresh:
        price = float(ws_tick["price"])
        prev_close = _clean_opt_float(ws_tick.get("previousClose")) or (
            round(float(latest_bar.close), 2) if latest_bar else None
        )
        change = _clean_opt_float(ws_tick.get("change"))
        change_pct = _clean_opt_float(ws_tick.get("changePercent"))
        if change is None and prev_close:
            change = round(price - prev_close, 2)
            change_pct = round((change / prev_close) * 100.0, 2)
        out = StockSnapshotOutput(
            symbol=symbol,
            yahoo_symbol=yf_sym,
            current_price=round(price, 2),
            daily_change=change,
            daily_change_percent=change_pct,
            day_open=_clean_opt_float(ws_tick.get("openPrice")),
            day_high=_clean_opt_float(ws_tick.get("dayHigh")),
            day_low=_clean_opt_float(ws_tick.get("dayLow")),
            previous_close=prev_close,
            volume=_clean_opt_float(ws_tick.get("dayVolume")),
            is_market_open=True,
            market_status="open",
            data_source="websocket_live",
            latest_bar_date=latest_bar_date.isoformat() if latest_bar_date else None,
            data_timestamp=ws_ts_dt.isoformat().replace("+00:00", "Z") if ws_ts_dt else utc_now_iso(),
            is_stale=False,
            warnings=warnings,
        )
        _SNAPSHOT_CACHE[symbol] = (time(), out.model_dump())
        return out

    # Fallback when WS tick unavailable or market closed -> check cached/live fundamentals during open hours, else EOD bar
    fund: dict = {}
    if market_open:
        try:
            fund = get_fundamentals(symbol) or {}
        except Exception as exc:
            warnings.append(f"Live quote fetch fallback warning: {exc}")

    if market_open and fund.get("current_price"):
        cur = float(fund["current_price"])
        prev_c = _clean_opt_float(fund.get("previous_close")) or (
            round(float(latest_bar.close), 2) if latest_bar else None
        )
        chg = round(cur - prev_c, 2) if prev_c else None
        chg_pct = round((chg / prev_c) * 100.0, 2) if (chg is not None and prev_c) else None
        out = StockSnapshotOutput(
            symbol=symbol,
            yahoo_symbol=yf_sym,
            current_price=round(cur, 2),
            daily_change=chg,
            daily_change_percent=chg_pct,
            previous_close=prev_c,
            volume=_clean_opt_float(fund.get("volume_today")),
            is_market_open=True,
            market_status="open",
            data_source="yahoo_v8_chart",
            latest_bar_date=latest_bar_date.isoformat() if latest_bar_date else None,
            data_timestamp=utc_now_iso(),
            is_stale=is_stale,
            stale_reason=stale_reason,
            warnings=warnings,
        )
        _SNAPSHOT_CACHE[symbol] = (time(), out.model_dump())
        return out

    if latest_bar is None:
        return StockSnapshotOutput(
            symbol=symbol,
            yahoo_symbol=yf_sym,
            is_market_open=market_open,
            market_status="open" if market_open else "closed",
            data_source="postgresql_stock_data",
            data_timestamp=utc_now_iso(),
            is_stale=True,
            stale_reason="No historical price data available in database.",
            warnings=["No OHLCV bars found for this ticker."],
        )

    close_val = float(latest_bar.close)
    prev_val = float(prev_bar.close) if prev_bar else None
    chg = round(close_val - prev_val, 2) if prev_val else None
    chg_pct = round((chg / prev_val) * 100.0, 2) if (chg is not None and prev_val) else None
    if market_open:
        warnings.append("Live stream unavailable right now; showing latest stored daily close.")

    out = StockSnapshotOutput(
        symbol=symbol,
        yahoo_symbol=yf_sym,
        current_price=round(close_val, 2),
        daily_change=chg,
        daily_change_percent=chg_pct,
        day_open=round(float(latest_bar.open), 2),
        day_high=round(float(latest_bar.high), 2),
        day_low=round(float(latest_bar.low), 2),
        previous_close=round(prev_val, 2) if prev_val else None,
        volume=round(float(latest_bar.volume), 2) if latest_bar.volume else None,
        is_market_open=market_open,
        market_status="open" if market_open else "closed",
        data_source="postgresql_stock_data_eod",
        latest_bar_date=latest_bar_date.isoformat() if latest_bar_date else None,
        data_timestamp=f"{latest_bar_date.isoformat()}T10:00:00Z" if latest_bar_date else utc_now_iso(),
        is_stale=is_stale or market_open,
        stale_reason=stale_reason or ("Market is open and live feed is disconnected." if market_open else None),
        warnings=warnings,
    )
    _SNAPSHOT_CACHE[symbol] = (time(), out.model_dump())
    return out


def get_stock_chart_summary_tool(db: Session, inp: ChartSummaryInput) -> StockChartSummaryOutput:
    symbol = validate_supported_symbol(db, inp.symbol)

    if inp.range == "LIVE":
        bars = get_stock_intraday(symbol)
        if not bars:
            return StockChartSummaryOutput(
                symbol=symbol,
                range="LIVE",
                bar_count=0,
                trend_direction="unavailable",
                data_source="yahoo_v8_intraday_1m",
                data_timestamp=utc_now_iso(),
                is_stale=True,
                stale_reason="Intraday 1-minute bars are currently unavailable.",
                warnings=["No intraday bars returned for LIVE timeframe."],
            )
        start_p = float(bars[0]["open"])
        end_p = float(bars[-1]["close"])
        ret_pct = round(((end_p - start_p) / start_p) * 100.0, 2) if start_p else None
        p_high = round(max(float(b["high"]) for b in bars), 2)
        p_low = round(min(float(b["low"]) for b in bars), 2)
        start_dt = datetime.fromtimestamp(int(bars[0]["time"]) - 19800, tz=timezone.utc).astimezone(IST)
        end_dt = datetime.fromtimestamp(int(bars[-1]["time"]) - 19800, tz=timezone.utc).astimezone(IST)
        trend = "upward" if (ret_pct or 0) > 0.3 else ("downward" if (ret_pct or 0) < -0.3 else "sideways")
        return StockChartSummaryOutput(
            symbol=symbol,
            range="LIVE",
            start_date=start_dt.isoformat(),
            end_date=end_dt.isoformat(),
            bar_count=len(bars),
            start_price=round(start_p, 2),
            end_price=round(end_p, 2),
            period_return_pct=ret_pct,
            period_high=p_high,
            period_low=p_low,
            avg_volume=None,
            trend_direction=trend,
            data_source="yahoo_v8_intraday_1m",
            data_timestamp=utc_now_iso(),
            is_stale=False,
        )

    df = _load_stock_df_from_db(db, symbol)
    if df.empty:
        return StockChartSummaryOutput(
            symbol=symbol,
            range=inp.range,
            bar_count=0,
            trend_direction="unavailable",
            data_source="postgresql_stock_data",
            data_timestamp=utc_now_iso(),
            is_stale=True,
            stale_reason="No historical data available in PostgreSQL.",
        )

    max_dt = df["date"].max()
    lookback_days = {"1M": 30, "6M": 180, "1Y": 365, "5Y": 1825}.get(inp.range)
    if lookback_days is not None:
        cutoff = max_dt - timedelta(days=lookback_days)
        sliced = df[df["date"] >= cutoff]
    else:
        sliced = df

    if sliced.empty:
        sliced = df.tail(1)

    start_p = float(sliced.iloc[0]["close"])
    end_p = float(sliced.iloc[-1]["close"])
    ret_pct = round(((end_p - start_p) / start_p) * 100.0, 2) if start_p else None
    latest_date = sliced.iloc[-1]["date"].date()
    is_stale, stale_reason = compute_bar_staleness(latest_date)
    trend = "upward" if (ret_pct or 0) > 2.0 else ("downward" if (ret_pct or 0) < -2.0 else "sideways")
    avg_vol = float(sliced["volume"].dropna().mean()) if not sliced["volume"].dropna().empty else None

    return StockChartSummaryOutput(
        symbol=symbol,
        range=inp.range,
        start_date=sliced.iloc[0]["date"].strftime("%Y-%m-%d"),
        end_date=latest_date.isoformat(),
        bar_count=len(sliced),
        start_price=round(start_p, 2),
        end_price=round(end_p, 2),
        period_return_pct=ret_pct,
        period_high=round(float(sliced["high"].max()), 2),
        period_low=round(float(sliced["low"].min()), 2),
        avg_volume=round(avg_vol, 2) if avg_vol is not None else None,
        trend_direction=trend,
        data_source="postgresql_stock_data",
        data_timestamp=f"{latest_date.isoformat()}T10:00:00Z",
        is_stale=is_stale,
        stale_reason=stale_reason,
    )


def get_technical_indicators_tool(db: Session, inp: SymbolInput) -> TechnicalIndicatorsOutput:
    symbol = validate_supported_symbol(db, inp.symbol)
    implemented = list(FEATURES)
    unimplemented = ["MACD", "EMA", "Bollinger Bands", "ATR"]
    warnings = [
        "QuantEdge currently computes only SMA_20, RSI_14, daily_return, and volatility_20. MACD, EMA, Bollinger Bands, and ATR are not implemented."
    ]

    raw_df = _load_stock_df_from_db(db, symbol)
    if raw_df.empty:
        return TechnicalIndicatorsOutput(
            symbol=symbol,
            implemented_indicators=implemented,
            unimplemented_indicators=unimplemented,
            data_timestamp=utc_now_iso(),
            is_stale=True,
            stale_reason=f"No data available for ticker {symbol}",
            warnings=warnings,
        )

    df = calculate_features(raw_df, for_training=False)

    if df.empty:
        return TechnicalIndicatorsOutput(
            symbol=symbol,
            implemented_indicators=implemented,
            unimplemented_indicators=unimplemented,
            data_timestamp=utc_now_iso(),
            is_stale=True,
            stale_reason="Insufficient bars (minimum 20 trading days required for SMA_20/volatility_20).",
            warnings=warnings,
        )

    latest = df.iloc[-1]
    as_of_date = latest["date"].date()
    is_stale, stale_reason = compute_bar_staleness(as_of_date)
    close_val = float(latest["close"])
    sma_val = float(latest["SMA_20"])
    rsi_val = float(latest["RSI_14"])
    daily_ret_pct = float(latest["daily_return"]) * 100.0
    vol_val = float(latest["volatility_20"])
    vs_sma_pct = ((close_val - sma_val) / sma_val) * 100.0 if sma_val else None

    return TechnicalIndicatorsOutput(
        symbol=symbol,
        as_of_date=as_of_date.isoformat(),
        latest_close=round(close_val, 2),
        rsi_14=round(rsi_val, 2),
        rsi_label=_classify_rsi(rsi_val),
        sma_20=round(sma_val, 2),
        price_vs_sma_20_pct=round(vs_sma_pct, 2) if vs_sma_pct is not None else None,
        daily_return_pct=round(daily_ret_pct, 2),
        volatility_20_pct=round(vol_val, 4),
        implemented_indicators=implemented,
        unimplemented_indicators=unimplemented,
        data_timestamp=f"{as_of_date.isoformat()}T10:00:00Z",
        is_stale=is_stale,
        stale_reason=stale_reason,
        warnings=warnings,
    )


def get_prediction_tool(db: Session, inp: SymbolInput) -> PredictionToolOutput:
    symbol = validate_supported_symbol(db, inp.symbol)
    conf_def = (
        "Heuristic multi-signal score bounded between 0.40 and 0.99 derived from regressor return, "
        "classifier up/down probability, RSI thresholds (<35 / >65), and volatility dampening. "
        "NOT a statistically calibrated probability of profit."
    )
    res = make_prediction(ticker_symbol=symbol, model_type="rf")

    if "error" in res:
        return PredictionToolOutput(
            symbol=symbol,
            available=False,
            confidence_definition=conf_def,
            features_used=list(FEATURES),
            generated_at=utc_now_iso(),
            is_stale=True,
            stale_reason=res["error"],
            error=res["error"],
            warnings=["Prediction models are not yet available for this ticker."],
        )

    tm = (
        db.query(TrainedModel)
        .filter(TrainedModel.ticker == symbol, TrainedModel.model_type == "rf")
        .first()
    )
    cutoff_str = res.get("date")
    cutoff_date = datetime.strptime(cutoff_str, "%Y-%m-%d").date() if cutoff_str else None
    is_stale, stale_reason = compute_bar_staleness(cutoff_date)

    return PredictionToolOutput(
        symbol=symbol,
        available=True,
        decision=res["decision"],
        reference_price=res["current_price"],
        predicted_price=res["predicted_price"],
        predicted_return_pct=res["predicted_return_pct"],
        classifier_up_probability=res["signal_strength_up"],
        confidence_score=res["confidence"],
        confidence_definition=conf_def,
        risk_level=res["risk"],
        market_sentiment=res["market_sentiment"],
        reasons=list(res.get("reason") or []),
        features_used=list(FEATURES),
        data_cutoff_date=cutoff_str,
        model_updated_at=tm.updated_at.isoformat() + "Z" if tm and tm.updated_at else None,
        generated_at=utc_now_iso(),
        is_stale=is_stale,
        stale_reason=stale_reason,
        warnings=[
            "Model predictions are statistical next-trading-day estimates using 4 technical features only; no news or fundamentals are modeled."
        ],
    )


def get_key_statistics_tool(db: Session, inp: SymbolInput) -> KeyStatisticsOutput:
    symbol = validate_supported_symbol(db, inp.symbol)
    warnings: List[str] = []
    sources: List[str] = []

    fund: dict = {}
    try:
        fund = get_fundamentals(symbol) or {}
        if fund:
            sources.extend(["Yahoo Finance v8 chart", "Screener.in"])
    except Exception as exc:
        warnings.append(f"Fundamentals provider failed: {exc}")

    # Compute 52-week stats directly from stock_data (last 252 trading days)
    recent_rows = (
        db.query(StockData.date, StockData.close)
        .filter(StockData.ticker == symbol)
        .order_by(StockData.date.desc())
        .limit(252)
        .all()
    )
    w52_high = None
    w52_low = None
    pct_high = None
    pct_low = None
    latest_date = None
    if recent_rows:
        sources.append("PostgreSQL stock_data")
        closes = [float(r[1]) for r in recent_rows if r[1] is not None]
        latest_date = recent_rows[0][0].date()
        if closes:
            latest_c = closes[0]
            w52_high = round(max(closes), 2)
            w52_low = round(min(closes), 2)
            pct_high = round(((latest_c - w52_high) / w52_high) * 100.0, 2) if w52_high else None
            pct_low = round(((latest_c - w52_low) / w52_low) * 100.0, 2) if w52_low else None

    mcap = _clean_opt_float(fund.get("market_cap"))
    pe = _clean_opt_float(fund.get("pe_ratio"))
    div = _clean_opt_float(fund.get("dividend_yield"))
    vol_today = _clean_opt_float(fund.get("volume_today"))
    vol_avg = _clean_opt_float(fund.get("volume_avg"))
    ma50 = _clean_opt_float(fund.get("fifty_day_avg"))

    field_map = {
        "market_cap_inr": mcap,
        "pe_ratio": pe,
        "dividend_yield_pct": div,
        "volume_today": vol_today,
        "volume_avg_10d": vol_avg,
        "fifty_day_avg_inr": ma50,
        "week52_high_inr": w52_high,
        "week52_low_inr": w52_low,
    }
    missing = [name for name, val in field_map.items() if val is None]
    is_stale, stale_reason = compute_bar_staleness(latest_date)
    if not fund:
        warnings.append("Live Screener.in / Yahoo fundamental fields were unavailable.")

    return KeyStatisticsOutput(
        symbol=symbol,
        market_cap_inr=round(mcap, 2) if mcap is not None else None,
        pe_ratio=round(pe, 2) if pe is not None else None,
        dividend_yield_pct=round(div, 2) if div is not None else None,
        volume_today=round(vol_today, 2) if vol_today is not None else None,
        volume_avg_10d=round(vol_avg, 2) if vol_avg is not None else None,
        fifty_day_avg_inr=round(ma50, 2) if ma50 is not None else None,
        week52_high_inr=w52_high,
        week52_low_inr=w52_low,
        pct_from_52w_high=pct_high,
        pct_from_52w_low=pct_low,
        missing_fields=missing,
        sources=sources,
        retrieved_at=utc_now_iso(),
        is_stale=is_stale or not bool(fund),
        stale_reason=stale_reason or ("Live fundamentals unavailable." if not fund else None),
        warnings=warnings,
    )


def compare_stocks_tool(db: Session, inp: CompareStocksInput) -> StockComparisonOutput:
    entries: List[ComparedStockEntry] = []
    any_stale = False
    warnings: List[str] = []

    validated_symbols = [validate_supported_symbol(db, raw_sym) for raw_sym in inp.symbols]

    # Align historical comparison date window across all compared symbols when using daily bars
    aligned_start: Optional[datetime] = None
    aligned_end: Optional[datetime] = None
    aligned_start_str: Optional[str] = None
    aligned_end_str: Optional[str] = None
    per_sym_sliced: Dict[str, Any] = {}

    if inp.range != "LIVE":
        lookback_days = {"1M": 30, "6M": 180, "1Y": 365, "5Y": 1825}.get(inp.range)
        raw_starts: List[datetime] = []
        raw_ends: List[datetime] = []
        for sym in validated_symbols:
            df_sym = _load_stock_df_from_db(db, sym)
            if df_sym.empty:
                per_sym_sliced[sym] = df_sym
                continue
            max_dt = df_sym["date"].max()
            if lookback_days is not None:
                cutoff = max_dt - timedelta(days=lookback_days)
                sliced = df_sym[df_sym["date"] >= cutoff]
            else:
                sliced = df_sym
            if len(sliced) >= 2:
                raw_starts.append(sliced.iloc[0]["date"])
                raw_ends.append(sliced.iloc[-1]["date"])
            per_sym_sliced[sym] = sliced

        if raw_starts and raw_ends:
            common_start = max(raw_starts)
            common_end = min(raw_ends)
            if common_start < common_end:
                aligned_start = common_start
                aligned_end = common_end
                aligned_start_str = common_start.strftime("%Y-%m-%d")
                aligned_end_str = common_end.strftime("%Y-%m-%d")
                if len(set(d.strftime("%Y-%m-%d") for d in raw_starts)) > 1 or len(
                    set(d.strftime("%Y-%m-%d") for d in raw_ends)
                ) > 1:
                    warnings.append(
                        f"Returns aligned to common overlapping trading window {aligned_start_str} to {aligned_end_str}."
                    )

    for sym in validated_symbols:
        snap = get_stock_snapshot_tool(db, SymbolInput(symbol=sym))
        chart = get_stock_chart_summary_tool(db, ChartSummaryInput(symbol=sym, range=inp.range))
        ind = get_technical_indicators_tool(db, SymbolInput(symbol=sym))
        pred = get_prediction_tool(db, SymbolInput(symbol=sym))
        stats = get_key_statistics_tool(db, SymbolInput(symbol=sym))

        aligned_ret = chart.period_return_pct
        if inp.range != "LIVE" and aligned_start is not None and aligned_end is not None:
            sym_df = per_sym_sliced.get(sym)
            if sym_df is not None and not sym_df.empty:
                overlap = sym_df[(sym_df["date"] >= aligned_start) & (sym_df["date"] <= aligned_end)]
                if len(overlap) >= 2:
                    s_p = float(overlap.iloc[0]["close"])
                    e_p = float(overlap.iloc[-1]["close"])
                    aligned_ret = round(((e_p - s_p) / s_p) * 100.0, 2) if s_p else None
                else:
                    aligned_ret = None
            else:
                aligned_ret = None
            if aligned_start_str is None:
                aligned_start_str = chart.start_date
            if aligned_end_str is None:
                aligned_end_str = chart.end_date
        elif inp.range == "LIVE":
            aligned_start_str = aligned_start_str or chart.start_date
            aligned_end_str = aligned_end_str or chart.end_date

        missing: List[str] = []
        if snap.current_price is None:
            missing.append("current_price")
        if aligned_ret is None:
            missing.append("period_return_pct")
        if not pred.available:
            missing.append("prediction")
        if ind.rsi_14 is None:
            missing.append("rsi_14")
        for mf in ("market_cap_inr", "pe_ratio", "dividend_yield_pct"):
            if mf in stats.missing_fields:
                missing.append(mf)

        stale_flag = snap.is_stale or chart.is_stale or ind.is_stale
        if stale_flag:
            any_stale = True

        entries.append(
            ComparedStockEntry(
                symbol=sym,
                current_price=snap.current_price,
                period_return_pct=aligned_ret,
                decision=pred.decision if pred.available else None,
                predicted_price=pred.predicted_price if pred.available else None,
                predicted_return_pct=pred.predicted_return_pct if pred.available else None,
                confidence_score=pred.confidence_score if pred.available else None,
                risk_level=pred.risk_level if pred.available else None,
                rsi_14=ind.rsi_14,
                sma_20=ind.sma_20,
                volatility_20_pct=ind.volatility_20_pct,
                market_cap_inr=stats.market_cap_inr,
                pe_ratio=stats.pe_ratio,
                dividend_yield_pct=stats.dividend_yield_pct,
                latest_bar_date=snap.latest_bar_date or ind.as_of_date,
                is_stale=stale_flag,
                missing_fields=missing,
                error=pred.error if not pred.available else None,
            )
        )

    return StockComparisonOutput(
        range=inp.range,
        currency="INR",
        aligned_start_date=aligned_start_str,
        aligned_end_date=aligned_end_str,
        stocks=entries,
        comparable_fields=[
            "current_price",
            "period_return_pct",
            "decision",
            "predicted_price",
            "predicted_return_pct",
            "confidence_score",
            "risk_level",
            "rsi_14",
            "sma_20",
            "volatility_20_pct",
            "market_cap_inr",
            "pe_ratio",
            "dividend_yield_pct",
        ],
        confidence_definition=(
            "Heuristic multi-signal score bounded [0.40, 0.99]; NOT a calibrated probability of profit."
        ),
        retrieved_at=utc_now_iso(),
        any_stale=any_stale,
        warnings=warnings,
    )
