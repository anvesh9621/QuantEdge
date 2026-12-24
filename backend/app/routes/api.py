from fastapi import APIRouter, HTTPException, BackgroundTasks, Depends
from sqlalchemy.orm import Session
from datetime import datetime
from time import time
import gc
import glob
import json
import os
import threading
from app.database.db import get_db
from app.database.models import PredictionHistory, StockData
from app.ml.predict import make_prediction
from app.ml.train import train_model
from app.services.data_service import (
    bulk_update_stock_data,
    get_intraday_stock_data,
    get_stock_fundamentals,
)

router = APIRouter()

# ── In-memory caches ─────────────────────────────────────────────────────────
_stocks_cache = {"ts": 0.0, "stocks": None}
STOCKS_CACHE_TTL = 600  # 10 minutes: prevents keep-alive/UI hits from hitting Neon DB
_train_all_lock = threading.Lock()
_train_all_state = {"running": False, "last_started": None, "last_finished": None, "last_summary": None}

_fundamentals_cache = {}  # {ticker: {"ts": timestamp, "data": {...}}}
_intraday_cache = {}      # {ticker: {"ts": timestamp, "data": [...]}}
INTRADAY_CACHE_TTL = 30
CACHE_TTL = 300      # 5 minutes for valid data
FAIL_CACHE_TTL = 120  # 2 minutes for failed/empty results (prevents retry spam)

@router.get("/stocks")
def get_available_stocks(db: Session = Depends(get_db)):
    """Returns a list of unique tickers available in the database (cached)."""
    now = time()
    if _stocks_cache["stocks"] is not None and (now - _stocks_cache["ts"]) < STOCKS_CACHE_TTL:
        return {"stocks": _stocks_cache["stocks"]}
    stocks = db.query(StockData.ticker).distinct().all()
    ticker_list = [s[0] for s in stocks]
    _stocks_cache["stocks"] = ticker_list
    _stocks_cache["ts"] = now
    return {"stocks": ticker_list}

@router.get("/history/{ticker}")
def get_stock_history(ticker: str, db: Session = Depends(get_db)):
    """Returns historical raw data for the TradingView chart (last 1000 days)."""
    data = db.query(StockData).filter(StockData.ticker == ticker).order_by(StockData.date.desc()).limit(1000).all()
    
    unique_data = {}
    for d in data:
        unique_data[d.date.strftime("%Y-%m-%d")] = d
        
    sorted_dates = sorted(unique_data.keys())
    return [{
        "time": date_str,
        "open": round(unique_data[date_str].open, 2),
        "high": round(unique_data[date_str].high, 2),
        "low": round(unique_data[date_str].low, 2),
        "close": round(unique_data[date_str].close, 2),
        "volume": unique_data[date_str].volume
    } for date_str in sorted_dates]


@router.get("/intraday/{ticker}")
def get_stock_intraday(ticker: str):
    """Returns 1-minute intraday bars for the LIVE chart view (cached 30s)."""
    now = time()
    cached = _intraday_cache.get(ticker)
    if cached and (now - cached["ts"]) < INTRADAY_CACHE_TTL:
        return cached["data"]
    bars = get_intraday_stock_data(ticker)
    if bars:
        _intraday_cache[ticker] = {"ts": now, "data": bars}
        return bars
    return cached["data"] if cached else []

@router.get("/predict/{ticker}")
def predict_stock(ticker: str, background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    """Generates a decision support prediction for a stock using the trained model."""
    try:
        res = make_prediction(ticker_symbol=ticker, model_type='rf')
        
        if "error" in res:
            # Model might not be trained. Trigger background training!
            background_tasks.add_task(train_model, ticker, 'rf')
            return res
            
        # Save to Prediction History
        history = PredictionHistory(
            ticker=ticker,
            prediction=res["decision"],
            confidence=res["confidence"],
            risk_level=res["risk"],
            reasoning=json.dumps(res["reason"]) # Store multiple reasons as JSON string
        )
        db.add(history)
        db.commit()
        
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/fundamentals/{ticker}")
def get_fundamentals(ticker: str):
    """Returns basic fundamental statistics from Yahoo Finance with caching."""
    now = time()
    cached = _fundamentals_cache.get(ticker)
    
    # Serve from cache if fresh enough (whether successful or a cached failure)
    if cached:
        ttl = CACHE_TTL if cached["data"] else FAIL_CACHE_TTL
        age = now - cached["ts"]
        if age < ttl:
            status = "cache" if cached["data"] else "cached-empty"
            print(f"[{ticker}] Fundamentals: serving from {status} (age: {int(age)}s)")
            return cached["data"] or {}
    
    # Try fetching fresh data — no retries (fail fast, non-critical data)
    try:
        print(f"[{ticker}] Fundamentals: fetching fresh from yfinance")
        res = get_stock_fundamentals(ticker)
        # Cache result whether successful or empty — prevents immediate retry on rate limit
        _fundamentals_cache[ticker] = {"ts": now, "data": res if res else None}
        return res or {}
    except Exception as e:
        print(f"[{ticker}] Fundamentals fetch error: {e}")
        # Cache the failure so we don't hammer Yahoo again for FAIL_CACHE_TTL seconds
        _fundamentals_cache[ticker] = {"ts": now, "data": None}
    
    # yfinance failed — serve stale cache if available (better than nothing)
    if cached and cached["data"]:
        print(f"[{ticker}] Fundamentals: yfinance failed, serving stale cache")
        return cached["data"]
    
    # No cache, no fresh data — return empty with 200 (not 404!)
    print(f"[{ticker}] Fundamentals: no data available, returning empty")
    return {}

@router.post("/train/{ticker}")
def background_train_model(ticker: str, background_tasks: BackgroundTasks):
    """Triggers model training in the background. Useful if model is missing."""
    background_tasks.add_task(train_model, ticker, 'rf')
    return {"message": f"Training process started in the background for {ticker}!"}

@router.api_route("/models/refresh", methods=["GET", "POST"])
def refresh_local_model_cache():
    """Clears local disk .pkl cache so subsequent predictions reload fresh models from Neon DB."""
    removed = 0
    for path in glob.glob(os.path.join("models", "*.pkl")):
        try:
            os.remove(path)
            removed += 1
        except OSError:
            pass
    return {"status": "ok", "cleared": removed}


@router.get("/train_all/status")
def get_train_all_status():
    """Returns current or last bulk-retrain status without starting a new job."""
    return _train_all_state


@router.get("/train_all")
def background_train_all_models(
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    skip_update: bool = False,
):
    """Triggers bulk model training for ALL stocks in the background via a single batched Yahoo refresh."""
    if not _train_all_lock.acquire(blocking=False):
        return {
            "status": "already_running",
            "message": "Bulk training is already in progress.",
            "state": _train_all_state,
        }

    try:
        DEAD_TICKERS = {'HDFC', 'HDFC.NS', 'MM', 'MM.NS'}
        tickers = db.query(StockData.ticker).distinct().all()
        tickers = [
            t[0] for t in tickers
            if t[0].upper() not in DEAD_TICKERS
            and t[0].upper().replace('.NS', '') not in DEAD_TICKERS
        ]
    except Exception:
        _train_all_lock.release()
        raise

    _train_all_state["running"] = True
    _train_all_state["last_started"] = datetime.utcnow().isoformat() + "Z"

    def train_all_task():
        ok_count = 0
        fail_count = 0
        update_summary = None
        try:
            if not skip_update:
                update_summary = bulk_update_stock_data(tickers)
                print(f"[train_all] Bulk data update summary: {update_summary}")

            for t in tickers:
                try:
                    res = train_model(t, 'rf', skip_update=True)
                    if isinstance(res, dict) and res.get("status") == "success":
                        ok_count += 1
                    else:
                        fail_count += 1
                except Exception as e:
                    fail_count += 1
                    print(f"Failed to train {t}: {e}")
                finally:
                    gc.collect()
        finally:
            _train_all_state["running"] = False
            _train_all_state["last_finished"] = datetime.utcnow().isoformat() + "Z"
            _train_all_state["last_summary"] = {
                "tickers": len(tickers),
                "trained": ok_count,
                "failed": fail_count,
                "data_update": update_summary,
            }
            _train_all_lock.release()

    background_tasks.add_task(train_all_task)
    return {
        "status": "started",
        "message": f"Bulk training started in the background for {len(tickers)} stocks.",
    }
