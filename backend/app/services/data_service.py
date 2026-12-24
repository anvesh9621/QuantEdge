import pandas as pd
import requests
import time
from datetime import datetime, timedelta, date, timezone
from zoneinfo import ZoneInfo
from app.database.db import engine
from sqlalchemy import text
from app.ml.features import calculate_features
from curl_cffi import requests as cffi_requests

_IST = ZoneInfo("Asia/Kolkata")
_CHART_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
}

# Some NSE tickers were renamed/restructured on Yahoo Finance
YAHOO_TICKER_MAP = {
    "TATAMOTORS": "TMCV",   # Tata Motors restructured: now TMCV (Commercial Vehicles)
}


class _YahooRateLimitError(Exception):
    """Raised immediately on HTTP 429 so callers abort without stalling."""


def to_yf_symbol(ticker_symbol: str) -> str:
    base = YAHOO_TICKER_MAP.get(ticker_symbol.upper(), ticker_symbol)
    return f"{base}.NS"


def _latest_expected_trading_date() -> date:
    """Return the latest weekday date whose NSE session could have daily bars."""
    now_ist = datetime.now(_IST)
    d = now_ist.date()
    # Before 16:00 IST, today's daily close bar is not finalized yet
    if now_ist.hour < 16:
        d -= timedelta(days=1)
    # Roll back weekends to Friday
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def _fetch_yahoo_v8_chart(
    yf_sym: str, start_date: date, end_date: date, timeout: int = 5
) -> pd.DataFrame:
    """
    Fetch daily OHLCV directly from Yahoo's crumb-free v8 chart endpoint.
    Avoids yfinance's fc.yahoo.com crumb lookup (which gets HTTP 429 on Render IPs).
    """
    p1 = int(datetime(start_date.year, start_date.month, start_date.day, tzinfo=timezone.utc).timestamp())
    end_plus = end_date + timedelta(days=1)
    p2 = int(datetime(end_plus.year, end_plus.month, end_plus.day, tzinfo=timezone.utc).timestamp())

    last_exc = None
    resp = None
    for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
        url = f"https://{host}/v8/finance/chart/{yf_sym}?period1={p1}&period2={p2}&interval=1d"
        try:
            r = requests.get(url, headers=_CHART_HEADERS, timeout=timeout)
        except Exception as exc:
            last_exc = exc
            continue
        if r.status_code == 429:
            last_exc = _YahooRateLimitError(f"HTTP 429 from {host} for {yf_sym}")
            continue
        if r.status_code == 404:
            return pd.DataFrame()
        if r.status_code != 200:
            last_exc = RuntimeError(f"HTTP {r.status_code} from {host} for {yf_sym}")
            continue
        resp = r
        break

    if resp is None:
        if isinstance(last_exc, _YahooRateLimitError):
            raise last_exc
        if last_exc is not None:
            raise last_exc
        return pd.DataFrame()

    payload = resp.json()
    results = (payload.get("chart") or {}).get("result") or []
    if not results:
        return pd.DataFrame()

    res0 = results[0]
    timestamps = res0.get("timestamp") or []
    quotes = ((res0.get("indicators") or {}).get("quote") or [{}])[0]
    opens = quotes.get("open") or []
    highs = quotes.get("high") or []
    lows = quotes.get("low") or []
    closes = quotes.get("close") or []
    volumes = quotes.get("volume") or []

    rows = []
    for i, ts in enumerate(timestamps):
        c = closes[i] if i < len(closes) else None
        if c is None:
            continue
        bar_date = datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(_IST).date()
        if bar_date < start_date or bar_date > end_date:
            continue
        rows.append(
            {
                "date": pd.Timestamp(bar_date),
                "open": opens[i] if i < len(opens) and opens[i] is not None else c,
                "high": highs[i] if i < len(highs) and highs[i] is not None else c,
                "low": lows[i] if i < len(lows) and lows[i] is not None else c,
                "close": float(c),
                "volume": float(volumes[i]) if i < len(volumes) and volumes[i] is not None else 0.0,
            }
        )
    return pd.DataFrame(rows)

# Create a browser-impersonating session for HTML scraping (Screener.in / Yahoo HTML)
try:
    yf_session = cffi_requests.Session(impersonate="chrome110", verify=False)
except Exception as e:
    print(f"Failed to initialize curl_cffi session: {e}. Falling back to default.")
    yf_session = None

def get_or_update_stock_data(ticker_symbol: str, skip_update: bool = False) -> pd.DataFrame:
    """
    Fetches raw stock data from DB for ticker.
    If stale and skip_update is False, fetches missing daily bars using Yahoo's
    crumb-free v8 chart API (with fast 5s timeout and no 429 retry loops).
    """
    query = text("SELECT date, open, high, low, close, volume FROM stock_data WHERE ticker = :ticker ORDER BY date ASC")
    df = pd.read_sql(query, engine, params={"ticker": ticker_symbol})

    if not df.empty:
        df['date'] = pd.to_datetime(df['date']).dt.tz_localize(None)

    yf_ticker = to_yf_symbol(ticker_symbol)
    expected_latest = _latest_expected_trading_date()
    new_data = pd.DataFrame()

    if not skip_update:
        if df.empty:
            start_d = expected_latest - timedelta(days=1825)
            print(f"[{ticker_symbol}] No DB history. Fetching from {start_d}...")
            try:
                new_data = _fetch_yahoo_v8_chart(yf_ticker, start_d, expected_latest)
            except Exception as exc:
                print(f"[{ticker_symbol}] Giving up on full history fetch: {exc}")
        else:
            max_date = df['date'].max()
            if max_date.date() < expected_latest:
                start_d = max_date.date() + timedelta(days=1)
                print(f"[{ticker_symbol}] Stale DB history. Fetching delta from {start_d} to {expected_latest}...")
                try:
                    new_data = _fetch_yahoo_v8_chart(yf_ticker, start_d, expected_latest)
                except Exception as exc:
                    print(f"[{ticker_symbol}] Giving up on incremental fetch: {exc}")

    if not new_data.empty:
        new_data['ticker'] = ticker_symbol
        new_data['date'] = pd.to_datetime(new_data['date']).dt.tz_localize(None)

        try:
            new_data.to_sql('stock_data', engine, if_exists='append', index=False)
            df = pd.concat([df, new_data], ignore_index=True)
            print(f"[{ticker_symbol}] Successfully appended {len(new_data)} new rows to DB.")
        except Exception as e:
            print(f"[{ticker_symbol}] Failed to append to DB: {e}")

    if not df.empty:
        df = df.drop_duplicates(subset=['date']).sort_values(by='date').reset_index(drop=True)

    return df


def bulk_update_stock_data(
    tickers: list[str], chunk_size: int = 25, max_seconds: int = 25
) -> dict:
    """
    Refresh stale OHLCV bars via Yahoo's crumb-free v8 chart endpoint with
    strict timeout + immediate HTTP 429 circuit-breaker so Render never hangs.
    """
    del chunk_size  # kept for caller compatibility
    expected_latest = _latest_expected_trading_date()
    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT ticker, MAX(date) AS max_date FROM stock_data GROUP BY ticker")
        ).fetchall()

    max_dates: dict[str, date | None] = {}
    for t, md in rows:
        if md is None:
            max_dates[t] = None
        elif hasattr(md, "date"):
            max_dates[t] = md.date()
        else:
            max_dates[t] = pd.to_datetime(md).date()

    stale_tickers: list[str] = []
    for t in tickers:
        md = max_dates.get(t)
        if md is None or md < expected_latest:
            stale_tickers.append(t)

    if not stale_tickers:
        return {
            "status": "up_to_date",
            "expected_latest": expected_latest.isoformat(),
            "stale_tickers": 0,
            "rows_inserted": 0,
            "failed_tickers": 0,
        }

    started = time.monotonic()
    rows_inserted = 0
    failed_tickers = 0
    rate_limited = False
    timed_out = False

    for idx, t in enumerate(stale_tickers):
        if time.monotonic() - started > max_seconds:
            timed_out = True
            print(f"[BulkUpdate] Reached {max_seconds}s time budget after {idx}/{len(stale_tickers)} tickers.")
            break

        md = max_dates.get(t)
        start_d = (expected_latest - timedelta(days=1825)) if md is None else (md + timedelta(days=1))
        yf_sym = to_yf_symbol(t)

        try:
            sub = _fetch_yahoo_v8_chart(yf_sym, start_d, expected_latest, timeout=5)
        except _YahooRateLimitError as exc:
            print(f"[BulkUpdate] Aborting refresh immediately due to rate limit: {exc}")
            rate_limited = True
            break
        except Exception as exc:
            print(f"[BulkUpdate] Failed {t} ({yf_sym}): {exc}")
            failed_tickers += 1
            continue

        if sub.empty:
            continue

        to_insert = sub if md is None else sub[sub["date"].dt.date > md]
        if to_insert.empty:
            continue

        to_insert = to_insert.drop_duplicates(subset=["date"]).copy()
        to_insert["ticker"] = t
        try:
            to_insert.to_sql("stock_data", engine, if_exists="append", index=False)
            rows_inserted += len(to_insert)
        except Exception as e:
            print(f"[BulkUpdate] Failed to insert rows for {t}: {e}")
            failed_tickers += 1

        if idx + 1 < len(stale_tickers):
            time.sleep(0.15)

    status = "rate_limited" if rate_limited else ("time_capped" if timed_out else "updated")
    return {
        "status": status,
        "expected_latest": expected_latest.isoformat(),
        "stale_tickers": len(stale_tickers),
        "rows_inserted": rows_inserted,
        "failed_tickers": failed_tickers,
    }


def get_processed_stock_data(ticker_symbol: str, for_training=True, skip_update=False) -> pd.DataFrame:
    df = get_or_update_stock_data(ticker_symbol, skip_update=skip_update)
    if df.empty:
        raise ValueError(f"No data available for ticker {ticker_symbol}")
    return calculate_features(df, for_training=for_training)

# Verified Screener.in / NSE sector & industry fallback for QuantEdge's 49 NIFTY 50 tickers
STOCK_CLASSIFICATION: dict[str, tuple[str, str]] = {
    "ADANIPORTS": ("Transport Infrastructure", "Port & Port services"),
    "ASIANPAINT": ("Consumer Durables", "Paints"),
    "AXISBANK": ("Banks", "Private Sector Bank"),
    "BAJAJ-AUTO": ("Automobiles", "2/3 Wheelers"),
    "BAJAJFINSV": ("Finance", "Holding Company"),
    "BAJFINANCE": ("Finance", "Non Banking Financial Company (NBFC)"),
    "BHARTIARTL": ("Telecom - Services", "Telecom - Cellular & Fixed line services"),
    "BPCL": ("Petroleum Products", "Refineries & Marketing"),
    "BRITANNIA": ("Food Products", "Packaged Foods"),
    "CIPLA": ("Pharmaceuticals & Biotechnology", "Pharmaceuticals"),
    "COALINDIA": ("Consumable Fuels", "Coal"),
    "DRREDDY": ("Pharmaceuticals & Biotechnology", "Pharmaceuticals"),
    "EICHERMOT": ("Automobiles", "2/3 Wheelers"),
    "GAIL": ("Gas", "Gas Transmission/Marketing"),
    "GRASIM": ("Cement & Cement Products", "Cement & Cement Products"),
    "HCLTECH": ("IT - Software", "Computers - Software & Consulting"),
    "HDFC": ("Finance", "Housing Finance Company"),
    "HDFCBANK": ("Banks", "Private Sector Bank"),
    "HEROMOTOCO": ("Automobiles", "2/3 Wheelers"),
    "HINDALCO": ("Non - Ferrous Metals", "Aluminium"),
    "HINDUNILVR": ("Diversified FMCG", "Diversified FMCG"),
    "ICICIBANK": ("Banks", "Private Sector Bank"),
    "INDUSINDBK": ("Banks", "Private Sector Bank"),
    "INFY": ("IT - Software", "Computers - Software & Consulting"),
    "IOC": ("Petroleum Products", "Refineries & Marketing"),
    "ITC": ("Diversified FMCG", "Diversified FMCG"),
    "JSWSTEEL": ("Ferrous Metals", "Iron & Steel"),
    "KOTAKBANK": ("Banks", "Private Sector Bank"),
    "LT": ("Construction", "Civil Construction"),
    "MARUTI": ("Automobiles", "Passenger Cars & Utility Vehicles"),
    "MM": ("Automobiles", "Passenger Cars & Utility Vehicles"),
    "NESTLEIND": ("Food Products", "Packaged Foods"),
    "NTPC": ("Power", "Power Generation"),
    "ONGC": ("Oil", "Oil Exploration & Production"),
    "POWERGRID": ("Power", "Power - Transmission"),
    "RELIANCE": ("Petroleum Products", "Refineries & Marketing"),
    "SBIN": ("Banks", "Public Sector Bank"),
    "SHREECEM": ("Cement & Cement Products", "Cement & Cement Products"),
    "SUNPHARMA": ("Pharmaceuticals & Biotechnology", "Pharmaceuticals"),
    "TATAMOTORS": ("Agricultural, Commercial & Construction Vehicles", "Commercial Vehicles"),
    "TATASTEEL": ("Ferrous Metals", "Iron & Steel"),
    "TCS": ("IT - Software", "Computers - Software & Consulting"),
    "TECHM": ("IT - Software", "Computers - Software & Consulting"),
    "TITAN": ("Consumer Durables", "Gems, Jewellery And Watches"),
    "ULTRACEMCO": ("Cement & Cement Products", "Cement & Cement Products"),
    "UPL": ("Fertilizers & Agrochemicals", "Pesticides & Agrochemicals"),
    "VEDL": ("Diversified Metals", "Diversified Metals"),
    "WIPRO": ("IT - Software", "Computers - Software & Consulting"),
    "ZEEL": ("Entertainment", "TV Broadcasting & Software Production"),
}

SCREENER_SLUG_MAP = {
    "TATAMOTORS": "TMCV",   # Tata Motors is listed as TMCV on Screener
    "MM":         "M%26M",  # M&M uses URL-encoded ampersand on Screener
}


def get_stock_fundamentals(ticker_symbol: str) -> dict:
    try:
        yf_ticker = to_yf_symbol(ticker_symbol)
        default_sector, default_industry = STOCK_CLASSIFICATION.get(
            ticker_symbol.upper(), ("Unknown", "Unknown")
        )

        fundamentals = {
            "market_cap": 0, "volume_today": 0, "volume_avg": 0,
            "fifty_day_avg": 0, "current_price": 0, "previous_close": 0,
            "pe_ratio": 0, "dividend_yield": 0,
            "sector": default_sector,
            "industry": default_industry,
        }

        # 1. Yahoo v8 chart meta — crumb-free price/volume/50d stats
        try:
            r = requests.get(
                f"https://query1.finance.yahoo.com/v8/finance/chart/{yf_ticker}?range=3mo&interval=1d",
                headers=_CHART_HEADERS,
                timeout=5,
            )
            if r.status_code == 200:
                results = (r.json().get("chart") or {}).get("result") or []
                if results:
                    meta = results[0].get("meta") or {}
                    quotes = ((results[0].get("indicators") or {}).get("quote") or [{}])[0]
                    closes = [c for c in (quotes.get("close") or []) if c is not None]
                    vols = [v for v in (quotes.get("volume") or []) if v is not None]
                    fundamentals["current_price"] = meta.get("regularMarketPrice") or (closes[-1] if closes else 0)
                    fundamentals["previous_close"] = meta.get("chartPreviousClose") or meta.get("previousClose") or (closes[-2] if len(closes) >= 2 else 0)
                    fundamentals["volume_today"] = meta.get("regularMarketVolume") or (vols[-1] if vols else 0)
                    if vols:
                        fundamentals["volume_avg"] = sum(vols[-10:]) / min(len(vols), 10)
                    if closes:
                        fundamentals["fifty_day_avg"] = sum(closes[-50:]) / min(len(closes), 50)
        except Exception as e:
            print(f"v8 chart fundamentals failed for {ticker_symbol}: {e}")
            
        # 2. Screener.in — PRIMARY source for P/E, Dividend Yield, Sector, and Industry
        #    Covers all NSE stocks, has no rate limits, is free and public.
        screener_slug = SCREENER_SLUG_MAP.get(ticker_symbol.upper(), ticker_symbol.upper())
        
        try:
            from bs4 import BeautifulSoup
            sres = None
            for screener_url in (
                f"https://www.screener.in/company/{screener_slug}/consolidated/",
                f"https://www.screener.in/company/{screener_slug}/",
            ):
                candidate = (
                    yf_session.get(screener_url, timeout=7)
                    if yf_session
                    else requests.get(screener_url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=7, verify=False)
                )
                if candidate.status_code == 200:
                    sres = candidate
                    break
                print(f"Screener.in HTTP {candidate.status_code} for {screener_url}")

            if sres is not None:
                ssoup = BeautifulSoup(sres.content.decode('utf-8', errors='ignore'), 'html.parser')
                peer_links = [
                    a.get_text(strip=True)
                    for a in ssoup.select('#peers p.sub a')
                    if a.get_text(strip=True)
                ]
                if len(peer_links) >= 1:
                    fundamentals["sector"] = peer_links[0]
                if len(peer_links) >= 2:
                    fundamentals["industry"] = peer_links[1]
                for li in ssoup.select('#top-ratios li'):
                    name_el = li.find('span', class_='name')
                    val_el  = li.find('span', class_='nowrap')
                    if not name_el or not val_el:
                        continue
                    name = name_el.text.strip()
                    val_text = val_el.text.strip()
                    # Strip currency symbols, whitespace, commas; keep digits and dot
                    raw = val_text.replace(',', '')
                    numeric_str = ''.join(c for c in raw if c.isdigit() or c == '.').strip('.')
                    try:
                        numeric_val = float(numeric_str) if numeric_str else 0
                    except ValueError:
                        continue
                    if 'Market Cap' in name and fundamentals["market_cap"] == 0:
                        # Screener reports Market Cap in Crores (1 Cr = 10,000,000 INR)
                        fundamentals["market_cap"] = numeric_val * 10_000_000 if 'Cr' in val_text else numeric_val
                    elif 'P/E' in name and fundamentals["pe_ratio"] == 0:
                        fundamentals["pe_ratio"] = numeric_val
                    elif 'Dividend Yield' in name and fundamentals["dividend_yield"] == 0:
                        fundamentals["dividend_yield"] = numeric_val
        except Exception as e:
            print(f"Screener.in scrape failed for {ticker_symbol}: {e}")

        # 3. Yahoo Finance HTML — fallback if Screener still didn't fill PE/Div
        if fundamentals["pe_ratio"] == 0 or fundamentals["dividend_yield"] == 0:
            try:
                from bs4 import BeautifulSoup
                yurl = f"https://finance.yahoo.com/quote/{yf_ticker}/"
                yres = (yf_session.get(yurl, timeout=5) if yf_session
                        else __import__('requests').get(yurl, headers={'User-Agent': 'Mozilla/5.0'}, timeout=5, verify=False))
                    
                if yres.status_code == 200:
                    ysoup = BeautifulSoup(yres.text, 'html.parser')
                    if fundamentals["pe_ratio"] == 0:
                        for tag in ysoup.find_all('fin-streamer', {'data-field': 'trailingPE'}):
                            try:
                                val = float(tag.text.strip().replace(',', ''))
                                if val > 0:
                                    fundamentals["pe_ratio"] = val
                                    break
                            except Exception: pass
                    if fundamentals["dividend_yield"] == 0:
                        for li in ysoup.find_all('li'):
                            t = li.text.strip()
                            if 'Yield' in t and '%' in t:
                                try:
                                    fundamentals["dividend_yield"] = float(t.split('(')[1].split('%')[0])
                                    break
                                except Exception: pass
            except Exception as e:
                print(f"Yahoo HTML fallback failed for {ticker_symbol}: {e}")

        return fundamentals
    except Exception as e:
        print(f"Critical error fetching fundamentals for {ticker_symbol}: {e}")
        return {}


def get_intraday_stock_data(ticker_symbol: str) -> list[dict]:
    """Fetch today's 1-minute intraday bars from Yahoo v8 chart (IST-shifted unix seconds)."""
    yf_ticker = to_yf_symbol(ticker_symbol)
    for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
        try:
            r = requests.get(
                f"https://{host}/v8/finance/chart/{yf_ticker}?range=1d&interval=1m",
                headers=_CHART_HEADERS,
                timeout=5,
            )
            if r.status_code != 200:
                continue
            results = (r.json().get("chart") or {}).get("result") or []
            if not results:
                continue
            res0 = results[0]
            timestamps = res0.get("timestamp") or []
            quotes = ((res0.get("indicators") or {}).get("quote") or [{}])[0]
            opens = quotes.get("open") or []
            highs = quotes.get("high") or []
            lows = quotes.get("low") or []
            closes = quotes.get("close") or []
            bars = []
            seen = set()
            for i, ts in enumerate(timestamps):
                c = closes[i] if i < len(closes) else None
                if c is None:
                    continue
                # Shift by +05:30 IST so Lightweight Charts renders Indian market hours on X-axis
                ist_ts = int(ts) + 19800
                if ist_ts in seen:
                    continue
                seen.add(ist_ts)
                o = opens[i] if i < len(opens) and opens[i] is not None else c
                h = highs[i] if i < len(highs) and highs[i] is not None else c
                l_val = lows[i] if i < len(lows) and lows[i] is not None else c
                bars.append(
                    {
                        "time": ist_ts,
                        "open": round(float(o), 2),
                        "high": round(float(h), 2),
                        "low": round(float(l_val), 2),
                        "close": round(float(c), 2),
                    }
                )
            if bars:
                return bars
        except Exception as exc:
            print(f"[{ticker_symbol}] Intraday fetch error from {host}: {exc}")
    return []
