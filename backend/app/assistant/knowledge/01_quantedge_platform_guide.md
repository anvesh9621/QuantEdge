# QuantEdge Platform Guide

## What QuantEdge Does
QuantEdge is a stock-market research and decision-support platform focused on Indian NIFTY 50 equities listed on the National Stock Exchange (NSE). It provides interactive historical and intraday price charts, live market-hour WebSocket quotes, fundamental ratios, and next-trading-day Random Forest model estimates for 47 active NIFTY 50 tickers (excluding retired/merged symbols HDFC and MM; TATAMOTORS is mapped to TMCV.NS on Yahoo Finance and TMCV on Screener.in).

## How QuantEdge Predictions Work
For each active stock, QuantEdge trains two independent scikit-learn models (`app/ml/train.py`) using a chronological 80/20 train-test split (no random shuffling):
1. A Random Forest Classifier (`n_estimators=50`, `max_depth=6`) estimating whether the next trading day's close will be strictly higher than today's close.
2. A Random Forest Regressor (`n_estimators=30`, `max_depth=5`) estimating the next trading day's closing price in INR.

Both models use only four technical input features computed in `app/ml/features.py`:
- `SMA_20`: 20-day Simple Moving Average of closing prices.
- `RSI_14`: 14-day Relative Strength Index.
- `daily_return`: Percentage change between consecutive closing prices.
- `volatility_20`: Rolling 20-day standard deviation of daily returns (in percentage points).

## Market Signal Logic (BUY, SELL, HOLD)
QuantEdge generates the BUY, SELL, or HOLD badge deterministically in `app/ml/predict.py` by combining signals into a numeric score:
- Regressor target contribution: `+1.0` if predicted return > `+1.0%`; `-1.0` if predicted return < `-1.0%`.
- Classifier probability contribution: `+(proba_up - 0.50) * 5` if `proba_up > 0.55`; `-(proba_down - 0.50) * 5` if `proba_down > 0.55`.
- RSI rule adjustment: `+0.8` when `RSI_14 < 35` (oversold territory); `-0.8` when `RSI_14 > 65` (overbought territory).
- High-volatility dampener: if `volatility_20 > 3.0` and `score < 0`, the negative score is halved (`score *= 0.5`).
- Final decision thresholds: `score >= +0.8` yields `BUY`; `score <= -0.8` yields `SELL`; otherwise `HOLD`.

## What Confidence Score, Risk Level, and Market Sentiment Mean
- **Confidence Score (`confidence`)**: QuantEdge computes `confidence` as `min(0.99, 0.50 + |score| * 0.08)` for BUY/SELL and `max(0.40, 0.60 - |score| * 0.05)` for HOLD. It is a **heuristic multi-signal score bounded between 40% and 99%**, NOT a statistically calibrated probability of profit.
- **Risk Level (`risk`)**: Derived directly from `volatility_20`: `HIGH` when `volatility_20 > 2.5`, `MEDIUM` when `> 1.5`, and `LOW` otherwise.
- **Market Sentiment (`market_sentiment`)**: Combines RSI distance from 50 and price distance from `SMA_20` onto a 0-100 scale mapped to `EXTREME FEAR` (<= 20), `FEAR` (<= 40), `NEUTRAL`, `GREED` (>= 60), and `EXTREME GREED` (>= 80).

## Data Sources and Limitations
- Historical daily OHLCV bars are stored in PostgreSQL (`stock_data`) and refreshed via Yahoo Finance `v8/finance/chart` after NSE market close.
- Live WebSocket prices stream from Yahoo Finance (`wss://streamer.finance.yahoo.com`) during NSE trading hours (Monday-Friday, 09:15 to 15:30 IST). Outside market hours, QuantEdge falls back to official end-of-day closes from history.
- Fundamentals (`Market Cap`, `P/E Ratio`, `Dividend Yield`) are gathered from Screener.in and Yahoo chart/HTML metadata (`get_stock_fundamentals`).
- **Known Limitations**: The ML models do not read corporate news, earnings announcements, balance sheets, or macroeconomic events. Next-day predictions are statistical estimates, not guarantees, and QuantEdge does not provide personalized investment advice or execute trades.
