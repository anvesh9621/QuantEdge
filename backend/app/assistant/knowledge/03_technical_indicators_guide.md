# Technical Indicators Guide

## Simple Moving Average (SMA) and Exponential Moving Average (EMA)
- **SMA (Simple Moving Average):** The unweighted average closing price over the last `N` trading days (for example `SMA_20` averages the last 20 closes). When price trades above a rising SMA, it indicates positive medium-term trend strength; when below, weakness.
- **EMA (Exponential Moving Average):** Similar to SMA, but assigns greater weight to recent prices so it reacts faster to new trend shifts.
- **Limitation:** Moving averages are lagging indicators computed from past prices; in sideways markets they frequently produce false crossovers.

## Relative Strength Index (RSI)
**RSI** measures the speed and magnitude of recent price gains versus losses over a lookback period (commonly 14 days, `RSI_14`), producing a value between **0 and 100**:
- **Above 70 (Overbought):** Recent upward momentum has been strong; the stock may be stretched, though strong uptrends can remain above 70 for weeks.
- **Below 30 (Oversold):** Recent selling pressure has been heavy. **Important:** An oversold RSI does NOT guarantee a price bounce; stocks in downtrends can stay oversold while continuing to fall.
- **30 to 70 (Neutral to Trending):** QuantEdge applies an internal score boost below `35` and a trim above `65` when combining signals.

## MACD (Moving Average Convergence Divergence)
**MACD** measures trend direction and momentum changes using two EMAs (standard settings: 12-day EMA minus 26-day EMA for the MACD line, plus a 9-day EMA signal line):
- A **MACD histogram** (`MACD - Signal`) above zero indicates bullish momentum acceleration; below zero indicates bearish momentum.
- Like all moving-average tools, MACD lags sharp reversals.

## Volatility, Bollinger Bands, and ATR
- **Daily Return Volatility (`volatility_20`):** Measures how widely daily percentage returns fluctuate over 20 trading days. Higher volatility means larger typical daily swings and higher uncertainty.
- **Bollinger Bands:** Plot a 20-day moving average with upper and lower bands set 2 standard deviations away. Bands widen during volatile regimes and narrow ("squeeze") during quiet consolidation.
- **ATR (Average True Range):** Measures average daily price range in INR (including overnight gaps). Traders use ATR to judge typical daily movement and set wider stops on volatile stocks.

## Support, Resistance, and Volume
- **Support** is a price zone where buying interest has previously slowed declines; **resistance** is a zone where selling has capped advances. Neither level is guaranteed to hold.
- **Volume** shows the number of shares traded. Price breakouts accompanied by volume significantly above the recent average carry stronger participation than low-volume moves.
