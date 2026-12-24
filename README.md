<div align="center">

# ⚡ QuantEdge

### AI-Powered Stock Market Decision Support & Research Platform

**Real-time NIFTY 50 market intelligence, Dual-ML forecasting, and Ask QuantEdge AI Assistant | Built with FastAPI + React**

🔗 **[Live Demo](https://quantedge-ruddy.vercel.app/)** · **[API Server](https://quantedge-8mse.onrender.com/docs)** · **[Deployment Guide](docs/DEPLOYMENT.md)**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-ASGI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-19-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Neon-4169E1?style=for-the-badge&logo=postgresql&logoColor=white)](https://neon.tech/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Gemini](https://img.shields.io/badge/Google-Gemini_AI-8E75B2?style=for-the-badge&logo=googlegemini&logoColor=white)](https://ai.google.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)
[![Lint](https://github.com/anvesh9621/QuantEdge/actions/workflows/lint.yml/badge.svg)](https://github.com/anvesh9621/QuantEdge/actions/workflows/lint.yml)

</div>

---

## 📖 Overview

**QuantEdge** is a full-stack stock market decision-support and AI research platform built for the Indian NIFTY 50 market. It combines:

1. A **Dual-Model Machine Learning pipeline** (Random Forest Classifier for directional probability + Random Forest Regressor for next-day price targeting) backed by PostgreSQL model persistence.
2. **Real-time market streaming & intraday charting** via a backend Yahoo Finance Protobuf WebSocket relay and TradingView Lightweight Charts.
3. **Ask QuantEdge**, a floating AI Market Research Assistant powered by **hybrid RAG + live backend tool calling**, conversation memory, financial-policy guardrails, and conclusion-first UI presentation.

> ⚠️ **Disclaimer:** QuantEdge and Ask QuantEdge are educational and analytical frameworks, not investment or financial advice. Predictions and confidence scores are statistical outputs from historical market patterns and are never guarantees of future performance.

---

## 🌐 Live Deployment

| Service | URL | Platform |
|---|---|---|
| 🖥️ **Frontend Dashboard** | [quantedge-ruddy.vercel.app](https://quantedge-ruddy.vercel.app/) | Vercel (Edge CDN) |
| ⚙️ **Backend API** | [quantedge-8mse.onrender.com](https://quantedge-8mse.onrender.com/) | Render |
| 📖 **API Documentation** | [Interactive Swagger Docs](https://quantedge-8mse.onrender.com/docs) | Auto-generated |
| 🗄️ **Database** | Neon Serverless PostgreSQL | Neon |
| 🔄 **Daily Retraining** | [Daily Model Retrain](.github/workflows/daily_retrain.yml) | GitHub Actions |

---

## ✨ Key Features

### Dashboard, Real-Time Market Data & ML
| Feature | Description |
|---|---|
| 🤖 **Dual AI Engine** | `RandomForestClassifier` (direction) + `RandomForestRegressor` (price target) with multi-signal BUY / SELL / HOLD synthesis |
| 📊 **LIVE + Historical Charts** | TradingView Lightweight Charts v4 supporting **LIVE** 1-minute intraday bars and `1M`, `6M`, `1Y`, `5Y`, `MAX` views in Area or Candlestick mode |
| 📡 **Real-Time WebSocket Relay** | Backend `ws_manager` multiplexes Yahoo Finance `wss://streamer.finance.yahoo.com` Protobuf ticks to browser clients with reference counting and circuit breaking |
| 🔢 **Live Odometer Display** | Smooth digit-rolling `LivePriceScroller` driven by WebSocket ticks and live fallback fundamentals |
| 🏷️ **Sector & Industry Classification** | Live `#peers` extraction from Screener.in paired with a verified 49-stock NIFTY 50 fallback map (`STOCK_CLASSIFICATION`) |
| 🌐 **Resilient Fundamentals & Anti-429 Design** | Crumb-free Yahoo v8 chart API + `curl_cffi` TLS impersonation + Screener.in scraping + TTL caching (5m valid / 2m failed) and immediate HTTP 429 circuit-breakers |
| 📈 **52-Week & Risk Analytics** | 52-week High/Low, % from peak/trough, 50-day average, volatility-derived risk tier, and Market Sentiment gauge |
| 💾 **DB-Backed Model Persistence** | Trained `.pkl` artifacts stored in Neon PostgreSQL (`trained_models`) with local disk caching and `/api/models/refresh` cache invalidation |
| ⏰ **Automated Post-Market Retraining** | GitHub Actions workflow refreshes OHLCV bars and retrains active tickers into Neon DB every weekday at 16:45 IST |

### Ask QuantEdge (AI Market Research Assistant)
| Feature | Description |
|---|---|
| 💬 **Floating AI Launcher & Window** | Non-intrusive bottom-right launcher with animated typing prompt (`prefers-reduced-motion` aware) and resizable floating chat window that preserves chart/stock selection |
| 🧠 **Intelligent Intent Orchestration** | Classifies 14 intents (educational concepts, snapshots, technicals, predictions, chart analysis, multi-stock comparisons, follow-ups) to fetch only required RAG context and tools |
| 📚 **Portable Hybrid RAG** | PostgreSQL knowledge store supporting `pgvector` cosine similarity when installed and JSONB + NumPy cosine + PostgreSQL full-text search fallback anywhere else |
| 🛠️ **7 Live Backend Tools** | Strictly typed Pydantic tools: `list_supported_stocks`, `get_stock_snapshot`, `get_stock_chart_summary`, `get_technical_indicators`, `get_prediction`, `get_key_statistics`, `compare_stocks` |
| 🧩 **Modular LLM & Embeddings** | Clean `LLMProvider` / `EmbeddingProvider` abstractions defaulting to Google Gemini (`gemini-3.5-flash-lite` + `gemini-embedding-001`) with an OpenAI-compatible adapter |
| 🔗 **Follow-Up Context & Switching** | Resolves pronouns ("it", "its RSI", "compare it with TCS") and cleanly respects sidebar stock switches without stale-symbol bleed |
| 🛡️ **Financial Guardrails & Security** | Post-generation policy validator blocks guaranteed-return claims, mislabeled probability statements, ungrounded numbers, and prompt-injection payloads; secrets are scrubbed from logs/errors |
| ⚡ **Conclusion-First Streaming UI** | Real-time SSE streaming with quick takeaways, key-number cards, plain-English explanations, comparison tables, clickable RAG citations, stale-data warnings, and collapsible deep analysis |

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                              QuantEdge System                                │
│                                                                              │
│  ┌──────────────────────────────┐        REST + SSE + WebSocket (Protobuf)   │
│  │  React 19 Frontend (Vercel)  │ ◄────────────────────────────────────────► │
│  │  • Dashboard & StockSelector │                                            │
│  │  • Lightweight Charts (LIVE) │   ┌──────────────────────────────────────┐ │
│  │  • LivePriceScroller         │   │     FastAPI Backend (Render)         │ │
│  │  • FloatingAssistant         │   │                                      │ │
│  │    └─ AskQuantEdgePanel      │   │  ┌────────────────────────────────┐  │ │
│  └──────────────────────────────┘   │  │ Ask QuantEdge Orchestrator     │  │ │
│                                     │  │ • Intent Router & Memory       │  │ │
│  Upstream Providers:                │  │ • Hybrid RAG Retriever         │  │ │
│  • wss://streamer.finance.yahoo.com │  │ • 7 Validated Market Tools     │  │ │
│  • query1/2.finance.yahoo.com (v8)  │  │ • Financial Policy Validator   │  │ │
│  • https://www.screener.in          │  │ • Gemini / OpenAI LLM Adapter  │  │ │
│  • Google Gemini API                │  └────────────────────────────────┘  │ │
│                                     │  ┌──────────────┐ ┌───────────────┐  │ │
│                                     │  │ Dual ML (RF) │ │ Data & WS Svc │  │ │
│                                     │  └──────────────┘ └───────────────┘  │ │
│                                     └───────────────────┬──────────────────┘ │
│                                                         │ SQLAlchemy/Alembic │
│                                                         ▼                    │
│                                     ┌──────────────────────────────────────┐ │
│                                     │   Neon Serverless PostgreSQL         │ │
│                                     │   • stock_data & prediction_history  │ │
│                                     │   • trained_models (serialized pkl)  │ │
│                                     │   • assistant_* (RAG + chat tables)  │ │
│                                     └──────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 🛠️ Tech Stack

### Backend
| Technology | Purpose |
|---|---|
| **Python 3.12.9 + FastAPI + Uvicorn** | High-performance ASGI REST, SSE streaming, and WebSocket server |
| **SQLAlchemy + Alembic + Psycopg2** | ORM, schema migrations, and PostgreSQL integration (`NullPool` for serverless DBs) |
| **Google GenAI SDK (`google-genai`)** | Gemini chat, tool calling, and `768`-dim text embeddings (swappable via provider interface) |
| **Scikit-Learn + Joblib** | Random Forest Classifier + Regressor with DB-backed compressed model storage |
| **Pandas + Pandas-TA** | OHLCV preprocessing and technical indicator calculations (`SMA_20`, `RSI_14`, returns, `volatility_20`) |
| **websockets + Protobuf + curl_cffi** | Real-time Yahoo Finance binary stream decoding and TLS-impersonated Screener.in scraping |
| **yfinance** | Historical ingestion support and symbol compatibility |

### Frontend
| Technology | Purpose |
|---|---|
| **React 19 + Vite 8** | Fast component-based dashboard and floating assistant UI |
| **TradingView Lightweight Charts v4** | Candlestick and area charts with real-time `LIVE` intraday tick updates |
| **Lucide React** | Crisp UI iconography for assistant controls and states |
| **Vanilla CSS + Custom Odometer** | Dark HUD styling, responsive layouts, and animated live price scroller |

### Database, CI & Infrastructure
| Technology | Purpose |
|---|---|
| **Neon Serverless PostgreSQL** | Cloud PostgreSQL storing historical OHLCV bars, trained models, and Ask QuantEdge RAG/chat state |
| **GitHub Actions** | Automated weekday post-market retraining ([daily_retrain.yml](.github/workflows/daily_retrain.yml)) and lint checks ([lint.yml](.github/workflows/lint.yml)) |
| **Vercel + Render** | Edge-hosted React frontend + ASGI Python backend |
| **cron-job.org** | Lightweight `/health` keep-alive pings without touching the database |

---

## 🤖 ML Pipeline Deep Dive

### 1. Feature Engineering (`app/ml/features.py`)
Raw OHLCV bars are transformed into 4 predictive technical features (strictly preserved across assistant updates):

| Feature | Indicator | Window |
|---|---|---|
| `SMA_20` | Simple Moving Average | 20 days |
| `RSI_14` | Relative Strength Index | 14 days |
| `daily_return` | % price change | 1 day |
| `volatility_20` | Rolling std of returns | 20 days |

### 2. Dual Model Training (`app/ml/train.py`)
- **80/20 chronological split** (prevents lookahead bias)
- `RandomForestClassifier` → predicts next-day directional probability (UP / DOWN)
- `RandomForestRegressor` → predicts next-day close price
- Models are serialized into PostgreSQL (`trained_models`) and cached locally as `.pkl` files per ticker

### 3. Multi-Signal Decision Engine (`app/ml/predict.py`)
Signals are synthesized on a weighted scale:

```text
Score = Regressor signal (+/-1.0)
      + Classifier signal (up to +/-1.25)
      + RSI override (+/-0.8)
      + Volatility dampener (x0.5 multiplier)

Score >= +0.8 → BUY  🟢
Score <= -0.8 → SELL 🔴
Otherwise     → HOLD 🟡
```

---

## 🧠 Ask QuantEdge Architecture

When a user sends a message from the floating assistant:
1. **Intent & Follow-Up Resolution (`intent_router.py`)** identifies the query intent, resolves stock symbols/aliases/pronouns (`it`, `compare it with TCS`, active sidebar stock), and extracts requested chart timeframes (`LIVE`, `1M`, `6M`, `1Y`, `5Y`, `MAX`).
2. **Parallel Evidence Gathering (`conversation_service.py`)** runs hybrid RAG retrieval (`pgvector` or JSONB + NumPy + FTS) and relevant backend tool calls concurrently while deduplicating identical calls.
3. **Structured Generation & Guardrails (`evidence_builder.py`, `policy_validator.py`)** enforces conclusion-first JSON/SSE sections (`Quick Takeaway`, `Important Numbers`, `What This Means`, `Risks to Consider`, collapsible `Detailed Analysis`), strips guaranteed-return or probability-mislabeling phrasing, validates cited numbers, and redacts any secrets.

---

## 💻 Local Setup

### Prerequisites
- Python **3.12+** (`3.12.9` pinned in `backend/.python-version`)
- Node.js **18+**
- PostgreSQL database (local PostgreSQL or Neon)
- Optional: Gemini API key (`GEMINI_API_KEY` or `LLM_API_KEY`) for live Ask QuantEdge LLM responses

### 1. Clone the Repository
```bash
git clone https://github.com/anvesh9621/QuantEdge.git
cd QuantEdge
```

### 2. Configure the Backend
```bash
cd backend

# Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\activate      # Windows
# source venv/bin/activate   # macOS / Linux

# Install dependencies
pip install -r requirements.txt
```

Copy [backend/.env.example](backend/.env.example) to `backend/.env` and fill in your credentials:
```env
DATABASE_URL=postgresql://postgres:password@localhost:5432/stock_market
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_api_key
LLM_MODEL=gemini-3.5-flash-lite
EMBEDDING_PROVIDER=gemini
EMBEDDING_MODEL=gemini-embedding-001
ASSISTANT_ADMIN_KEY=replace_with_a_strong_random_key
```

### 3. Migrate & Seed the Database
```bash
# Apply Ask QuantEdge Alembic migrations
alembic upgrade head

# Import historical NIFTY 50 OHLCV data
python import_data.py
```

### 4. Train ML Models (Optional for Local Predict)
```bash
python train_all.py
```

### 5. Run Tests & Start the Backend API
```bash
# Run full backend test suite
pytest tests -v

# Start FastAPI server
uvicorn app.main:app --reload --port 8000
# API docs: http://localhost:8000/docs
```

### 6. Start the Frontend Dashboard
```bash
# In a new terminal
cd frontend
npm install
npm run lint
npm run build
npm run dev
# Dashboard: http://localhost:5173
```

---

## 🚀 Deployment & Automation

QuantEdge is deployed across **Neon + Render + Vercel**, with full details and smoke checks documented in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

- **Render Keep-Alive:** Point external uptime monitors at `GET /health` (lightweight no-DB probe) instead of heavy `/api/stocks` or `/api/train_all` routes.
- **Automated Daily Retraining:** [.github/workflows/daily_retrain.yml](.github/workflows/daily_retrain.yml) runs Monday–Friday at `16:45 IST` (`11:15 UTC`) via GitHub Actions using the `DATABASE_URL` repository secret, refreshes stale OHLCV bars, retrains active tickers directly into Neon DB, and calls `POST /api/models/refresh` on Render.
- **Protobuf Schema:** `backend/app/schemas/pricing_pb2.py` is pre-generated and compiled during startup by `backend/startup.sh`.

---

## 📡 API Reference

### Core Market, Streaming & ML Endpoints
| Method | Endpoint | Description |
|---|---|---|
| `GET` / `HEAD` | `/health` | Lightweight uptime probe (no DB or external API calls) |
| `GET` | `/api/stocks` | List available NIFTY 50 tickers from PostgreSQL (10-min cached) |
| `GET` | `/api/history/{ticker}` | Last 1,000 daily OHLCV bars for charting |
| `GET` | `/api/intraday/{ticker}` | Today's 1-minute intraday bars for `LIVE` chart view (30s cached) |
| `GET` | `/api/predict/{ticker}` | Dual-ML prediction, confidence score, risk level, and reasoning |
| `GET` | `/api/fundamentals/{ticker}` | Live price, market cap, P/E, dividend yield, volume, sector & industry |
| `POST` | `/api/train/{ticker}` | Trigger background training for a single ticker |
| `GET` | `/api/train_all` | Trigger background bulk refresh + retrain (`?skip_update=true` supported) |
| `GET` | `/api/train_all/status` | Inspect current/last bulk-retrain status |
| `GET` / `POST` | `/api/models/refresh` | Clear cached local `.pkl` files so Render reloads fresh DB models |
| `WS` | `/ws/prices/{ticker}` | Real-time price/change tick stream decoded from Yahoo Finance Protobuf |

### Ask QuantEdge Endpoints
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/assistant/health` | Assistant configuration status, active LLM/embedding models, RAG backend & tool list |
| `POST` | `/api/assistant/chat` | Send chat message (`stream: true` for SSE streaming or `false` for structured JSON) |
| `GET` | `/api/assistant/conversations` | List conversations scoped to `X-Assistant-Session` |
| `GET` | `/api/assistant/conversations/{id}` | Retrieve messages and structured metadata for a conversation |
| `DELETE` | `/api/assistant/conversations/{id}` | Delete a session-owned conversation |
| `POST` | `/api/assistant/feedback` | Submit thumbs up/down feedback on an assistant message |
| `GET` / `POST` / `DELETE` | `/api/assistant/knowledge/*` | Admin knowledge base management & reindexing (requires `X-Admin-Key`) |

---

## 📁 Project Structure

```text
QuantEdge/
├── .github/workflows/
│   ├── daily_retrain.yml          # Post-market weekday data refresh & model retrain
│   └── lint.yml                   # Backend ruff & frontend eslint checks
├── docs/
│   └── DEPLOYMENT.md              # Env vars, Alembic migrations & production smoke tests
├── backend/
│   ├── alembic/                   # Database migrations (Ask QuantEdge RAG & chat tables)
│   ├── app/
│   │   ├── assistant/             # Ask QuantEdge: router, RAG, LLM adapters, 7 tools, policy validator
│   │   ├── database/              # SQLAlchemy engine (NullPool) & ORM models
│   │   ├── ml/                    # Feature engineering, RF training & multi-signal prediction
│   │   ├── routes/                # api.py, assistant.py, assistant_knowledge.py
│   │   ├── schemas/               # Pydantic assistant schemas & pricing.proto / pricing_pb2.py
│   │   ├── services/              # data_service.py (v8 chart, Screener.in, sector/industry map)
│   │   ├── main.py                # FastAPI app, lifespan seeding & /ws/prices/{ticker}
│   │   └── ws_manager.py          # Yahoo Protobuf WS fan-out manager
│   ├── tests/                     # Fundamentals tests & assistant Phase 1–6 deterministic test suites
│   ├── .env.example
│   ├── .python-version            # 3.12.9
│   ├── import_data.py
│   ├── requirements.txt
│   ├── startup.sh
│   └── train_all.py
└── frontend/
    ├── src/
    │   ├── components/
    │   │   ├── AskQuantEdgePanel.jsx   # Assistant chat UI, cards, citations & follow-ups
    │   │   ├── AssistantLogo.jsx       # QuantEdge AI logo icon
    │   │   ├── Chart.jsx
    │   │   ├── Dashboard.jsx           # Main trading HUD, LIVE chart & WebSocket handler
    │   │   ├── FloatingAssistant.jsx   # Bottom-right animated launcher & floating window
    │   │   ├── MarkdownContent.jsx     # Safe structured Markdown renderer
    │   │   ├── PredictionCard.jsx
    │   │   └── StockSelector.jsx
    │   ├── utils/
    │   │   └── assistantPresentation.js # Conclusion-first response formatter & Indian number helpers
    │   ├── App.jsx
    │   ├── index.css
    │   └── main.jsx
    ├── Dockerfile
    ├── nginx.conf.template
    └── package.json
```

---

## 📊 Supported Stocks (NIFTY 50)

The historical database holds 49 NIFTY 50 equities (`ADANIPORTS`, `ASIANPAINT`, `AXISBANK`, `BAJAJ-AUTO`, `BAJAJFINSV`, `BAJFINANCE`, `BHARTIARTL`, `BPCL`, `BRITANNIA`, `CIPLA`, `COALINDIA`, `DRREDDY`, `EICHERMOT`, `GAIL`, `GRASIM`, `HCLTECH`, `HDFCBANK`, `HEROMOTOCO`, `HINDALCO`, `HINDUNILVR`, `ICICIBANK`, `INDUSINDBK`, `INFY`, `IOC`, `ITC`, `JSWSTEEL`, `KOTAKBANK`, `LT`, `MARUTI`, `NESTLEIND`, `NTPC`, `ONGC`, `POWERGRID`, `RELIANCE`, `SBIN`, `SHREECEM`, `SUNPHARMA`, `TATAMOTORS`, `TATASTEEL`, `TCS`, `TECHM`, `TITAN`, `ULTRACEMCO`, `UPL`, `VEDL`, `WIPRO`, `ZEEL`, plus legacy `HDFC` and `MM` entries).
- Retired/merged tickers (`HDFC`, `MM`) are excluded from bulk ML retraining and Ask QuantEdge active stock queries.
- `TATAMOTORS` automatically maps to `TMCV` for live Yahoo Finance and Screener.in queries.

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

1. Fork the repository
2. Create your feature branch: `git checkout -b feature/my-feature`
3. Commit your changes: `git commit -m 'feat: add some feature'`
4. Push to the branch: `git push origin feature/my-feature`
5. Open a Pull Request

---

## 📄 License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.

---

<div align="center">

Built with ❤️ for the Indian stock market

**[Live App](https://quantedge-ruddy.vercel.app/)** · **[GitHub](https://github.com/anvesh9621/QuantEdge)** · **[Report Bug](https://github.com/anvesh9621/QuantEdge/issues)** · **[Request Feature](https://github.com/anvesh9621/QuantEdge/issues)**

</div>
