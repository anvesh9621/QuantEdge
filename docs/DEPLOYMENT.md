# Ask QuantEdge & QuantEdge Deployment Guide

This document covers environment configuration, database migrations, RAG knowledge seeding, deployment on **Neon + Render + Vercel**, and end-to-end smoke verification.

---

## 1. Required Environment Variables

### Backend (`backend/.env` locally, Render Environment Variables in production)

| Variable | Required | Default | Description |
| :--- | :--- | :--- | :--- |
| `DATABASE_URL` | **Yes** | — | PostgreSQL connection URL (Neon serverless Postgres or local Postgres). |
| `LLM_PROVIDER` | **Yes** | `gemini` | Active LLM adapter (`gemini` or `openai`). |
| `LLM_API_KEY` | **Yes*** | — | Unified API key fallback read by the factory when `GEMINI_API_KEY` or `OPENAI_API_KEY` is omitted. |
| `GEMINI_API_KEY` | Optional* | — | Google Gemini API key (takes precedence over `LLM_API_KEY` when `LLM_PROVIDER=gemini`). |
| `LLM_MODEL` | **Yes** | `gemini-3.5-flash-lite` | Chat + tool-calling model identifier. |
| `EMBEDDING_PROVIDER` | Optional | inherits `LLM_PROVIDER` | Embedding provider (`gemini` or `openai`). |
| `EMBEDDING_MODEL` | **Yes** | `gemini-embedding-001` | Embedding model name (`768` dims configured by default). |
| `EMBEDDING_DIM` | Optional | `768` | Embedding output dimensionality. |
| `OPENAI_API_KEY` | Optional | — | API key when `LLM_PROVIDER=openai` / `openai_compatible`. |
| `OPENAI_BASE_URL` | Optional | `https://api.openai.com/v1` | Custom base URL for OpenAI-compatible endpoints. |
| `ASSISTANT_ADMIN_KEY` | **Yes (for admin API)** | — | Protects `/api/assistant/knowledge/*` (`X-Admin-Key` header via constant-time verification). Placeholder defaults disable admin routes (`503`). |
| `ASSISTANT_RATE_LIMIT_PER_MIN` | Optional | `30` | Sliding-window request limit per `X-Assistant-Session` (`<= 0` disables). |

\* Either `LLM_API_KEY` or the provider-specific key (`GEMINI_API_KEY` / `OPENAI_API_KEY`) must be set. Never commit `.env` files or API keys to git.

### Frontend (Vercel Environment Variables / `frontend/.env.local`)

| Variable | Required | Default | Description |
| :--- | :--- | :--- | :--- |
| `VITE_API_URL` | **Yes (prod)** | `http://localhost:8000` | Base URL of the FastAPI backend (`https://quantedge-8mse.onrender.com` in production). |

---

## 2. Local Setup & Migrations

```powershell
# 1. Create and activate Python venv (Python 3.12)
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# 2. Configure environment variables
copy .env.example .env
# Edit backend/.env with DATABASE_URL, LLM_API_KEY (or GEMINI_API_KEY), and ASSISTANT_ADMIN_KEY

# 3. Apply Ask QuantEdge Alembic migrations
alembic upgrade head

# 4. Run tests & lint checks
ruff check --select F,E9,W6 app\assistant app\routes\assistant.py app\schemas\assistant.py tests\assistant
pytest tests\assistant -v

# 5. Start backend locally
uvicorn app.main:app --reload --port 8000
```

Frontend local setup:

```powershell
cd frontend
npm install
npm run lint
npm run build
npm run dev
```

---

## 3. Production Deployment (Neon + Render + Vercel)

### Step A — Neon PostgreSQL
1. Provision a Neon Postgres database (if `pgvector` is installed in the cluster, Ask QuantEdge automatically uses `pgvector_hybrid`; otherwise it transparently falls back to `postgres_jsonb_hybrid` with full-text search).
2. Run Ask QuantEdge migrations against the Neon connection string before or during deploy:
   ```bash
   DATABASE_URL="postgresql://..." alembic -c backend/alembic.ini upgrade head
   ```

### Step B — Render Backend Service
1. Root directory: `backend`
2. Build command: `pip install -r requirements.txt`
3. Start command: `bash startup.sh`
   - `startup.sh` ensures tables exist (`Base.metadata.create_all`), compiles `app/schemas/pricing.proto`, and launches Uvicorn.
   - `app.main` lifespan checks `assistant_documents`; if zero active documents exist and an embedding key is configured, it seeds default educational & QuantEdge methodology documents automatically.
4. Set all backend environment variables in the Render dashboard (`DATABASE_URL`, `LLM_PROVIDER`, `GEMINI_API_KEY` / `LLM_API_KEY`, `LLM_MODEL`, `EMBEDDING_MODEL`, `ASSISTANT_ADMIN_KEY`, `ASSISTANT_RATE_LIMIT_PER_MIN`).
5. Use `/health` (`GET`/`HEAD`) as the lightweight uptime keep-alive probe (does not query the database or hit Yahoo/Gemini).

### Step C — Vercel Frontend Deployment
1. Root directory: `frontend`
2. Framework preset: Vite (`npm run build`, output directory `dist`)
3. Set `VITE_API_URL=https://<your-render-service>.onrender.com` in Vercel Environment Variables.

---

## 4. Knowledge Base Administration (Optional Manual Seed / Reindex)

All `/api/assistant/knowledge/*` routes require `X-Admin-Key: <ASSISTANT_ADMIN_KEY>`:

- **List documents:** `GET /api/assistant/knowledge/documents`
- **Re-seed built-in knowledge:** `POST /api/assistant/knowledge/seed-defaults`
- **Upload / update custom document (versioned automatically):** `POST /api/assistant/knowledge/documents`
- **Reindex existing document chunks:** `POST /api/assistant/knowledge/documents/{doc_id}/reindex`

---

## 5. End-to-End Smoke Checklist

1. `GET https://quantedge-8mse.onrender.com/health` → `200 {"status": "ok"}`
2. `GET https://quantedge-8mse.onrender.com/api/stocks` → `200` returning active NIFTY 50 tickers
3. `GET https://quantedge-8mse.onrender.com/api/assistant/health` → `200` with `"status": "configured"`, `"phase": "phase4_orchestrated"`, valid `"retrieval_backend"`, and `"knowledge_documents" > 0`
4. `POST https://quantedge-8mse.onrender.com/api/assistant/chat` (with `X-Assistant-Session` header, `"message": "What is RSI?"`, `"stream": false`) → `200` returning grounded explanation + citations (`DELETE /api/assistant/conversations/{id}` afterwards to keep DB tidy)
5. `GET https://quantedge-ruddy.vercel.app/` → `200` HTML shell and Ask QuantEdge drawer/page UI functional.

---

## 6. Security & Financial Policy Controls

- **API keys stay backend-only:** Never place `GEMINI_API_KEY`, `LLM_API_KEY`, `OPENAI_API_KEY`, `DATABASE_URL`, or `ASSISTANT_ADMIN_KEY` in `frontend/`.
- **Secret redaction in logs & errors:** Configured keys and `postgres://` URIs are scrubbed before writing error details or assistant messages.
- **Session isolation & rate limiting:** Every conversation/feedback check verifies `X-Assistant-Session` ownership; per-session throttling enforces `ASSISTANT_RATE_LIMIT_PER_MIN`.
- **Financial policy guardrails:** Post-generation checks strip guaranteed-return promises, rewrite mislabeled probability-of-profit claims, flag ungrounded numbers, and prevent untrusted RAG chunks from authorizing fabricated `₹` prices.
