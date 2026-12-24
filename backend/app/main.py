import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from app.assistant.llm import get_embedding_provider
from app.assistant.rag.ingestion import seed_default_knowledge
from app.database.db import engine, Base, SessionLocal
from app.database.models import AssistantDocument, StockData
from app.routes.api import router as api_router
from app.routes.assistant import router as assistant_router
from app.routes.assistant_knowledge import router as assistant_knowledge_router
from app.ws_manager import manager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create tables
Base.metadata.create_all(bind=engine)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Startup ───────────────────────────────────────────────────────────
    # Pre-load all tickers from the DB so the upstream WS subscribes to them
    # immediately, even before any browser client connects.
    try:
        with SessionLocal() as db:
            rows = db.query(StockData.ticker).distinct().all()
            tickers = [r[0] for r in rows]
            manager.set_all_tickers(tickers)
            logger.info(f"Loaded {len(tickers)} tickers from DB for WS subscription.")
            active_docs = db.query(AssistantDocument).filter(AssistantDocument.status == "active").count()
            if active_docs == 0:
                emb = get_embedding_provider()
                if emb.is_configured():
                    seed_default_knowledge(db, embedding_provider=emb)
                    logger.info("Seeded default Ask QuantEdge RAG knowledge base.")
    except Exception as e:
        logger.error(f"Failed startup initialization: {e}")

    manager.start()
    yield

    # ── Shutdown (Task 4) ─────────────────────────────────────────────────
    # Sends clean close frames to every browser client and closes Yahoo upstream.
    await manager.shutdown()


app = FastAPI(
    title="Stock Market Prediction API",
    description="Backend for Stock Market Prediction and Decision Support System",
    version="1.0.0",
    lifespan=lifespan,
)

# Setup CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix="/api")
app.include_router(assistant_router, prefix="/api/assistant", tags=["Ask QuantEdge"])
app.include_router(
    assistant_knowledge_router,
    prefix="/api/assistant/knowledge",
    tags=["Ask QuantEdge Knowledge Admin"],
)


@app.websocket("/ws/prices/{ticker}")
async def websocket_prices(websocket: WebSocket, ticker: str):
    await manager.connect(websocket, ticker)
    try:
        while True:
            # We push data TO the client; just keep the receive loop alive.
            await websocket.receive_text()
    except WebSocketDisconnect:
        # Clean disconnect (browser tab closed normally)
        await manager.disconnect(websocket, ticker)
    except Exception:
        # Abrupt drop (network loss, process kill, etc.) — Task 1 guarantee:
        # cleanup still happens so the client is removed from broadcast list.
        await manager.disconnect(websocket, ticker)


@app.api_route("/", methods=["GET", "HEAD"])
def health_check():
    return {"status": "ok", "message": "Stock Market Prediction API is running"}


@app.api_route("/health", methods=["GET", "HEAD"])
def lightweight_health():
    return {"status": "ok"}


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)
