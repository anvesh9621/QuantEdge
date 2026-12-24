"""CLI helper to seed default QuantEdge knowledge documents into PostgreSQL."""

from dotenv import load_dotenv

from app.assistant.llm import get_embedding_provider
from app.assistant.rag.ingestion import seed_default_knowledge
from app.database.db import Base, SessionLocal, engine


def main() -> None:
    load_dotenv(".env")
    Base.metadata.create_all(bind=engine)
    emb = get_embedding_provider()
    with SessionLocal() as db:
        summary = seed_default_knowledge(db, embedding_provider=emb)
    print("Knowledge seed complete:", summary)


if __name__ == "__main__":
    main()
