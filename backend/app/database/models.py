from sqlalchemy import (
    JSON,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import relationship
from datetime import datetime
import uuid
from app.database.db import Base

class StockData(Base):
    __tablename__ = "stock_data"

    id = Column(Integer, primary_key=True, index=True)
    ticker = Column(String, index=True)
    date = Column(DateTime, index=True)
    open = Column(Float)
    high = Column(Float)
    low = Column(Float)
    close = Column(Float)
    volume = Column(Float)

class PredictionHistory(Base):
    __tablename__ = "prediction_history"

    id = Column(Integer, primary_key=True, index=True)
    ticker = Column(String, index=True)
    date = Column(DateTime, default=datetime.utcnow)
    prediction = Column(String)  # BUY, SELL, HOLD
    confidence = Column(Float)
    risk_level = Column(String)
    reasoning = Column(String)  # We can store a JSON string or comma-separated list


class TrainedModel(Base):
    __tablename__ = "trained_models"
    __table_args__ = (UniqueConstraint("ticker", "model_type", name="uq_trained_model_ticker_type"),)

    id = Column(Integer, primary_key=True, index=True)
    ticker = Column(String, index=True, nullable=False)
    model_type = Column(String, default="rf", nullable=False)
    classifier_blob = Column(LargeBinary, nullable=False)
    regressor_blob = Column(LargeBinary, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class AssistantConversation(Base):
    __tablename__ = "assistant_conversations"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    session_id = Column(String(64), index=True, nullable=False)
    user_id = Column(String(64), index=True, nullable=True)
    title = Column(String(200), nullable=True)
    selected_symbol = Column(String(32), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

    messages = relationship(
        "AssistantMessage",
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="AssistantMessage.created_at.asc()",
    )


class AssistantMessage(Base):
    __tablename__ = "assistant_messages"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    conversation_id = Column(
        String(36),
        ForeignKey("assistant_conversations.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    role = Column(String(24), nullable=False)  # 'user' | 'assistant' | 'tool'
    content = Column(Text, nullable=False)
    structured_content = Column(JSON, nullable=True)
    sources = Column(JSON, nullable=True)
    tool_metadata = Column(JSON, nullable=True)
    model_name = Column(String(100), nullable=True)
    prompt_version = Column(String(32), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    conversation = relationship("AssistantConversation", back_populates="messages")
    feedback_items = relationship(
        "AssistantFeedback",
        back_populates="message",
        cascade="all, delete-orphan",
    )


class AssistantFeedback(Base):
    __tablename__ = "assistant_feedback"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    message_id = Column(
        String(36),
        ForeignKey("assistant_messages.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    session_id = Column(String(64), index=True, nullable=False)
    user_id = Column(String(64), nullable=True)
    rating = Column(String(24), nullable=False)  # 'helpful' | 'not_helpful'
    comment = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    message = relationship("AssistantMessage", back_populates="feedback_items")
