from sqlalchemy import Column, Integer, String, Float, DateTime, LargeBinary, UniqueConstraint
from datetime import datetime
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
