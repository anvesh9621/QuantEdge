"""Pydantic schemas for Ask QuantEdge Phase 1 APIs."""

from datetime import datetime
from typing import Any, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator


class AssistantContext(BaseModel):
    page: str = Field(default="stock_detail", max_length=64)
    selected_symbol: Optional[str] = Field(default=None, max_length=32)
    chart_range: Optional[str] = Field(default=None, max_length=16)
    chart_type: Optional[str] = Field(default=None, max_length=16)

    @field_validator("selected_symbol")
    @classmethod
    def normalize_symbol(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip().upper()
        return cleaned or None


class ChatRequest(BaseModel):
    conversation_id: Optional[str] = Field(default=None, max_length=64)
    message: str = Field(min_length=1, max_length=4000)
    context: AssistantContext = Field(default_factory=AssistantContext)
    stream: bool = True

    @field_validator("message")
    @classmethod
    def strip_nonempty(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Message cannot be empty.")
        return cleaned


class SourceCitation(BaseModel):
    title: str
    url: Optional[str] = None
    document_id: str


class MessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    conversation_id: str
    role: str
    content: str
    structured_content: Optional[dict[str, Any]] = None
    sources: Optional[List[SourceCitation]] = None
    model_name: Optional[str] = None
    prompt_version: Optional[str] = None
    created_at: datetime


class ChatResponse(BaseModel):
    conversation_id: str
    message: MessageOut
    sources: List[SourceCitation] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    disclaimer: str = "Educational information; not investment advice or a guaranteed outcome."


class ConversationSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    title: Optional[str] = None
    selected_symbol: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class ConversationDetail(ConversationSummary):
    messages: List[MessageOut] = Field(default_factory=list)


class FeedbackRequest(BaseModel):
    message_id: str = Field(min_length=1, max_length=64)
    rating: Literal["helpful", "not_helpful"]
    comment: Optional[str] = Field(default=None, max_length=1000)


class FeedbackResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    message_id: str
    rating: str
    created_at: datetime


class AssistantHealthResponse(BaseModel):
    status: Literal["configured", "unconfigured"]
    provider: str
    model: str
    embedding_provider: str
    embedding_model: str
    phase: str
    detail: Optional[str] = None
