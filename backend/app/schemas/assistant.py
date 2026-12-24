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
    section_heading: Optional[str] = None
    score: Optional[float] = None


class ToolTrace(BaseModel):
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    ok: bool
    duration_ms: float = 0.0
    data_timestamp: Optional[str] = None
    is_stale: Optional[bool] = None
    error: Optional[str] = None


class KeyFact(BaseModel):
    symbol: Optional[str] = None
    label: str
    value: str
    timestamp: Optional[str] = None
    is_stale: bool = False
    source_tool: Optional[str] = None


class AnswerSection(BaseModel):
    heading: str = Field(min_length=1, max_length=120)
    content: str = Field(min_length=1, max_length=8000)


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
    intent: Optional[str] = None
    sections: List[AnswerSection] = Field(default_factory=list)
    sources: List[SourceCitation] = Field(default_factory=list)
    tool_traces: List[ToolTrace] = Field(default_factory=list)
    key_facts: List[KeyFact] = Field(default_factory=list)
    analysis_steps: List[str] = Field(default_factory=list)
    comparison_rows: List[dict[str, Any]] = Field(default_factory=list)
    follow_up_prompts: List[str] = Field(default_factory=list)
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
    retrieval_backend: Optional[str] = None
    knowledge_documents: Optional[int] = None
    registered_tools: List[str] = Field(default_factory=list)
    detail: Optional[str] = None


class KnowledgeDocumentIn(BaseModel):
    slug: str = Field(min_length=2, max_length=120, pattern=r"^[a-zA-Z0-9_-]+$")
    title: str = Field(min_length=2, max_length=255)
    content: str = Field(min_length=10, max_length=200000)
    source_name: str = Field(min_length=2, max_length=255)
    source_url: Optional[str] = Field(default=None, max_length=500)
    source_type: str = Field(default="internal_documentation", max_length=64)
    category: str = Field(min_length=2, max_length=64)
    language: str = Field(default="en", max_length=16)
    access_scope: Literal["public", "private"] = "public"
    topics: List[str] = Field(default_factory=list)


class KnowledgeDocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    slug: str
    title: str
    source_name: str
    source_url: Optional[str] = None
    source_type: str
    category: str
    language: str
    access_scope: str
    version: int
    status: str
    updated_at: datetime
    chunk_count: int = 0
