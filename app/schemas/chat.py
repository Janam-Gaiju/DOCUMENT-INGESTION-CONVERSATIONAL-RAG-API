"""Schemas for the Conversational RAG API."""

import uuid
from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.booking import BookingStatus

SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    session_id: str = Field(pattern=SESSION_ID_PATTERN, examples=["session_101"])
    message: str = Field(min_length=1, max_length=2000, examples=["What is the refund policy?"])


class SourceRef(BaseModel):
    document_id: uuid.UUID
    filename: str
    chunk_index: int
    page_number: int | None
    score: float


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    intent: Literal["rag", "booking"] = "rag"
    sources: list[SourceRef] = []
    booking: BookingStatus | None = None


class HistoryResponse(BaseModel):
    session_id: str
    messages: list[ChatMessage]
