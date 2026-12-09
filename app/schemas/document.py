"""Request/response schemas for the Document Ingestion API."""

import enum
import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict

from app.models.document import DocumentStatus


class ChunkingStrategy(enum.StrEnum):
    FIXED = "fixed"
    RECURSIVE = "recursive"


class ChunkPreview(BaseModel):
    chunk_index: int
    page_number: int | None
    length: int
    text: str


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    filename: str
    content_type: str
    file_size_bytes: int
    page_count: int | None
    chunking_strategy: str
    chunk_size: int
    chunk_overlap: int
    chunk_count: int
    embedding_model: str
    status: DocumentStatus
    error_message: str | None
    created_at: datetime


class UploadResponse(DocumentResponse):
    """Upload result plus a small preview so chunk boundaries are visible."""

    chunk_preview: list[ChunkPreview]


class ChunkListResponse(BaseModel):
    document_id: uuid.UUID
    total_returned: int
    chunks: list[ChunkPreview]
