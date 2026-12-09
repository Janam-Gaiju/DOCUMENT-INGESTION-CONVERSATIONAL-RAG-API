"""Document Ingestion API."""

import uuid
from typing import Annotated

from fastapi import APIRouter, File, Form, Response, UploadFile, status

from app.core.dependencies import AppSettings, DbSession, Embedder, Vectors
from app.schemas.document import (
    ChunkingStrategy,
    ChunkListResponse,
    DocumentResponse,
    UploadResponse,
)
from app.services import document_service

router = APIRouter()


@router.post("/upload", response_model=UploadResponse, status_code=status.HTTP_201_CREATED)
def upload_document(
    db: DbSession,
    vectors: Vectors,
    embedder: Embedder,
    settings: AppSettings,
    file: Annotated[UploadFile, File(description="A .pdf or .txt file")],
    chunking_strategy: Annotated[ChunkingStrategy, Form()] = ChunkingStrategy.RECURSIVE,
    chunk_size: Annotated[int, Form(ge=50, le=4000)] = 500,
    chunk_overlap: Annotated[int, Form(ge=0, le=1000)] = 100,
) -> UploadResponse:
    """Upload a document, chunk it with the chosen strategy, embed and store it."""
    # Sync endpoint => runs in FastAPI's threadpool, so blocking I/O doesn't stall the loop.
    data = file.file.read(settings.max_upload_bytes + 1)
    document, chunks = document_service.ingest_document(
        db=db,
        vectors=vectors,
        embedder=embedder,
        settings=settings,
        filename=file.filename or "unnamed",
        content_type=file.content_type or "application/octet-stream",
        data=data,
        strategy=chunking_strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    base = DocumentResponse.model_validate(document)
    return UploadResponse(
        **base.model_dump(),
        chunk_preview=[
            document_service.to_preview(c) for c in chunks[: document_service.PREVIEW_CHUNKS]
        ],
    )


@router.get("/{document_id}", response_model=DocumentResponse)
def get_document(document_id: uuid.UUID, db: DbSession) -> DocumentResponse:
    return DocumentResponse.model_validate(document_service.get_document(db, document_id))


@router.get("/{document_id}/chunks", response_model=ChunkListResponse)
def list_document_chunks(
    document_id: uuid.UUID, db: DbSession, vectors: Vectors, limit: int = 50
) -> ChunkListResponse:
    """Inspect the stored chunks (useful to compare chunking strategies)."""
    document_service.get_document(db, document_id)
    chunks = vectors.list_chunks(document_id, limit=min(max(limit, 1), 200))
    return ChunkListResponse(document_id=document_id, total_returned=len(chunks), chunks=chunks)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(document_id: uuid.UUID, db: DbSession, vectors: Vectors) -> Response:
    document_service.delete_document(db, vectors, document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
