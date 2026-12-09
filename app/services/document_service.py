"""Ingestion orchestration: validate -> extract -> chunk -> embed -> store."""

import logging
import uuid

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import (
    AppError,
    ExternalServiceError,
    NotFoundError,
    PayloadTooLargeError,
)
from app.models.document import Document, DocumentStatus
from app.schemas.document import ChunkingStrategy, ChunkPreview
from app.services.chunking import Chunk, chunk_pages, get_chunker
from app.services.embedding import EmbeddingService
from app.services.extraction import extract_pages, validate_extension
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)

PREVIEW_CHUNKS = 3


def to_preview(chunk: Chunk) -> ChunkPreview:
    return ChunkPreview(
        chunk_index=chunk.index,
        page_number=chunk.page_number,
        length=len(chunk.text),
        text=chunk.text,
    )


def ingest_document(
    *,
    db: Session,
    vectors: VectorStore,
    embedder: EmbeddingService,
    settings: Settings,
    filename: str,
    content_type: str,
    data: bytes,
    strategy: ChunkingStrategy,
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[Document, list[Chunk]]:
    """Run the full ingestion pipeline. Client errors are raised *before* any DB row exists."""
    validate_extension(filename)
    if len(data) > settings.max_upload_bytes:
        raise PayloadTooLargeError(f"File exceeds the {settings.max_upload_mb} MB limit.")

    chunker = get_chunker(strategy, chunk_size, chunk_overlap)  # validates parameters
    pages = extract_pages(filename, data)
    chunks = chunk_pages(chunker, pages)
    if len(chunks) > settings.max_chunks_per_document:
        raise PayloadTooLargeError(
            f"This document would produce {len(chunks)} chunks (limit "
            f"{settings.max_chunks_per_document}). Use a larger chunk_size or split the file."
        )

    is_pdf = filename.lower().endswith(".pdf")
    document = Document(
        id=uuid.uuid4(),
        filename=filename,
        content_type=content_type,
        file_size_bytes=len(data),
        page_count=len(pages) if is_pdf else None,
        chunking_strategy=strategy.value,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        chunk_count=0,
        embedding_model=embedder.model_name,
        status=DocumentStatus.PROCESSING,
    )
    db.add(document)
    db.commit()

    try:
        embeddings = embedder.embed_documents([c.text for c in chunks])
        vectors.upsert_chunks(document.id, filename, strategy.value, chunks, embeddings)
        document.chunk_count = len(chunks)
        document.status = DocumentStatus.COMPLETED
        db.commit()
    except Exception as exc:
        logger.exception("Ingestion failed for %s", document.id)
        _mark_failed(db, vectors, document, exc)
        if isinstance(exc, AppError):
            raise
        raise ExternalServiceError("Document processing failed.") from exc
    return document, chunks


def _mark_failed(db: Session, vectors: VectorStore, document: Document, exc: Exception) -> None:
    """Best-effort cleanup so no orphaned vectors remain."""
    try:
        vectors.delete_document(document.id)
    except Exception:
        logger.warning("Cleanup of vectors failed for %s", document.id)
    document.status = DocumentStatus.FAILED
    document.error_message = (exc.message if isinstance(exc, AppError) else "Processing failed.")[
        :500
    ]
    db.commit()


def get_document(db: Session, document_id: uuid.UUID) -> Document:
    document = db.get(Document, document_id)
    if document is None:
        raise NotFoundError("Document not found.")
    return document


def delete_document(db: Session, vectors: VectorStore, document_id: uuid.UUID) -> None:
    document = get_document(db, document_id)
    vectors.delete_document(document_id)  # vectors first: a failure keeps the row for retry
    db.delete(document)
    db.commit()
