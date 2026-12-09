"""Thin wrapper over Qdrant: all vector-DB knowledge lives here."""

import logging
import uuid
from dataclasses import dataclass

from qdrant_client import QdrantClient, models

from app.core.exceptions import ExternalServiceError
from app.schemas.document import ChunkPreview
from app.services.chunking import Chunk

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievedChunk:
    document_id: str
    filename: str
    chunk_index: int
    page_number: int | None
    text: str
    score: float


class VectorStore:
    def __init__(self, client: QdrantClient, collection: str) -> None:
        self._client = client
        self._collection = collection

    @staticmethod
    def point_id(document_id: uuid.UUID, chunk_index: int) -> str:
        """Deterministic ID => re-ingesting the same chunk is idempotent."""
        return str(uuid.uuid5(document_id, str(chunk_index)))

    def upsert_chunks(
        self,
        document_id: uuid.UUID,
        filename: str,
        strategy: str,
        chunks: list[Chunk],
        vectors: list[list[float]],
    ) -> None:
        points = [
            models.PointStruct(
                id=self.point_id(document_id, chunk.index),
                vector=vector,
                payload={
                    "document_id": str(document_id),
                    "filename": filename,
                    "chunk_index": chunk.index,
                    "page_number": chunk.page_number,
                    "chunking_strategy": strategy,
                    "text": chunk.text,
                },
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        try:
            for i in range(0, len(points), 100):
                self._client.upsert(self._collection, points=points[i : i + 100], wait=True)
        except Exception as exc:
            logger.exception("Qdrant upsert failed")
            raise ExternalServiceError("Vector database is unavailable.") from exc

    def search(
        self, vector: list[float], top_k: int, min_score: float | None = None
    ) -> list[RetrievedChunk]:
        try:
            result = self._client.query_points(
                self._collection,
                query=vector,
                limit=top_k,
                with_payload=True,
                score_threshold=min_score,
            )
        except Exception as exc:
            logger.exception("Qdrant search failed")
            raise ExternalServiceError("Vector database is unavailable.") from exc
        chunks: list[RetrievedChunk] = []
        for point in result.points:
            payload = point.payload or {}
            page = payload.get("page_number")
            chunks.append(
                RetrievedChunk(
                    document_id=str(payload.get("document_id", "")),
                    filename=str(payload.get("filename", "unknown")),
                    chunk_index=int(payload.get("chunk_index", 0)),
                    page_number=int(page) if page is not None else None,
                    text=str(payload.get("text", "")),
                    score=float(point.score),
                )
            )
        return chunks

    def delete_document(self, document_id: uuid.UUID) -> None:
        try:
            self._client.delete(
                self._collection,
                points_selector=models.FilterSelector(filter=self._doc_filter(document_id)),
                wait=True,
            )
        except Exception as exc:
            logger.exception("Qdrant delete failed")
            raise ExternalServiceError("Vector database is unavailable.") from exc

    def list_chunks(self, document_id: uuid.UUID, limit: int = 50) -> list[ChunkPreview]:
        try:
            records, _ = self._client.scroll(
                self._collection,
                scroll_filter=self._doc_filter(document_id),
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )
        except Exception as exc:
            logger.exception("Qdrant scroll failed")
            raise ExternalServiceError("Vector database is unavailable.") from exc
        previews: list[ChunkPreview] = []
        for record in records:
            payload = record.payload or {}
            text = str(payload.get("text", ""))
            page = payload.get("page_number")
            previews.append(
                ChunkPreview(
                    chunk_index=int(payload.get("chunk_index", 0)),
                    page_number=int(page) if page is not None else None,
                    length=len(text),
                    text=text,
                )
            )
        return sorted(previews, key=lambda c: c.chunk_index)

    @staticmethod
    def _doc_filter(document_id: uuid.UUID) -> models.Filter:
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id", match=models.MatchValue(value=str(document_id))
                )
            ]
        )
